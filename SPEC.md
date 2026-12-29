# Jinx Language Specification — Phase 0 (v0.1 Draft)

- **Name:** Jinx
- **Extension:** `.jnx`
- **Goal:** One uniform AI and systems language that replaces the split stack (**Python + C++ + CUDA/Metal + Rust**) with one compilable language without a GC, without borrow-checker friction and without FFI glue.

---

## 1. Core Principles (The One-Line Philosophy)

1. **Host = Kernel = Systems**
   The same language writes API/IO code (`fn`), tensor graphs (`@fused fn`) and low-level GPU/SIMD kernels (`kernel fn`). The compiler lowers everything to one uniform IR and generates native machine code for CPU (LLVM/C), Apple Silicon Metal and NVIDIA CUDA/Vulkan.
2. **Compile-time Tensor Shapes & Hardware Contracts**
   Dimensions and precision are part of the type: `tensor<f16>[B, S, D]`. Shape mismatches, wrong layouts and unintended host↔device copies are **compile errors**, not runtime crashes after 2 hours of training.
3. **Region & Value Memory Safety (No GC, no lifetime hell)**
   - By default, **value semantics** apply, with automatic move/copy-on-write (no hidden aliasing).
   - Large buffers and KV caches live in explicit **regions** (`region arena { ... }`). Inside a region, allocation is O(1), and everything is freed deterministically in one go at the end of the block.
   - Mutation is always explicit (`mut`), without the developer having to write lifetime annotations (`'a`, `'static`).
4. **Automatic Kernel Fusion & Zero-Copy**
   Operations in a `@fused` block are fused by the compiler into a single GPU/SIMD kernel without intermediate VRAM writes.
5. **Zero-Friction C-ABI Interop**
   Existing C/C++ libraries (such as `ggml`, `ffmpeg`, OS sockets) can be called directly via `extern "C"` without wrapper code.

---

## 2. Basic Syntax & Types

### Primitive types
- Integers: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `usize`
- Floats (AI-first): `f64`, `f32`, `f16`, `bf16`, `fp8`
- Other: `bool`, `str` (UTF-8 slice), `bytes`

### Tensors & Symbolic dimensions
```jinx
dim B, S, D, H
let x: tensor<f16>[B, S, D] = ...
```
- **Device placement:** `@cpu`, `@gpu`, or `@auto` (default: follows the caller/target).
- **Explicit transfer:** `x.to(@gpu)` — implicit CPU↔GPU copies are forbidden (compile error).
- `.to(...)` may only be used on a tensor, an array literal or a numeric scalar (e.g. `dot(a, b).to(@cpu)`). `.to(@auto)` is forbidden, because it would erase the known device of the value.
- Known methods are `.to(@cpu)` / `.to(@gpu)` and `.transpose(a, b)`. An unknown method (e.g. `.reshape(...)`) is a compile error and is not silently ignored. Region allocators: `r.zeros`, `r.alloc`, `r.ones`, `r.empty`, `r.format`.
- `as` converts only between numeric types (including dimension values) and between numbers and `bool`. Casts from/to `str`, pointers, tensors, structs or results are a compile error.

### Functions & Kernels
- `fn name(a: T) -> R` — normal host/systems function.
- `@fused fn name(...) -> R` — the compiler fuses all tensor ops into minimal kernels.
- `kernel fn name<...>(...)` — direct parallel kernel with `grid_id()`, `block_id()`, `thread_id()` and `shared` memory.

### Memory: `region` & `mut`
```jinx
region scratch(64.MB, @gpu) {
    let mut buf = scratch.alloc<f16>[B, H]
    ...
} // 100% deterministically freed, no GC pause
```

### Error handling
No exceptions. Errors are typed values, with `?` for short propagation:
```jinx
fn load_weights(path: str) -> result<Weights, IoError>
```

---

## 3. Target Architecture (Compiler Pipeline)

```text
.jnx source code
   ↓  Phase 1: Lexer + Parser + AST + Type/Shape checker
Typed Jinx AST (shape-, precision- & region-safe)
   ↓  Phase 2: Jinx Unified IR (JIR) — kernel fusion, layout optimization, region planning
   ├── CPU backend   → C11 / LLVM (x86_64 AVX2/AVX-512, ARM64 NEON/AMX)
   ├── Apple backend → Metal Shading Language (.metal) + Host dispatch (M2 Max)
   └── GPU backend   → CUDA PTX / Vulkan SPIR-V (RTX 3060 etc.)
```

---

## 4. The 5 Reference Examples (Phase 0 Test Set)

All examples are in `examples/` and together form the acceptance test for the Phase 1 parser and type/shape checker:

1. `examples/01_hello_tensor.jnx` — Basic syntax, symbolic shapes, explicit device placement.
2. `examples/02_mlp_fusion.jnx` — `@fused` SwiGLU MLP layer with compile-time dimension check.
3. `examples/03_attention.jnx` — Causal self-attention with a KV cache in a lexical `region`.
4. `examples/04_custom_kernel.jnx` — Low-level `kernel fn` (RMSNorm) that compiles to both Metal and CUDA.
5. `examples/05_streaming_pipeline.jnx` — Systems code + AI inference + `extern "C"` in one `.jnx` file.

---

## 5. Phase 1 — Hardening (implemented in the `jinx` compiler)

### 5.1 Regions
- Every binding has a lexical `scope_depth`; every value that comes from a region (`r.alloc`, `r.zeros`, `r.ones`, `r.empty`, `r.format`) carries `origin_region_name` + `origin_region_depth`, even if it is inside a struct literal.
- A region allocation gets the **device of the region** (`region s(64.MB, @gpu)` → `@gpu`).
- Errors: `return` of region memory, use of a region outside its block, and assigning region memory to a binding with `scope_depth < origin_region_depth` (e.g. an outer `let mut`).
- An array literal `[...]` (including nested `[[...]]`) carries the region origin of its elements (the deepest region wins), just like a struct literal. `[s.zeros<f32>[N]]` therefore cannot escape via `return` or assignment to an outer binding.
- Interprocedural escape via `mut` parameters: a `mut` parameter is treated as if an assignment to it writes back to the caller's argument. The checker computes a summary per function: which `mut` parameter can be overwritten with (part of) which other parameter, including via local variables, field assignments, recursion and passing on to another function. If a call passes a `mut`-bound argument from an outer scope, and the callee can overwrite that `mut` parameter with an argument that is region memory from a deeper region, that is a compile error (e.g. stash(outer, x) with fn stash(mut dst, src) { dst = src }, where x comes from a region). If the callee itself stores region memory in a `mut` parameter, the call with a `mut` binding is also a compile error. A target binding that itself lives inside the same region is allowed.
- Early exit from a region: on a `return` inside one or more regions, the return value is first computed into a temporary variable, then every open region is freed from the inside out (`RegionExit`), and only then does `return` follow. A `?` inside a region does the same on the error path: on an error, all open regions are freed from the inside out before the error returns from the function. On the normal path, each region is freed exactly once at the end of its block.

### 5.2 Dimensions
- Dimensions are polynomials over symbols (`Heads * HeadDim + 1`, `(B + 1) * S`); equality is algebraic (canonical form).
- A symbolic `D` is **not** equal to a literal `4`, unless `dim D = 4` or a `where` clause proves it.
- `where A == B, ...` may appear after the return type of a `fn` and after the generics of a `struct`.
- At a call, the generics are filled in from the argument shapes; then each `where` constraint is checked. If both sides yield a constant and they are unequal, that is a compile error (`where constraint violated`).
- In a struct literal (e.g. P<2, 3> { ... }), the struct's where constraints are checked after the generic arguments are filled in, in the same way as for a function call: if both sides are constant and unequal, that is a compile error (where constraint violated in struct literal).
- A generic parameter may not have the same name as a module-level **constant** `dim` (e.g. `dim B = 2`). Such a declaration is a compile error. Inside the function/struct, the name always refers to the generic parameter, never to the module constant. A symbolic module-level `dim` without a value (e.g. `dim B`) may have the same name as a generic parameter.

### 5.3 Types, `result`, `unsafe`
- Scalar types are checked strictly (`let`, operators, comparisons, arguments, returns). Integer literals fit every integer type, float literals fit every float type; otherwise an explicit `as` cast is required.
- A `result<T, E>` that is discarded as a standalone expression statement is a compile error (must-use). This also applies to a result as an element of an array literal, as an operand of a unary or binary operator, or as the receiver of a method.
- A `let` binding of a `result` that is never read, unpacked with `?` or returned before it goes out of scope (or is shadowed) is a compile error.
- A function with a return type must end with a `return` on every path (definite return). An `if` without `else`, an `if`/`else` in which one branch does not return, a `for` loop (which may run zero times) or a trailing expression without `return` does not count as a return. Jinx has no implicit tail return.
- Calling an `extern "C"` function outside `unsafe { ... }` is a compile error.

### 5.4 Kernel contract
- `shared name: tensor<...>` only inside `kernel fn`.
- `barrier()` only inside `kernel fn`.
- Uniform control flow: `barrier()` may not be inside a divergent branch or loop (`if`, `else`, `for`) in a `kernel fn`. Every thread of the block must reach the same barrier; otherwise the block can deadlock. A `barrier()` after an `if` (on the uniform path) is allowed.
- `barrier()` after a divergent early return: if a return is inside a divergent branch or loop (if, else, for) of a kernel fn, no barrier() may follow later in the same kernel. Threads that returned on that divergent path do not reach the barrier, which can deadlock the block on real GPUs. Instead of an early return, use a guard if <active> { ... } around the global loads/stores, so that all threads participate in the barrier (examples/04_custom_kernel.jnx follows this rule).
- Layout: `tensor<f16, row_major|col_major|strided>[...]` (default `row_major`).

### 5.5 CLI
```
jinx check <file.jnx>   lex, parse, static checks
jinx ast   <file.jnx>   show AST
jinx ir    <file.jnx>   show JIR (after check): DeviceTransfer, RegionEnter/RegionExit, FusedKernel
jinx run   <file.jnx>   check → JIR → C11 → cc -std=c11 -O2 → execute
```
The v0.1 C backend emulates `@gpu` tensors in host memory; `DeviceTransfer` is only a device tag there.

### 5.6 C11 backend (v0.1)
- Tensors keep their real rank and shape. Region allocations with rank >= 1 (r.zeros<f32>[B, S, D]) are supported; the number of elements is the product of the dimensions, with overflow checking.
- Multidimensional indexing a[i, j, ...] (reading and writing, including +=) is row-major and is bounds-checked at runtime.
- Real CPU implementations: @ (matmul, 2D, batched ND with broadcasting of batch dimensions, and matrix-vector), .transpose(a, b) (including negative axes), silu, softmax(x, axis: k) (numerically stable, default last axis) and causal_mask (column > row becomes -inf).
- region.format("... {} ...", args) creates a string in the region (freed with the region). Supported arguments: integers, floats, bool, str.
- result<T, E> is generated as its own C struct { bool is_ok; T ok; E err; } for each combination of T and E, so also result<tensor<f32>[N], str>. ? propagates the error on the error path, even if the caller's ok type differs.
- extern "C" parameters of type str or *const u8 are passed as const char *, so calls to libc functions such as strlen compile without pointer-signedness warnings.
- Generic dimensions used as values (e.g. HeadDim as f16) are read at runtime from the shape of a tensor parameter.

---

## 0. Core Principles and Language Vision (addition of 27 December 2026)

- **Five paradigms in one language.** JNX unites **Python** (productivity and readability), **C++** (performance and systems control), **PHP** (web and safe responses), **SQL** (parameterized data and query processing) and **JavaScript** (JSON and frontend/web interoperability) in one coherent language. See section 7.
- **Human-centered design.** The end user is central instead of the machine: people are no longer subordinate to the technology, and `.jnx` should feel intuitive to people from every background, without unnecessary toolchain friction or cryptic syntax.
- **JNX as the new Python and new AI standard**, with one single-file `.jnx` format for model, encoding, runtime logic and hardware abstraction.

## 6. Single-file `.jnx` container format (JNXC v1.0) — "MP3/MP4 for AI"

This specification describes exactly the format implemented in `src/container.rs` (compiler: `jinx pack`, `jinx sign`, `jinx verify`, `jinx unpack`) and in `runtime/jx_gguf.c` (`jx_jnxc_write_file`, `jx_jnxc_find_section`). Textual `.jnx` source files remain plain UTF-8 text; a container is recognized by its magic bytes.

### 6.1 Magic bytes

| Offset | Size | Value |
|---:|---:|---|
| 0 | 8 | `4A 4E 58 46 49 4C 45 00` = ASCII `JNXFILE` followed by a NUL byte |

### 6.2 Header (64 bytes, all multi-byte fields little-endian)

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 8 | `magic` | `JNXFILE\0` |
| 8 | 2 | `version_major` | u16, currently 1 |
| 10 | 2 | `version_minor` | u16, currently 0 |
| 12 | 4 | `flags` | u32: bit 0 = SIGNED (signature section present), bit 1 = HAS_GGUF, bit 2 = HAS_WEIGHTS; all other bits must be 0 |
| 16 | 4 | `section_count` | u32, at most 1024 |
| 20 | 4 | `header_size` | u32, must equal 64 + 32 × `section_count` |
| 24 | 8 | `file_size` | u64, must equal the actual file size (at most 64 GiB) |
| 32 | 32 | `sha256` | SHA-256 over the whole file, with these 32 bytes themselves treated as zero |
| 64 | 32 × n | section table | n = `section_count` |

### 6.3 Section table (32 bytes per section, little-endian)

| Offset in entry | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 4 | `kind` | u32 section type |
| 4 | 4 | `flags` | u32, must be 0 |
| 8 | 8 | `offset` | u64, absolute from the start of the file, multiple of 8 |
| 16 | 8 | `size` | u64, size in bytes |
| 24 | 8 | `reserved` | u64, must be 0 |

Section types:

| `kind` | Name | Content |
|---:|---|---|
| 1 | source | runtime logic: UTF-8 `.jnx` source text (required, exactly one) |
| 2 | weights | embedded model storage: compact tensors (`f16`/`bf16`/`fp8`), in the test MLP as a blob `JXW1` + version + f16-w1 + bf16-w2 + f16-x0 |
| 3 | gguf | native GGUF v3 payload (magic `GGUF`, version 3), included unchanged |
| 4 | profile | hardware abstraction profile (UTF-8 text) |
| 5 | signature | 32 bytes HMAC-SHA256 (optional) |

Validation rules (both implementations): every section lies after the header and within the file; `offset + size` must not overflow; sections must not overlap; each section type occurs at most once; the flag bits must match the sections present; the source section is required. Every violation leads to rejection, never to partial loading.

### 6.4 Embedded model storage

- Compact storage uses the same encodings as the Jinx runtime: `f16` (IEEE binary16, 2 bytes), `bf16` (2 bytes), `fp8` (OCP E4M3, 1 byte), plus GGUF types F32 (0), F16 (1), Q8_0 (8), BF16 (30) and F8_E4M3 (43).
- The GGUF payload remains a fully valid GGUF v3 file and can also be used on its own.
- The embedded approach compiles the same compact weights as a byte array into one binary (`benchmarks/gguf/embedded_mlp.jnx` / `mlp_embedded`), without an external model file.

### 6.5 Checksum and signature

- **Checksum:** SHA-256 (FIPS 180-4) over the whole file with the `sha256` field (offset 32..64) set to zero. It is checked on every `jinx verify` and every container read, with a constant-time comparison.
- **Signature (optional):** section 5 contains HMAC-SHA256 over the whole file, with both the `sha256` field and the 32 signature bytes themselves set to zero. The key comes exclusively from `--key-file <path>` or the environment variable `JNX_SIGNING_KEY`, must be at least 16 bytes and is never stored in code or in a file. In addition, Ed25519 (RFC 8032) is implemented in pure Rust std (`src/ed25519.rs`, checked against RFC 8032 test vectors 1, 2 and 3). An Ed25519 signature section is 97 bytes: algorithm ID 2, 32 bytes public key and 64 bytes signature; what is signed is `"JNXC-SIG-v1\0" || sha256(manifest)`, where the manifest is the file with the checksum field and signature bytes set to zero. A 32-byte section remains the backward-compatible HMAC-SHA256 (algorithm 1); a 33-byte section starting with byte 1 is HMAC-SHA256 with an explicit algorithm ID. Reading and verification are streamed in blocks of 64 KiB.
- **Textual `.jnx` source:** `jinx sign <source.jnx>` writes a sidecar `<source.jnx>.jxsig` with the lines `JNXSIG1`, `sha256 <hex>` and optionally `hmac-sha256 <hex>`.

### 6.6 Versioning

- Readers reject a `version_major` other than 1.
- A higher `version_minor` within major 1 is allowed, provided no unknown flag bits, section types or section flags are used; unknown values are rejected rather than ignored.
- New section types or flag bits require a new major version or an explicitly documented minor extension that lets old readers reject them safely.

### 6.7 CLI

```
jinx pack <source.jnx> -o <out.jnx> [--weights <bin>] [--gguf <model.gguf>] [--profile <file>] [--sign] [--key-file <path>]
jinx sign <file.jnx> [--key-file <path>] [--checksum-only]
jinx verify <file.jnx> [--key-file <path>] [--require-signature]
jinx unpack <container.jnx> --list
jinx keygen <path>                       (Ed25519 private key, 0600 on Unix, plus <path>.pub)
jinx sign <container.jnx> --ed25519 <private key>
jinx verify <container.jnx> --pubkey <public key> [--require-signature]
jinx run <container.jnx> [--pubkey <pub> | --key-file <key> | --allow-unsigned] [--timeout <sec>] [--max-mem-mb <MiB>]
```

`jinx run` on a container first checks the SHA-256, then requires the signature (unsigned or unverifiable only with `--allow-unsigned`), then the source section (at most 16 MB, no NUL). `extern "C"` remains disabled by default. The executed program gets a default time limit of 30 s (`--timeout 0` disables it), a memory limit of 16 GiB (`--max-mem-mb`, not with `--debug` because of ASan), at most 256 open files and at most 1 GiB per written file; on Unix it runs in its own process group, which is stopped completely on timeout, on Linux with `PR_SET_NO_NEW_PRIVS`, and on Windows in a Job Object with `KILL_ON_JOB_CLOSE`. On Linux the memory limit is the kernel address-space cap `RLIMIT_AS`. macOS does not enforce `RLIMIT_AS` (Apple Silicon rejects lowering it, and older macOS accepts the call without applying it) and also does not enforce `RLIMIT_DATA`. On macOS, `jinx run` still tries those limits, then samples the process `phys_footprint` and stops the process group when it exceeds `--max-mem-mb`. That check is sampled, so a spike between polls can briefly overshoot, and it measures resident footprint rather than reserved address space. CPU time, open-file count, written-file size, the process group, and the wall-clock timeout are still applied on macOS.

## 7. Five paradigms in one language: Python + C++ + PHP + SQL + JavaScript (GB-62)

JNX is intended as a **global standard** for AI, systems, web and data, with the **human and end user at the center**. Five paradigms come together in one language and one single-file `.jnx` format:

| Paradigm | Role in JNX | What works now |
|---|---|---|
| **Python** | productivity, readability, AI | Python-like syntax, `result`, tensors, regions |
| **C++** | performance and systems | C11 backend, C-ABI (`jinx build --shared`), region memory, bounds checks |
| **PHP** | web and safe responses | `html_escape`, `http_response` (section 7.1) |
| **SQL** | declarative, parameterized data | in-memory tables with parameter binding (section 7.2) |
| **JavaScript** | JSON and frontend/web interoperability | `json_escape`, JSON contract, `integrations/jinx_client.mjs` (section 7.3) |

All functions below are built-in functions (builtins) of the compiler and the C11 runtime (`src/runtime.c`). They are zero-dependency, copy their input into a new heap string managed by the heap tracker, and may therefore also return a result from a `region`. A wrong number of arguments or wrong types are rejected by `jinx check`.

### 7.1 PHP layer: web and HTML with automatic XSS escaping

| Function | Type | Meaning |
|---|---|---|
| `html_escape(s: str) -> str` | text | replaces `&`, `<`, `>`, `"`, `'` with `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&#39;` |
| `http_response(status: integer, content_type: str, body: str) -> str` | text | builds a complete HTTP/1.1 response |

`http_response` always sets these headers: `Content-Length` (exact byte length of the body), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` and `Cache-Control: no-store`.

Rejection (fixed `400 Bad Request` response that does not echo any of the input):
- `status` outside 100..599;
- `content_type` empty, longer than 128 bytes, or containing a character outside `A-Z a-z 0-9 / ; = space - . + _`. As a result, `\r`, `\n`, NUL and other control characters are rejected: **CRLF header injection is impossible**.

Example: `examples/06_web_php.jnx` renders a page in which `<script>alert(1)</script>` appears as `&lt;script&gt;alert(1)&lt;/script&gt;`, and shows that a CRLF attack yields a 400.

### 7.2 SQL layer: in-memory tables with parameterized queries

| Function | Type | Meaning |
|---|---|---|
| `sql_create(name: str) -> i64` | handle | new table (max. 16); -1 for an invalid name (`[A-Za-z0-9_]+`, max. 63) or when full |
| `sql_add_column(t: i64, column: str) -> i64` | index | add a column (max. 8, only before the first row); -1 on error |
| `sql_insert_begin(t: i64) -> i64` | row | opens a new empty row (max. 1024); -1 on error |
| `sql_insert_set(t: i64, column: str, value: str) -> bool` | bool | sets a cell of the most recently opened row; the value is copied literally (max. 4096 bytes) |
| `sql_count_where(t: i64, column: str, value: str) -> i64` | count | `SELECT COUNT(*) WHERE column = <parameter>`; -1 for an unknown table/column |
| `sql_select_where(t: i64, column: str, value: str) -> str` | text | `SELECT * WHERE column = <parameter>`; one line per row, cells separated by ` | ` |
| `sql_sum_where(t: i64, sum_column: str, column: str, value: str) -> f64` | number | `SELECT SUM(sum_column) WHERE column = <parameter>`; non-numeric cells are not counted |
| `sql_escape(s: str) -> str` | text | creates an SQL literal `'...'` with `''` for every `'` (only for export/display) |

**Security model:** there is no SQL text parser. A filter value is always compared byte for byte (on both length and content) as a literal value and is never executed as query logic. Input such as `' OR '1'='1` therefore yields 0 rows, unless a cell literally contains that text. **SQL injection is impossible by construction.**

Example: `examples/07_data_sql.jnx`.

Limitations (honestly): tables live only in the process memory (no disk storage), all cells are text, and there are only equality filters on a single column.

### 7.3 JavaScript layer: JSON, web interoperability and JS bindings

| Function | Type | Meaning |
|---|---|---|
| `json_escape(s: str) -> str` | text | escapes a string for use inside JSON quotation marks |

`json_escape` escapes `"` and `\`, writes `\n \r \t \b \f` and all other control characters `< 0x20` as `\u00XX`, and writes `<`, `>` and `&` as `\u003C`, `\u003E`, `\u0026`, plus U+2028/U+2029 as `\u2028`/`\u2029`. The output is valid JSON and never contains `<`, so `</script>` cannot break out of a `<script>` block in HTML.

**JSON contract (version 1):** a JNX program writes one JSON object to stdout (possibly after status lines; the client reads the last non-empty line) with `versie: 1` and the fields `gebruiker`, `melding`, `html` (strings) and `bezoekers` (integer >= 0). See `integrations/js_bridge.jnx`.

**JS client:** `integrations/jinx_client.mjs` is an ES module without dependencies for Node.js. It starts `jinx run`, reads exclusively with `JSON.parse`, validates size (max. 1 MiB), type, version and fields, and displays text only via `textContent`. No `eval`, `Function()` or `innerHTML` is used. For direct integration in other languages, `jinx build --shared` provides the C-ABI (`jx_abi_validate_buf`, `jx_shared_run`).

Example: `examples/08_json_js.jnx`.

### 7.4 Tests

`tests/run_tests.sh` contains tests for all three layers, including negative security tests (XSS, CRLF header injection, SQL injection, wrong arguments, invalid JSON) and strict C11 and ASan/LSan/UBSan checks on the new files.

## 8. Web, data and systems paradigms in one JNX language (GB-64)

Besides Python, C++, PHP, SQL and JavaScript, JNX also bundles safe core building blocks for CSS, HTML markup, HTTP clients (cURL-style), YAML/TOML configuration, regular expressions, shell arguments, TypeScript-style schema validation and Go-style pipelines. Everything is zero-dependency: pure Rust `std` in the compiler and the C11 standard library in `src/runtime.c`. Rejected input always returns an empty string (for `str` functions) or `false` (for `bool` functions): fail-closed.

| Function | Layer | Meaning |
|---|---|---|
| `css_escape(s: str) -> str` | CSS | escapes every character outside `[A-Za-z0-9_-]` as `\HH ` |
| `css_rule(selector: str, prop: str, val: str) -> str` | CSS | builds `selector { prop: val; }` if all parts are safe |
| `html_tag(tag: str, text: str) -> str` | HTML | `<tag>html_escape(text)</tag>` for tags from the allowlist |
| `http_url_safe(url: str) -> bool` | HTTP client | `true` only for http(s) to a public host |
| `http_request_build(method: str, host: str, path: str) -> str` | HTTP client | builds an HTTP/1.1 request |
| `config_get(doc: str, key: str) -> str` | YAML/TOML | reads `key: value` or `key = value` |
| `regex_match(pattern: str, text: str) -> bool` | Regex | linear pattern search (Pike VM) |
| `shell_arg_safe(arg: str) -> bool` | Shell | `false` for NUL, newline or other control characters |
| `shell_quote(arg: str) -> str` | Shell | POSIX single-quote quoting |
| `schema_check_type(val: str, expected_type: str) -> bool` | TypeScript-style | validates `int`, `float`, `bool`, `email`, `url` |

### 8.1 CSS (safe styling without CSS injection)

`css_rule` uses allowlists: the selector may contain only letters, digits, space and `# . - _ : > + ~ * [ ] = " ' ,`; the property only `a-z` and `-`; the value only letters, digits, space and `# . - _ % , ( ) / " ' + !`. As a result, `{`, `}`, `;`, `<`, `>`, `\` and `@` can never break out of the rule. In addition, a normalization step (lowercase, CSS comments and escapes decoded, whitespace and NUL removed) scans for `javascript:`, `vbscript:`, `expression(`, `@import`, `</style`, `<`, `behavior:`, `-moz-binding` and `@charset`. Control characters and CRLF are rejected. `css_escape` rejects the same dangerous constructs and control characters.

### 8.2 HTML / UI markup (XSS-safe)

`html_tag` only allows these tags: `div p span h1 h2 h3 ul ol li a section article header footer nav main button code pre strong em table tr td th`. `script`, `iframe`, `svg`, `style` and tags with attributes (such as `div onclick=...`) are rejected, so `on*` handlers cannot be injected via the tag name. The content is always escaped with `html_escape`. In doing so, an existing off-by-one in `html_escape` was fixed: `&quot;` is 6 characters but was counted as 5, which truncated text containing quotation marks and wrote one byte past the buffer.

### 8.3 Safe cURL / HTTP client building blocks (SSRF and CRLF protected)

`http_url_safe` accepts only `http://` and `https://`. Rejected are, among others, `file:`, `gopher:`, `javascript:`, CRLF and other control characters, spaces, backslashes, non-ASCII, userinfo (`@`), `localhost` and its subdomains, `.local`/`.internal`, metadata names, loopback (`127.0.0.0/8`, `::1`), `0.0.0.0/8`, `10/8`, `172.16/12`, `192.168/16`, `169.254/16` (cloud metadata), `100.64/10`, multicast/reserved, and IPv6 ULA/link-local/multicast. IPv4 is also recognized in decimal, octal, hexadecimal and shortened form (`2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`); IPv4-mapped, IPv4-compatible and NAT64 IPv6 are checked on the embedded IPv4 address.

`http_request_build` only allows `GET`, `POST`, `PUT` and `DELETE`, applies the same host check to the `Host` header, requires a path that starts with `/` without spaces or control characters, and produces a complete request with `User-Agent`, `Accept` and `Connection: close`.

Limitation: these are building blocks for validation and request construction. JNX does not perform a network or TLS connection itself; DNS rebinding (a public name that later points to a private IP) can only be caught at the actual connection.

### 8.4 YAML / TOML / configuration (zero-dep)

`config_get` reads both `key: value` (YAML style) and `key = "value"` (TOML style), line by line. The key must consist of `[A-Za-z0-9_.-]` (max. 128 characters), so key injection with `:`, `=` or line breaks is impossible. Documents with NUL bytes or larger than 16 MiB are rejected. Values between single or double quotation marks are unquoted, comments (`#` at the start or after a space) are removed, section headers `[section]` are skipped and the first match wins. Code is never executed. Limitation: no nested YAML/TOML structures, lists or multi-line values.

### 8.5 Safe, ReDoS-free regex

`regex_match` compiles the pattern to a Thompson NFA and simulates it with a Pike VM: all active states are tracked in parallel per character, without backtracking. The running time is O(pattern length × text length), also for classic ReDoS patterns such as `(a+)+$`. Supported: literals, `.`, `*`, `+`, `?`, `^` (start), `$` (end), `[a-z]`, `[^...]`, groups `( )`, alternation `|` and escapes with `\`. The search is unanchored unless `^`/`$` are used. An invalid pattern, an empty pattern, a pattern longer than 512 characters or text longer than 16 MiB returns `false`. Limitation: byte-based (no Unicode classes), no `{n,m}`, no captures.

### 8.6 Safe argv shell, TypeScript-style schema validation and Go-style pipeline

`shell_arg_safe` rejects NUL, line breaks and other control characters. `shell_quote` puts the argument between single quotation marks and replaces `'` with `'\\''`, so `$(rm -rf /)`, backticks and `;` remain literal. Intended for safely constructing arguments; JNX does not start a shell itself.

`schema_check_type` checks `int` (optional sign, 1–19 digits), `float` (decimal with optional exponent, no `nan`/`inf`), `bool` (`true`/`false`), `email` (one `@`, allowed characters, domain with a dot) and `url` (same policy as `http_url_safe`).

Go-style pipeline: small functions pass values to the next step, and each step rejects unsafe input itself. Example in `examples/11_config_regex_shell.jnx`: read config (`config_get`) → validate schema (`schema_check_type`) → check pattern (`regex_match`) → create a safe shell argument (`shell_quote`).

### 8.7 Examples and tests

Examples: `examples/09_style_css_html.jnx`, `examples/10_http_curl_client.jnx`, `examples/11_config_regex_shell.jnx`. `tests/run_tests.sh` contains positive and negative tests for all parts (XSS, CSS injection, SSRF, CRLF, ReDoS, config, shell quoting, type errors) plus strict C11 and ASan/LSan/UBSan checks.


## 9. Targets, C-ABI v1001 and CLI security (as of 28-12-2026)

- **WebAssembly 1.0 target (`jinx build --target wasm <file.jnx> -o <out.wasm>`):** zero-dependency binary WASM generator (`src/codegen_wasm.rs`, header `\0asm\x01\0\0\0`) for scalar functions (`i32`, `i64`, `f32`, `f64`, `bool`), arithmetic, control flow (`if/else`, `for .. in a..b`), casts and function calls. Host constructs (`extern "C"`, `unsafe`, regions, tensors) are rejected with explicit compile errors.
- **`@gpu` integration and Vulkan backend:** `src/runtime.c` links `@gpu` `matmul` and `vec_add` to `runtime/gpu/jx_gpu.h` via `--gpu-backend <cpu|vulkan>` (`-DJX_GPU_LINKED`) with automatic deterministic CPU fallback. `runtime/gpu/jx_gpu_vulkan.c` implements the same ABI without compile-time Vulkan SDK dependencies.
- **Uniform versioned C-ABI (v1001):** `jx_buf_t` contains `abi_version = 1001` and `struct_size = sizeof(jx_buf_t)` (identical in `jinx build --shared` and `benchmarks/integration/jx_abi.h`). In library mode (`#ifdef JX_SHARED_LIB`), runtime errors are caught via thread-local `setjmp`/`longjmp` (`JX_ABI_ERR_RUNTIME = 11`, `jx_abi_last_error()`) without `abort()`. All runtime state is thread-local.
- **Container and CLI hardening:** `jinx pack` streams in 64 KiB blocks and fully validates GGUF v3 (also during `verify`); `jinx verify` without a key on signed containers returns exit code `3` (`NIET GECONTROLEERD`, unless `--checksum-only`); output commands refuse to overwrite without `--force`, Windows-reserved device names and UNC paths; `choose_cc()` requires an absolute `$CC` path and skips relative `PATH` directories (`.`).
