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

- **Core language for AI and systems programming.** JNX is compared only with **C++**, **Rust**, **Blood** and **Python**. Earlier SQL, JSON, HTML/CSS, PHP/web, HTTP, shell, regex and configuration builtins have been removed. See section 7.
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

## 7. Scope: core language, compared with C++, Rust, Blood and Python

JNX focuses on its core language for AI and systems programming. The built-in SQL, JSON, HTML/CSS, PHP/web, HTTP client, shell, regex and configuration functions that earlier versions added (GB-62 and GB-64) have been removed. Calling one of them is now a `jinx check` error (`unknown function`).

Comparisons and positioning of JNX are made only against **C++**, **Rust**, **Blood** and **Python**. The side-by-side MLP benchmark in `benchmarks/` (`mlp_bench.jnx`, `mlp_bench.cpp`, `mlp_bench.rs`, `mlp_bench.py`) covers C++, Rust and Python; see `benchmarks/RESULTS.md`. Blood (a memory-safe systems language that compiles to native code and WebAssembly) is a comparison target, but there is no Blood version of the benchmark and no measured Blood numbers in this repository.

Core string operations that remain: string literals, `print`, `region.format`, concatenation with `+`, byte-exact `==`/`!=` and `.len`.


## 9. Targets, C-ABI v1001 and CLI security (as of 28-12-2026)

- **WebAssembly 1.0 target (`jinx build --target wasm <file.jnx> -o <out.wasm>`):** zero-dependency binary WASM generator (`src/codegen_wasm.rs`, header `\0asm\x01\0\0\0`) for scalar functions (`i32`, `i64`, `f32`, `f64`, `bool`), arithmetic, control flow (`if/else`, `for .. in a..b`), casts and function calls. Host constructs (`extern "C"`, `unsafe`, regions, tensors) are rejected with explicit compile errors.
- **`@gpu` integration and Vulkan backend:** `src/runtime.c` links `@gpu` `matmul` and `vec_add` to `runtime/gpu/jx_gpu.h` via `--gpu-backend <cpu|vulkan>` (`-DJX_GPU_LINKED`) with automatic deterministic CPU fallback. `runtime/gpu/jx_gpu_vulkan.c` implements the same ABI without compile-time Vulkan SDK dependencies.
- **Uniform versioned C-ABI (v1001):** `jx_buf_t` contains `abi_version = 1001` and `struct_size = sizeof(jx_buf_t)` (identical in `jinx build --shared` and `benchmarks/integration/jx_abi.h`). In library mode (`#ifdef JX_SHARED_LIB`), runtime errors are caught via thread-local `setjmp`/`longjmp` (`JX_ABI_ERR_RUNTIME = 11`, `jx_abi_last_error()`) without `abort()`. All runtime state is thread-local.
- **Container and CLI hardening:** `jinx pack` streams in 64 KiB blocks and fully validates GGUF v3 (also during `verify`); `jinx verify` without a key on signed containers returns exit code `3` (`NIET GECONTROLEERD`, unless `--checksum-only`); output commands refuse to overwrite without `--force`, Windows-reserved device names and UNC paths; `choose_cc()` requires an absolute `$CC` path and skips relative `PATH` directories (`.`).
