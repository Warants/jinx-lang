# AGENTS.md — guide for AI agents working with JNX

JNX is an experimental compiled language (files end in `.jnx`). The compiler is the Rust program `jinx`. It checks a source file, lowers it to C11, compiles that C with the system C compiler, and runs the result.

Read this file first. The full language rules are in [SPEC.md](SPEC.md). Working programs are in [examples/](examples/).

## Build the compiler

Requirements: Rust (edition 2021, `cargo`) and a C compiler (`cc`, `clang` or `gcc`). There are no third-party Rust dependencies.

```sh
cargo build --release
```

The binary is `target/release/jinx`. The test suite uses that path by default:

```sh
bash tests/run_tests.sh
```

### macOS

The checked-in `bin/jinx` is a Linux x86-64 ELF binary. It does not run on macOS. Build from source instead:

```sh
xcode-select --install   # once, if the Command Line Tools are missing
cargo build --release
./target/release/jinx check examples/01_hello_tensor.jnx
```

`jinx run` calls the system C compiler. On macOS that is Apple `clang` from the Command Line Tools. If you set `CC`, it must be an absolute path (for example `/usr/bin/clang`). A relative `CC`, or a `CC` containing `..`, is rejected.

## CLI

```text
jinx check <file.jnx>                 lex, parse, static checks
jinx ast   <file.jnx>                 print the AST
jinx ir    <file.jnx>                 print the IR
jinx run   <file.jnx|container.jnx>   check, generate C11, compile, run
jinx build --shared <file.jnx> -o <lib>
jinx build --target wasm <file.jnx> -o <out.wasm>
jinx build --target riscv64 <file.jnx> -o <out>
jinx pack | sign | verify | unpack | keygen
```

Useful flags:

- `--timeout <sec>` — time limit for the program started by `jinx run` (default 30 s for containers; `0` disables it).
- `--max-mem-mb <MiB>` — memory limit for that program. Linux enforces it as an address-space cap (`RLIMIT_AS`). macOS cannot enforce `RLIMIT_AS`; `jinx run` then samples physical footprint and stops the process if it exceeds the limit.
- `--allow-extern` — opt in to `extern "C"`. It is off by default.
- `--allow-extern-fn=<name>` — allow only the named extern symbols (repeatable).
- `--emit-c <out.c>` — also write the generated C.
- `--force` — allow overwriting an existing output file.

Start with `jinx check`. Use `jinx run` only after check succeeds.

## Safe run flags

Prefer a time limit and a memory limit when running code you did not write, or code an agent just generated:

```sh
./target/release/jinx run --timeout 10 --max-mem-mb 512 script.jnx
```

Do not pass `--allow-extern` unless the script really needs a C function, and then prefer `--allow-extern-fn=<name>`. Do not pass `--allow-unsigned` for a container unless you intend to run an unsigned or unverifiable container. Output files are not overwritten unless you pass `--force`.

## Core syntax

Comments are `//` to the end of the line. `#` is not a comment.

A file usually starts with `module name`, but that line is optional.

```jnx
fn add(a: i64, b: i64) -> i64 {
    return a + b
}

fn main() {
    let mut total: i64 = 0
    for i in 0..5 {
        total = total + i
    }
    print("total", total, add(2, 3))
}
```

- `jinx run` needs a `fn main()`. A file without `main` can pass `jinx check` and still fail at link time with `undefined reference to main`. `examples/04_custom_kernel.jnx` is such a file.
- Types can be written (`let x: i64 = 1`) or inferred (`let x = 1`).
- Mutation requires `mut`: `let mut n: i64 = 0`.
- Loops are `for i in 0..n`. There is no `while`.
- Conditions are `if` / `else`.
- A function with a return type must `return` on every path. There is no implicit tail return.
- `print(a, b, c)` prints its arguments separated by spaces.
- Regions: `region name(1.MB) { ... }`. Allocations and `name.format(...)` belong to that region and are freed when the block ends.
- Errors are values: `result<T, E>`, `ok(...)`, `err(...)`, `?`. A discarded result is a compile error.
- `extern "C"` calls must be inside `unsafe { ... }`, and extern is disabled unless you opt in.
- `include "path.jnx"` (top level only) splices another file's `dim`/`fn`/`struct` items into this module. It is recursive, include-once and cycle-safe; the path is relative to the including file.
- Tensor matmul is `@`. Device placement is `@cpu` / `@gpu`, and copies must be explicit (`x.to(@gpu)`).

## Common pitfalls

These were checked against the current compiler:

1. **String `+` concatenates.** `"a" + "b"` gives a new heap string. Only `str + str` is allowed; `str + int` is a `jinx check` error.
2. **String `==` and `!=` compare byte for byte** (length-aware). Ordering comparisons on strings are not defined. `s.len` gives the byte length.
3. **No `while`.** It is not a keyword. The error is `unknown variable 'while'`. Use `for i in a..b`.
4. **`&&`, `||` and `!` work on `bool` operands.** A non-bool operand is a `jinx check` error.
5. **`format` lives on a region.** Write `r.format("x={}", n)` inside `region r(1.MB) { ... }`. The syntax `region r { ... }` is rejected (`expected '(', found '{'`).
6. **A `format` result cannot leave its region.** Returning it is a compile error (`region memory from 'r' cannot escape`). Using the binding after the region block fails with `unknown variable`. Print or consume the string inside the region. A string created with `+` is a heap string and may be used outside a region.
7. **Extra `format` arguments are dropped.** `r.format("x={}", 1, 2)` prints `x=1` and does not report the extra argument. Too few arguments is a runtime error: `more '{}' placeholders than arguments`.
8. **No SQL, JSON, HTML/CSS, PHP/web, HTTP, shell, regex or configuration builtins.** Functions such as `sql_create`, `json_escape`, `html_escape`, `html_tag`, `css_rule`, `http_response`, `http_url_safe`, `config_get`, `regex_match`, `shell_quote` and `schema_check_type` were removed; calling them is an `unknown function` error.
9. **The WASM backend rejects `print`**, tensors, regions, `unsafe` and `extern "C"`. It only supports scalar functions.
10. **`extern "C"` is off by default.** `examples/05_streaming_pipeline.jnx` needs `jinx run --allow-extern examples/05_streaming_pipeline.jnx`.
11. **Comments are `//` only.**

## Examples

| File | What it shows | How to run |
|---|---|---|
| `examples/01_hello_tensor.jnx` | tensors, shapes, device placement | `jinx run` |
| `examples/02_mlp_fusion.jnx` | `@fused` SwiGLU | `jinx run` |
| `examples/03_attention.jnx` | attention and a KV cache in a region | `jinx run` |
| `examples/04_custom_kernel.jnx` | `kernel fn` RMSNorm | `jinx check` (no `main`, so `jinx run` does not link) |
| `examples/05_streaming_pipeline.jnx` | regions, `format`, `extern "C"` | `jinx run --allow-extern` |

## Where to read more

- [SPEC.md](SPEC.md) — language rules, regions, dimensions, the container format, and the comparison scope (C++, Rust, Blood, Python).
- [examples/](examples/) — the reference programs above.
- `tests/run_tests.sh` — the acceptance suite. Run it after changing the compiler.

## License

JNX is licensed under your choice of the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`).

Copyright (c) 2026-2027 Fedor Breugem (War Ants)

Programs produced by the `jinx` compiler that contain or link JNX runtime code may be distributed under any terms without including the JNX license text or notice. See [RUNTIME-EXCEPTION.md](RUNTIME-EXCEPTION.md).
