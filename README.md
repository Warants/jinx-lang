# JNX (`jnx`)

JNX (`.jnx`) is a small compiled language for tensor workloads: compile-time shape checking, explicit memory regions, typed tensors (`f64`, `f32`, `f16`, `bf16`, `fp8`), `@cpu`/`@gpu` annotations, and a zero-dependency C11 runtime.

*Formerly named `jinx`; renamed to `jnx` to avoid collision with existing Jinx projects.*

## Quick start

Requirements: Rust (edition 2021, `cargo`) and a C11 compiler (`cc`, `clang`, `gcc`, or MSVC `cl`).

```sh
cargo build --release
./target/release/jnx check examples/01_hello_tensor.jnx
./target/release/jnx run examples/01_hello_tensor.jnx
```

See [AGENTS.md](AGENTS.md) for CLI flags and safe run defaults, and [SPEC.md](SPEC.md) for the language specification.

## Benchmarks (Apple M2 Max, median of 10 warm runs)

MLP inference step with residual feedback (`B=128, D=256, H=128`, 10 iterations, `f64`). All checksums match within `1e-9` relative tolerance. Full methodology and caveats: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Variant | Flags / version | Median runtime (ms) | Relative to JNX |
|---|---|---:|---:|
| **JNX** (generated C11) | `clang -std=c11 -O3` (Apple clang 21.0.0) | **14.54** | **1.00x** |
| Blood 0.0.30 (pre-alpha) | `blood build --release` | 60.51 | 4.16x |
| Rust | `rustc -C opt-level=3` (1.101.0) | 62.63 | 4.31x |
| C++17 | `c++ -std=c++17 -O3` (Apple clang 21.0.0) | 73.80 | 5.08x |
| Python + NumPy | Python 3.15.2, NumPy 2.6.0 | 90.88 | 6.25x |

![Runtime benchmark](docs/benchmarks/runtime.png)

![Relative runtime](docs/benchmarks/relative.png)

## License

JNX is licensed under your choice of the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`).

Copyright (c) 2026-2027 Fedor Breugem (War Ants)

Programs produced by the `jnx` compiler that contain or link JNX runtime code may be distributed under any terms without including the JNX license text or notice. See [RUNTIME-EXCEPTION.md](RUNTIME-EXCEPTION.md).
