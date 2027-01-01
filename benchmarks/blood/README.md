# Blood port of the MLP benchmark

`mlp_bench.blood` is a Blood port of `../mlp_bench.rs`: the same MLP inference step with residual feedback, 10 iterations, all `f64`, the same deterministic initialization, row-major flat arrays and plain i-j-k matmul loops with an `f64` accumulator (no BLAS or library matmul). It prints the same line:

```
checksum [<x[0]>, <sum of x>, <sum of x[n]*(n+1)>]
```

with 15 significant digits, formatted by a small helper (`fmt_g15`) because the port does not rely on a printf-style formatter.

`exp` is called from the C math library through an `extern service` (`Libm`), the same `exp` that the C++, Rust and JNX binaries call. Blood's own `std.f64.exp` is documented as accurate to within 1 ulp and could land on different last digits.

Blood 0.0.30 is pre-alpha.

## Build and run

```sh
cd benchmarks/blood
blood build --release -o mlp_bench
./mlp_bench
```

`--release` is Blood's optimized build mode. `--release --opt=3` and `--release --opt=3 --lto=full` were also tried on the Apple M2 Max and gave the same runtime within noise (about 62 ms), so the benchmark uses plain `--release`.

The benchmark harness `../run_benchmarks.sh` builds and measures this port automatically when `blood` is on PATH, and skips it otherwise.
