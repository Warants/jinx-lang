# MLP benchmark on the Apple M2 Max, including Blood (1 January 2027)

Measured with `PY=<python-with-numpy> bash benchmarks/run_benchmarks.sh` in `~/jinx-lang-mac` (branch `local/mac-improvements`). Same method as the Linux run in `../`: compile time is the minimum of 2 compilations, runtime is the median wall time of 3 runs of the whole process, and checksums are compared with the C++ result with a relative tolerance of 1e-9.

The files in this folder are from the second of two full runs. `results.md`, `results.csv` and `omgeving.txt` are the script output.

## Results (median of 3 runs)

| Variant | Flags | Median runtime (ms) | Compile time (s) | Checksum | Checksum status |
|---|---|---:|---:|---|---|
| JNX (generated C11, clang -O3) | `-std=c11 -O3` | 21.3 | 0.445 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | identical to C++ |
| Blood 0.0.30 | `blood build --release` | 63.1 | 0.031 | [-0.484567265835795, -0.446649884426802, -4344.68062468109] | within 1e-9 |
| Rust | `rustc -C opt-level=3` | 64.7 | 0.143 | [-4.84567265835795e-1, -4.46649884426802e-1, -4.34468062468109e3] | within 1e-9 |
| C++17 | `c++ -std=c++17 -O3` | 76.2 | 0.350 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | reference |
| Python + NumPy | default | 97.8 | n/a | [-0.484567265835795, -0.446649884426792, -4344.68062468073] | within 1e-9 |

First full run, same method: JNX 19.7 ms, Blood 62.4 ms, Rust 63.7 ms, C++ 83.0 ms, Python + NumPy 96.1 ms.

Extra check outside the harness: 2 warm-up runs, then the median of 9 runs: JNX 19.1 ms, Blood 62.0 ms, Rust 63.8 ms, C++ 76.8 ms, Python + NumPy 96.0 ms.

## Environment

- Apple M2 Max, 12 logical CPUs, macOS (Darwin 25.6.0 arm64)
- cc and c++: Apple clang 21.0.0 (clang-2100.1.1.101). On macOS `cc` is clang, so the "cc/gcc" rows are clang too.
- Rust: rustc 1.101.0 (Homebrew)
- Python 3.15.2 with NumPy 2.6.0 (in a temporary venv, because the system python3 has no NumPy)
- Blood: blood 0.0.30 (#76630ce8), pre-alpha
- No `-march=native`. Blood's default CPU on Apple silicon is `apple-m1`.

## Notes

- Blood is about as fast as Rust (63 ms vs 65 ms), faster than C++ -O3 (76 ms) and Python + NumPy (98 ms), and about 3x slower than the JNX-generated C compiled with clang -O3 (21 ms).
- The first run of a freshly built native binary was often much slower (for example C++ 0.27-0.38 s, JNX 0.2-0.3 s), probably macOS checking the new binary on first launch. The median of 3 discards that first run.
- Checksums: JNX and C++ are bit-identical. Rust, Blood and NumPy differ only in the last digits, within the 1e-9 relative tolerance. On this Mac all variants differ in the last digits from the Linux reference values in `../`.
- The "Piek-RSS" column in `results.md` is in bytes on macOS, not KiB, because macOS reports `ru_maxrss` in bytes. Divide by 1024 for KiB.
- The harness was made portable for macOS: `stat -f %z` fallback, `sysctl` for CPU name and core count, and `PY` to choose the Python with NumPy.
- These numbers are for this Mac only and are not comparable one-to-one with the Linux x86_64 results in `../`.
