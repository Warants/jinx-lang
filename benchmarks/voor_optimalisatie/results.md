| Variant | Compile-tijd (s) | Bestandsgrootte (bytes) | Gestript (bytes) | Mediaan runtime (s) | Piek-RSS (KiB) | Checksum [x[0,0], som, gewogen som] | Checksum |
|---|---:|---:|---:|---:|---:|---|---|
| Jinx (jinx run, cc -O2) | 0.701 | 42056 | 39160 | 0.4217 | 5924 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Jinx (gegenereerde C11, cc/gcc -O3) | 1.117 | 54424 | 51440 | 0.1246 | 5920 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Jinx (gegenereerde C11, clang -O3) | 0.454 | 37768 | 35096 | 0.4164 | 5880 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| C++17 (c++/clang++ -O3) | 0.326 | 16496 | 14632 | 0.0956 | 5940 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Rust (rustc -C opt-level=3) | 0.300 | 11423160 | 420352 | 0.0970 | 5864 | [-4.84567265835795e-1, -4.46649884426798e-1, -4.34468062468107e3] | gelijk (identiek) |
| Python + NumPy | n.v.t. | 1079 | 1079 | 0.1086 | 28684 | [-0.484567265835795, -0.446649884426801, -4344.68062468093] | gelijk (binnen rel. tol. 1e-9) |
