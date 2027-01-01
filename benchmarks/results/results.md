| Variant | Compile-tijd (s) | Bestandsgrootte (bytes) | Gestript (bytes) | Mediaan runtime (s) | Piek-RSS (KiB) | Checksum [x[0,0], som, gewogen som] | Checksum |
|---|---:|---:|---:|---:|---:|---|---|
| Jinx (jinx run, cc -O3) | 1.191 | 58568 | 55536 | 0.0347 | 5952 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Jinx (gegenereerde C11, cc/gcc -O3) | 1.191 | 58568 | 55536 | 0.0340 | 5992 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Jinx (gegenereerde C11, clang -O3) | 0.527 | 41864 | 39192 | 0.0295 | 5884 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| C++17 (c++/clang++ -O3) | 0.320 | 16496 | 14632 | 0.0967 | 5864 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Rust (rustc -C opt-level=3) | 0.299 | 11423160 | 420352 | 0.1001 | 5928 | [-4.84567265835795e-1, -4.46649884426798e-1, -4.34468062468107e3] | gelijk (identiek) |
| Python + NumPy | n.v.t. | 1079 | 1079 | 0.1119 | 28824 | [-0.484567265835795, -0.446649884426801, -4344.68062468093] | gelijk (binnen rel. tol. 1e-9) |
