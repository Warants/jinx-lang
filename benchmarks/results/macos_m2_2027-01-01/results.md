| Variant | Compile-tijd (s) | Bestandsgrootte (bytes) | Gestript (bytes) | Mediaan runtime (s) | Piek-RSS (KiB) | Checksum [x[0,0], som, gewogen som] | Checksum |
|---|---:|---:|---:|---:|---:|---|---|
| Jinx (jinx run, cc -O3) | 0.444 | 70472 | 67560 | 0.0220 | 4915200 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | gelijk (identiek) |
| Jinx (gegenereerde C11, cc/gcc -O3) | 0.444 | 70472 | 67560 | 0.0203 | 5046272 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | gelijk (identiek) |
| Jinx (gegenereerde C11, clang -O3) | 0.445 | 70480 | 67560 | 0.0213 | 5062656 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | gelijk (identiek) |
| C++17 (c++/clang++ -O3) | 0.350 | 33752 | 33736 | 0.0762 | 2572288 | [-0.484567265835795, -0.446649884426792, -4344.68062468071] | gelijk (identiek) |
| Rust (rustc -C opt-level=3) | 0.143 | 473416 | 376952 | 0.0647 | 2818048 | [-4.84567265835795e-1, -4.46649884426802e-1, -4.34468062468109e3] | gelijk (binnen rel. tol. 1e-9) |
| Python + NumPy | n.v.t. | 1079 | 1079 | 0.0978 | 30801920 | [-0.484567265835795, -0.446649884426792, -4344.68062468073] | gelijk (binnen rel. tol. 1e-9) |
| Blood (blood build --release) | 0.031 | 169046 | 169064 | 0.0631 | 2752512 | [-0.484567265835795, -0.446649884426802, -4344.68062468109] | gelijk (binnen rel. tol. 1e-9) |
