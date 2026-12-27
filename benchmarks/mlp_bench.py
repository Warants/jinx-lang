#!/usr/bin/env python3
# mlp_bench.py — exact dezelfde berekening als mlp_bench.jnx (Python + NumPy, f64).
# Let op: NumPy gebruikt voor @ de BLAS-bibliotheek (hier scipy-openblas), dus een andere
# optelvolgorde; het resultaat moet binnen floating-point-tolerantie gelijk zijn.
import numpy as np

B, D, H, ITERS = 128, 256, 128, 10

x = np.zeros((B, D), dtype=np.float64)
w1 = np.zeros((D, H), dtype=np.float64)
w2 = np.zeros((H, D), dtype=np.float64)
for i in range(B):
    for j in range(D):
        x[i, j] = ((i * 7 + j * 3) % 17) / 16.0 - 0.5
for i in range(D):
    for j in range(H):
        w1[i, j] = ((i * 5 + j * 11) % 13) / 64.0 - 0.09375
for i in range(H):
    for j in range(D):
        w2[i, j] = ((i * 3 + j * 2) % 11) / 64.0 - 0.078125

for _ in range(ITERS):
    h = x @ w1
    h = h / (1.0 + np.exp(-h))
    y = h @ w2
    x = x + y * 0.125

s = 0.0
wsum = 0.0
for i in range(B):
    for j in range(D):
        v = float(x[i, j])
        s = s + v
        wsum = wsum + v * float(i * D + j + 1)

print("checksum [%.15g, %.15g, %.15g]" % (x[0, 0], s, wsum))
