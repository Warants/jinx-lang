| Pad | Latency (ms/call) | Throughput (calls/s) | Piek-RSS client (MiB) | Piek-RSS server (MiB) | Checksum | Status |
|---|---:|---:|---:|---:|---|---|
| Native Jinx-aanroep (baseline, in-process) | 32.7812 | 30.51 | 5.97 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| C-ABI dlopen vóór (per aanroep laden + allocatie/kopie) | 32.3737 | 30.89 | 5.95 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| C-ABI dlopen ná (eenmalig laden, hergebruikte zero-copy buffer) | 34.2580 | 29.19 | 5.95 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Plugin laden (dlopen + init + free, eenmalige laadkosten) | 0.0433 | 23070.18 | 5.97 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Plugin invoke (geladen plugin, herhaalde aanroep) | 32.1110 | 31.14 | 5.95 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Python ctypes C-ABI vóór (per aanroep allocatie/kopie) | 32.1305 | 31.12 | 22.02 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| ComfyUI ná: Python ctypes C-ABI zero-copy buffer | 33.6049 | 29.76 | 21.89 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Obsidian vóór: per actie subprocess + JSON/tekstuitvoer | 34.5041 | 28.98 | 19.99 | — | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| ComfyUI vóór: Python JSON/HTTP + JSON-float-array (nieuwe connectie) | 37.6955 | 26.53 | 23.54 | 23.59 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Obsidian ná: persistente lokale HTTP keep-alive brug (JSON) | 35.4635 | 28.20 | 23.19 | 23.01 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Atomic Chat vóór: per bericht JSON/HTTP nieuwe connectie | 36.9848 | 27.04 | 23.72 | 23.15 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Atomic Chat ná: keep-alive + binaire payload (octet-stream) | 33.2335 | 30.09 | 23.01 | 23.12 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
