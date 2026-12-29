| Pad | Buffer | Overhead (µs/call, mediaan van 5) | Checksum (som bytes) | Gelijk |
|---|---|---:|---:|---|
| Directe C-aanroep (in-process) | 1 KB | 0.6207 | 125690.0 | ja |
| C-ABI via dlopen (eenmalig geladen) | 1 KB | 0.6207 | 125690.0 | ja |
| IPC via pipe (heen buffer, terug som) | 1 KB | 9.6073 | 125690.0 | ja |
| Python ctypes -> C-ABI | 1 KB | 1.3094 | 125690.0 | ja |
| Directe C-aanroep (in-process) | 1 MB | 660.0185 | 131064401.0 | ja |
| C-ABI via dlopen (eenmalig geladen) | 1 MB | 661.1457 | 131064401.0 | ja |
| IPC via pipe (heen buffer, terug som) | 1 MB | 1131.3969 | 131064401.0 | ja |
| Python ctypes -> C-ABI | 1 MB | 659.6405 | 131064401.0 | ja |
| Directe C-aanroep (in-process) | 16 MB | 10623.1985 | 2097144125.0 | ja |
| C-ABI via dlopen (eenmalig geladen) | 16 MB | 10597.3896 | 2097144125.0 | ja |
| IPC via pipe (heen buffer, terug som) | 16 MB | 18675.6697 | 2097144125.0 | ja |
| Python ctypes -> C-ABI | 16 MB | 10614.0162 | 2097144125.0 | ja |
