# GGUF-benchmark: losse GGUF-aanpak vs embedded single-file `.jnx`

Gemeten op de Linux x86_64-box (CPU), mediaan van 5 runs. Wandtijd = hele proces inclusief openen/parsen/laden. Geen metingen op Mac, Windows of Samsung.

| Variant | Wandtijd mediaan (ms) | Piek-RSS (MiB) | Checksum | Bit-identiek |
|---|---:|---:|---|---|
| 1. Losse GGUF-aanpak (gcc -O3) | 19.185 | 9.37 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |
| 1b. Single-file JNX-container met SHA-256-controle (gcc -O3) | 20.679 | 9.37 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |
| 2. Embedded single-file binary (gcc -O3) | 18.811 | 9.37 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |
| 1. Losse GGUF-aanpak (clang -O3) | 20.227 | 9.37 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |
| 2. Embedded single-file binary (clang -O3) | 20.173 | 9.37 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |
| 2b. embedded_mlp.jnx via jinx run (incl. C-compilatie) | 1308.562 | 72.42 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | ja |

Verschil gcc -O3: embedded is 1.02x zo snel als los; absoluut verschil 0.375 ms (los 19.185 ms, embedded 18.811 ms).

## Alleen laden en decoderen (zonder MLP-rekenwerk), mediaan van 15 runs

| Variant | Wandtijd mediaan (ms) | Piek-RSS (MiB) | Gewichten-checksum |
|---|---:|---:|---|
| 1. Losse GGUF-aanpak (gcc -O3) | 2.268 | 9.39 | [-0.4375, -0.4375, -0.4375] |
| 1b. Single-file JNX-container met SHA-256-controle (gcc -O3) | 4.056 | 9.39 | [-0.4375, -0.4375, -0.4375] |
| 2. Embedded single-file binary (gcc -O3) | 2.128 | 9.39 | [-0.4375, -0.4375, -0.4375] |
| 1. Losse GGUF-aanpak (clang -O3) | 2.117 | 9.39 | [-0.4375, -0.4375, -0.4375] |
| 2. Embedded single-file binary (clang -O3) | 2.069 | 9.39 | [-0.4375, -0.4375, -0.4375] |

Gewichten-checksums bij alleen laden allemaal gelijk: ja.

Bestandsgroottes (bytes):

| Bestand | Bytes |
|---|---:|
| `build/mlp_test.gguf` | 196832 |
| `build/embedded_mlp.jnxc` | 393787 |
| `build/mlp_gguf` | 42576 |
| `build/mlp_embedded` | 239280 |
| `embedded_mlp.jnx` | 1820 |

Eerlijke kanttekening: de test-MLP is klein (~197 KB gewichten); het verschil is vooral laad-/parse-overhead plus processtart en kan deels binnen de meetruis vallen. `jinx run` bevat ook de C-compilatie en is daarom niet direct vergelijkbaar.
