# Benchmark: JNX (.jnx) tegenover C++, Rust en Python + NumPy

Lokale AI-inferentiestap op de CPU. Alle cijfers hieronder zijn gemeten op deze machine met `bash run_benchmarks.sh` (laatste run: zie `results/omgeving.txt`). Er zijn geen geschatte of overgenomen getallen gebruikt.

## Workload

Eén MLP-stap met residuele terugkoppeling, 10 keer herhaald, alles in `f64`:

```
h = silu(x @ w1)        [128,256] @ [256,128] -> [128,128]
y = h @ w2              [128,128] @ [128,256] -> [128,256]
x = x + 0.125 * y
```

- Deterministische invoer uit indexformules (bijv. `x[i,j] = ((i*7 + j*3) % 17) / 16 - 0.5`), identiek in alle vier de bronbestanden.
- Checksum na afloop: `[x[0,0], som(x), gewogen som(x)]`, geprint met 15 significante cijfers.
- C++, Rust en de door JNX gegenereerde C11-runtime gebruiken dezelfde matmul-volgorde (i, j, k) met een `double`-accumulator. NumPy gebruikt BLAS, dus een andere optelvolgorde.
- Residuele terugkoppeling is gekozen omdat `x = y * 0.125` de waarden binnen enkele iteraties naar ~1e-55 liet zakken (underflow), wat de checksum betekenisloos maakt.

## Omgeving

| Onderdeel | Waarde |
|---|---|
| CPU | Intel Xeon Processor, 8 logische CPUs, AVX2/AVX-512 aanwezig |
| OS | Linux 6.12.120+ x86_64 |
| C-compiler (`cc`, gebruikt door `jnx run`) | gcc 14.2.0 |
| C++-compiler (`c++`) | clang 19.1.7 (g++ ontbreekt: `cc1plus` niet geïnstalleerd) |
| clang | 19.1.7 |
| Rust | rustc 1.85.1 |
| Python / NumPy | Python 3.13.5 / NumPy 2.5.5, BLAS = scipy-openblas 0.3.34 |
| GPU / CUDA | `nvidia-smi` en `nvcc` niet aanwezig |
| Mojo | `mojo` niet aanwezig |
| `/usr/bin/time` | niet aanwezig; piek-RSS gemeten via `os.wait4()` (`ru_maxrss`), gelijkwaardig aan `time -v` |

## Optimalisatievlaggen

- `jnx run` compileert de gegenereerde C11-code volgens `src/main.rs` met `-std=c11 -O2 -Wall -Wextra -lm`. Dat is de standaard die een gebruiker krijgt.
- Daarnaast is dezelfde gegenereerde C gecompileerd met gcc `-O3` en met clang `-O3`, zodat de vergelijking met `-O3` eerlijk is.
- C++: `c++ -std=c++17 -O3` (clang++). Rust: `rustc -C opt-level=3` (gelijk aan `-O`).
- Geen `-march=native` bij een van de varianten.

## Resultaten

Meetmethode: compile-tijd = minimum van 2 compilaties. Bij JNX is de frontend erbij opgeteld (mediaan van 5× `jnx ir`, 0,012 s). Runtime = mediaan van 3 runs, wandtijd van het hele proces. Piek-RSS = mediaan van 3 runs.

| Variant | Compile-tijd (s) | Bestandsgrootte (bytes) | Gestript (bytes) | Mediaan runtime (s) | Piek-RSS (KiB) | Checksum [x[0,0], som, gewogen som] | Checksum |
|---|---:|---:|---:|---:|---:|---|---|
| JNX (jnx run, gcc -O2) | 0.701 | 42056 | 39160 | 0.4217 | 5924 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| JNX (gegenereerde C11, gcc -O3) | 1.117 | 54424 | 51440 | 0.1246 | 5920 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| JNX (gegenereerde C11, clang -O3) | 0.454 | 37768 | 35096 | 0.4164 | 5880 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| C++17 (clang++ -O3) | 0.326 | 16496 | 14632 | 0.0956 | 5940 | [-0.484567265835795, -0.446649884426798, -4344.68062468107] | gelijk (identiek) |
| Rust (rustc -C opt-level=3) | 0.300 | 11423160 | 420352 | 0.0970 | 5864 | [-4.84567265835795e-1, -4.46649884426798e-1, -4.34468062468107e3] | gelijk (identiek) |
| Python + NumPy | n.v.t. | 1079 (bronbestand) | 1079 | 0.1086 | 28684 | [-0.484567265835795, -0.446649884426801, -4344.68062468093] | gelijk (binnen rel. tol. 1e-9) |

Aanvullende metingen uit dezelfde run:
- JNX-frontend (`jnx ir`): 0,012 s. gcc -O2 op de gegenereerde C: 0,689 s. gcc -O3: 1,105 s. clang -O3: 0,442 s.
- Python-start (`python3 -c pass`): 0,013 s. `import numpy` alleen: 0,077 s (mediaan van 3). Een groot deel van de 0,109 s van Python + NumPy is dus opstarten en importeren, niet rekenen.
- Bronbestanden: `.jnx` 1594 bytes, `.cpp` 1804 bytes, `.rs` 1764 bytes, `.py` 1079 bytes. De gegenereerde C is 47 226 bytes (inclusief de volledige runtime).
- Rust schrijft standaard debuginfo weg: 11 423 160 bytes ongestript, 420 352 bytes gestript.

## Zelf-audit

1. **Zelfde berekening?** Ja. JNX (alle drie de builds), C++ en Rust geven bit-identieke checksums. NumPy wijkt pas af in de laatste cijfers (gewogen som -4344.68062468093 tegenover -4344.68062468107), ruim binnen de relatieve tolerantie van 1e-9. Het script vergelijkt dit automatisch en stopt met een fout als een checksum afwijkt.
2. **Eerlijke vlaggen?** Ja, met één kanttekening: `jnx run` gebruikt standaard `-O2`, niet `-O3`. Daarom staan beide in de tabel. Verder bleek `c++` hier clang++ te zijn, terwijl `cc` gcc is. Daarom is de JNX-C ook met clang -O3 gemeten. Opvallend: clang -O3 maakt de gegenereerde JNX-runtime juist traag (0,416 s), gcc -O3 niet (0,125 s).
3. **Zwaar genoeg?** Ja voor de native varianten: 0,096 tot 0,422 s per run. Python + NumPy zit rond 0,109 s, maar daarvan is het grootste deel opstarttijd.
4. **NumPy?** Geïnstalleerd (2.5.5, scipy-openblas). Gemeten met standaardinstellingen.
5. **CUDA/Mojo?** Niet aanwezig op deze machine, dus niet gemeten en geen getallen opgenomen.
6. **Regressie?** `bash tests/run_tests.sh`: 80 PASS, 0 FAIL.

## Eerlijke analyse

**Waar JNX nu al goed scoort**
- **Correctheid en geheugen:** zelfde resultaat als C++ en Rust, piek-RSS rond 5,9 MiB, gelijk aan C++ en Rust en ongeveer een vijfde van Python + NumPy (28,7 MiB).
- **Compacte broncode:** het `.jnx`-bestand (1594 bytes) is iets korter dan C++ (1804) en Rust (1764), met shape-checks en regions in de taal.
- **Kleine binary en geen dependencies:** 38–54 KB, alleen libc/libm. Groter dan C++ (16 KB) omdat de algemene tensor-runtime wordt meegecompileerd, maar veel kleiner dan Rust gestript (420 KB).
- **Draagbaar:** de uitvoer is standaard C11.

**Waar JNX nu nog verliest**
- **Snelheid:** met gcc -O3 is JNX 0,125 s tegenover 0,096 s voor C++ en 0,097 s voor Rust, dus ongeveer 30% langzamer. Dat komt door de algemene runtime: elk element gaat via dtype-dispatch (`jx_get_f`/`jx_put_f`) en er zijn heap-sweeps tussen statements.
- **Standaard `jnx run` (-O2):** 0,422 s, ongeveer 4,4× langzamer dan C++ -O3. Een `-O3`-optie voor `jnx run` is een goedkope verbetering.
- **Compile-tijd:** JNX + gcc kost 0,70 s (-O2) tot 1,12 s (-O3), tegenover ongeveer 0,30–0,33 s voor C++ en Rust. De JNX-frontend zelf is maar 0,012 s; de tijd zit in het compileren van de gegenereerde C met de runtime.
- **Python + NumPy:** in wandtijd (0,109 s) vergelijkbaar met C++, maar dat is vooral opstarttijd. Voor grotere matrices zal OpenBLAS met SIMD de pure loops van JNX, en waarschijnlijk ook die van deze C++/Rust-versies, ruim verslaan. Dat is niet op grotere maten gemeten, dus het is een verwachting en geen meetresultaat. Dit bevestigt de conclusie uit `POSITIONERING.md`: JNX heeft een BLAS/SIMD-matmul-backend nodig om op rekensnelheid te concurreren.

## CUDA en Mojo

- **CUDA:** op deze machine niet draaibaar; er is geen NVIDIA GPU en `nvidia-smi` en `nvcc` ontbreken. Meten kan op de Windows-desktop met de RTX 3060 (CUDA Toolkit + `nvcc`), met dezelfde workload, invoer en checksum. CUDA is een GPU-programmeermodel en geen volledige taal zoals JNX; een eerlijke vergelijking vraagt dezelfde matmul op de GPU, inclusief of exclusief host-device-kopieën, en dat moet expliciet vermeld worden. JNX heeft nu alleen een CPU-backend, dus op GPU kan JNX nog niet meedoen.
- **Mojo:** op deze machine niet draaibaar; de `mojo`-compiler/SDK ontbreekt. Meten kan na installatie van de Mojo SDK (Linux x86-64 of de Windows-desktop), met dezelfde workload en checksum.
- Er zijn voor CUDA en Mojo bewust geen getallen opgenomen.

## Bestanden

- `mlp_bench.jnx`, `mlp_bench.cpp`, `mlp_bench.rs`, `mlp_bench.py`: de vier implementaties.
- `run_benchmarks.sh`: compileert, meet en vergelijkt checksums; schrijft `results/results.csv`, `results/results.md` en `results/omgeving.txt`.
- `build/`: gegenereerde C en binaries van de laatste run.

---

## Benodigde software en wat er nu draait op Apple M2 Max

> De gemeten cijfers in onderstaande tabel zijn de interne metingen op deze Linux x86_64 CPU-box (27-12-2026); de laatste kolom geeft eerlijk aan wat er op dit moment direct op de Apple M2 Max MacBook Pro (macOS 26.7.3 met Xcode Command Line Tools en Homebrew) kan draaien.

| Partij | Nodig om te bouwen | Nodig om te draaien (eindgebruiker) | Gemeten (Linux CPU-box) | Draait nu op Apple M2 Max? |
| --- | --- | --- | --- | --- |
| **JNX (`.jnx`)** | `jnx` + standaard C11-compiler (`cc`/`clang`/`gcc`/MSVC) | **Niets** (standalone binary, ~39–54 KB) | `0,125 s` (`gcc -O3`), `5,9 MiB` RSS | **Ja (CPU direct)** via Xcode `clang`; Metal GPU volgt in Fase 2C. |
| **Python + NumPy** | Python 3 + `pip`/`venv` + NumPy + OpenBLAS | Volledige Python + packages op de doel-PC | `0,109 s` *(0,077 s import)*, `28,7 MiB` RSS | **Ja**, met Python + NumPy-omgeving. |
| **C++ (C++17)** | `clang++`/`g++`/MSVC | **Niets** (standalone binary, ~15–16 KB) | `0,096 s`, `5,9 MiB` RSS | **Ja**, direct via Xcode `clang++`. |
| **Rust** | `rustup` + `rustc` + `cargo` | **Niets** (standalone binary, ~420 KB gestript) | `0,097 s`, `5,9 MiB` RSS | **Ja**, met `rustc` geïnstalleerd. |
| **CUDA** | NVIDIA CUDA Toolkit (`nvcc`) + NVIDIA-driver | NVIDIA GPU + CUDA-driver/runtime | *Niet meetbaar op CPU-box* | **Nee** (NVIDIA-only; niet op Apple Silicon, wel op Windows RTX 3060). |
| **Mojo** | Modular SDK / `magic` | Mojo-runtime / Modular-toolchain | *Niet meetbaar op CPU-box* | **Alleen na installatie Modular SDK** (niet standaard aanwezig). |

## Cross-platform compiler/matmul-optimalisatie (vóór vs ná)

Optimalisatie: `jnx run` gebruikt nu `-O3` (MSVC blijft `/O2`), en `jx_matmul` gebruikt voor f64/f32 i-k-j-volgorde met 64x64-tiling en `restrict` (standaard C11).

| Variant | Vóór (s) | Ná (s) |
|---|---:|---:|
| JNX `jnx run` (vóór cc -O2, ná cc -O3) | 0,4218 | 0,0331 |
| JNX gegenereerde C11, gcc -O3 | 0,1246 | 0,0347 |
| JNX gegenereerde C11, clang -O3 (macOS-compiler) | 0,4164 | 0,0288 |
| C++17 clang++ -O3 | 0,0956 | 0,0954 |
| Rust opt-level=3 | 0,0970 | 0,0950 |

Checksum vóór en ná identiek: `[-0.484567265835795, -0.446649884426798, -4344.68062468107]`. Alles gemeten op de Linux-box. macOS M2 Max en Windows zijn niet uitgevoerd; `x86_64-w64-mingw32-gcc -O3` compileert de gegenereerde C wel schoon (cross-compile, niet uitgevoerd).

Integratie-benchmarks: zie `integration/INTEGRATION_RESULTS.md`.

## Apple M2 Max met Blood (1 januari 2027)

Dezelfde benchmark is opnieuw gedraaid op de Apple M2 Max (macOS, Apple clang 21.0.0, rustc 1.101.0, Python 3.15.2 + NumPy 2.6.0), nu met een Blood-versie: `benchmarks/blood/mlp_bench.blood` (Blood 0.0.30, pre-alpha, `blood build --release`). De Blood-port rekent hetzelfde als `mlp_bench.rs` en gebruikt dezelfde i-j-k-matmul. Volledige uitvoer en toelichting: `results/macos_m2_2027-01-01/`.

| Variant | Mediaan runtime (ms) | Checksum |
|---|---:|---|
| JNX (gegenereerde C11, clang -O3) | 21,3 | identiek aan C++ |
| Blood 0.0.30 (`blood build --release`) | 63,1 | binnen rel. tol. 1e-9 |
| Rust (`rustc -C opt-level=3`) | 64,7 | binnen rel. tol. 1e-9 |
| C++17 (clang++ -O3) | 76,2 | referentie |
| Python + NumPy | 97,8 | binnen rel. tol. 1e-9 |

Blood is ongeveer even snel als Rust, sneller dan C++ en Python + NumPy, en ongeveer 3x langzamer dan JNX op deze Mac. De tabel hierboven in dit bestand blijft de Linux x86_64-meting; die is niet een-op-een vergelijkbaar met deze Mac-meting.


## Apple M2 Max — 10-run warm benchmark after runtime optimization (1 January 2027)

Re-run on the same Apple M2 Max (2 warm-up runs + median of 10 runs) after renaming the compiler to `jnx` and adding 4-row micro-blocked tiled `f64` matmul plus typed `f64`/`f32` fast paths for elementwise arithmetic and `silu` in `src/runtime.c` (bit-identical checksum to C++).

| Variant | Flags / version | Median runtime (ms) | Relative to JNX | Checksum |
|---|---|---:|---:|---|
| JNX (generated C11) | `clang -std=c11 -O3` (Apple clang 21.0.0) | 14.54 | 1.00x | identical to C++ |
| Blood 0.0.30 (pre-alpha) | `blood build --release` | 60.51 | 4.16x | within 1e-9 |
| Rust | `rustc -C opt-level=3` (1.101.0) | 62.63 | 4.31x | within 1e-9 |
| C++17 | `c++ -std=c++17 -O3` (Apple clang 21.0.0) | 73.80 | 5.08x | reference |
| Python + NumPy | Python 3.15.2, NumPy 2.6.0 | 90.88 | 6.25x | within 1e-9 |

![Runtime benchmark](../docs/benchmarks/runtime.png)

![Relative runtime](../docs/benchmarks/relative.png)
