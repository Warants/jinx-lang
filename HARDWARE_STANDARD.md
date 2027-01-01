# Jinx: 1 Code, 1 Standard

Doel: één `.jnx`-bestand, één numeriek contract, op NVIDIA, AMD, Apple Silicon en CPU, onder Windows, macOS en Linux. Een GPU is een GPU en een CPU is een CPU; het besturingssysteem bepaalt de uitkomst niet. Maximale prestaties met zo min mogelijk installatie bij de eindgebruiker.

## 1. Architectuur

```
.jnx-bron  ->  lexer/parser  ->  checker (shapes, regio's, unsafe)  ->  JIR
                                                                      |
                        +----------------------+----------------------+---------------------+
                        v                      v                      v                     v
                 CPU: C11 getiled        NVIDIA: CUDA /          AMD: ROCm / hipBLAS    Apple Silicon:
                 SIMD (+ OpenMP/BLAS)    cuBLAS / Tensor Cores   + Vulkan Compute       Metal / MPS / Accelerate
```

- **Eén IR, meerdere backends.** De JIR legt vormen, dtypes en regio's vast. De backend-keuze gebeurt pas bij het bouwen/uitvoeren en verandert de bron niet.
- **Hardware-zelfcheck in plaats van OS-keuze.** De backend wordt gekozen op basis van aanwezige hardware (CPU, CUDA, ROCm, Vulkan, Metal), niet op basis van Windows/macOS/Linux. Zie `integrations/hardware_check.jnx` en `profiles/cross_vendor_standard.jnx`.
- **Deterministisch referentiepad.** Zolang een GPU-backend niet gebouwd is (Fase 2C), valt elk profiel terug op het CPU-referentiepad in standaard C11. Daardoor is de checksum nu op elk platform bit-identiek.
- **Minimale installatie.** `jinx run` genereert C11 en roept één aanwezige C-compiler aan (`$CC`, anders cc/clang/gcc, op Windows ook MSVC). De runtime is één C-bestand zonder externe afhankelijkheden. GPU-backends worden later als optionele bibliotheken gekoppeld; wie alleen CPU gebruikt, installeert niets extra's.

Stand vandaag: alleen de C11 CPU-backend bestaat en is getest. CUDA, ROCm, Vulkan en Metal zijn ontwerp, nog geen werkende code.

## 2. Profielen in `profiles/`

| Bestand | Profiel | Wat het laat zien |
|---|---|---|
| `profiles/rtx3060_12gb.jnx` | consumenten-GPU, 12 GB | klein budget `region(8.MB)`, compacte opslag f16 (2 bytes) en fp8 (1 byte), kleine tegel/batch |
| `profiles/datacenter_h100_b200_b300.jnx` | datacenter H100/B200/B300 | groot budget `region(1.GB)`, bf16/fp8-opslag, bf16-matmul met uitkomst in f32, grote tegel/batch |
| `profiles/cross_vendor_standard.jnx` | NVIDIA CUDA, AMD ROCm, Vulkan, Apple Metal, CPU | zelfde kern voor vijf combinaties van OS en gewenste backend; uitvoerpad nu steeds CPU-referentie |

De modelkern (`mlp_checksum`) is in alle drie de bestanden letterlijk gelijk. Alle drie geven dezelfde checksum als `benchmarks/mlp_bench.jnx`:

`[-0.484567265835795, -0.446649884426798, -4344.68062468107]`

Gemeten opslag voor dezelfde gewichten [256, 128] in het RTX 3060-profiel: f64 262144 bytes, f16 65536 bytes, fp8 32768 bytes.

Let op: Jinx heeft geen `include`/`import`, dus de kern is per bestand gekopieerd. De testsuite controleert dat de checksum in elk profiel gelijk blijft.

## 3. Variantenstrategie: van RTX 3060 12 GB naar B300

Hetzelfde `.jnx`-bestand, andere backend-variant:

| Variant | Geheugenbudget | Opslag | Rekenvorm | Accumulator |
|---|---|---|---|---|
| RTX 3060 12 GB | strakke `region`, past binnen 12 GB | f16 / fp8 | kleine tegels, kleine batch | f32 |
| H100 | ruim (80 GB HBM3) | fp8 / bf16 | grote Tensor-Core-tegels, grote batch | f32 |
| B200 | ruimer (HBM3e) | fp8 / bf16 / fp4 | grote tegels, grote batch | f32 |
| B300 (Blackwell Ultra) | grootst (HBM3e) | fp8 / bf16 / fp4 | grote tegels, grootste batch | f32 |

Regels:
1. De bron verandert niet; alleen tegelgrootte, batch en opslagprecisie zijn backend-parameters.
2. Lage precisie is een opslagkeuze. De referentie-uitkomst blijft gedefinieerd door het f64/f32-contract; afwijkingen door kwantisatie moeten per dtype gedocumenteerd worden.
3. Past een model niet in het geheugenbudget, dan kiest de backend kleinere tegels of compactere opslag, geen ander programma.

## 4. Roofline en benchmarks: gemeten tegenover theoretisch

### 4a. Echt gemeten op deze Linux CPU-box

Bron: `benchmarks/results/results.md` (Intel Xeon, 8 logische CPUs, Linux x86_64, geen GPU aanwezig). MLP-stap, 10 iteraties, f64.

| Variant | Mediaan runtime (s) |
|---|---:|
| Jinx (`jinx run`, cc -O3) | 0,0331 |
| Jinx (gegenereerde C11, gcc -O3) | 0,0347 |
| Jinx (gegenereerde C11, clang -O3) | 0,0288 |
| C++17 (clang++ -O3) | 0,0954 |
| Rust (opt-level=3) | 0,0950 |
| Python + NumPy | 0,1040 |

Dit zijn CPU-metingen. Er is op deze box geen GPU gemeten.

### 4b. Officiële hardware-specificaties (theoretische roofline / doelen, geen metingen)

| GPU | Geheugen | Geheugenbandbreedte | FP16/BF16 | FP8 | Bron |
|---|---|---|---|---|---|
| RTX 3060 12 GB | 12 GB GDDR6 | 360 GB/s | geen officiële Tensor-TFLOPS op de NVIDIA-productpagina gevonden | geen native FP8 (Ampere) | NVIDIA RTX 3060-productpagina; bandbreedte via Wikipedia "GeForce RTX 30 series" |
| H100 SXM | 80 GB HBM3 | 3,35 TB/s | 1.979 TFLOPS* | 3.958 TFLOPS* | nvidia.com/en-us/data-center/h100/ |
| B200 | NVIDIA DGX B200: 1.440 GB totaal voor 8 GPU's | DGX B200: 64 TB/s totaal | HGX B200: 36 PFLOPS* voor 8 GPU's | HGX B200: 72 PFLOPS* voor 8 GPU's | nvidia.com DGX B200 en HGX |
| B300 (Blackwell Ultra) | DGX B300: 2,1 TB totaal voor 8 GPU's | niet per GPU op de opgehaalde NVIDIA-pagina vermeld | HGX B300: 36 PFLOPS* voor 8 GPU's | HGX B300: 72 PFLOPS* voor 8 GPU's | nvidia.com DGX B300 en HGX |
| AMD Instinct MI300X | 192 GB HBM3 | 5,3 TB/s | 1,3 PFLOPS | 2,61 PFLOPS | amd.com MI300X |

\* NVIDIA markeert deze waarden als sparse; dense is de helft.

Opmerkingen:
- De opdracht noemt B200 met 192 GB en B300 met 288 GB. De opgehaalde NVIDIA-systeempagina's geven totalen per 8 GPU's (1.440 GB en 2,1 TB). Die zijn hier niet omgerekend naar een getal per GPU dat de bron niet zelf noemt.
- Roofline-idee: rekenintensiteit = FLOPs / bytes uit geheugen. Ligt die onder (piek-TFLOPS / bandbreedte), dan is de kernel geheugengebonden. Voor de kleine MLP-stap hierboven is de CPU-tijd vooral overhead en geheugenverkeer; een GPU-versnelling is pas zinvol bij grotere batches. Dat is een verwachting, geen meting.

## 5. Wat nog ontbreekt voor live GPU-gebruik

- Echte GPU-backends (Metal, CUDA, ROCm, Vulkan) achter `@gpu`.
- Automatische keuze van tegel/batch per geheugenbudget.
- Metingen op echte hardware: RTX 3060 (Windows-desktop), Apple M2 Max, en gehuurde H100/B200/B300.
- `jinx build --shared` voor koppeling met Python/C++/Rust (ComfyUI, Obsidian, Atomic Chat).

## 6. Uniforme resource-laag: Samsung, Windows-desktop en Macintosh

| Doel | Platform | Versneller | Rol |
|---|---|---|---|
| Samsung | Android ARM64 | Vulkan / NPU | gelijkwaardig hardware-target |
| Windows-desktop | x86_64 | NVIDIA RTX 3060 12 GB, CUDA + Vulkan | gelijkwaardig hardware-target, offload-doel voor zware taken |
| Macintosh | Apple Silicon M2 Max, 96 GB | Metal | gelijkwaardig hardware-target |

`profiles/resource_balancer.jnx` modelleert deze drie doelen als gelijke targets. De keuze hangt alleen af van beschikbare vrije capaciteit, niet van merk of OS. JNX houdt CPU/GPU-scheduling en region-geheugenbeheer in eigen beheer; het region-budget per doel is maximaal 50% van het RAM.

Harde balansregels (getest in `tests/run_tests.sh`):

| Regel | Gedrag | Voorbeeld uit de run |
|---|---|---|
| R1 | nooit meer dan 1 zwaar model tegelijk op de Mac | tweede zwaar model op de Mac → `verplaatsen_naar_desktop` (desktop online) of `pauzeren` (offline) |
| R2 | lichte modellen mogen parallel | licht model op bezette Mac → `parallel` |
| R3 | vrij geheugen < 25% | zware taak → verplaatsen naar desktop of pauzeren; lichte taak → `terugschalen_licht` |

Eerlijke beperking: de balancer is een uitvoerbare beslislogica in Jinx. Hij leest nog niet zelf `/proc`, `sysctl` of Android-geheugenstatus; de invoerwaarden (vrij percentage, actieve modellen) worden in het model meegegeven. Er zijn geen echte GPU-backends (CUDA/Metal/Vulkan) gebouwd; `@gpu` draait nog in hostgeheugen.

## 7. GGUF en embedded single-file `.jnx`

`runtime/jx_gguf.c` + `runtime/jx_gguf.h` laden en schrijven echte GGUF v3-bestanden (F32, F16, BF16, FP8 E4M3, Q8_0) met bounds- en overflow-controles, en lezen het single-file JNX-containerformaat met SHA-256-controle. Gemeten cijfers staan in `benchmarks/gguf/GGUF_RESULTS.md`; die metingen zijn alleen op de Linux CPU-box gedaan, niet op Samsung, RTX 3060 of M2 Max.
