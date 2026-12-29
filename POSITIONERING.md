# Positionering van Jinx (`.jnx`)

## 0. Leidende visie en kernprincipes (JINX, 27 december 2026)

- **JNX als nieuwe Python en nieuwe AI-standaard.** JNX moet net zo toegankelijk en productief zijn als Python, maar met compile-time tensor-shapes, region/value memory management, hardware-abstractie over NVIDIA, AMD, Apple Silicon, Samsung (Android), Windows, macOS en Linux, en AI-native functionaliteit ingebouwd. `.jnx` is de beoogde standaard bestandsindeling en programmeertaal voor AI-ontwikkeling, ter vervanging van de gefragmenteerde Python + C++ + Rust-stack.
- **Single-file `.jnx` + native GGUF.** Eén `.jnx`-bestand verenigt model, codering (`f16`/`bf16`/`fp8`), runtime-logica en hardware-abstractie, zonder losse modelbestanden ernaast. Het binaire containerformaat (JNXC v1.0) is formeel vastgelegd in `SPEC.md`.
- **Vijf paradigma's in één taal.** JNX verenigt **Python** (productiviteit en leesbaarheid), **C++** (performance en systems-controle), **PHP** (web en veilige responses), **SQL** (geparametriseerde data- en query-verwerking) en **JavaScript** (JSON en frontend/web-interoperabiliteit) in één samenhangende taal. De PHP-, SQL- en JavaScript-lagen zijn nu als veilige builtins gebouwd en getest (zie sectie 9).
- **Mens-centraal ontwerp.** De eindgebruiker staat centraal in plaats van de machine: mensen zijn niet langer ondergeschikt aan de technologie, en `.jnx` moet intuïtief aanvoelen voor mensen uit elke achtergrond, zonder overbodige toolchain-frictie of cryptische syntax.

## 1. De ene concrete klus
**Lokale AI-modellen en inference-pipelines verschepen als één leesbaar `.jnx`-bestand dat op elke PC compileert naar één kleine, snelle native binary — zonder Python, Docker, conda, pip of runtime-crashes.**

Halide won niet door een algemene taal voor alles te zijn, maar door één taak aantoonbaar beter te doen dan handgeschreven C++. Jinx volgt dezelfde strategie: eerst onverslaanbaar worden voor lokale, zelfstandige AI-inference op eigen hardware, en pas daarna verbreden.

---

## 2. Waarom klanten `.jnx`-bestanden moeten gebruiken

1. **Geen dependency-hel ("1 bestand -> 1 binary")**
   - Bij Python-projecten moet een gebruiker eerst de juiste Python-versie, venv/conda, PyTorch, CUDA-drivers en gigabytes aan packages werkend krijgen.
   - Een `.jnx`-bestand is één compact, leesbaar tekstbestand dat direct compileert naar een zelfstandige binary op Linux, macOS en Windows.

2. **Fouten vóórdat je draait, niet bij de klant**
   - Verkeerde tensor-dimensies, gemengde devices (`@cpu` vs `@gpu`) of geheugen dat uit een `region` ontsnapt worden tijdens `jinx check` geblokkeerd.
   - Geen runs die pas na minuten crashen op een shape-mismatch of ongeldige geheugentoegang.

3. **Voorspelbaar geheugen zonder garbage-collector-haperingen**
   - Met expliciete `region`-blokken (bijv. `region(2.GB)`) ligt het geheugenbudget vooraf vast en wordt tussentijds geheugen deterministisch opgeruimd — ook bij vroege `return`- en `?`-foutpaden.
   - Cruciaal op laptops en desktops met beperkt RAM en VRAM.

4. **Volledige controle en geen vendor lock-in**
   - Platte, auditeerbare `.jnx`-broncode die compileert naar standaard C11.
   - Geen verplichte cloud-API, geen verborgen telemetrie, en directe `extern "C"`-interop met bestaande C-libraries.

---

## 3. Wat Jinx beter doet dan de concurrentie

| Alternatief | Sterke punt van alternatief | Waar `.jnx` concreet beter is |
| --- | --- | --- |
| **Python / PyTorch** | Enorm ecosysteem, snel prototypen | Geen gigabytes aan runtime of versieconflicten; compile-time shape- en device-checks; directe native binary zonder GIL/GC-overhead. |
| **C / C++** | Maximale controle en snelheid | Dezelfde C11-snelheid en `extern "C"`-koppeling, maar zonder handmatige `malloc`/`free`-lekken, pointer-risico's of duizenden regels boilerplate. |
| **Rust** | IJzersterk geheugenbeheer zonder GC | Tensor-shapes, compacte `f16`/`bf16`/`fp8`-opslag en `region`-geheugen zijn ingebouwd in de taal zelf, met een veel lagere drempel voor AI-code. |
| **CUDA** | Hoogste pieksnelheid op NVIDIA-GPU's | Niet vastgeketend aan één GPU-fabrikant; één `.jnx`-bronbestand voor CPU en (straks) meerdere hardware-targets met compile-time device-veiligheid en deadlock-checks op `barrier()`. |
| **Mojo** | Python-achtige syntax + MLIR | Klein, lichtgewicht en draagbaar via standaard C11 op elke PC zonder zware eigen runtime of vendor lock-in. |

---

## 4. Eerlijke stand van zaken en prioriteiten

**Wat vandaag al aantoonbaar werkt (geverifieerd):**
- Werkende Jinx-compiler en C11-backend met **80/80 geslaagde tests**, 0 compiler-warnings, en 0 lekken onder AddressSanitizer, LeakSanitizer en UBSan.
- Groene CI op **Linux, macOS en Windows (MSVC)**.
- Compile-time shape-, device- en region-escape-checks, compacte `f16`/`bf16`/`fp8`-opslag en `extern "C"`-interop.

**Strategische volgorde:**
- **Nu eerst:** alles in de kern en de **hardware-versnelde matmul-backend** (zie sectie 5) rock-solid en snel werkend krijgen.
- **Nu (besluit JINX, 27 december 2026):** native GGUF v3-ondersteuning en embedded single-file `.jnx`-opslag zijn opgenomen (zie `runtime/jx_gguf.c`, `benchmarks/gguf/` en `SPEC.md`). De keuze *óf* Jinx open source wordt blijft open.

---

## 5. Uitwerking stap 2: Hardware-versnelde matmul-backend

### Doel
De huidige C11-matmul in `src/runtime.c` is een simpele triple-loop (`i-j-k`). Voor echte lokale AI-inference moet `matmul` in Jinx op CPU op het niveau van OpenBLAS/Accelerate komen en daarna op GPU via `@gpu` schalen — zonder dat `.jnx`-code verandert en zonder dat draagbaarheid op Linux/macOS/Windows kapot gaat.

### Fase 2A — Snelle CPU-matmul (directe winst, 0 verplichte dependencies)
1. **Cache-vriendelijke C11-fallback (`i-k-j` + tiling + `restrict`):**
   - Herorden de loops naar `i-k-j` met blokken (bijv. 64×64) zodat de binnenste loop sequentieel over geheugen loopt en GCC/Clang/MSVC automatisch AVX2/NEON-SIMD vectoriseren.
   - Optionele multi-threading via OpenMP (`#pragma omp parallel for` op de buitenste dimensie voor grote matrices, uitgeschakeld voor kleine matrices zodat er geen thread-overhead is).
2. **Optionele systeem-BLAS (`--blas` / auto-detect):**
   - **macOS:** Apple `Accelerate` (`-framework Accelerate`, `cblas_sgemm` — standaard aanwezig op elke Mac, direct snel op M2 Max).
   - **Linux / Windows:** `OpenBLAS` indien aanwezig, anders naadloze fallback naar de getilede C11-kernel.
   - **Belangrijk:** één uniforme C-interface `jx_matmul_f32(...)` in `src/runtime.c`; de gegenereerde `.c`-code verandert niet.

### Fase 2B — Snelle lage-precisie matmul (`f16` / `bf16` / `fp8`)
- Directe gevectoriseerde kernels die `f16`/`bf16`/`fp8` blokgewijs uitpakken in registers en accumuleren in `f32`.
- Voordeel: 2× tot 4× minder geheugenbandbreedte (de echte bottleneck bij lokale LLM-inference) zonder nauwkeurigheidsverlies in de accumulator.

### Fase 2C — Echte GPU-backends achter `@gpu`
De taal heeft `@gpu`, `.to(@gpu)` en deadlock-vrije `barrier()` al in de checker. De backend koppelt dat per platform aan een dunne C-bridge:
1. **Apple Silicon — Metal / MPS:** eerst bouwen en meten op de MacBook Pro M2 Max (96 GB unified memory, zero-copy buffers).
2. **NVIDIA — CUDA / cuBLAS:** testen op de Windows RTX 3060 (12 GB VRAM).
3. **Overige GPU's — Vulkan Compute:** draagbare fallback voor AMD/Intel-GPU's.

### Harde acceptatiecriteria per fase (zelf-audit)
- **Numerieke gelijkheid:** maximale afwijking t.o.v. de referentie-C11-loop `< 1e-4` op `f32`.
- **Geheugen & veiligheid:** 0 fouten/lekken onder ASan/LSan/UBSan en 0 warnings onder `-Wall -Wextra -Werror` op Linux, macOS en Windows (MSVC).
- **Bewijs uit benchmarks:** elke fase moet aantoonbaar sneller zijn in `/workspace/jinx-lang/benchmarks/` met reproduceerbare getallen (mediaan van 3 runs + peak RSS).

---

## 6. Benodigde software, eindgebruiker-eisen en status op Apple M2 Max

> **Eerlijke noot:** De meetcijfers hieronder komen uit onze interne benchmark (`/workspace/jinx-lang/benchmarks/RESULTS.md`, gemeten op de Linux x86_64 CPU-box op 27-12-2026: MLP `128×256 @ 256×128 -> SiLU -> @ 128×256`, 10 iteraties, `f64`).

| Partij | Nodig om te bouwen | Nodig om te draaien (bij klant) | Gemeten (Linux CPU-box) | Draait nu op Apple M2 Max MacBook? |
| --- | --- | --- | --- | --- |
| **Jinx (`.jnx`)** | `jinx`-binary + standaard C11-compiler (`cc`/`clang`/`gcc`/MSVC) | **Niets** (1 standalone binary, ~39–54 KB) | `0,125 s` (`gcc -O3`), `5,9 MiB` RSS | **Ja (CPU nu direct)** via Xcode Command Line Tools (`clang`); Metal GPU-backend komt in Fase 2C. |
| **Python + NumPy** | Python 3 + `pip`/`venv`/`conda` + NumPy + OpenBLAS (~150–400 MB; met PyTorch meerdere GB) | Volledige Python-omgeving + juiste packages | `0,109 s` *(0,077 s import)*, `28,7 MiB` RSS | **Ja**, mits Python + NumPy/venv geïnstalleerd zijn (via Homebrew/conda). |
| **C++ (C++17)** | C++-compiler (`clang++`/`g++`/MSVC) + evt. CMake/BLAS | **Niets** (1 standalone binary, ~15–16 KB) | `0,096 s`, `5,9 MiB` RSS | **Ja**, direct via Xcode Command Line Tools (`clang++`). |
| **Rust** | `rustup` + `rustc` + `cargo` (~1 GB toolchain) | **Niets** (1 standalone binary, ~420 KB gestript) | `0,097 s`, `5,9 MiB` RSS | **Ja**, zodra `rustup`/`rustc` geïnstalleerd is. |
| **CUDA** | NVIDIA CUDA Toolkit (`nvcc`) + NVIDIA-driver + ondersteunde C++-compiler (meerdere GB) | NVIDIA GPU + passende CUDA-driver/runtime | *Niet meetbaar op CPU-box* | **Nee** — CUDA werkt uitsluitend op NVIDIA-GPU's, niet op Apple Silicon (wel straks op Windows RTX 3060). |
| **Mojo** | Modular SDK / `magic` package manager + eigen runtime | Mojo-runtime / gecompileerde Modular-binary | *Niet meetbaar op CPU-box* | **Alleen met aparte Modular SDK** (niet standaard aanwezig; Apple-GPU-support is nog in opbouw). |

---

## 7. Adoptie- en migratiestrategie: pijnloos overstappen naar `.jnx`

### Het kernprobleem
`.jnx` is een gloednieuw bestandsformaat dat nog nergens standaard wordt herkend. Niemand herschrijft op dag 1 een werkende Python-, C++- of Rust-codebase, en geen enkele hardware-eigenaar wil nieuwe drivers of complexe runtimes installeren voor één nieuw formaat.

**Kernprincipe:** geen "alles-of-niets"-overstap. `.jnx` schuift eerst geruisloos **naast** bestaande software als losse, uitwisselbare bouwsteen.

---

### A. Voor software-ontwikkelaars (Python, C++, Rust)
1. **Inbedden in plaats van vervangen (C-ABI als universele brug)**
   - Omdat Jinx al naar standaard C11 compileert, is de kortste brug een export-modus (`jinx build --shared`, gepland) die naast de binary een standaard `.so` / `.dylib` / `.dll` plus een schone C-header (`.h`) genereert.
   - **C / C++:** direct `#include "stap.h"` en linken zonder extra runtime.
   - **Python:** direct aanroepen via `ctypes` of een dunne gegenereerde wrapper — de bestaande Python-app blijft staan, alleen de trage of geheugenkritische stap draait in `.jnx`.
   - **Rust:** directe koppeling via standaard `extern "C"` FFI.
2. **Bestaande dataformaten hergebruiken (geen eigen data-eiland)**
   - Geen verplicht nieuw gewichten-formaat verzinnen. Eerst simpele, universele binaire tensors (raw `f32`/`f16`, `.npy`) in- en uitvoeren, en daarnaast directe GGUF v3-ondersteuning: GGUF-modellen kunnen native worden geladen, of als GGUF-payload in één single-file `.jnx`-container worden opgenomen.
3. **Herkenbaarheid en lage instapdrempel**
   - Korte "Voor/Na"-migratievoorbeelden (1-op-1 van NumPy/PyTorch en C++ naar `.jnx`, inclusief automatische checksum-vergelijking zoals in `benchmarks/`).
   - Lichte editor-ondersteuning (syntax-highlighting en `jinx check`-foutmeldingen in VS Code / Cursor) zodat `.jnx` direct vertrouwd aanvoelt.

---

### B. Voor hardware-eigenaren (laptops, desktops, servers)
1. **Nul extra software om te draaien (werkt nu al)**
   - Een gecompileerde `.jnx`-binary heeft geen Jinx-runtime, geen Python en geen Docker nodig op de doelmachine. De hardware-eigenaar krijgt één kleine executable (~39–54 KB in onze benchmarks).
2. **Automatische hardware-detectie (`jinx doctor`, gepland)**
   - Eén commando dat laat zien wat de machine aankan (CPU-SIMD, Accelerate/OpenBLAS, Metal op Apple Silicon, CUDA op NVIDIA, Vulkan) en automatisch de snelste veilige backend kiest — zonder driver-uitzoekwerk.
3. **Voorspelbaar geheugenbudget op bestaande hardware (werkt nu al)**
   - Met expliciete `region`-blokken ligt het maximale geheugengebruik vast, zodat hardware-eigenaren precies weten of een workload veilig op hun eigen RAM/VRAM past.

---

### C. Stapsgewijs overstappad (4 treden)
| Trede | Wat de gebruiker doet | Risico | Status |
| --- | --- | --- | --- |
| **1. Parallel testen** | Eén losse stap (bijv. MLP of datapijplijn) in `.jnx` naast bestaande code draaien en checksums vergelijken. | Nul | **Nu al mogelijk** (`benchmarks/` toont dit aan) |
| **2. Inbedden als library** | `.jnx` bouwen als `.so`/`.dylib`/`.dll` + `.h` en aanroepen vanuit Python, C++ of Rust. | Laag | **Geplande adoptie-tooling** (`--shared`) |
| **3. Zelfstandige binary** | Hele inference-pipeline in `.jnx` verschepen als 1 kleine native binary zonder Python/venv. | Laag | **Nu al mogelijk voor CPU**; GPU volgt in Fase 2C |
| **4. Multi-hardware schalen** | Dezelfde `.jnx`-file draait op Linux/macOS/Windows CPU én Metal/CUDA/Vulkan GPU's. | Gecontroleerd | **Volgt na Fase 2A–2C** |

---

## 8. Platformonafhankelijk: geen Mac vs Windows
**Een CPU is een CPU, een GPU is een GPU.** Jinx dwingt geen keuze tussen Mac en Windows af: één `.jnx`-bestand moet op Linux, macOS en Windows dezelfde numerieke uitkomst geven. De hardware-zelfcheck (`integrations/hardware_check.jnx`) kiest de backend op basis van de aanwezige hardware, niet op basis van het OS. Zie `INTEGRATIE_API.md` en de vóór/ná-matrix in `benchmarks/RESULTS.md`.

---

## 9. JNX als wereldwijde standaard: vijf paradigma's, mens centraal

**Doel:** JNX wordt de wereldwijde standaard waarin de eindgebruiker centraal staat. Mensen hoeven niet langer ondergeschikt te zijn aan de technologie of aan vijf verschillende ecosystemen: één taal, één `.jnx`-bestand, veilige standaardinstellingen.

| Paradigma | Wat JNX ervan overneemt | Status in JNX |
|---|---|---|
| **Python** | productiviteit, leesbaarheid, AI-native werken | aanwezig (syntax, tensors, `result`) |
| **C++** | performance, systems-controle, C-ABI | aanwezig (C11-backend, `jinx build --shared`, regio's) |
| **PHP** | web en HTML-templating | **gebouwd**: `html_escape` (automatische XSS-escaping) en `http_response` (veilige headers, CRLF-injectie geweigerd); `examples/06_web_php.jnx` |
| **SQL** | declaratieve data en queries | **gebouwd**: in-memory tabellen met uitsluitend geparametriseerde filters, selectie en aggregatie; SQL-injectie per constructie onmogelijk; `examples/07_data_sql.jnx` |
| **JavaScript** | JSON en frontend/web-interoperabiliteit | **gebouwd**: `json_escape` (geldig en `</script>`-veilig JSON), JSON-contract en ES-module `integrations/jinx_client.mjs` zonder `eval`/`innerHTML`; `examples/08_json_js.jnx`, `integrations/js_bridge.jnx` |

**Veilig voor de eindgebruiker, standaard:** uitvoer wordt standaard ge-escaped, queries zijn altijd geparametriseerd, HTTP-responses krijgen altijd veilige headers, en er zijn geen externe afhankelijkheden (`Cargo.toml` blijft zonder externe crates).

**Eerlijke beperkingen:** dit zijn ingebouwde, veilige bouwstenen, geen volledige PHP-, SQL- of JavaScript-interpreter. Er is nog geen HTTP-server, geen SQL-tekstparser, geen schijfopslag voor tabellen en geen WASM-runtime. Die uitbreidingen moeten eerst door de 3-laags zeefprocedure.

## 10. Eén verenigd JNX-ecosysteem (GB-64)

JNX brengt de paradigma's van meerdere talen samen in één `.jnx`-bestand, met veilige standaardinstellingen en zonder externe dependencies:

| Paradigma | Wat JNX ervan overneemt | Status |
|---|---|---|
| Python | leesbare syntax, tensor-/AI-code | aanwezig |
| C++ | native snelheid via C11-backend, regions zonder GC | aanwezig |
| Rust | geheugenveiligheid via regions, geen borrow-checker-frictie | aanwezig |
| PHP | veilige HTML-responses, `html_escape`, `http_response` | aanwezig |
| SQL | geparametriseerde in-memory tabellen | aanwezig |
| JavaScript | JSON (`json_escape`), JS-bridge | aanwezig |
| CSS | `css_escape`, `css_rule` zonder CSS-injectie | aanwezig (GB-64) |
| HTML | `html_tag` met tag-allowlist en XSS-escaping | aanwezig (GB-64) |
| cURL/HTTP | `http_url_safe`, `http_request_build` (SSRF/CRLF-veilig) | bouwstenen (GB-64), geen eigen netwerk/TLS |
| YAML/TOML | `config_get` | platte sleutel/waarde (GB-64) |
| Regex | `regex_match` in lineaire tijd | aanwezig (GB-64) |
| Shell | `shell_arg_safe`, `shell_quote` | aanwezig (GB-64) |
| TypeScript | `schema_check_type` | aanwezig (GB-64) |
| Go | pipelines van kleine, zelf-weigerende stappen | patroon (GB-64) |
| Swift/Kotlin, WebAssembly | mobiele en browser-doelen | nog geen eigen backend |
| GPU-compute (Metal/CUDA/Vulkan) | `runtime/gpu/` | Metal gemeten op M2 Max; CUDA nog niet gebouwd op Windows; Vulkan open |

Eerlijke beperking: de nieuwe lagen zijn veilige kernbouwstenen in de JNX-runtime, geen volledige externe runtimes (geen browser-CSS-engine, geen HTTP-stack met TLS, geen volledige YAML/TOML-parser).
