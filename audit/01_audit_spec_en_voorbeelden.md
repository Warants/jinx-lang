# Jinx (.jnx) Audit — Blok 1 van 3: Taalspec & Voorbeelden

Je bent een kritische compiler-architect. Beoordeel ALLEEN deze taalspecificatie (`SPEC.md`) en de 5 `.jnx`-voorbeelden.
Zoek concreet naar:
1. Tegenstrijdigheden tussen `SPEC.md` en de 5 `.jnx`-voorbeelden.
2. Ontwerpgaten in het geheugenmodel (`region`), device-model (`@gpu`/`@cpu`) of GPU-kernelcontract (`shared`, `barrier()`, layout).
3. Ambiguïteiten in de syntax die lastig te parsen of uit te breiden zijn.

Geef per bevinding: ernst (hoog/midden/laag), exacte plek, waarom het misgaat, en een concrete verbetering. Verzin geen ontbrekende bestanden die niet in dit blok staan.

---
> **Bijgewerkt na de laatste afronding:** `examples/02_mlp_fusion.jnx`, `examples/03_attention.jnx` en `examples/05_streaming_pipeline.jnx` hebben nu een `fn main()` en draaien direct met `jinx run`; `write_stdout_bytes` wordt geleverd door de C11-runtime (`fwrite`). `f16`, `bf16` en `fp8` worden compact opgeslagen (2, 2 en 1 byte per element).
## SPEC.md
```markdown
# Jinx Language Specification — Fase 0 (v0.1 Draft)

- **Naam:** Jinx
- **Extensie:** `.jnx`
- **Doel:** Eén uniforme AI- en systeemtaal die de gespleten stack (**Python + C++ + CUDA/Metal + Rust**) vervangt door één compileerbare taal zonder GC, zonder borrow-checker-frictie en zonder FFI-lijm.

---

## 1. Kernprincipes (De 1-lijn filosofie)

1. **Host = Kernel = Systems**
   Dezelfde taal schrijft API/IO-code (`fn`), tensor-grafen (`@fused fn`) en low-level GPU/SIMD-kernels (`kernel fn`). De compiler verlaagt alles naar één uniforme IR en genereert native machinecode voor CPU (LLVM/C), Apple Silicon Metal en NVIDIA CUDA/Vulkan.
2. **Compile-time Tensor Shapes & Hardware Contracts**
   Dimensies en precisie zijn onderdeel van het type: `tensor<f16>[B, S, D]`. Shape-mismatches, verkeerde layouts en onbedoelde host↔device-kopieën zijn **compile-errors**, geen runtime-crashes na 2 uur trainen.
3. **Region & Value Memory Safety (Geen GC, geen lifetime-hell)**
   - Standaard geldt **value semantics** met automatische move/copy-on-write (geen verborgen aliasing).
   - Grote buffers en KV-caches leven in expliciete **regions** (`region arena { ... }`). Binnen een region is allocatie O(1) en wordt alles aan het einde van het blok deterministisch in één keer vrijgegeven.
   - Mutatie is altijd expliciet (`mut`), zonder dat de ontwikkelaar lifetime-annotaties (`'a`, `'static`) hoeft te schrijven.
4. **Automatische Kernel-Fusie & Zero-Copy**
   Operaties in een `@fused`-blok worden door de compiler samengesmolten tot één enkele GPU/SIMD-kernel zonder tussentijdse VRAM-schrijfacties.
5. **Zero-Friction C-ABI Interop**
   Bestaande C/C++-libraries (zoals `ggml`, `ffmpeg`, OS-sockets) zijn rechtstreeks aan te roepen via `extern "C"` zonder wrapper-code.

---

## 2. Basis-syntax & Types

### Primitieve types
- Integers: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `usize`
- Floats (AI-first): `f64`, `f32`, `f16`, `bf16`, `fp8`
- Overig: `bool`, `str` (UTF-8 slice), `bytes`

### Tensors & Symbolische dimensies
```jinx
dim B, S, D, H
let x: tensor<f16>[B, S, D] = ...
```
- **Device-plaatsing:** `@cpu`, `@gpu`, of `@auto` (standaard: volgt de aanroeper/target).
- **Expliciete verplaatsing:** `x.to(@gpu)` — impliciete CPU↔GPU-kopieën zijn verboden (compile-error).
- `.to(...)` mag alleen op een tensor, een array-literal of een numerieke scalar (bijv. `dot(a, b).to(@cpu)`). `.to(@auto)` is verboden, omdat het de bekende device van de waarde zou wissen.
- Bekende methoden zijn `.to(@cpu)` / `.to(@gpu)` en `.transpose(a, b)`. Een onbekende methode (bijv. `.reshape(...)`) is een compile-error en wordt niet stil genegeerd. Region-allocators: `r.zeros`, `r.alloc`, `r.ones`, `r.empty`, `r.format`.
- `as` converteert alleen tussen numerieke types (inclusief dimensiewaarden) en tussen getallen en `bool`. Casts van/naar `str`, pointers, tensors, structs of results zijn een compile-error.

### Functies & Kernels
- `fn naam(a: T) -> R` — normale host/systeemfunctie.
- `@fused fn naam(...) -> R` — compiler smelt alle tensor-ops samen tot minimale kernels.
- `kernel fn naam<...>(...)` — directe parallelle kernel met `grid_id()`, `block_id()`, `thread_id()` en `shared` geheugen.

### Geheugen: `region` & `mut`
```jinx
region scratch(64.MB, @gpu) {
    let mut buf = scratch.alloc<f16>[B, H]
    ...
} // 100% deterministisch vrijgegeven, geen GC-pauze
```

### Foutafhandeling
Geen exceptions. Fouten zijn getypeerde waarden met `?` voor korte propagatie:
```jinx
fn load_weights(path: str) -> result<Weights, IoError>
```

---

## 3. Target-architectuur (Compiler Pipeline)

```text
.jnx broncode
   ↓  Fase 1: Lexer + Parser + AST + Type/Shape-checker
Typed Jinx AST (vorm-, precisie- & region-veilig)
   ↓  Fase 2: Jinx Unified IR (JIR) — kernel-fusie, layout-optimalisatie, region-planning
   ├── CPU backend   → C11 / LLVM (x86_64 AVX2/AVX-512, ARM64 NEON/AMX)
   ├── Apple backend → Metal Shading Language (.metal) + Host-dispatch (M2 Max)
   └── GPU backend   → CUDA PTX / Vulkan SPIR-V (RTX 3060 e.a.)
```

---

## 4. De 5 Referentie-voorbeelden (Fase 0 Testset)

Alle voorbeelden staan in `examples/` en vormen samen de acceptatietest voor de Fase 1-parser en type/shape-checker:

1. `examples/01_hello_tensor.jnx` — Basis-syntax, symbolische shapes, expliciete device-plaatsing.
2. `examples/02_mlp_fusion.jnx` — `@fused` SwiGLU MLP-laag met compile-time dimensiecheck.
3. `examples/03_attention.jnx` — Causal self-attention met KV-cache in een lexicale `region`.
4. `examples/04_custom_kernel.jnx` — Low-level `kernel fn` (RMSNorm) die naar Metal én CUDA compileert.
5. `examples/05_streaming_pipeline.jnx` — Systeemcode + AI-inferentie + `extern "C"` in één `.jnx`-bestand.

---

## 5. Fase 1 — Hardening (geïmplementeerd in de `jinx` compiler)

### 5.1 Regions
- Elke binding heeft een lexicale `scope_depth`; elke waarde die uit een region komt (`r.alloc`, `r.zeros`, `r.ones`, `r.empty`, `r.format`) draagt `origin_region_name` + `origin_region_depth`, ook als hij in een struct-literal zit.
- Een region-allocatie krijgt het **device van de region** (`region s(64.MB, @gpu)` → `@gpu`).
- Fouten: `return` van region-geheugen, gebruik van een region buiten zijn blok, en toekennen van region-geheugen aan een binding met `scope_depth < origin_region_depth` (bijv. een buitenste `let mut`).
- Een array-literal `[...]` (ook genest `[[...]]`) draagt de region-herkomst van zijn elementen (de diepste region wint), net als een struct-literal. `[s.zeros<f32>[N]]` kan dus niet ontsnappen via `return` of toekenning aan een buitenste binding.
- Interprocedurale escape via `mut`-parameters: een `mut`-parameter wordt behandeld alsof een toekenning eraan terugschrijft naar het argument van de aanroeper. De checker berekent per functie een samenvatting: welke `mut`-parameter kan worden overschreven met (een deel van) welke andere parameter, ook via lokale variabelen, veldtoekenningen, recursie en doorgeven aan een andere functie. Geeft een aanroep een `mut`-gebonden argument uit een buitenste scope mee, en kan de callee die `mut`-parameter overschrijven met een argument dat region-geheugen uit een diepere region is, dan is dat een compile-error (bijv. stash(outer, x) met fn stash(mut dst, src) { dst = src }, waarbij x uit een region komt). Ook als de callee zelf region-geheugen in een `mut`-parameter opslaat, is de aanroep met een `mut`-binding een compile-error. Een doelbinding die zelf binnen dezelfde region leeft, is toegestaan.
- Vroege uitgang uit een region: bij een `return` binnen één of meer regions wordt eerst de return-waarde in een tijdelijke variabele berekend, daarna wordt elke open region van binnen naar buiten vrijgegeven (`RegionExit`), en pas dan volgt `return`. Een `?` binnen een region doet hetzelfde op het foutpad: bij een fout worden alle open regions van binnen naar buiten vrijgegeven voordat de fout uit de functie terugkeert. Op het normale pad wordt elke region precies één keer vrijgegeven aan het einde van zijn blok.

### 5.2 Dimensies
- Dimensies zijn polynomen over symbolen (`Heads * HeadDim + 1`, `(B + 1) * S`); gelijkheid is algebraïsch (canonieke vorm).
- Een symbolische `D` is **niet** gelijk aan een literal `4`, tenzij `dim D = 4` of een `where`-clause het bewijst.
- `where A == B, ...` mag na de return-type van een `fn` en na de generics van een `struct`.
- Bij een aanroep worden de generics uit de argumentvormen ingevuld; daarna wordt elke `where`-constraint gecontroleerd. Leveren beide kanten een constante op en zijn die ongelijk, dan is dat een compile-error (`where constraint violated`).
- Bij een struct-literal (bijv. P<2, 3> { ... }) worden de where-constraints van de struct na invulling van de generieke argumenten op dezelfde manier gecontroleerd als bij een functieaanroep: zijn beide kanten constant en ongelijk, dan is dat een compile-error (where constraint violated in struct literal).
- Een generieke parameter mag niet dezelfde naam hebben als een module-level **constante** `dim` (bijv. `dim B = 2`). Zo'n declaratie is een compile-error. Binnen de functie/struct verwijst de naam altijd naar de generieke parameter, nooit naar de module-constante. Een symbolische module-`dim` zonder waarde (bijv. `dim B`) mag wel dezelfde naam hebben als een generieke parameter.

### 5.3 Types, `result`, `unsafe`
- Scalaire types worden strikt gecontroleerd (`let`, operatoren, vergelijkingen, argumenten, returns). Integer-literals passen op elk integer-type, float-literals op elk float-type; verder is een expliciete `as`-cast nodig.
- Een `result<T, E>` die als losse expressie-statement wordt weggegooid is een compile-error (must-use). Dat geldt ook voor een result als element van een array-literal, als operand van een unaire of binaire operator, of als receiver van een methode.
- Een `let`-binding van een `result` die nooit gelezen, met `?` uitgepakt of teruggegeven wordt voordat hij uit scope gaat (of overschaduwd wordt), is een compile-error.
- Een functie met een return-type moet op elk pad eindigen met een `return` (definite return). Een `if` zonder `else`, een `if`/`else` waarvan één tak niet terugkeert, een `for`-lus (kan nul keer lopen) of een slot-expressie zonder `return` telt niet als return. Jinx heeft geen impliciete tail-return.
- Een `extern "C"`-functie aanroepen buiten `unsafe { ... }` is een compile-error.

### 5.4 Kernel-contract
- `shared naam: tensor<...>` alleen binnen `kernel fn`.
- `barrier()` alleen binnen `kernel fn`.
- Uniforme control flow: `barrier()` mag niet binnen een divergente tak of lus staan (`if`, `else`, `for`) in een `kernel fn`. Elke thread van het blok moet dezelfde barrier bereiken; anders kan het blok vastlopen. Een `barrier()` ná een `if` (op het uniforme pad) is toegestaan.
- `barrier()` na een divergente vroege return: als een return binnen een divergente tak of lus (if, else, for) van een kernel fn staat, mag daarna in dezelfde kernel geen barrier() meer volgen. Threads die op dat divergente pad terugkeerden bereiken de barrier niet, waardoor het blok op echte GPU's kan vastlopen. Gebruik in plaats van een vroege return een bewaking if <actief> { ... } rond de globale loads/stores, zodat alle threads aan de barrier deelnemen (examples/04_custom_kernel.jnx volgt deze regel).
- Layout: `tensor<f16, row_major|col_major|strided>[...]` (standaard `row_major`).

### 5.5 CLI
```
jinx check <file.jnx>   lexen, parsen, statische checks
jinx ast   <file.jnx>   AST tonen
jinx ir    <file.jnx>   JIR tonen (na check): DeviceTransfer, RegionEnter/RegionExit, FusedKernel
jinx run   <file.jnx>   check → JIR → C11 → cc -std=c11 -O2 → uitvoeren
```
De v0.1 C-backend emuleert `@gpu`-tensors in host-geheugen; `DeviceTransfer` is daar alleen een device-tag.

### 5.6 C11-backend (v0.1)
- Tensoren bewaren hun echte rank en shape. Region-allocaties met rank >= 1 (r.zeros<f32>[B, S, D]) worden ondersteund; het aantal elementen is het product van de dimensies, met overflow-controle.
- Meerdimensionale indexering a[i, j, ...] (lezen en schrijven, ook +=) is row-major en wordt op runtime op grenzen gecontroleerd.
- Echte CPU-implementaties: @ (matmul, 2D, batched ND met broadcast van batchdimensies, en matrix-vector), .transpose(a, b) (ook negatieve assen), silu, softmax(x, axis: k) (numeriek stabiel, standaard laatste as) en causal_mask (kolom > rij wordt -inf).
- region.format("... {} ...", args) maakt een string in de region (vrijgegeven met de region). Ondersteunde argumenten: integers, floats, bool, str.
- result<T, E> wordt per combinatie van T en E als eigen C-struct { bool is_ok; T ok; E err; } gegenereerd, dus ook result<tensor<f32>[N], str>. ? geeft op het foutpad de fout door, ook als het ok-type van de aanroeper verschilt.
- extern "C"-parameters van type str of *const u8 worden als const char * doorgegeven, zodat aanroepen van libc-functies zoals strlen zonder pointer-signedness-waarschuwing compileren.
- Generieke dimensies die als waarde worden gebruikt (bijv. HeadDim as f16) worden op runtime uit de shape van een tensorparameter gelezen.

```

## examples/01_hello_tensor.jnx
```jinx
// 01_hello_tensor.jnx — Basis-syntax, compile-time shapes en expliciete device-plaatsing

module hello_tensor

dim N = 4

fn main() {
    let a: tensor<f32>[N] @gpu = [1.0, 2.0, 3.0, 4.0].to(@gpu)
    let b: tensor<f32>[N] @gpu = [10.0, 20.0, 30.0, 40.0].to(@gpu)

    // Element-wise optelling + dot-product op de GPU
    let c: tensor<f32>[N] @gpu = a + b
    let score: f32 = dot(a, b).to(@cpu)

    print("score =", score)
    print("c =", c.to(@cpu))
}

```

## examples/02_mlp_fusion.jnx
```jinx
// 02_mlp_fusion.jnx — SwiGLU MLP met @fused kernel-fusie en compile-time shape-check

module mlp_fusion

dim B, S, D, H

struct SwiGluWeights<D, H> {
    w_gate: tensor<f16>[D, H] @gpu,
    w_up:   tensor<f16>[D, H] @gpu,
    w_down: tensor<f16>[H, D] @gpu,
}

// @fused dwingt de compiler om matmul + silu + vermenigvuldiging samen te smelten
// zonder tussentijdse VRAM-buffers te schrijven.
@fused
fn swiglu<B, S, D, H>(
    x: tensor<f16>[B, S, D] @gpu,
    w: SwiGluWeights<D, H>,
) -> tensor<f16>[B, S, D] @gpu {
    let gate = silu(x @ w.w_gate)   // [B, S, H]
    let up   = x @ w.w_up           // [B, S, H]
    return (gate * up) @ w.w_down   // [B, S, D] — mismatch is compile-error
}

// Direct uitvoerbaar met `jinx run examples/02_mlp_fusion.jnx`: kleine concrete tensors
// (B = 1, S = 2, D = 2, H = 2) door dezelfde generieke swiglu-functie.
fn main() {
    region mem(1.MB, @gpu) {
        let mut x = mem.zeros<f16>[1, 2, 2]
        x[0, 0, 0] = 1.0
        x[0, 0, 1] = 2.0
        x[0, 1, 0] = 0.5
        x[0, 1, 1] = -1.0
        let mut g = mem.zeros<f16>[2, 2]
        g[0, 0] = 1.0
        g[1, 1] = 1.0
        let mut u = mem.zeros<f16>[2, 2]
        u[0, 0] = 2.0
        u[1, 1] = 0.5
        let d = mem.ones<f16>[2, 2]
        let w = SwiGluWeights<2, 2> { w_gate: g, w_up: u, w_down: d }
        let y = swiglu(x, w)
        print("swiglu =", y)
    }
}

```

## examples/03_attention.jnx
```jinx
// 03_attention.jnx — Causal self-attention met KV-cache in een deterministische region

module attention

dim B, T, Heads, HeadDim

struct KvCache<B, MaxT, Heads, HeadDim> {
    mut k: tensor<f16>[B, MaxT, Heads, HeadDim] @gpu,
    mut v: tensor<f16>[B, MaxT, Heads, HeadDim] @gpu,
    mut pos: usize,
}

@fused
fn causal_attention<B, T, Heads, HeadDim>(
    q: tensor<f16>[B, T, Heads, HeadDim] @gpu,
    k: tensor<f16>[B, T, Heads, HeadDim] @gpu,
    v: tensor<f16>[B, T, Heads, HeadDim] @gpu,
) -> tensor<f16>[B, T, Heads, HeadDim] @gpu {
    let scale: f16 = 1.0 / sqrt(HeadDim as f16)
    let scores = (q @ k.transpose(-2, -1)) * scale
    let probs  = softmax(causal_mask(scores), axis: -1)
    return probs @ v
}

fn run_session() {
    // Alle tijdelijke KV-buffers leven in deze region en worden aan het eind
    // in één O(1)-operatie vrijgegeven (geen GC, geen lifetime-annotaties).
    region session(2.GB, @gpu) {
        let mut cache = KvCache<1, 4096, 32, 128> {
            k: session.zeros<f16>[1, 4096, 32, 128],
            v: session.zeros<f16>[1, 4096, 32, 128],
            pos: 0,
        }
        print("KV-cache klaar op positie", cache.pos)
    }
}

// Direct uitvoerbaar met `jinx run examples/03_attention.jnx`: eerst de KV-cache-sessie,
// daarna causal attention op kleine concrete tensors (B = 1, T = 2, Heads = 2, HeadDim = 2).
fn main() {
    run_session()
    region probe(1.MB, @gpu) {
        let q = probe.ones<f16>[1, 2, 2, 2]
        let k = probe.ones<f16>[1, 2, 2, 2]
        let mut v = probe.zeros<f16>[1, 2, 2, 2]
        v[0, 0, 0, 0] = 1.0
        v[0, 0, 0, 1] = 2.0
        v[0, 0, 1, 0] = 3.0
        v[0, 0, 1, 1] = 4.0
        v[0, 1, 0, 0] = 5.0
        v[0, 1, 0, 1] = 6.0
        v[0, 1, 1, 0] = 7.0
        v[0, 1, 1, 1] = 8.0
        let out = causal_attention(q, k, v)
        print("attention =", out)
    }
}

```

## examples/04_custom_kernel.jnx
```jinx
// 04_custom_kernel.jnx — Eén low-level GPU-kernel voor zowel Apple Metal als NVIDIA CUDA

module custom_kernel

dim Rows, Cols

// Compileert direct naar Metal (M2 Max) én CUDA PTX (RTX 3060) zonder C++/CUDA-lijm.
kernel fn rms_norm<Rows, Cols>(
    x: tensor<f16, row_major>[Rows, Cols] @gpu,
    weight: tensor<f16>[Cols] @gpu,
    mut out: tensor<f16, row_major>[Rows, Cols] @gpu,
    eps: f32,
) {
    let row = block_id().x
    // Geen vroege 'return' vóór een barrier(): threads met row >= Rows zouden de
    // barrier() nooit bereiken (deadlock). In plaats daarvan blijft elke thread
    // deelnemen en worden alleen de globale loads/stores bewaakt met 'if row < Rows'.
    let active = row < Rows

    // Gedeeld blokgeheugen: elke thread schrijft zijn partiële kwadratensom.
    shared partial: tensor<f32>[256]
    let tid = thread_id().x

    let mut sum_sq: f32 = 0.0
    if active {
        for col in thread_stride(0..Cols) {
            let val = x[row, col] as f32
            sum_sq += val * val
        }
    }
    partial[tid] = sum_sq
    barrier() // alle threads hebben hun deel geschreven

    let mean_sq = block_reduce_sum(partial[tid]) / (Cols as f32)
    let inv_rms = rsqrt(mean_sq + eps)
    barrier() // iedereen heeft gelezen voordat partial eventueel hergebruikt wordt

    if active {
        for col in thread_stride(0..Cols) {
            let normed = (x[row, col] as f32) * inv_rms
            out[row, col] = (normed * (weight[col] as f32)) as f16
        }
    }
}

```

## examples/05_streaming_pipeline.jnx
```jinx
// 05_streaming_pipeline.jnx — Systeemlaag, zero-copy C-interop en AI-inferentie in één bestand

module streaming_pipeline

extern "C" {
    fn write_stdout_bytes(ptr: *const u8, len: usize) -> i32
}

struct TokenChunk {
    text: str,
    logprob: f32,
}

fn stream_tokens(prompt: str, max_tokens: usize) -> result<usize, str> {
    let mut emitted: usize = 0

    // Host-region voor tijdelijke strings en IO-buffers: nul heap-fragmentatie
    region request_mem(16.MB, @cpu) {
        for step in 0..max_tokens {
            let chunk = TokenChunk {
                text: request_mem.format("tok_{} ", step),
                logprob: -0.12,
            }

            let rc = unsafe { write_stdout_bytes(chunk.text.ptr, chunk.text.len) }
            if rc < 0 {
                return err("stdout schrijffout")
            }
            emitted += 1
        }
    }

    return ok(emitted)
}

// Direct uitvoerbaar met `jinx run examples/05_streaming_pipeline.jnx`:
// write_stdout_bytes wordt door de Jinx C11-runtime geleverd (fwrite naar stdout).
fn main() {
    let r = stream_tokens("hallo", 3)
    print("emitted:", r.is_ok, r.ok)
    let e = stream_tokens("hallo", 0)
    print("empty:", e.is_ok, e.ok)
}

```
