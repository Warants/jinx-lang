# Jinx (.jnx) Audit — Blok 1 van 3: Taalspec & Voorbeelden

Je bent een kritische compiler-architect. Beoordeel ALLEEN deze taalspecificatie (`SPEC.md`) en de 5 `.jnx`-voorbeelden.
Zoek concreet naar:
1. Tegenstrijdigheden tussen `SPEC.md` en de 5 `.jnx`-voorbeelden.
2. Ontwerpgaten in het geheugenmodel (`region`), device-model (`@gpu`/`@cpu`) of GPU-kernelcontract (`shared`, `barrier()`, layout).
3. Ambiguïteiten in de syntax die lastig te parsen of uit te breiden zijn.

Geef per bevinding: ernst (hoog/midden/laag), exacte plek, waarom het misgaat, en een concrete verbetering. Verzin geen ontbrekende bestanden die niet in dit blok staan.

---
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

### 5.2 Dimensies
- Dimensies zijn polynomen over symbolen (`Heads * HeadDim + 1`, `(B + 1) * S`); gelijkheid is algebraïsch (canonieke vorm).
- Een symbolische `D` is **niet** gelijk aan een literal `4`, tenzij `dim D = 4` of een `where`-clause het bewijst.
- `where A == B, ...` mag na de return-type van een `fn` en na de generics van een `struct`.

### 5.3 Types, `result`, `unsafe`
- Scalaire types worden strikt gecontroleerd (`let`, operatoren, vergelijkingen, argumenten, returns). Integer-literals passen op elk integer-type, float-literals op elk float-type; verder is een expliciete `as`-cast nodig.
- Een `result<T, E>` die als losse expressie-statement wordt weggegooid is een compile-error (must-use).
- Een `extern "C"`-functie aanroepen buiten `unsafe { ... }` is een compile-error.

### 5.4 Kernel-contract
- `shared naam: tensor<...>` alleen binnen `kernel fn`.
- `barrier()` alleen binnen `kernel fn`.
- Layout: `tensor<f16, row_major|col_major|strided>[...]` (standaard `row_major`).

### 5.5 CLI
```
jinx check <file.jnx>   lexen, parsen, statische checks
jinx ast   <file.jnx>   AST tonen
jinx ir    <file.jnx>   JIR tonen (na check): DeviceTransfer, RegionEnter/RegionExit, FusedKernel
jinx run   <file.jnx>   check → JIR → C11 → cc -std=c11 -O2 → uitvoeren
```
De v0.1 C-backend emuleert `@gpu`-tensors in host-geheugen; `DeviceTransfer` is daar alleen een device-tag.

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
    if row >= Rows { return }

    // Gedeeld blokgeheugen: elke thread schrijft zijn partiële kwadratensom.
    shared partial: tensor<f32>[256]
    let tid = thread_id().x

    let mut sum_sq: f32 = 0.0
    for col in thread_stride(0..Cols) {
        let val = x[row, col] as f32
        sum_sq += val * val
    }
    partial[tid] = sum_sq
    barrier() // alle threads hebben hun deel geschreven

    let mean_sq = block_reduce_sum(partial[tid]) / (Cols as f32)
    let inv_rms = rsqrt(mean_sq + eps)
    barrier() // iedereen heeft gelezen voordat partial eventueel hergebruikt wordt

    for col in thread_stride(0..Cols) {
        let normed = (x[row, col] as f32) * inv_rms
        out[row, col] = (normed * (weight[col] as f32)) as f16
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

```
