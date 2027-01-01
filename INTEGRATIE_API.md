# Jinx integratie-API (beknopt overzicht)

Hoofdresultaat zijn de uitvoerbare `.jnx`-bestanden in `integrations/` en `benchmarks/integration/`.

## OS-onafhankelijk principe: CPU is CPU, GPU is GPU
Jinx dwingt geen Mac-of-Windows-keuze af. Eén `.jnx`-bestand compileert via standaard C11 op Linux, macOS en Windows.
De backend-keuze hangt alleen af van de hardware, niet van het OS (`integrations/hardware_check.jnx`).
GPU-backends (Metal/CUDA/Vulkan) bestaan nog niet (Fase 2C); tot die tijd kiest de zelfcheck deterministisch het CPU-referentiepad, zodat de uitkomst overal gelijk is.

## Bruggen
- **Stabiele C-ABI** (`benchmarks/integration/jx_abi.h`): `jx_buf_t` (zero-copy buffer), foutcodes, `jx_abi_version()` (1000 = v1.0), export als `.so`/`.dylib`/`.dll`. Model in Jinx: `integrations/c_abi_bridge.jnx`.
- **JSON/HTTP + binaire IPC**: JSON voor tekst-apps, `application/octet-stream` + keep-alive + TCP_NODELAY voor tensors. Gemeten in `benchmarks/integration/`.
- **Plugin-contract**: `jx_plugin_init` / `jx_plugin_invoke` / `jx_plugin_free` via `dlopen`/`LoadLibrary`. Model in Jinx: `integrations/plugin_loader.jnx`.
- **Veilig plugin-laden (W1, 27 december 2026)**: laad een plugin alleen via een absoluut, gecanoniseerd pad en met een verplichte SHA-256-pin.
  - C11: `runtime/jx_plugin_load.h` / `runtime/jx_plugin_load.c`, functie `jx_plugin_load_verified(pad, sha256_hex, &fout)`. Weigert relatieve paden en kale namen, symlinks (ook in een paddeel), niet-canonieke paden, een ontbrekende of ongeldige pin en een afwijkende hash. Op Linux wordt daarna het al geopende en gecontroleerde bestand geladen via `/proc/self/fd/<fd>`.
  - Controle zonder laden: `jinx plugin-verify <absoluut-pad> --sha256 <hex>`; pin bepalen: `jinx plugin-hash <absoluut-pad>`.
  - Windows: weigert reparse points (symlink/junction) en laadt met `LoadLibraryExW(pad, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)`, zodat de huidige werkmap en `PATH` niet in de zoekvolgorde van afhankelijkheden zitten. Niet live op Windows getest.
  - `benchmarks/integration/bench_native.c` en `bench_transport.c` gebruiken deze lader; zij bepalen eenmalig het canonieke pad en de pin.

## Voorbeelden
| App | Bestaand patroon | Jinx-aanpak | `.jnx`-bestand |
|---|---|---|---|
| ComfyUI | Python-node + JSON/HTTP | `ctypes` C-ABI zero-copy buffer | `integrations/comfyui_node.jnx` |
| Obsidian | proces starten per actie | persistente lokale HTTP keep-alive brug | `integrations/obsidian_bridge.jnx` |
| Atomic Chat | JSON-bericht per nieuwe connectie | keep-alive + binaire tensor-payload | `integrations/atomic_chat_bridge.jnx` |

Status 27 december 2026: `jinx build --shared <file.jnx> -o <lib.so>` bestaat nu en bouwt de gedeelde bibliotheek direct uit de `.jnx`-bron. De integratiebenchmark zelf gebruikt nog de eerdere handmatige bouw (`-Dmain=jx_mlp_main`) zodat de meetreeks vergelijkbaar blijft. De `.jnx`-bestanden kunnen geen externe invoer lezen; ze voeren het contract en de MLP-stap zelfstandig uit.

## `jinx build --shared` en veilige C-ABI-buffervalidatie

```
jinx build --shared model.jnx -o libmodel.so [--allow-extern] [--debug]
```

Compileert met `-std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC` en voegt een veilige C-ABI-wrapper toe. Geëxporteerd: `jx_abi_validate_buf`, `jx_abi_version` (1000), `jx_shared_run` en `jx_module_main`.

`jx_buf_t` aan de shared-library-grens: `void *data`, `int64_t len`, `int64_t bytes`, `int32_t dtype`, `int32_t ndim`, `int64_t dims[8]`.

| Code | Betekenis |
|---:|---|
| 0 | geldig |
| 2 | ongeldige dtype (geldig: f32, f64, f16, bf16, fp8) |
| 3 | ongeldige shape (ndim buiten 1..8, dimensie <= 0, of product wijkt af van len) |
| 4 | NULL-pointer (buffer of data) |
| 7 | `bytes` te klein voor len × dtype-grootte |
| 9 | overflow in product van dimensies of bytes |

Bufferfouten geven een foutcode terug en roepen geen `abort()` aan. Let op: dit `jx_buf_t` heeft twee extra velden (`ndim`, `dims`) ten opzichte van het oudere `benchmarks/integration/jx_abi.h`; gebruik voor `jinx build --shared` de bovenstaande layout.

## Uniforme resource-laag

Samsung (Android ARM64/Vulkan/NPU), Windows-desktop (RTX 3060 12 GB) en Macintosh (M2 Max) zijn gelijke targets; zie `profiles/resource_balancer.jnx` en `HARDWARE_STANDARD.md` sectie 6.

## Formaat-integriteit

`jinx pack`, `jinx sign`, `jinx verify` en `jinx unpack --list` voor single-file containers en tekstuele `.jnx`-bronnen; zie `SPEC.md` sectie 6.
