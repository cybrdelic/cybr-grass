# CYBR Grass

**Standalone ecological grass modeling, closed-manifold botany, 72 Hz reduced-order wind & lodging solvers, GPU CUDA aerial sward renderer, and Vulkan GLSL foliage shader pack.**

Extracted from [`cybrvybe-first-light`](../first-light) into a clean, self-contained repository with **zero mandatory dependency on `cybrvybe-engine`**, zero fire/water/audio subsystems, and zero hardcoded artwork.

---

## Showcase

All stills below were rendered directly by `cybr-grass` (standalone CUDA + Python/NumPy/OpenCV, `1280 × 640` 2×2 supersampled):

| **Aerial Sward (`cybr_grass_sward`)** — `53.6 ms/frame` | **Advected Crosswind (`cybr_grass_crosswind`)** — `81.4 ms/frame` |
|---|---|
| ![Standalone CUDA aerial grass sward](media/aerial_sward.jpg) | ![Standalone CUDA advected crosswind grass](media/aerial_crosswind.jpg) |
| Up to ~22M blades over a `1792 × 1792` field with directional shadow map & morning haze | 448×448 2D forced wind advection with terrain shelter & angular springs |

| **Unlit Clay Pass** — `52.3 ms/frame` | **56-Day Ecological Site Model** |
|---|---|
| ![Clay geometry inspection](media/aerial_clay.jpg) | ![56-day hydrological competition and biomass map](media/ecological_site.jpg) |
| Albedo, transmission, and haze stripped for geometry density & wind-wave inspection | Runoff, moisture, humus, compaction clearing, and 3,452 living sites across 3 species |

---

## Architecture

| Layer | Directory / Files | Responsibility |
|---|---|---|
| **Ecology & Soil** | [`python/cybr_grass/terrain.py`](python/cybr_grass/terrain.py) | Loam heightfield, compaction/moisture, 56-day daily runoff & clonal competition (`128 × 128`), embedded rock clods, branching root strands. |
| **Closed-Manifold Botany** | [`python/cybr_grass/botany.py`](python/cybr_grass/botany.py) | Paired-edge 2-manifold blade topology (`ring_indices`) across 4 LOD tiers, nested tillers, flowering culms with lateral glumes, litter, white clover, wildflowers, and pure-NumPy CPU evaluator for `.ply`/`.obj` export. |
| **Wind & Generic Lodging** | [`python/cybr_grass/wind.py`](python/cybr_grass/wind.py) | Numba 72 Hz reduced-order elastic bending/torsion + 3D spatial-hash contact, generic SDF combing/settling/pressing (`make_circle_sdf`, `make_trail_sdf`, `make_sdf_from_mask`), and C1 curved bank warp. |
| **Standalone CUDA Renderer & PBD** | [`cuda/`](cuda/) · [`tools/build_cuda.py`](tools/build_cuda.py) | `cybr_grass_sward`, `cybr_grass_crosswind`, `cybr_grass_shock`, `cybr_grass_fold` (analytic sunrise sky or optional HDR), 120 Hz `cybr_grass_pbd` Coulomb contact solver, and zero-dep `cybr_grass_camera`. |
| **GLSL Foliage Shaders** | [`shaders/`](shaders/) | Clean grass/clover/wildflower Vulkan compute deformation (`deform.comp`, `culm.glsl`, `trefoil.glsl`, `corolla.glsl`, `lamina.glsl`, `fescue.glsl`, `cereal.glsl`) and ray-query shading pack. |
| **Blender Macro Study** | [`python/cybr_grass/blender_macro.py`](python/cybr_grass/blender_macro.py) | Parameterized Blender 4.x Cycles folded-leaf & dew-droplet builder (safe to import without `bpy`; Nishita sky fallback). |
| **Optional CybrVybe Adapter** | [`integrations/cybrvybe/`](integrations/cybrvybe/) | Wire-compatible `.bin`/`.nodes` exporter and reference headless host build script. |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for coordinate conventions, binary formats, and known limitations.

---

## Quick Start

### 1. Install Python package
```powershell
python -m pip install -e . --no-build-isolation --no-deps
python -m cybr_grass info
```

### 2. Build standalone CUDA & C++ tools
Requires CUDA Toolkit (`nvcc`) and MSVC Build Tools (`vcvars64.bat`, override with `CYBR_GRASS_VCVARS`). Default target architecture is `sm_89`:
```powershell
python tools/build_cuda.py --arch sm_89
```

### 3. Run examples
```powershell
# 56-day ecology -> closed-manifold meadow -> 72 Hz wind -> .ply/.obj export
python examples/01_botany_meadow.py --quick

# Generic procedural ring or trail SDF lodging & separation -> .ply export
python examples/02_imprint_lodging.py --quick --pattern ring

# Standalone CUDA aerial grass stills & flyover contact sheet
python examples/03_cuda_aerial_sward.py --width 1280 --media-dir media

# Optional Blender 4.x Cycles macro grass & dew study
blender --background --python examples/04_blender_macro_dew.py -- --save
```

### 4. CLI shortcuts
```powershell
python -m cybr_grass season --out out/site.npz
python -m cybr_grass meadow --max-sites 300 --clover 20 --flowers 12 --out out/meadow.ply
python -m cybr_grass lodging --radius 180 --ring-width 90 --out out/lodged.ply
python -m cybr_grass aerial --mode crosswind --width 1280 --out-dir out/aerial
```

---

## Verification

```powershell
python -m pytest -v
```

Covers ecological determinism, 2-manifold paired-edge checks across all 4 LOD tiers, CPU closed-blade evaluation & `.ply`/`.obj` exports, 72 Hz wind root-anchoring & inextensibility, generic SDF lodging & bank warp invariants, exact camera basis parity, GLSL local `#include` closure (zero stripped subsystem leaks), and end-to-end GPU execution of all 6 compiled CUDA/C++ binaries (`camera`, `sward`, `crosswind`, `shock`, `fold`, `pbd`).

## License

MIT License — see [`LICENSE`](LICENSE).
