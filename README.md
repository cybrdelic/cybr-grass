# CYBR Grass

**Standalone ecological grass modeling, closed-manifold botany, 72 Hz reduced-order wind & lodging solvers, GPU CUDA aerial sward renderer, and Vulkan GLSL foliage shader pack.**

Extracted from `cybrvybe-first-light` into a clean, self-contained repository with **zero mandatory dependency on `cybrvybe-engine`**, zero fire/water/audio subsystems, and zero hardcoded artwork.

---

## Animated Showcase Gallery

### Cybernetic Fiber-Optic Möbius Strip (V3) — Obsidian Rotunda, 7-Cut Kino & Codex `Breath-Relay`

`36,000` hair-fine cleaved smoked-quartz optical glass filaments (`34,000` fine `pages=1` + `2,000` hero relay spires `pages=2` with brushed champagne-gold ferrules) planted with area-preserving blue-noise Jacobian sampling across the full `4π` single-sided surface of a hovering, watertight CNC dual-rail anodized-titanium Möbius core with inlaid brushed copper edge rails (`6,400` verts / `12,800` tris, `0` boundary edges), housed inside a seamless dark curved architectural **obsidian rotunda cyclorama** with a circular skylight oculus, `4` slender overhead softbox arcs, multi-tiered copper-inlaid stator plinth, and an **overhead-only `k=4` studio lighting dome** (`2,750,169` verts / `5,349,344` tris). Driven by a `72 Hz` per-fiber 2nd-order elastic cantilever ODE solver (`arc_err = 2.35e-14`, core/floor pen `0.000 mm`, min tip `120.5 mm`, `9` detected `4π` wave collisions) with PCHIP speed ramping (`~0.34–0.42×` slow-motion across wave collisions).

- **6-Shot Kino Cinematography (`7` cuts in Director's Cut):** `macro` (grazing `45 mm f/3.2` live-crest cleaved tips), `floor` (ultra-low wet honed-basalt reflection skim past the stator plinth), `portal` (axial fly-through plunging straight through the hollow `1.37 m` glowing eye), `rider` (upper-arc FPV optical-fiber canyon coaster), `eclipse` (high axial infinity zenith), and `hero` (dramatic wide pullback).
- **Rendering (`DLSS_RR`, `scale=0.75`, `4` bounces, `24 fps`):** lookdev `129.21 ms` avg (`7.74 fps` GPU, p95 `164.45 ms`); master `1920×1080` continuous `hero` **`180.30 ms` avg (`5.55 fps`, p95 `345.29 ms`)**; synchronized `960×540` Relay secondary feeds `macro 81.58 ms` (`12.26 fps`), `rider 96.58 ms` (`10.35 fps`), `portal 64.28 ms` (`15.56 fps`), `floor 61.64 ms` (`16.22 fps`), `eclipse 95.02 ms` (`10.52 fps`).
- **Tactile Sound & Motion Design:** `cybr_grass.sound` (zero additive sine chords, FM choirs, or arpeggios — standalone broadband room pressure, noise-excited titanium/glass resonators, brittle fiber micro-crackles, Doppler air-rush gusts, damped sub-pressure impacts & dual-contact shutters at **`-16.2 LUFS` / `-4.7 dBFS` peak**, plus native `--audio-stems` auto-detection for 48 kHz Codex ferro stem remixing; V3 masters measured **`-17.3 LUFS`, `LRA 6.0 LU`, `-4.8 dBFS` peak** Cinema & **`-17.3 LUFS`, `LRA 6.6 LU`, `-3.7 dBFS` peak** Relay) + `cybr_grass.motion_design` (LUT pyramid linear-light halation, anamorphic star glare, and **Codex `Breath-Relay` 9-aperture multi-plane parallax array** with 45°-chamfered circuit links, animated amber/cyan tracers, Cascadia Mono `CAM 01..06` / `01B..03B` labels & live `00:SS.FF` timecode).

| **V3 Kino Director's Cut (7 Cuts, `0.34×` Slow-Mo Collision)** | **V3 Codex `Breath-Relay` (9-Aperture Parallax Array)** |
|---|---|
| ![Cybernetic fiber-optic Mobius strip V3 cinema director's cut](media/cyber_mobius_cinema.gif) | ![Cybernetic fiber-optic Mobius V3 Breath-Relay parallax array](media/cyber_mobius_relay.gif) |
| Obsidian rotunda, grazing `45mm` macro, portal dive, FPV rider, floor skim & zenith | Synchronized multi-plane feeds drifting in negative space w/ circuit tracers & timecode |

![Cybernetic Fiber-Optic Mobius V3 Cinema contact sheet](media/cyber_mobius_cinema_sheet.jpg)
![Cybernetic Fiber-Optic Mobius V3 Breath-Relay contact sheet](media/cyber_mobius_contact_sheet.jpg)

---

### Cybernetic Fiber-Optic / Neural Pulse Field — CybrVybe RT + DLSS 4.5 RR

`18,200` optical filaments (`17,200` fine + `1,000` hero relay spires with brushed champagne-gold ferrules), `2,624,001` vertices / `5,173,120` triangles, 3-bounce hardware ray tracing + NVIDIA DLSS 4.5 Ray Reconstruction (`960×540 → 1920×1080`, `24 fps`, `360` master frames / `390` incl. preroll). Measured on GPU: `355.59 ms` avg (`2.81 fps`, p95 `588.34 ms`); coupled elastic-rod wave bake: max arc-length error `4.85e-15`, floor penetration `0.000 mm`.

| **Dipole Parting** | **Floor Reflection Glide** |
|---|---|
| ![Cybernetic dipole parting wave](media/cyber_dipole_parting.gif) | ![Cybernetic floor reflection glide](media/cyber_floor_reflection.gif) |
| Live electromagnetic dipole eye parting dark filaments with amber-gold & cryo-cyan core pulses | Honed-basalt floor reflections & beveled anodized-titanium containment ring |

![Cybernetic Fiber-Optic RT+RR 6-panel contact sheet](media/cyber_contact_sheet.jpg)

---

### Photoreal Organic Meadow — CybrVybe RT + DLSS 4.5 RR

Multi-species botanical meadow rendered with hardware ray tracing, volumetric haze, optical bokeh DoF, and DLSS 4.5 Ray Reconstruction (`examples/06_cybrvybe_rt_rr_kino.py`).

| **Wind Wave Sweep** | **Spiral Lodging Pattern** |
|---|---|
| ![Organic meadow wind wave](media/organic_meadow_wind.gif) | ![Organic meadow spiral lodging](media/organic_meadow_spiral.gif) |
| Coupled reduced-order wind propagation across closed-manifold blades | Generic SDF lodging & recovery with root-anchored blades |

![Organic meadow RT+RR contact sheet](media/kino_contact_sheet.jpg)

---

### Standalone CUDA 22M-Blade Simulations

Rendered directly by `cybr-grass` CUDA binaries with **zero `cybrvybe-engine` dependency**:

| **Radial Shockwave (`cybr_grass_shock`)** | **Fold Vault (`cybr_grass_fold`)** |
|---|---|
| ![CUDA grass radial shockwave](media/cuda_shockwave.gif) | ![CUDA grass fold vault](media/cuda_fold_vault.gif) |
| Propagating impulse wave across dense elastic blades | High-curvature fold & elastic canopy rebound |

---

### CUDA Aerial Sward, Ecological Model & Botanical Studies

Static renders produced directly by standalone CUDA + Python/NumPy/OpenCV (`1280 × 640` 2×2 supersampled) plus variation showcase plates (`examples/05_variation_showcase.py`):

| **Aerial Sward (`cybr_grass_sward`)** — `53.6 ms/frame` | **Advected Crosswind (`cybr_grass_crosswind`)** — `81.4 ms/frame` |
|---|---|
| ![Standalone CUDA aerial grass sward](media/aerial_sward.jpg) | ![Standalone CUDA advected crosswind grass](media/aerial_crosswind.jpg) |
| Up to ~22M blades over a `1792 × 1792` field with directional shadow map & morning haze | 448×448 2D forced wind advection with terrain shelter & angular springs |

| **Unlit Clay Pass** — `52.3 ms/frame` | **56-Day Ecological Site Model** |
|---|---|
| ![Clay geometry inspection](media/aerial_clay.jpg) | ![56-day hydrological competition and biomass map](media/ecological_site.jpg) |
| Albedo, transmission, and haze stripped for geometry density & wind-wave inspection | Runoff, moisture, humus, compaction clearing, and 3,452 living sites across 3 species |

| **Closed-Manifold Botanical Anatomy** | **Aerial Lodging Imprints** |
|---|---|
| ![Closed-manifold botanical anatomy showcase](media/showcase_botany_anatomy.jpg) | ![Aerial SDF lodging imprints showcase](media/showcase_aerial_imprints.jpg) |
| Paired-edge 2-manifold grass blades, culms, tillers, clover, and wildflowers | Procedural ring, trail, and mask SDF lodging patterns over the CUDA field |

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
| **Sound Engine** | [`python/cybr_grass/sound.py`](python/cybr_grass/sound.py) | Standalone 48 kHz tactile acoustic stereo synthesis & mastering (zero sine chords/arpeggios; broadband room pressure, noise-excited resonators, brittle fiber micro-crackles, air-rush gusts, sub-pressure impacts, dual-contact shutter foley, 8-tap gallery reverb, and auto-detected drop-in `--audio-stems` remixing). |
| **Motion Design & Optics** | [`python/cybr_grass/motion_design.py`](python/cybr_grass/motion_design.py) | Monotonic PCHIP speed ramping, exact pinhole 3D-to-screen projection, fast LUT pyramid linear-light optical halation & anamorphic glare, Codex `Breath-Relay` 9-aperture parallax array w/ circuit tracers & Cascadia Mono telemetry, and `Breath-Focus` sliding apertures. |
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

# Six-grid variation showcase (botanical anatomy, SDF imprints, species & wind states)
python examples/05_variation_showcase.py

# Optional CybrVybe RT + DLSS 4.5 RR showcases (requires local cybrvybe-engine & film-grass.exe)
python integrations/cybrvybe/build_adapter.py
python examples/06_cybrvybe_rt_rr_kino.py --mode master --upscaler rr --scale 0.50 --bounces 3
python examples/09_cybernetic_fiber_optic_field.py --mode master --upscaler rr --scale 0.50 --bounces 3
python examples/10_cybernetic_fiber_optic_mobius.py --mode master --upscaler rr --scale 0.75 --bounces 4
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
