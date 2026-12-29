# CYBR Grass Architecture

`cybr-grass` splits photorealistic grass generation, physics, and rendering across three decoupled scales:

## 1. Ecological & Botanical Micro-Scale (`python/cybr_grass/`)
- **Units:** Millimetres, Y-up. Default patch is 1 m × 1 m (`[-500, 500]` mm).
- **`terrain.py`:** Deterministic loam soil bed with compaction hollow, moisture, clod/crumb relief, embedded mineral fragments, branching visual root strands, and a 56-day daily hydrological simulation (128×128 grid tracking runoff, sediment deposition, infiltration, humus mineralization, directional canopy shading, and clonal spreading of 3 turfgrass species).
- **`botany.py`:** Closed 2-manifold blade topology (`ring_indices(n, m)`) with sealed seam endcaps and paired opposite edges across 4 LOD tiers (`2`, `6`, `15`, `30` pages). Generates nested tillers, flowering culms with paired lateral glumes, leaf litter, stolon-connected white clover, and wildflowers. `evaluate_closed_blade_mesh` provides a vectorized CPU NumPy port of `shaders/culm.glsl` so full closed meshes export directly to `.ply`/`.obj`.
- **`wind.py`:**
  - `advance_wind` (`@njit`): 72 Hz reduced-order elastic bending & torsion beams with rotational arc inextensibility, strict root pinning, and a cycling half-cell 3D spatial hash for reciprocal blade-to-blade contact torques.
  - `LodgingSolver`: Generic SDF-driven directional combing, `cKDTree` neighbor separation, alternating segment-length projection, ground clearance inequality, and upward-arc progressive pressing (`make_circle_sdf`, `make_trail_sdf`, `make_sdf_from_mask`).
  - `warp_curved_bank`: C1 arc-length-preserving sheet bend.

## 2. Standalone GPU Aerial & PBD Scale (`cuda/`)
- **Units:** Metres, Y-up (for aerial renderer); millimetres (for PBD input).
- **`sward.cu`:** Renders a `1792 × 1792` field with up to 7 blades/cell (~22M max blade slots), 4-segment blade curve profiles (`curves.bin`), directional light-space shadow/transmittance map (`sunmap`), 2×2 supersampled 64-bit depth+color `atomicMax` rasterizer, procedural soil under-layer, distance haze, and print tone curve.
  - `cybr_grass_sward`: analytical expanding gust waves.
  - `cybr_grass_crosswind`: 448×448 2D forced wind advection with terrain shelter & angular blade springs.
  - `cybr_grass_shock`: adds bowed compression pressure fronts.
  - `cybr_grass_fold`: curved rolling meadow surface with analytic sunrise sky (or optional HDR panorama `sky.bin`).
- **`canopy_pbd.cu`:** 120 Hz CUDA Position-Based Dynamics solver for 6-point grass stems with 3D spatial-hash Coulomb contact impulses, distance constraints, and plastic yield under a travelling platen load.
- **`camera.cpp`:** Zero-dependency C++17 `track.txt` → `basis.txt` converter (`lens = focalLengthMm / (2 * sensorHeightMm)`).

## 3. Optional Vulkan GLSL Foliage Shader Pack (`shaders/`)
Cleaned compute deformation shaders (`deform.comp`, `wind.glsl`, `culm.glsl`, `trefoil.glsl`, `corolla.glsl`, `lamina.glsl`, `fescue.glsl`, `cereal.glsl`) and ray-query shading modules (`crop_material.glsl`, `stand_light.glsl`, `underfoot.glsl`, `botany.glsl`, `meadow.glsl`) with zero dependencies on fire, water, or event-specific shaders.

### Binary Format Quick Reference
- **`curves.bin`:** `16384 × 4 × float3` (786,432 bytes) normalized 4-segment blade curves.
- **`comb.bin`:** `1024 × 2048 × float3` (25,165,824 bytes) `[sdf_dist, grad_x, grad_z]`.
- **`blades.bin` (PBD):** `int32 count` followed by `count × 88`-byte `Blade` structs (`float3 p[6], radius, angle, mask, seed`).
- **`basis.txt`:** `time pos.xyz fwd.xyz right.xyz up.xyz lens clay` per line.

## Known Limitations
- Wind/crosswind models are forced reduced-order / 2D advected fields, not pressure-projected 3D CFD.
- Blade-to-blade contact uses sampled spatial-hash impulses and does not certify zero interpenetration.
- Closed 2-manifold verification checks paired opposite edges, not global self-intersection freedom.
- Aerial GPU rasterizer targets CUDA compute capability `sm_89` by default (`--arch` overrides for other GPUs).
