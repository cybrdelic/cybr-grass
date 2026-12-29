# CYBR Grass — GLSL Foliage Shader Pack

Self-contained Vulkan GLSL compute and ray-query shading pack for closed-manifold grass blades, flowering culms, white clover, wildflowers, and dew-on-grass macro studies. All non-grass subsystems (fire/pyro, surf/water films, lantern/event overrides) have been stripped so every local `#include` resolves within this directory.

## Deformation Compute Shaders (`deform.comp`)

| File | Function | Spine Layout |
|---|---|---|
| `deform.comp` | Entry point (`local_size_x = 128`), push constants (`dst`, `fixedAddr`, `frameAddr`, `count`, `kind`) | Kind `7` = macro, Kind `8` = meadow |
| `wind.glsl` | Catmull-Rom spline, parallel transport, dispatch by `Stalk.pressure.y` | 6-point or 12-point rods |
| `culm.glsl` | Closed 2-manifold grass blade with wrapped sheath, collar lip, folded V-section, midrib, split tips (`-1001`, `-1002`, `-1005`) | 12-point rods (`mm`) |
| `trefoil.glsl` | White clover (`Trifolium repens`) petiole + 3 leaflets (`-1006`) | Nearby 12-point grass stalk |
| `corolla.glsl` | Wildflower stems, sepals, ray & disc florets (`-1003`, `-1004`) | 12-point flower stem rods |
| `lamina.glsl` | Open-blade grass lamina & stalk-borne organs (`<= -900`) | 12-point rods |
| `fescue.glsl` | Fescue fan crowns (`<= -200`) | 6-point rods (`1/16 m`) |
| `cereal.glsl` | Cereal culms, keeled ears, spikelets, awns (`< -0.5`) | 6-point rods (`1/16 m`) |

## Ray-Query Shading Pack

| File | Purpose |
|---|---|
| `crop_material.glsl` | Procedural vascular bundles, keel, rust, and leaf roughness |
| `stand_light.glsl` | Direct sun visibility, canopy openness, thin-leaf transmission, dielectric GGX |
| `underfoot.glsl` | Analytic daylight + secondary bounce shading (`f-stop` mode `20.x`) |
| `botany.glsl` | Multi-bounce thin-leaf path transport and aperture sampling (`f-stop` mode `21.x`) |
| `meadow.glsl` | Macro grass + refractive dew (`IOR 1.333`) + field dispatch entry point |

> **Host engine contract:** `underfoot.glsl`, `botany.glsl`, `stand_light.glsl`, and `meadow.glsl` expect host Vulkan ray-query bindings (`uTLAS`, `uCam`, `uSettings`, `uEnvMap`, `uRawRadiance`, `uSpecRaw`, `HitSurface`, `traceRayQueryIndirect`). See [`integrations/cybrvybe/`](../integrations/cybrvybe/README.md) for wiring into CybrVybe Engine.
