# CybrVybe Engine Integration (Optional)

`cybr-grass` builds, simulates, exports (`.ply`, `.obj`, `.npz`), and renders aerial meadows **100% standalone** via Python + Numba + CUDA.

This directory preserves the optional wire-compatible adapter for plugging `cybr-grass` binary assets (`.bin`, `.nodes`) and GLSL shaders (`shaders/*.glsl`) into an existing **CybrVybe Engine** source tree.

## Usage

1. Export a meadow and wind cache from Python:
   ```python
   from cybr_grass import generate_soil_bed, simulate_season, MeadowBuilder, WindSolver, export_cybrvybe_bin, pack_cybrvybe_nodes
   ```
2. Point `CYBRVYBE_ENGINE` at a built CybrVybe Engine checkout (containing `build-fast/build.ninja`).
3. Build the headless adapter:
   ```powershell
   python integrations/cybrvybe/build_adapter.py
   ```
4. Render a camera track:
   ```powershell
   .\integrations\cybrvybe\film-grass.exe track.txt 1280 720 1 out.rgba meadow.bin 0 wind.nodes
   ```

The adapter patches only the local copy of `vk_accel_blas.cpp` to enable deformation kinds `7` and `8`, leaving the host engine tree unmodified.
