"""Full 1080p 24 fps CybrVybe Engine RT + NVIDIA DLSS 4.5 RR showcase kino renderer.

Builds a 56-day ecological meadow with sub-mm soil, quartz grit, roots, multi-LOD
closed 2-manifold grass blades, flowering culms/glumes, white clover, and hero
wildflowers, simulates 72 Hz Numba wind + wildflower unfurling + a living
Archimedean spiral imprint, and renders through integrations/cybrvybe/film-grass.exe
with Hardware Ray Tracing and DLSS 4.5 Transformer Ray Reconstruction.

Usage:
    python examples/06_cybrvybe_rt_rr_kino.py --mode scout
    python examples/06_cybrvybe_rt_rr_kino.py --mode master
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from cybr_grass import (
    LodgingSolver,
    MeadowBuilder,
    MeadowData,
    WindSolver,
    export_cybrvybe_bin,
    generate_soil_bed,
    make_sdf_from_mask,
    pack_cybrvybe_nodes,
    sample_grid,
    simulate_season,
)

SCALE = 0.008
ORIGIN_X = 48.0
MAX_SPINE_PATHS = 43500
PREROLL_PER_SHOT = 6
FPS = 24
SHOT_FRAMES = 72
NUM_SHOTS = 5

DEFAULT_HDRI = Path(
    r"C:\Users\alexf\.gemini\antigravity\scratch\cybrvybe-scenes\hdri\california_golden_clouds_4k.hdr"
)
ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
CACHE_DIR = ROOT / "out" / "kino" / "cache"
OUT_DIR = ROOT / "out" / "kino"

HERO_SOIL_MM = (-85.0, 45.0)
HERO_BLOOM_MM = (85.0, 10.0)


def world_pt(x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float, float]:
    return (ORIGIN_X + SCALE * x_mm, SCALE * y_mm, SCALE * z_mm)


def smooth01(x: float | np.ndarray) -> float | np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def make_spiral_sdf(
    grid_n: int = 1001,
    half_extent_mm: float = 500.0,
    center: tuple[float, float] = (0.0, -20.0),
    width_mm: float = 54.0,
) -> np.ndarray:
    """Create a smooth Archimedean botanical spiral SDF (mm, positive inside trail)."""
    mask = np.zeros((grid_n, grid_n), dtype=np.uint8)
    scale = (grid_n - 1) / (2.0 * half_extent_mm)
    thetas = np.linspace(0.35 * math.pi, 3.85 * math.pi, 360)
    radii = 38.0 + 24.5 * thetas
    xs = center[0] + radii * np.cos(thetas)
    zs = center[1] + radii * np.sin(thetas)
    pts = np.stack([(xs + half_extent_mm) * scale, (zs + half_extent_mm) * scale], axis=1).astype(np.int32)
    thickness = max(2, int(round(width_mm * scale)))
    cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness, lineType=cv2.LINE_AA)
    return make_sdf_from_mask(mask > 0, half_extent_mm=half_extent_mm)


def build_meadow() -> tuple[MeadowData, np.ndarray]:
    print("[1/4] Simulating 56-day ecological site (1001x1001, 1 m x 1 m)...", flush=True)
    t0 = time.perf_counter()
    soil = generate_soil_bed(seed=2941, grid_n=1001, half_extent_mm=500.0)
    site = simulate_season(soil=soil, days=56, initial_sites=1560, seed=9274)

    builder = MeadowBuilder(site, seed=7713, focus_points=(HERO_SOIL_MM, HERO_BLOOM_MM))
    builder.grow(include_litter=True, include_seed_heads=True, max_sites=1650, tag=-1002.0)

    # Curated hero wildflower cluster right around HERO_BLOOM_MM for Shot 2 macro beauty.
    rng = np.random.default_rng(4021)
    bx, bz = HERO_BLOOM_MM
    hero_flowers: list[tuple[float, float, float]] = []
    offsets = [
        (0.0, 0.0, 10.6),
        (-22.0, -14.0, 9.4),
        (24.0, -12.0, 9.8),
        (-16.0, 22.0, 8.7),
        (19.0, 24.0, 9.1),
        (-42.0, 4.0, 8.8),
        (40.0, 8.0, 9.2),
        (-6.0, -34.0, 8.9),
        (8.0, 38.0, 8.5),
        (-34.0, -32.0, 8.2),
        (36.0, -28.0, 8.4),
        (54.0, -14.0, 8.6),
    ]
    for dx, dz, rad in offsets:
        hero_flowers.append((bx + dx, bz + dz, rad))

    spiral_sdf = make_spiral_sdf(grid_n=site.grid_n, half_extent_mm=site.half_extent_mm)

    # Fill remaining meadow with natural wildflower scatter avoiding the spiral core and Pocket A.
    placed = [(x, z) for x, z, _ in hero_flowers]
    for _ in range(2800):
        if len(hero_flowers) >= 120:
            break
        x = float(rng.uniform(-420.0, 420.0))
        z = float(rng.uniform(-420.0, 420.0))
        if math.hypot(x - HERO_SOIL_MM[0], z - HERO_SOIL_MM[1]) < 62.0:
            continue
        if float(sample_grid(spiral_sdf, x, z, site.half_extent_mm)) > -18.0:
            continue
        if any(math.hypot(x - px, z - pz) < 34.0 for px, pz in placed):
            continue
        placed.append((x, z))
        hero_flowers.append((x, z, float(rng.uniform(6.4, 10.2))))

    # Reserve spine slots for wildflowers before topping up understory blades.
    remaining_for_understory = MAX_SPINE_PATHS - len(builder.paths) - len(hero_flowers)
    understory_shoots = max(0, min(3200, remaining_for_understory // 3))
    if understory_shoots > 0:
        builder.add_understory(count=understory_shoots, seed=2371, tag=-1002.0)

    # Add creeping white clover colonies across the meadow + lush pocket around Shot 2.
    builder.add_clover_colonies(colonies=170, mask_sdf=spiral_sdf, seed=55913)
    builder.add_wildflowers(centers=hero_flowers, seed=2371)

    meadow = builder.build()
    total_paths = len(meadow.rest_paths) + len(meadow.flower_paths)
    if total_paths * 12 > 530000:
        raise RuntimeError(f"Spine count {total_paths} exceeds 530000 metadata base ({total_paths * 12})")
    print(
        f"    Built meadow in {time.perf_counter() - t0:.2f}s: "
        f"grass_paths={len(meadow.rest_paths)}, organs={len(meadow.organs)}, "
        f"clover_pages={len(meadow.clover_records)}, flowers={len(meadow.flower_paths)}, "
        f"flower_organs={len(meadow.flower_records)}, total_paths={total_paths}",
        flush=True,
    )
    return meadow, spiral_sdf


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    """Return (sunX, sunY, sunZ, sunInt, sunR, sunG, sunB, envInt, envRotDeg, ev)."""
    if shot_name == "soil_backlight":
        return (0.48, 0.28, -0.83, 114000.0, 1.00, 0.80, 0.54, 3600.0, 38.0, 1.18)
    if shot_name == "clover_bloom":
        return (0.58, 0.42, -0.70, 102000.0, 1.00, 0.88, 0.68, 3700.0, 115.0, 0.98)
    if shot_name == "wind_wave":
        return (0.52, 0.24, -0.82, 106000.0, 1.00, 0.82, 0.56, 3300.0, 0.0, 0.80)
    if shot_name == "spiral_imprint":
        return (-0.64, 0.56, -0.52, 108000.0, 1.00, 0.92, 0.78, 3850.0, 200.0, 1.16)
    # golden_horizon
    return (0.42, 0.21, -0.89, 114000.0, 1.00, 0.74, 0.46, 3500.0, 28.0, 0.86)


def _camera_for_frame(shot_name: str, u: float, ground: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    """Return (pos_xyz, target_xyz, focal_mm, f_stop, focus_dist_m)."""
    s = float(smooth01(u))
    if shot_name == "soil_backlight":
        yg = float(sample_grid(ground, HERO_SOIL_MM[0], HERO_SOIL_MM[1])) * SCALE
        px = 46.96 + 0.12 * s
        py = yg + 0.96 - 0.18 * s
        pz = 0.92 - 0.20 * s
        tx = 47.34 + 0.02 * s
        ty = yg + 0.06
        tz = 0.34 - 0.04 * s
        pos = (px, py, pz)
        tgt = (tx, ty, tz)
        dist = math.dist(pos, tgt)
        return pos, tgt, 54.0, 4.0, dist * 0.96

    if shot_name == "clover_bloom":
        yg = float(sample_grid(ground, HERO_BLOOM_MM[0], HERO_BLOOM_MM[1])) * SCALE
        ang = -0.54 + 0.42 * s
        rad = 1.50 - 0.14 * s
        bx, _, bz = world_pt(HERO_BLOOM_MM[0], 0.0, HERO_BLOOM_MM[1])
        pos = (bx + rad * math.sin(ang), yg + 0.85 + 0.05 * s, bz + rad * math.cos(ang))
        tgt = (bx, yg + 0.58, bz)
        return pos, tgt, 66.0, 2.8, math.dist(pos, tgt)

    if shot_name == "wind_wave":
        yg = float(sample_grid(ground, 0.0, 0.0)) * SCALE
        pos = (46.05 + 1.65 * s, yg + 1.24 - 0.08 * s, 2.38 - 0.28 * s)
        tgt = (48.20 + 0.72 * s, yg + 1.06 + 0.06 * s, -0.35 - 0.10 * s)
        return pos, tgt, 42.0, 3.5, math.dist(pos, tgt) * 0.92

    if shot_name == "spiral_imprint":
        yg = float(sample_grid(ground, 0.0, -20.0)) * SCALE
        pos = (48.00 + 0.14 * s, yg + 2.25 + 2.65 * s, 4.35 - 0.85 * s)
        tgt = (48.00, yg + 0.10, -0.16)
        return pos, tgt, 32.0, 4.0, math.dist(pos, tgt)

    # golden_horizon
    yg = float(sample_grid(ground, 0.0, -20.0)) * SCALE
    pos = (46.60 - 1.35 * s, yg + 1.04 + 0.34 * s, 3.15 + 1.05 * s)
    tgt = (48.10 - 0.15 * s, yg + 0.88 + 0.16 * s, -0.40)
    return pos, tgt, 32.0, 4.5, math.dist(pos, tgt) * 0.94


SHOT_ORDER = (
    "soil_backlight",
    "clover_bloom",
    "wind_wave",
    "spiral_imprint",
    "golden_horizon",
)


def bake_assets(force: bool = False) -> tuple[Path, Path, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "meadow.bin"
    nodes_path = CACHE_DIR / "wind.nodes"
    meta_path = CACHE_DIR / "scene_meta.json"

    if not force and bin_path.is_file() and nodes_path.is_file() and meta_path.is_file():
        print("[cache] Reusing cached meadow.bin & wind.nodes", flush=True)
        return bin_path, nodes_path, json.loads(meta_path.read_text(encoding="utf-8"))

    meadow, spiral_sdf = build_meadow()

    print("[2/4] Exporting multi-organ meadow.bin (soil + rocks + roots + grass + culms + clover + flowers + skirt)...", flush=True)
    t0 = time.perf_counter()
    export_cybrvybe_bin(
        bin_path,
        meadow,
        include_soil=True,
        include_roots=True,
        include_clover=True,
        include_flowers=True,
        include_horizon_skirt=True,
        scale=SCALE,
        origin=(ORIGIN_X, 0.0, 0.0),
    )
    print(f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB) in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[3/4] Solving spiral lodging & baking 72 Hz wind + bloom unfurling (.nodes)...", flush=True)
    t0 = time.perf_counter()
    lodging = LodgingSolver(
        meadow.rest_paths,
        meadow.elastic,
        meadow.site.ground,
        spiral_sdf,
        half_extent_mm=meadow.site.half_extent_mm,
        seed=2371,
    )
    # Build tangential headings along the spiral so blades lay cleanly along the curve.
    rx = meadow.rest_paths[:, 0, 0]
    rz = meadow.rest_paths[:, 0, 2] + 20.0
    spiral_ang = np.arctan2(rz, rx) + 0.5 * math.pi + 0.14
    from cybr_grass.wind import comb_blades

    lengths = np.linalg.norm(np.diff(meadow.rest_paths, axis=1), axis=2).astype(np.float32)
    lodged_paths = comb_blades(
        meadow.rest_paths,
        lengths,
        spiral_sdf,
        meadow.site.ground,
        lodging.active,
        spiral_ang.astype(np.float32),
        meadow.site.half_extent_mm,
    )

    wind = WindSolver(
        meadow.rest_paths,
        meadow.elastic,
        meadow.site.ground,
        dt=1.0 / (FPS * 3),
        wind_scale=1.0,
        half_extent_mm=meadow.site.half_extent_mm,
    )
    wind.warmup(steps=24, start_time=-0.33)

    n_grass = len(meadow.rest_paths)
    n_flowers = len(meadow.flower_paths)
    flower_rest = meadow.flower_paths.copy()
    flower_r = np.hypot(rx, rz)
    max_r = float(np.max(flower_r[lodging.active])) if np.any(lodging.active) else 350.0
    rng_onset = np.random.default_rng(881)
    flower_delay = rng_onset.uniform(0.0, 0.22, n_flowers).astype(np.float32)

    total_frames = NUM_SHOTS * SHOT_FRAMES
    zero_press = np.zeros(n_grass, dtype=np.float32)

    shot_starts: dict[str, int] = {}
    with nodes_path.open("wb") as nf:
        g_idx = 0
        for s_idx, shot_name in enumerate(SHOT_ORDER):
            shot_starts[shot_name] = g_idx
            for f_local in range(SHOT_FRAMES):
                u = f_local / max(1, SHOT_FRAMES - 1)
                t_sec = g_idx / FPS

                # Shot-driven wind intensity envelope.
                if shot_name == "soil_backlight":
                    wind.wind_scale = 0.85 + 0.35 * math.sin(u * math.pi)
                    open_base = 0.28 + 0.10 * u
                    press_wave = 0.0
                elif shot_name == "clover_bloom":
                    wind.wind_scale = 0.72 + 0.18 * math.sin(u * math.pi)
                    open_base = 0.16 + 0.86 * float(smooth01(u * 1.08))
                    press_wave = 0.0
                elif shot_name == "wind_wave":
                    wind.wind_scale = 1.25 + 1.05 * math.sin(u * math.pi) ** 1.2
                    open_base = 0.96
                    press_wave = 0.0
                elif shot_name == "spiral_imprint":
                    wind.wind_scale = 0.88
                    open_base = 1.0
                    press_wave = 1.35 * u
                else:
                    wind.wind_scale = 0.76 + 0.20 * math.sin(u * math.pi)
                    open_base = 1.0
                    press_wave = 1.35

                for sub in range(3):
                    wind.step(t_sec + sub / (FPS * 3))

                if press_wave > 0.0:
                    rad_norm = flower_r / max(1.0, max_r)
                    phase = np.clip((press_wave - rad_norm * 0.78) / 0.28, 0.0, 1.0).astype(np.float32)
                    grass_frame = lodging.apply_press(wind.pos, lodged_paths, phase, reach_bias=0.25)
                    pressure = np.where(lodging.active, smooth01(phase), 0.0).astype(np.float32)
                else:
                    grass_frame = wind.pos
                    pressure = zero_press

                # Subtle coherent sway on wildflower stems.
                fl_frame = np.zeros((n_flowers, 12, 4), dtype=np.float32)
                if n_flowers > 0:
                    st = np.linspace(0.0, 1.0, 12, dtype=np.float32)[None, :]
                    amp = 2.6 * wind.wind_scale
                    fx = flower_rest[:, 0, 0:1] * 0.012
                    fz = flower_rest[:, 0, 2:3] * 0.009
                    sway_x = amp * np.sin(2.4 * t_sec + fx + fz) * (st**1.6)
                    sway_z = amp * 0.6 * np.cos(1.9 * t_sec + fz - fx) * (st**1.6)
                    fl_frame[:, :, 0] = flower_rest[:, :, 0] + sway_x
                    fl_frame[:, :, 1] = flower_rest[:, :, 1] - 0.035 * (sway_x**2 + sway_z**2) / 10.0
                    fl_frame[:, :, 2] = flower_rest[:, :, 2] + sway_z
                    fl_stage = np.empty((n_flowers, 4), dtype=np.float32)
                    fl_stage[:, 0] = 0.0
                    fl_stage[:, 1] = 1.0
                    fl_stage[:, 2] = np.clip(open_base - flower_delay * (1.0 - min(1.0, open_base)), 0.08, 1.0)
                    fl_stage[:, 3] = 0.35 * np.sin(2.1 * t_sec + fx[:, 0])
                else:
                    fl_stage = None

                packed = pack_cybrvybe_nodes(
                    grass_frame,
                    flower_xyzt=fl_frame if n_flowers > 0 else None,
                    grass_pressure=pressure,
                    flower_stage=fl_stage,
                )
                packed.tofile(nf)
                g_idx += 1

    meta = {
        "total_frames": total_frames,
        "shot_starts": shot_starts,
        "shot_frames": SHOT_FRAMES,
        "fps": FPS,
        "ground_samples": {
            "soil": float(sample_grid(meadow.site.ground, HERO_SOIL_MM[0], HERO_SOIL_MM[1])),
            "bloom": float(sample_grid(meadow.site.ground, HERO_BLOOM_MM[0], HERO_BLOOM_MM[1])),
            "center": float(sample_grid(meadow.site.ground, 0.0, -20.0)),
        },
        "ground_npy": str(CACHE_DIR / "ground.npy"),
    }
    np.save(CACHE_DIR / "ground.npy", meadow.site.ground)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"    Baked {total_frames} frames ({nodes_path.stat().st_size / (1024 * 1024 * 1024):.2f} GiB) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return bin_path, nodes_path, meta


def write_track(
    track_path: Path,
    ground: np.ndarray,
    shot_starts: dict[str, int],
    mode: str,
) -> tuple[list[bool], list[str]]:
    """Write track file with PREROLL_ warmup rows before each cut.

    Returns (keep_mask, shot_labels) parallel to every rendered output frame.
    """
    keep_mask: list[bool] = []
    labels: list[str] = []
    lines: list[str] = []

    def emit(shot: str, pos, tgt, focal: float, fstop: float, focus: float, frame_idx: int, lighting, keep: bool) -> None:
        sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = lighting
        lines.append(
            f"{shot} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
            f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} 0.0 {ev:.3f} "
            f"{sx:.4f} {sy:.4f} {sz:.4f} {sint:.1f} {sr:.3f} {sg:.3f} {sb:.3f} {eint:.1f} {erot:.2f}"
        )
        keep_mask.append(keep)
        labels.append(shot)

    if mode == "scout":
        sample_us = (0.28, 0.78)
        for shot_name in SHOT_ORDER:
            start = shot_starts[shot_name]
            lit = _shot_lighting(shot_name)
            for k, u in enumerate(sample_us):
                f_idx = start + int(round(u * (SHOT_FRAMES - 1)))
                pos, tgt, focal, fstop, focus = _camera_for_frame(shot_name, u, ground)
                tag = f"{shot_name}_{k}"
                for _ in range(PREROLL_PER_SHOT):
                    emit(f"PREROLL_{tag}", pos, tgt, focal, fstop, focus, f_idx, lit, False)
                emit(tag, pos, tgt, focal, fstop, focus, f_idx, lit, True)
    else:
        for shot_name in SHOT_ORDER:
            start = shot_starts[shot_name]
            lit = _shot_lighting(shot_name)
            p0, t0, fl0, fs0, fd0 = _camera_for_frame(shot_name, 0.0, ground)
            for _ in range(PREROLL_PER_SHOT):
                emit(f"PREROLL_{shot_name}", p0, t0, fl0, fs0, fd0, start, lit, False)
            for f_local in range(SHOT_FRAMES):
                u = f_local / max(1, SHOT_FRAMES - 1)
                pos, tgt, focal, fstop, focus = _camera_for_frame(shot_name, u, ground)
                emit(shot_name, pos, tgt, focal, fstop, focus, start + f_local, lit, True)

    track_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return keep_mask, labels


def run_renderer(
    track_path: Path,
    rgba_path: Path,
    bin_path: Path,
    nodes_path: Path,
    hdri_path: Path,
    width: int,
    height: int,
    upscaler: str,
    scale: float,
    clay: bool = False,
) -> list[float]:
    cmd = [
        str(ADAPTER_EXE),
        str(track_path),
        str(width),
        str(height),
        "1",
        str(rgba_path),
        str(bin_path),
        "0",
        str(nodes_path),
        str(hdri_path),
        "--upscaler",
        upscaler,
        "--scale",
        f"{scale:.2f}",
        "--direct-frame",
    ]
    if clay:
        cmd.append("--clay")
    print(f"[4/4] Running CybrVybe RT+RR: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ADAPTER_EXE.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "DLSS_CAPS", "[DLSS]", "[Accel]", "[VRAM]", "[Renderer]", "[HeadlessSession]", "ERROR")):
            print("    " + line, flush=True)
        elif line.startswith("FRAME "):
            parts = line.split()
            for p in parts:
                if p.startswith("ms="):
                    ms_list.append(float(p[3:]))
            if len(ms_list) <= 3 or len(ms_list) % 60 == 0:
                print("    " + line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"film-grass.exe exited with code {rc}")
    return ms_list


def make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 3) -> None:
    if not images:
        return
    h, w = images[0][1].shape[:2]
    tw, th = 640, int(round(640 * h / w))
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (12, 14, 16), -1)
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (238, 232, 214), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scout", "master"), default="scout")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--hdri", type=Path, default=DEFAULT_HDRI)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    width = args.width or (1280 if args.mode == "scout" else 1920)
    height = args.height or (720 if args.mode == "scout" else 1080)

    if not ADAPTER_EXE.is_file():
        print(f"Adapter binary not found: {ADAPTER_EXE}. Run integrations/cybrvybe/build_adapter.py first.", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, meta = bake_assets(force=args.rebuild)
    ground = np.load(meta["ground_npy"])

    track_path = CACHE_DIR / f"track_{args.mode}.txt"
    rgba_path = CACHE_DIR / f"frames_{args.mode}.rgba"
    keep_mask, labels = write_track(track_path, ground, meta["shot_starts"], args.mode)

    frame_bytes = width * height * 4
    expected_frames = len(keep_mask)
    if args.encode_only and rgba_path.is_file() and rgba_path.stat().st_size == expected_frames * frame_bytes:
        print(f"[encode-only] Reusing rendered {rgba_path.name} ({expected_frames} frames)", flush=True)
    else:
        ms_list = run_renderer(
            track_path, rgba_path, bin_path, nodes_path, args.hdri, width, height, args.upscaler, args.scale, clay=False
        )
        actual_size = rgba_path.stat().st_size
        if actual_size != expected_frames * frame_bytes:
            raise RuntimeError(f"Expected {expected_frames} RGBA frames ({expected_frames * frame_bytes} B), got {actual_size} B")

        avg_ms = float(np.mean(ms_list)) if ms_list else 0.0
        print(f"    Render complete: {expected_frames} frames (avg {avg_ms:.2f} ms/frame GPU)", flush=True)

    if args.mode == "scout":
        raw = np.memmap(rgba_path, dtype=np.uint8, mode="r", shape=(expected_frames, height, width, 4))
        scout_dir = OUT_DIR / "scout"
        scout_dir.mkdir(parents=True, exist_ok=True)
        tiles: list[tuple[str, np.ndarray]] = []
        for idx, (keep, lbl) in enumerate(zip(keep_mask, labels)):
            if not keep:
                continue
            bgr = cv2.cvtColor(np.array(raw[idx, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(scout_dir / f"{lbl}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            tiles.append((lbl, bgr))

        # Render one neutral-clay RT+RR geometry check frame of Shot 4 (spiral_imprint).
        clay_track = CACHE_DIR / "track_clay.txt"
        clay_rgba = CACHE_DIR / "frames_clay.rgba"
        f_clay = meta["shot_starts"]["spiral_imprint"] + int(round(0.75 * (SHOT_FRAMES - 1)))
        pos, tgt, focal, fstop, focus = _camera_for_frame("spiral_imprint", 0.75, ground)
        lit = _shot_lighting("spiral_imprint")
        sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = lit
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint:.1f} {sr:.3f} {sg:.3f} {sb:.3f} {eint:.1f} {erot:.2f}"
            for _ in range(PREROLL_PER_SHOT)
        ]
        clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
        clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
        run_renderer(clay_track, clay_rgba, bin_path, nodes_path, args.hdri, width, height, args.upscaler, args.scale, clay=True)
        clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
        clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(scout_dir / "clay_spiral.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_spiral", clay_bgr))
        make_contact_sheet(tiles, scout_dir / "scout_sheet.jpg", cols=3)
        print(f"Saved scout stills + sheet to {scout_dir}", flush=True)
        return 0

    # Master mode: encode H.264 BT.709 MP4, hero stills & 3x2 contact sheet.
    mp4_path = OUT_DIR / "cybr_grass_rt_rr_showcase.mp4"
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None
    kept = 0
    shot_counts: dict[str, int] = {}
    hero_frames: dict[str, np.ndarray] = {}
    hero_targets = {s: int(round(0.68 * (SHOT_FRAMES - 1))) for s in SHOT_ORDER}
    diffs_by_shot: dict[str, list[float]] = {s: [] for s in SHOT_ORDER}
    prev_sub: np.ndarray | None = None
    prev_shot: str | None = None
    with rgba_path.open("rb") as rf:
        for keep, lbl in zip(keep_mask, labels):
            buf = rf.read(frame_bytes)
            if len(buf) != frame_bytes:
                raise RuntimeError(f"Short read from {rgba_path}: got {len(buf)} bytes, expected {frame_bytes}")
            if not keep:
                continue
            ff.stdin.write(buf)
            local_i = shot_counts.get(lbl, 0)
            shot_counts[lbl] = local_i + 1
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4)
            sub = arr[::4, ::4, :3].astype(np.float32)
            if prev_sub is not None and prev_shot == lbl:
                diffs_by_shot[lbl].append(float(np.mean(np.abs(sub - prev_sub))))
            prev_sub = sub
            prev_shot = lbl
            if local_i == hero_targets[lbl]:
                hero_frames[lbl] = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            kept += 1
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")

    hero_tiles: list[tuple[str, np.ndarray]] = []
    for s_i, shot_name in enumerate(SHOT_ORDER, start=1):
        bgr = hero_frames[shot_name]
        cv2.imwrite(str(OUT_DIR / f"hero_0{s_i}_{shot_name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        hero_tiles.append((f"0{s_i} {shot_name}", bgr))
        mean_d = float(np.mean(diffs_by_shot[shot_name])) if diffs_by_shot[shot_name] else 0.0
        print(f"    Shot 0{s_i} {shot_name}: {shot_counts[shot_name]} frames, mean inter-frame diff={mean_d:.2f}", flush=True)

    # Render a fresh master-resolution clay geometry reference matching the final spiral_imprint shot.
    clay_jpg = OUT_DIR / "hero_06_clay_spiral.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"]["spiral_imprint"] + hero_targets["spiral_imprint"]
    pos, tgt, focal, fstop, focus = _camera_for_frame("spiral_imprint", hero_targets["spiral_imprint"] / max(1, SHOT_FRAMES - 1), ground)
    sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("spiral_imprint")
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint:.1f} {sr:.3f} {sg:.3f} {sb:.3f} {eint:.1f} {erot:.2f}"
        for _ in range(PREROLL_PER_SHOT)
    ]
    clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
    clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
    run_renderer(clay_track, clay_rgba, bin_path, nodes_path, args.hdri, width, height, args.upscaler, args.scale, clay=True)
    clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
    clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(clay_jpg), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    hero_tiles.append(("06 clay RT+RR geometry", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_rt_rr_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
