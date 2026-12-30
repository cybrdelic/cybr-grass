"""1080p 24 fps Glass & Prism Meadow showcase in CybrVybe RT + NVIDIA DLSS 4.5 RR.

Reuses the cached multi-organ meadow.bin & 360-frame wind.nodes from out/kino/cache/
(generating them via 06_cybrvybe_rt_rr_kino.py if absent), switches every botanical
organ to dispersive closed-manifold optical crystal over dark polished obsidian, adds
faceted flint-glass optical prisms + jewel-toned dynamic point lights, and renders
with CybrVybe's standard DLSS 4.5 Transformer Ray Reconstruction (--scale 0.50).

Usage:
    python examples/07_glass_prism_meadow.py --mode scout
    python examples/07_glass_prism_meadow.py --mode master
"""

from __future__ import annotations

import argparse
import importlib.util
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

from cybr_grass import sample_grid

SCALE = 0.008
ORIGIN_X = 48.0
PREROLL_PER_SHOT = 6
FPS = 24
SHOT_FRAMES = 72

HERO_SOIL_MM = (-85.0, 45.0)
HERO_BLOOM_MM = (85.0, 10.0)

DEFAULT_HDRI = Path(
    r"C:\Users\alexf\.gemini\antigravity\scratch\cybrvybe-scenes\hdri\volcanic_twilight_4k.hdr"
)
ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
SHARED_CACHE_DIR = ROOT / "out" / "kino" / "cache"
OUT_DIR = ROOT / "out" / "prism_kino"
CACHE_DIR = OUT_DIR / "cache"

SHOT_ORDER = (
    "prism_macro",
    "crystal_bloom",
    "refraction_wave",
    "prism_spiral",
    "twilight_horizon",
)


def world_pt(x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float, float]:
    return (ORIGIN_X + SCALE * x_mm, SCALE * y_mm, SCALE * z_mm)


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def ensure_shared_cache() -> tuple[Path, Path, dict]:
    bin_path = SHARED_CACHE_DIR / "meadow.bin"
    nodes_path = SHARED_CACHE_DIR / "wind.nodes"
    meta_path = SHARED_CACHE_DIR / "scene_meta.json"
    if bin_path.is_file() and nodes_path.is_file() and meta_path.is_file():
        print("[cache] Reusing shared meadow.bin & wind.nodes from out/kino/cache", flush=True)
        return bin_path, nodes_path, json.loads(meta_path.read_text(encoding="utf-8"))

    print("[cache] Shared cache missing; running bake_assets() from 06_cybrvybe_rt_rr_kino.py...", flush=True)
    spec = importlib.util.spec_from_file_location("kino06", ROOT / "examples" / "06_cybrvybe_rt_rr_kino.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.bake_assets(force=False)


def _node_shot_for(prism_shot: str) -> str:
    return {
        "prism_macro": "soil_backlight",
        "crystal_bloom": "clover_bloom",
        "refraction_wave": "wind_wave",
        "prism_spiral": "spiral_imprint",
        "twilight_horizon": "golden_horizon",
    }[prism_shot]


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    """Return (sunX, sunY, sunZ, sunInt, sunR, sunG, sunB, envInt, envRotDeg, ev)."""
    if shot_name == "prism_macro":
        return (0.50, 0.24, -0.83, 175000.0, 1.00, 0.86, 0.66, 780.0, 175.0, 1.38)
    if shot_name == "crystal_bloom":
        return (0.58, 0.34, -0.74, 165000.0, 1.00, 0.90, 0.78, 860.0, 210.0, 1.42)
    if shot_name == "refraction_wave":
        return (0.52, 0.24, -0.82, 185000.0, 1.00, 0.84, 0.68, 760.0, 185.0, 1.62)
    if shot_name == "prism_spiral":
        return (-0.62, 0.48, -0.62, 175000.0, 0.96, 0.92, 1.00, 880.0, 195.0, 1.68)
    # twilight_horizon
    return (0.48, 0.22, -0.85, 195000.0, 1.00, 0.78, 0.54, 720.0, 178.0, 1.64)


def _camera_for_frame(
    shot_name: str, u: float, ground: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    """Return (pos_xyz, target_xyz, focal_mm, f_stop, focus_dist_m)."""
    s = smooth01(u)
    if shot_name == "prism_macro":
        yg = float(sample_grid(ground, HERO_SOIL_MM[0], HERO_SOIL_MM[1])) * SCALE
        pos = (47.02 + 0.12 * s, yg + 0.88 - 0.14 * s, 0.96 - 0.20 * s)
        tgt = (47.38, yg + 0.14, 0.28)
        return pos, tgt, 52.0, 4.0, math.dist(pos, tgt) * 0.96

    if shot_name == "crystal_bloom":
        yg = float(sample_grid(ground, HERO_BLOOM_MM[0], HERO_BLOOM_MM[1])) * SCALE
        ang = -0.52 + 0.44 * s
        rad = 1.56 - 0.14 * s
        bx, _, bz = world_pt(HERO_BLOOM_MM[0], 0.0, HERO_BLOOM_MM[1])
        pos = (bx + rad * math.sin(ang), yg + 0.88 + 0.04 * s, bz + rad * math.cos(ang))
        tgt = (bx + 0.06, yg + 0.56, bz - 0.08)
        return pos, tgt, 62.0, 3.2, math.dist(pos, tgt)

    if shot_name == "refraction_wave":
        yg = float(sample_grid(ground, 0.0, 0.0)) * SCALE
        pos = (46.05 + 1.55 * s, yg + 1.24 - 0.08 * s, 2.48 - 0.28 * s)
        tgt = (48.10 + 0.55 * s, yg + 0.88 + 0.06 * s, -0.35 - 0.08 * s)
        return pos, tgt, 40.0, 3.8, math.dist(pos, tgt) * 0.92

    if shot_name == "prism_spiral":
        yg = float(sample_grid(ground, 0.0, -20.0)) * SCALE
        pos = (48.00 + 0.18 * s, yg + 2.15 + 2.35 * s, 4.25 - 0.75 * s)
        tgt = (48.00, yg + 0.28, -0.16)
        return pos, tgt, 34.0, 4.0, math.dist(pos, tgt)

    # twilight_horizon
    yg = float(sample_grid(ground, 0.0, -20.0)) * SCALE
    pos = (46.55 - 1.25 * s, yg + 1.06 + 0.30 * s, 3.10 + 0.95 * s)
    tgt = (48.02 - 0.12 * s, yg + 0.92 + 0.16 * s, -0.35)
    return pos, tgt, 32.0, 4.5, math.dist(pos, tgt) * 0.94


def write_track(
    track_path: Path,
    ground: np.ndarray,
    shot_starts: dict[str, int],
    mode: str,
) -> tuple[list[bool], list[str]]:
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
            start = shot_starts[_node_shot_for(shot_name)]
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
            start = shot_starts[_node_shot_for(shot_name)]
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
    bounces: int,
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
        "--style",
        "prism",
        "--bounces",
        str(bounces),
        "--direct-frame",
    ]
    if clay:
        cmd.append("--clay")
    print(f"[render] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ADAPTER_EXE.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "DLSS_CAPS", "[DLSS]", "[Accel]", "[VRAM]", "[Renderer]", "[HeadlessSession]", "ERROR")):
            print("    " + line, flush=True)
        elif line.startswith("FRAME "):
            for p in line.split():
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
    sheet = np.full((rows * th, cols * tw, 3), 14, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (10, 12, 16), -1)
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (238, 240, 248), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scout", "master"), default="scout")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.50)
    ap.add_argument("--bounces", type=int, default=2)
    ap.add_argument("--hdri", type=Path, default=DEFAULT_HDRI)
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    width = args.width or 1920
    height = args.height or 1080

    if not ADAPTER_EXE.is_file():
        print(f"Adapter binary not found: {ADAPTER_EXE}. Run integrations/cybrvybe/build_adapter.py first.", file=sys.stderr)
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, meta = ensure_shared_cache()
    ground = np.load(meta["ground_npy"])

    track_path = CACHE_DIR / f"track_{args.mode}.txt"
    rgba_path = CACHE_DIR / f"frames_{args.mode}.rgba"
    keep_mask, labels = write_track(track_path, ground, meta["shot_starts"], args.mode)

    frame_bytes = width * height * 4
    expected_frames = len(keep_mask)
    t_render0 = time.perf_counter()
    if args.encode_only and rgba_path.is_file() and rgba_path.stat().st_size == expected_frames * frame_bytes:
        print(f"[encode-only] Reusing rendered {rgba_path.name} ({expected_frames} frames)", flush=True)
    else:
        ms_list = run_renderer(
            track_path, rgba_path, bin_path, nodes_path, args.hdri, width, height,
            args.upscaler, args.scale, args.bounces, clay=False,
        )
        actual_size = rgba_path.stat().st_size
        if actual_size != expected_frames * frame_bytes:
            raise RuntimeError(f"Expected {expected_frames} RGBA frames ({expected_frames * frame_bytes} B), got {actual_size} B")
        avg_ms = float(np.mean(ms_list)) if ms_list else 0.0
        p95_ms = float(np.percentile(ms_list, 95)) if ms_list else 0.0
        fps_gpu = (1000.0 / avg_ms) if avg_ms > 0.0 else 0.0
        print(
            f"    Render complete: {expected_frames} frames @ {width}x{height} scale={args.scale:.2f} "
            f"(avg {avg_ms:.2f} ms / {fps_gpu:.2f} fps GPU, p95 {p95_ms:.2f} ms, wall {time.perf_counter() - t_render0:.1f}s)",
            flush=True,
        )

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

        clay_track = CACHE_DIR / "track_clay_scout.txt"
        clay_rgba = CACHE_DIR / "frames_clay_scout.rgba"
        f_clay = meta["shot_starts"][_node_shot_for("prism_spiral")] + int(round(0.68 * (SHOT_FRAMES - 1)))
        pos, tgt, focal, fstop, focus = _camera_for_frame("prism_spiral", 0.68, ground)
        sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("prism_spiral")
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint:.1f} {sr:.3f} {sg:.3f} {sb:.3f} {eint:.1f} {erot:.2f}"
            for _ in range(PREROLL_PER_SHOT)
        ]
        clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
        clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
        run_renderer(
            clay_track, clay_rgba, bin_path, nodes_path, args.hdri, width, height,
            args.upscaler, args.scale, args.bounces, clay=True,
        )
        clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
        clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(scout_dir / "clay_prism_spiral.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_prism_spiral", clay_bgr))
        make_contact_sheet(tiles, scout_dir / "scout_sheet.jpg", cols=3)
        print(f"Saved scout stills + sheet to {scout_dir}", flush=True)
        return 0

    # Master mode: fast sequential RGBA stream to ffmpeg (H.264 High BT.709 CRF 16).
    mp4_path = OUT_DIR / "cybr_grass_prism_rt_rr_showcase.mp4"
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

    # Fresh master-resolution neutral-clay RT+RR check matching final prism_spiral shot.
    clay_jpg = OUT_DIR / "hero_06_clay_prism_spiral.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"][_node_shot_for("prism_spiral")] + hero_targets["prism_spiral"]
    pos, tgt, focal, fstop, focus = _camera_for_frame(
        "prism_spiral", hero_targets["prism_spiral"] / max(1, SHOT_FRAMES - 1), ground
    )
    sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("prism_spiral")
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint:.1f} {sr:.3f} {sg:.3f} {sb:.3f} {eint:.1f} {erot:.2f}"
        for _ in range(PREROLL_PER_SHOT)
    ]
    clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
    clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
    run_renderer(
        clay_track, clay_rgba, bin_path, nodes_path, args.hdri, width, height,
        args.upscaler, args.scale, args.bounces, clay=True,
    )
    clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
    clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(clay_jpg), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    hero_tiles.append(("06 clay RT+RR prisms", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_prism_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
