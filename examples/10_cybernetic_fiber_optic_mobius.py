"""V2 1080p 24 fps Cybernetic Fiber-Optic Mobius Strip — Cinema + Motion + Sound.

Museum-grade V2 showcase uniting:
  - 36,000 hair-fine cleaved smoked-quartz optical glass fibers (34,000 fine
    pages=1 + 2,000 hero relays pages=2 w/ brushed champagne-gold ferrules)
  - Real end-emitting fiber radiance with per-fiber Kelvin & coupling variance
  - Watertight 2-manifold CNC dual-rail anodized-titanium Mobius core w/ inlaid
    brushed copper/brass edge conductor rails (verified 0 bad edges)
  - Dark brutalist fluted-concrete gallery pavilion w/ open skylight oculus,
    recessed ceiling softboxes & multi-tiered titanium electromagnetic stator plinth
  - 17-strip rectangular architectural studio lighting dome (2048x1024 HDRI)
  - 72 Hz per-fiber 2nd-order elastic cantilever ODE solver + PCHIP speed ramping
    slowing to ~0.42x across the head-on 4*pi amber/cyan wave collision
  - Dual deliverables muxed w/ Codex-architecture physics-locked 48 kHz stereo audio:
      1. cybr_grass_mobius_v2_cinema.mp4  (clean cinema master + optical halation)
      2. cybr_grass_mobius_v2_focus.mp4   (Breath-Focus editorial panes + live 4pi HUD)

Usage:
    python examples/10_cybernetic_fiber_optic_mobius.py --mode lookdev --rebuild --bake-only
    python examples/10_cybernetic_fiber_optic_mobius.py --mode lookdev --upscaler rr --scale 0.75 --bounces 4
    python examples/10_cybernetic_fiber_optic_mobius.py --mode master --bake-only
    python examples/10_cybernetic_fiber_optic_mobius.py --mode master --upscaler rr --scale 0.75 --bounces 4
    python examples/10_cybernetic_fiber_optic_mobius.py --mode master --encode-only --audio-stems path/to/stems
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from cybr_grass import (
    DEFAULT_FOCUS_PAIRS,
    apply_cinema_halation,
    compose_focus_frame,
    encode_muxed_video,
    focus_pane_cues,
    pack_cybrvybe_nodes,
    pchip_speed_ramp,
    project_world_to_screen,
    ring_indices,
    synthesize_mobius_soundtrack,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _write_chunk

SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
FPS = 24
DURATION_S = 15.0
TOTAL_FRAMES = int(round(FPS * DURATION_S))  # 360
PREROLL_FRAMES = 6
INSET_W, INSET_H = 960, 540

# Shared closed-form Mobius geometry & wave constants (mirrored in film_grass.cpp:updateMobiusLights).
MOBIUS_R_MM = 235.0          # 1.88 m world radius
MOBIUS_W_MM = 64.0           # 0.512 m half-width
MOBIUS_BED_H_MM = 6.2        # recessed flat titanium fiber bed
MOBIUS_RAIL_H_MM = 9.2       # raised beveled outer flanges
MOBIUS_RAIL_IN_MM = 57.5     # inner face of raised rail
MOBIUS_CHAMFER_MM = 1.6      # crisp outer rail bevel
MOBIUS_PAD_MM = 8.5          # keeps fibers strictly inside [-55.5, +55.5] inside raised dual rails
MOBIUS_CENTER_Y_MM = 315.0   # 2.52 m world hover height
MOBIUS_TILT_X_RAD = math.radians(24.0)
MOBIUS_CT = math.cos(MOBIUS_TILT_X_RAD)
MOBIUS_ST = math.sin(MOBIUS_TILT_X_RAD)

TWO_PI = 2.0 * math.pi
FOUR_PI = 4.0 * math.pi
OMEGA_AMBER = FOUR_PI / 7.5
OMEGA_CYAN = FOUR_PI / 6.0

N_FINE = 34000
N_HERO = 2000
N_TOTAL = N_FINE + N_HERO

# Strictly monotonic PCHIP speed ramp slowing smoothly across the head-on wave collision (~3.4..5.8s).
PCHIP_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (2.2, 2.20),
    (3.4, 3.15),
    (5.8, 4.15),
    (9.5, 8.20),
    (12.8, 12.10),
    (15.0, 14.30),
)

ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
OUT_DIR = ROOT / "out" / "cyber_mobius"
CACHE_DIR = OUT_DIR / "cache"
TEX_DIR = CACHE_DIR / "textures"
SHARED_TEX_DIR = ROOT / "out" / "cyber_kino" / "cache" / "textures"
DEFAULT_HDRI = CACHE_DIR / "mobius_studio_2k.hdr"

LOOKDEV_SHOTS = (
    "mobius_reveal",
    "twist_archway",
    "optic_macro_twist",
    "floor_reflection_orbit",
    "zenith_infinity",
)


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def _tilt_points(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 1] * MOBIUS_CT - pts[..., 2] * MOBIUS_ST + MOBIUS_CENTER_Y_MM
    out[..., 2] = pts[..., 1] * MOBIUS_ST + pts[..., 2] * MOBIUS_CT
    return out


def _tilt_dirs(vecs: np.ndarray) -> np.ndarray:
    out = np.empty_like(vecs, dtype=np.float64)
    out[..., 0] = vecs[..., 0]
    out[..., 1] = vecs[..., 1] * MOBIUS_CT - vecs[..., 2] * MOBIUS_ST
    out[..., 2] = vecs[..., 1] * MOBIUS_ST + vecs[..., 2] * MOBIUS_CT
    return out


def _mobius_world_pt(u: float, normal_off_mm: float = 0.0) -> tuple[float, float, float]:
    cu, su = math.cos(u), math.sin(u)
    ch, sh = math.cos(0.5 * u), math.sin(0.5 * u)
    lx = MOBIUS_R_MM * cu + normal_off_mm * (-sh * cu)
    ly = normal_off_mm * ch
    lz = MOBIUS_R_MM * su + normal_off_mm * (-sh * su)
    wy = ly * MOBIUS_CT - lz * MOBIUS_ST + MOBIUS_CENTER_Y_MM
    wz = ly * MOBIUS_ST + lz * MOBIUS_CT
    return (ORIGIN_X + SCALE * lx, SCALE * wy, SCALE * wz)


def _mobius_world_dir(u: float, kind: str = "normal") -> tuple[float, float, float]:
    cu, su = math.cos(u), math.sin(u)
    ch, sh = math.cos(0.5 * u), math.sin(0.5 * u)
    if kind == "width":
        lx, ly, lz = ch * cu, sh, ch * su
    elif kind == "tangent":
        lx, ly, lz = -su, 0.0, cu
    else:
        lx, ly, lz = -sh * cu, ch, -sh * su
    dy = ly * MOBIUS_CT - lz * MOBIUS_ST
    dz = ly * MOBIUS_ST + lz * MOBIUS_CT
    inv = 1.0 / max(1.0e-8, math.sqrt(lx * lx + dy * dy + dz * dz))
    return (lx * inv, dy * inv, dz * inv)


# ==============================================================================
# Synthesized Floor PBR & 17-Strip Architectural Studio Lighting Dome
# ==============================================================================

def _lin_to_srgb_u8(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1.0e-7) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _periodic_fbm(
    h: int,
    w: int,
    rng: np.random.Generator,
    freqs: tuple[float, ...],
    amps: tuple[float, ...],
    aniso_x: float = 1.0,
    aniso_y: float = 1.0,
) -> np.ndarray:
    fy = np.fft.fftfreq(h, d=1.0 / h)[:, None]
    fx = np.fft.rfftfreq(w, d=1.0 / w)[None, :]
    r2 = (fx * aniso_x) ** 2 + (fy * aniso_y) ** 2
    out = np.zeros((h, w), dtype=np.float32)
    for freq, amp in zip(freqs, amps):
        spec = (rng.standard_normal((h, fx.shape[1])) + 1j * rng.standard_normal((h, fx.shape[1]))).astype(np.complex64)
        band = np.exp(-0.5 * ((np.sqrt(r2) - freq) / max(1.0, freq * 0.45)) ** 2).astype(np.float32)
        layer = np.fft.irfft2(spec * band, s=(h, w)).astype(np.float32)
        std = float(np.std(layer))
        if std > 1.0e-6:
            layer /= std
        out += layer * float(amp)
    mn, mx = float(np.min(out)), float(np.max(out))
    return (out - mn) / max(1.0e-6, mx - mn)


def generate_floor_pbr(tex_dir: Path, force: bool = False, size: int = 1024) -> Path:
    tex_dir.mkdir(parents=True, exist_ok=True)
    names = ("cyber_floor_albedo.png", "cyber_floor_normal.png", "cyber_floor_orm.png")
    if not force and all((tex_dir / n).is_file() for n in names):
        print(f"[cache] Reusing PBR floor texture set in {tex_dir}", flush=True)
        return tex_dir
    if not force and all((SHARED_TEX_DIR / n).is_file() for n in names):
        for n in names:
            shutil.copyfile(SHARED_TEX_DIR / n, tex_dir / n)
        print(f"[cache] Copied PBR floor texture set from {SHARED_TEX_DIR}", flush=True)
        return tex_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(4109)
    n_macro = _periodic_fbm(size, size, rng, (3.0, 7.0, 15.0), (1.0, 0.55, 0.28))
    n_mineral = _periodic_fbm(size, size, rng, (36.0, 82.0, 160.0), (0.65, 0.45, 0.25))
    brush = _periodic_fbm(size, size, rng, (48.0, 128.0), (0.7, 0.5), aniso_x=4.5, aniso_y=0.35)
    pore = _periodic_fbm(size, size, rng, (90.0, 190.0), (0.6, 0.4))

    base_lo = np.array([0.036, 0.041, 0.052], dtype=np.float32)
    base_hi = np.array([0.088, 0.096, 0.114], dtype=np.float32)
    alb = base_lo + (base_hi - base_lo) * (0.50 * n_macro + 0.30 * brush + 0.20 * n_mineral)[..., None]
    pit = np.clip((0.30 - pore) / 0.30, 0.0, 1.0)
    alb *= (1.0 - 0.30 * pit[..., None])

    height = np.clip(0.28 * n_macro + 0.42 * brush + 0.30 * n_mineral - 0.22 * pit, 0.0, 1.0)
    du = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dv = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx, ny, nz = -du * 3.4, -dv * 3.4, np.ones_like(height)
    inv_l = 1.0 / np.maximum(1.0e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nrm = np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1)

    ao = np.clip(0.76 + 0.24 * height, 0.68, 1.0)
    rough = np.clip(0.14 + 0.13 * n_macro + 0.08 * (1.0 - brush) + 0.07 * pit, 0.12, 0.36)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)

    cv2.imwrite(str(tex_dir / names[0]), _lin_to_srgb_u8(alb)[:, :, ::-1])
    cv2.imwrite(str(tex_dir / names[1]), np.clip(np.rint(nrm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    cv2.imwrite(str(tex_dir / names[2]), np.clip(np.rint(orm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    print(f"    Synthesized floor PBR maps in {time.perf_counter() - t0:.2f}s -> {tex_dir}", flush=True)
    return tex_dir


def generate_mobius_hdri(path: Path, width: int = 2048, height: int = 1024) -> Path:
    """17-strip architectural studio lighting dome (adapted from first-light/kino/ferro/pickup.py)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    az = np.radians((np.arange(width, dtype=np.float32) + 0.5) * 360.0 / width - 180.0)[None, :]
    el = 90.0 - (np.arange(height, dtype=np.float32)[:, None] + 0.5) * 180.0 / height
    out = np.full((height, width, 3), np.array([0.012, 0.016, 0.024], dtype=np.float32), dtype=np.float32)

    def strip(az_deg: float, w_deg: float, el_deg: float, h_deg: float, rgb: list[float], k: float = 2.0) -> None:
        d = 2.0 * (1.0 - np.cos(az - np.radians(az_deg))) / (np.radians(w_deg) ** 2)
        out[:] += np.exp(-d - np.abs((el - el_deg) / h_deg) ** k)[:, :, None] * np.array(rgb, dtype=np.float32)

    # Subtle ambient dark gallery flags & horizon fills
    strip(78, 30, 2, 15, [0.055, 0.072, 0.110])
    strip(-100, 39, 4, 16, [0.050, 0.064, 0.092])
    strip(90, 33, -7, 10, [0.16, 0.20, 0.28])
    strip(-90, 35, -2, 6, [0.18, 0.21, 0.27])
    # Sculpted mid-horizon soft reflectors
    strip(-68, 12, 9, 27, [1.85, 1.50, 1.25])
    strip(65, 14, 7, 21, [1.05, 1.18, 1.40])
    # High-contrast k=4 studio softbox strips separated by black negative fill (carves titanium & glass!)
    strip(-48, 8, 24, 34, [11.5, 8.8, 6.2], 4.0)
    strip(33, 9, 18, 30, [4.8, 7.6, 11.2], 4.0)
    strip(140, 12, 22, 28, [7.8, 4.4, 1.8], 4.0)
    strip(-157, 9, 19, 31, [4.6, 6.8, 8.8], 4.0)
    strip(-21, 22, 57, 5.5, [12.5, 16.0, 20.5], 4.0)
    strip(156, 38, 53, 8, [11.0, 12.2, 14.2], 4.0)
    strip(105, 5, -9, 30, [4.2, 5.1, 6.4], 4.0)
    strip(-137, 11, -15, 10, [5.4, 3.3, 1.8])
    strip(8, 20, -10, 9, [1.6, 2.2, 3.1])
    strip(171, 11, 3, 28, [1.6, 2.1, 2.8])
    strip(-85, 14, 39, 8, [12.0, 13.8, 16.5], 4.0)

    # Slight floor bounce attenuation
    out = np.where(el[..., None] < -18.0, out * 0.25, out)
    if not cv2.imwrite(str(path), out[:, :, ::-1].astype(np.float32)):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


# ==============================================================================
# Stage Geometry: Floor, Stator Plinth, Dual-Rail Titanium/Copper Mobius & Pavilion
# ==============================================================================

def _build_gallery_floor() -> dict[str, np.ndarray]:
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    radii = (0.0, 140.0, 320.0, 560.0, 920.0, 1400.0, 2000.0)
    verts_l = [[0.0, 0.0, 0.0]]
    ring_starts = []
    for r_mm in radii[1:]:
        ring_starts.append(len(verts_l))
        for k in range(n_th):
            verts_l.append([r_mm * ct[k], 0.0, r_mm * st[k]])
    tris_l = []
    r0 = ring_starts[0]
    for k in range(n_th):
        kn = (k + 1) % n_th
        tris_l.extend([0, r0 + kn, r0 + k])
    for ri in range(len(ring_starts) - 1):
        a0, b0 = ring_starts[ri], ring_starts[ri + 1]
        for k in range(n_th):
            kn = (k + 1) % n_th
            tris_l.extend([a0 + k, a0 + kn, b0 + kn, a0 + k, b0 + kn, b0 + k])
    pos = np.asarray(verts_l, dtype=np.float32)
    return {
        "positions_mm": pos,
        "normals": np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "tangents": np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "colors": np.ones_like(pos),
        "indices": np.asarray(tris_l, dtype=np.uint32),
    }


def _build_box(center: np.ndarray, size: np.ndarray, yaw_rad: float = 0.0) -> dict[str, np.ndarray]:
    hx, hy, hz = 0.5 * size
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    faces = [
        (([hx, -hy, -hz], [hx, -hy, hz], [hx, hy, hz], [hx, hy, -hz]), [1, 0, 0], [0, 0, 1]),
        (([-hx, -hy, hz], [-hx, -hy, -hz], [-hx, hy, -hz], [-hx, hy, hz]), [-1, 0, 0], [0, 0, -1]),
        (([-hx, hy, -hz], [hx, hy, -hz], [hx, hy, hz], [-hx, hy, hz]), [0, 1, 0], [1, 0, 0]),
        (([-hx, -hy, hz], [hx, -hy, hz], [hx, -hy, -hz], [-hx, -hy, -hz]), [0, -1, 0], [1, 0, 0]),
        (([-hx, -hy, hz], [-hx, hy, hz], [hx, hy, hz], [hx, -hy, hz]), [0, 0, 1], [1, 0, 0]),
        (([hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, -hz]), [0, 0, -1], [-1, 0, 0]),
    ]
    vl, nl, tl, il = [], [], [], []
    for quad, n_loc, t_loc in faces:
        base = len(vl)
        for p in quad:
            rx = p[0] * cy - p[2] * sy
            rz = p[0] * sy + p[2] * cy
            vl.append([center[0] + rx, center[1] + p[1], center[2] + rz])
            nl.append([n_loc[0] * cy - n_loc[2] * sy, n_loc[1], n_loc[0] * sy + n_loc[2] * cy])
            tl.append([t_loc[0] * cy - t_loc[2] * sy, t_loc[1], t_loc[0] * sy + t_loc[2] * cy])
        il.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    pos = np.asarray(vl, dtype=np.float32)
    return {
        "positions_mm": pos,
        "normals": unit(np.asarray(nl, dtype=np.float32)),
        "tangents": unit(np.asarray(tl, dtype=np.float32)),
        "colors": np.ones_like(pos),
        "indices": np.asarray(il, dtype=np.uint32),
    }


def _merge_meshes(meshes: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    pos_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], []
    off = 0
    for m in meshes:
        pos_l.append(m["positions_mm"])
        nrm_l.append(m["normals"])
        tan_l.append(m["tangents"])
        col_l.append(m["colors"])
        idx_l.append(m["indices"] + np.uint32(off))
        off += len(m["positions_mm"])
    return {
        "positions_mm": np.concatenate(pos_l, axis=0),
        "normals": np.concatenate(nrm_l, axis=0),
        "tangents": np.concatenate(tan_l, axis=0),
        "colors": np.concatenate(col_l, axis=0),
        "indices": np.concatenate(idx_l, axis=0),
    }


def _build_gallery_pavilion() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Dark brutalist fluted-concrete gallery w/ open skylight oculus (mat 6) & ceiling softboxes (mat 7)."""
    concrete_parts: list[dict[str, np.ndarray]] = []
    # 12 monolithic vertical fluted pilasters arranged at r=1040 mm (~8.3 m world radius)
    n_pil = 12
    for i in range(n_pil):
        ang = TWO_PI * i / n_pil + 0.14
        r = 1040.0
        cx, cz = r * math.cos(ang), r * math.sin(ang)
        concrete_parts.append(_build_box(np.array([cx, 480.0, cz]), np.array([150.0, 960.0, 220.0]), yaw_rad=-ang))
        # Subtle recessed structural wall fin backing the pilaster
        rb = 1190.0
        concrete_parts.append(_build_box(np.array([rb * math.cos(ang + 0.26), 240.0, rb * math.sin(ang + 0.26)]),
                                         np.array([80.0, 480.0, 390.0]), yaw_rad=-(ang + 0.26)))

    # 12 outer coffered ceiling fascia beams framing the wide central skylight oculus (r=650..1240 mm)
    for i in range(n_pil):
        ang = TWO_PI * i / n_pil
        r_beam = 935.0
        concrete_parts.append(_build_box(np.array([r_beam * math.cos(ang), 940.0, r_beam * math.sin(ang)]),
                                         np.array([580.0, 72.0, 110.0]), yaw_rad=-ang))

    # Perimeter low architectural curb / gallery dado wall (y=0..180 mm) enclosing the floor cleanly
    n_dado = 24
    for i in range(n_dado):
        ang = TWO_PI * i / n_dado
        r_d = 1320.0
        seg_len = 2.0 * r_d * math.sin(math.pi / n_dado) * 1.04
        concrete_parts.append(_build_box(np.array([r_d * math.cos(ang), 90.0, r_d * math.sin(ang)]),
                                         np.array([95.0, 180.0, seg_len]), yaw_rad=-ang))

    # 4 recessed ceiling architectural softbox light troughs (mat 7) facing downward into the gallery
    softboxes: list[dict[str, np.ndarray]] = []
    for ang_deg in (35.0, 125.0, 215.0, 305.0):
        ang = math.radians(ang_deg)
        r_s = 790.0
        softboxes.append(_build_box(np.array([r_s * math.cos(ang), 896.0, r_s * math.sin(ang)]),
                                    np.array([115.0, 18.0, 320.0]), yaw_rad=-ang))

    return _merge_meshes(concrete_parts), _merge_meshes(softboxes)


def _build_mobius_core(n_u: int = 320) -> dict[str, np.ndarray]:
    """Watertight 2-manifold CNC dual-rail anodized-titanium Mobius core w/ inlaid copper edge rails."""
    w = MOBIUS_W_MM
    h_bed = MOBIUS_BED_H_MM
    h_rail = MOBIUS_RAIL_H_MM
    w_in = MOBIUS_RAIL_IN_MM
    c = MOBIUS_CHAMFER_MM

    # 20-point antipodally symmetric CCW stepped dual-rail profile: (a_{k+10}, b_{k+10}) == (-a_k, -b_k).
    half_loop = [
        (w, h_rail - c),        # 0: outer right bevel (copper)
        (w - c, h_rail),        # 1: outer right crown (copper)
        (w_in + 1.0, h_rail),   # 2: inner right crown
        (w_in, h_bed),          # 3: step down to flat bed
        (0.0, h_bed),           # 4: bed center
        (-w_in, h_bed),         # 5: step up to left rail
        (-w_in - 1.0, h_rail),  # 6: inner left crown
        (-w + c, h_rail),       # 7: outer left crown (copper)
        (-w, h_rail - c),       # 8: outer left bevel (copper)
        (-w, 0.0),              # 9: outer web center
    ]
    profile = np.asarray(half_loop + [(-a, -b) for a, b in half_loop], dtype=np.float64)
    m = len(profile)   # 20
    half_m = m // 2    # 10
    copper_k = {0, 1, 7, 8, 10, 11, 17, 18}
    assert np.max(np.abs(profile[half_m:] + profile[:half_m])) < 1.0e-12

    us = np.linspace(0.0, TWO_PI, n_u, endpoint=False, dtype=np.float64)
    cu, su = np.cos(us), np.sin(us)
    ch, sh = np.cos(0.5 * us), np.sin(0.5 * us)

    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_vec = np.stack([ch * cu, sh, ch * su], axis=1)
    n_vec = np.stack([-sh * cu, ch, -sh * su], axis=1)
    t_vec = np.stack([-su, np.zeros_like(su), cu], axis=1)

    a = profile[None, :, 0]
    b = profile[None, :, 1]
    pts = _tilt_points(c_pos[:, None, :] + a[:, :, None] * w_vec[:, None, :] + b[:, :, None] * n_vec[:, None, :]).reshape(-1, 3)
    tans = np.broadcast_to(_tilt_dirs(t_vec)[:, None, :], (n_u, m, 3)).reshape(-1, 3)

    prof_cols = np.ones((m, 3), dtype=np.float32)
    for k in copper_k:
        prof_cols[k] = (1.0, 0.0, 0.0)  # color.g < 0.5 selects inlaid brushed copper/brass rail in shader
    cols = np.tile(prof_cols, (n_u, 1))

    tris = []
    for i in range(n_u):
        is_seam = (i == n_u - 1)
        i_next = 0 if is_seam else (i + 1)
        for k in range(m):
            kn = (k + 1) % m
            k_next = (k + half_m) % m if is_seam else k
            kn_next = (kn + half_m) % m if is_seam else kn
            v0 = i * m + k
            v1 = i_next * m + k_next
            v2 = i_next * m + kn_next
            v3 = i * m + kn
            tris.extend([v0, v3, v2, v0, v2, v1])

    idx = np.asarray(tris, dtype=np.uint32).reshape(-1, 3)
    edge_counts: Counter[tuple[int, int]] = Counter()
    for t0, t1, t2 in idx.tolist():
        for ea, eb in ((t0, t1), (t1, t2), (t2, t0)):
            edge_counts[(ea, eb) if ea < eb else (eb, ea)] += 1
    non_manifold = sum(1 for cnt in edge_counts.values() if cnt != 2)
    if non_manifold != 0:
        raise RuntimeError(f"Dual-rail Mobius core is NOT watertight 2-manifold: {non_manifold} bad edges!")

    fn = np.cross(pts[idx[:, 1]] - pts[idx[:, 0]], pts[idx[:, 2]] - pts[idx[:, 0]])
    nrms = np.zeros_like(pts, dtype=np.float64)
    np.add.at(nrms, idx[:, 0], fn)
    np.add.at(nrms, idx[:, 1], fn)
    np.add.at(nrms, idx[:, 2], fn)
    nrms = unit(nrms)

    ref_n = _tilt_dirs(np.array([0.0, 1.0, 0.0], dtype=np.float64))
    if float(np.dot(nrms[4], ref_n)) < 0.90:
        raise RuntimeError(f"Dual-rail Mobius core normal inverted at bed center: dot={np.dot(nrms[4], ref_n):.3f}")

    print(f"    Built watertight CNC dual-rail Mobius core: verts={len(pts)}, tris={len(idx)}, bad_edges=0", flush=True)
    return {
        "positions_mm": pts.astype(np.float32),
        "normals": nrms.astype(np.float32),
        "tangents": unit(tans.astype(np.float32)),
        "colors": cols,
        "indices": idx.reshape(-1),
    }


def _build_stator_plinth() -> dict[str, np.ndarray]:
    """Multi-tiered CNC-turned anodized-titanium electromagnetic stator plinth w/ inlaid copper ring."""
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    # (r_mm, y_mm, is_copper)
    profile = [
        (210.0, -0.5, False),
        (210.0, 4.0, False),
        (216.0, 8.0, False),
        (232.0, 8.0, False),
        (236.0, 15.5, True),
        (246.0, 15.5, True),
        (250.0, 11.0, False),
        (274.0, 11.0, False),
        (280.0, 16.0, False),
        (294.0, 16.0, False),
        (308.0, 6.5, False),
        (326.0, 2.5, False),
        (328.0, -0.5, False),
        (210.0, -0.5, False),
    ]
    rv, rn, rt, rc, ri_l = [], [], [], [], []
    for si in range(len(profile) - 1):
        r_a, y_a, cu_a = profile[si]
        r_b, y_b, cu_b = profile[si + 1]
        dr, dy = r_b - r_a, y_b - y_a
        ln = max(1.0e-8, math.hypot(dr, dy))
        nr, ny = -dy / ln, dr / ln
        col_a = (1.0, 0.0, 0.0) if cu_a else (1.0, 1.0, 1.0)
        col_b = (1.0, 0.0, 0.0) if cu_b else (1.0, 1.0, 1.0)
        base_i = len(rv)
        for k in range(n_th):
            c, s = ct[k], st[k]
            rv.append([r_a * c, y_a, r_a * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rc.append(col_a)
            rv.append([r_b * c, y_b, r_b * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rc.append(col_b)
        for k in range(n_th):
            kn = (k + 1) % n_th
            a0, a1 = base_i + 2 * k, base_i + 2 * k + 1
            b0, b1 = base_i + 2 * kn, base_i + 2 * kn + 1
            ri_l.extend([a0, b0, b1, a0, b1, a1])
    return {
        "positions_mm": np.asarray(rv, dtype=np.float32),
        "normals": unit(np.asarray(rn, dtype=np.float32)),
        "tangents": unit(np.asarray(rt, dtype=np.float32)),
        "colors": np.asarray(rc, dtype=np.float32),
        "indices": np.asarray(ri_l, dtype=np.uint32),
    }


# ==============================================================================
# 36,000 Hair-Fine Cleaved Optical Glass Filaments + 72 Hz Elastic ODE Solver
# ==============================================================================

def _write_mobius_fibers_chunk(
    f,
    material: int,
    rest_paths: np.ndarray,
    organs: np.ndarray,
    scale: float,
    origin_arr: np.ndarray,
) -> None:
    page_specs = {1: (9, 8), 2: (12, 12)}
    for pages, (rows, cols) in page_specs.items():
        sel = organs[organs[:, 3] == pages]
        if not len(sel):
            continue
        tri = ring_indices(rows, cols, verify=True)
        n_v = pages * 72
        idx = (tri[None, :] + np.arange(len(sel), dtype=np.uint32)[:, None] * n_v).reshape(-1)
        ids = (sel[:, 0].astype(np.int32) // 12)
        p_sel = rest_paths[ids]  # (K, 12, 3)
        t_rows = np.linspace(0.0, 11.0, rows, dtype=np.float32)
        k0 = np.clip(np.floor(t_rows).astype(np.int32), 0, 10)
        frac = (t_rows - k0)[None, :, None, None]
        spine = p_sel[:, k0, None, :] * (1.0 - frac) + p_sel[:, k0 + 1, None, :] * frac
        axis0 = unit(p_sel[:, 1] - p_sel[:, 0]).astype(np.float32)
        az = sel[:, 8].astype(np.float32)
        rt = np.clip(sel[:, 10].astype(np.float32), -0.999, 0.999)
        rh = np.sqrt(np.maximum(0.0, 1.0 - rt * rt)).astype(np.float32)
        ref_v = np.stack([rh * np.cos(az), rt, rh * np.sin(az)], axis=1)
        side0 = unit(np.cross(ref_v, axis0)).astype(np.float32)
        face0 = unit(np.cross(side0, axis0)).astype(np.float32)
        angles = (np.arange(cols, dtype=np.float32) * (TWO_PI / cols))[None, None, :, None]
        rad_dir = np.cos(angles) * side0[:, None, None, :] + np.sin(angles) * face0[:, None, None, :]
        w_col = sel[:, 1, None, None, None].astype(np.float32)
        taper = (1.0 - 0.08 * np.linspace(0.0, 1.0, rows, dtype=np.float32))[None, :, None, None].copy()
        taper[:, -1, :, :] = 0.03
        pts = (spine + rad_dir * (w_col * taper)).reshape(len(sel), n_v, 3)

        v = np.zeros((len(sel), n_v, 16), dtype=np.float32)
        v[:, :, :3] = pts * np.float32(scale) + origin_arr
        v[:, :, 5] = 1.0
        v[:, :, 8] = 1.0
        v[:, :, 11:] = 1.0
        f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
        v.astype("<f4").tofile(f)
        idx.astype("<u4").tofile(f)
        fields = np.repeat(sel, pages, axis=0)
        fields[:, 3] = 100 * pages + np.tile(np.arange(pages), len(sel))
        fields.astype("<f4").tofile(f)


def _generate_mobius_uv_blue_noise(n_target: int, v_lim: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mean_circ = FOUR_PI * MOBIUS_R_MM
    height_v = 2.0 * v_lim
    area = mean_circ * height_v
    spacing_mm = math.sqrt((area / (n_target * 1.65)) / 0.8660254)
    n_rows = max(6, int(round(height_v / (spacing_mm * 0.8660254))))
    dv_exact = height_v / n_rows
    n_cols = max(32, int(round(FOUR_PI / (spacing_mm / MOBIUS_R_MM))))
    du_exact = FOUR_PI / n_cols

    u_list, v_list = [], []
    for ri in range(n_rows):
        v_base = -v_lim + (ri + 0.5) * dv_exact
        u_off = 0.5 * du_exact if (ri & 1) else 0.0
        us = np.arange(n_cols, dtype=np.float64) * du_exact + u_off
        vs = np.full_like(us, v_base)
        us = (us + rng.uniform(-0.28 * du_exact, 0.28 * du_exact, us.shape)) % FOUR_PI
        vs = np.clip(vs + rng.uniform(-0.28 * dv_exact, 0.28 * dv_exact, vs.shape), -v_lim, v_lim)
        u_list.append(us)
        v_list.append(vs)

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    j = np.sqrt((MOBIUS_R_MM + v_all * np.cos(0.5 * u_all)) ** 2 + 0.25 * v_all * v_all)
    j_max = math.hypot(MOBIUS_R_MM + v_lim, 0.5 * v_lim)
    keep = rng.random(len(u_all)) < (j / j_max)
    u_acc, v_acc = u_all[keep], v_all[keep]
    if len(u_acc) < n_target:
        raise RuntimeError(f"Mobius UV sampler accepted only {len(u_acc)} < {n_target} roots!")
    perm = rng.permutation(len(u_acc))[:n_target]
    return u_acc[perm], v_acc[perm]


def _build_mobius_fibers(seed: int = 6209) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    v_lim = MOBIUS_W_MM - MOBIUS_PAD_MM  # 55.5 mm strictly inside dual raised rails ([-57.5, +57.5])
    u, v = _generate_mobius_uv_blue_noise(N_TOTAL, v_lim, rng)

    cu, su = np.cos(u), np.sin(u)
    ch, sh = np.cos(0.5 * u), np.sin(0.5 * u)
    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_loc = np.stack([ch * cu, sh, ch * su], axis=1)
    n0_loc = np.stack([-sh * cu, ch, -sh * su], axis=1)
    tc_loc = np.stack([-su, np.zeros_like(su), cu], axis=1)

    t_loc = unit((MOBIUS_R_MM + v * ch)[:, None] * tc_loc + (0.5 * v)[:, None] * n0_loc)
    roots = _tilt_points(c_pos + v[:, None] * w_loc + MOBIUS_BED_H_MM * n0_loc)
    n_face = unit(_tilt_dirs(n0_loc))
    t_dir = unit(_tilt_dirs(t_loc))
    w_dir = unit(_tilt_dirs(w_loc))

    is_hero = np.zeros(N_TOTAL, dtype=bool)
    is_hero[N_FINE:] = True

    vn = v / v_lim
    edge_taper = 0.78 + 0.22 * (1.0 - vn * vn)
    wave_h = 0.08 * np.cos(u * 1.5) + 0.05 * np.sin(u * 3.0)
    h_fine = rng.uniform(44.0, 74.0, N_TOTAL) * (edge_taper + wave_h)
    h_hero = rng.uniform(66.0, 92.0, N_TOTAL) * (edge_taper + 0.6 * wave_h)
    heights = np.where(is_hero, h_hero, h_fine)

    # Hair-fine optical fibers (1.76..2.72 mm fine, 3.52..4.80 mm hero relays at SCALE=0.008)
    w_mm = np.where(is_hero, rng.uniform(0.44, 0.60, N_TOTAL), rng.uniform(0.22, 0.34, N_TOTAL))
    pages = np.where(is_hero, 2.0, 1.0)
    age = np.where(is_hero, 0.85, 0.20)
    seeds = rng.random(N_TOTAL)

    az = np.arctan2(w_dir[:, 2], w_dir[:, 0]).astype(np.float32)
    twist = np.clip(w_dir[:, 1], -0.999, 0.999).astype(np.float32)

    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0
    curve = s_seg[None, :] ** 1.35
    fan_w = (0.11 * vn + rng.normal(0.0, 0.032, N_TOTAL))[:, None] * curve
    fan_t = rng.normal(0.0, 0.030, (N_TOTAL, 11)) * curve
    dirs = n_face[:, None, :] + fan_w[:, :, None] * w_dir[:, None, :] + fan_t[:, :, None] * t_dir[:, None, :]
    dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    seg_lens = np.broadcast_to((heights / 11.0)[:, None], (N_TOTAL, 11)).copy()
    rest_paths = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    rest_paths[:, 0, :] = roots
    rest_paths[:, 1:, :] = roots[:, None, :] + np.cumsum(dirs * seg_lens[:, :, None], axis=1)

    # Physical 2nd-order cantilever eigenfrequency & damping per filament
    omega0 = np.clip(14.5 * (w_mm / 0.30) * ((62.0 / heights) ** 1.6), 6.5, 22.0)
    zeta = rng.uniform(0.16, 0.28, N_TOTAL)

    offsets = np.arange(N_TOTAL, dtype=np.float32) * 12.0
    organs = np.zeros((N_TOTAL, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = w_mm.astype(np.float32)
    organs[:, 2] = 9.0
    organs[:, 3] = pages.astype(np.float32)
    organs[:, 4:7] = 1.0
    organs[:, 7] = age.astype(np.float32)
    organs[:, 8] = az
    organs[:, 9] = -1001.0
    organs[:, 10] = twist
    organs[:, 11] = seeds.astype(np.float32)

    print(
        f"    Generated {N_FINE} hair-fine (pages=1) + {N_HERO} hero (pages=2) optical fibers "
        f"(total={N_TOTAL}, bed v in [-{v_lim:.1f}, +{v_lim:.1f}]mm)",
        flush=True,
    )
    return {
        "u": u,
        "v": v,
        "roots": roots,
        "n_face": n_face,
        "t_dir": t_dir,
        "w_dir": w_dir,
        "base_dirs": dirs,
        "seg_lens": seg_lens,
        "omega0": omega0,
        "zeta": zeta,
        "rest_paths": rest_paths.astype(np.float32),
        "organs_fine": organs[:N_FINE],
        "organs_hero": organs[N_FINE:],
        "phase": seeds * TWO_PI,
    }


def _ang_diff_4pi(u: np.ndarray, center: float) -> np.ndarray:
    return ((u - center + TWO_PI) % FOUR_PI) - TWO_PI


def _wave_forcing(fib: dict, t_sec: float) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    u, v, ph = fib["u"], fib["v"], fib["phase"]
    u_a1 = (t_sec * OMEGA_AMBER) % FOUR_PI
    u_a2 = (u_a1 + TWO_PI) % FOUR_PI
    da1 = _ang_diff_4pi(u, u_a1)
    da2 = _ang_diff_4pi(u, u_a2)
    env_a = np.exp(-((da1 / 0.60) ** 2)) + np.exp(-((da2 / 0.60) ** 2))

    u_c1 = (-t_sec * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
    u_c2 = (u_c1 + TWO_PI) % FOUR_PI
    dc1 = _ang_diff_4pi(u, u_c1)
    dc2 = _ang_diff_4pi(u, u_c2)
    env_c = np.maximum(np.exp(-((dc1 / 0.54) ** 2)), np.exp(-((dc2 / 0.54) ** 2)))

    f_t = 0.56 * env_a - 0.30 * env_c + 0.065 * np.sin(1.4 * t_sec + u * 2.0 + ph)
    f_w = 0.44 * env_c * np.sin(v * 0.048 + u * 1.5 - t_sec * 3.2) + 0.05 * np.cos(1.1 * t_sec + u * 3.0 + v * 0.04 + ph)
    return f_t, f_w, u_a1, u_a2, u_c1, u_c2


def _eval_ode_frame(
    fib: dict,
    q_t: np.ndarray,
    q_w: np.ndarray,
    t_sec: float,
    u_nodes: np.ndarray,
    s_profile: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    u = fib["u"]
    u_a1 = (t_sec * OMEGA_AMBER) % FOUR_PI
    u_a2 = (u_a1 + TWO_PI) % FOUR_PI
    da1 = _ang_diff_4pi(u, u_a1)
    da2 = _ang_diff_4pi(u, u_a2)
    env_a1 = np.exp(-((da1 / 0.60) ** 2))
    env_a2 = np.exp(-((da2 / 0.60) ** 2))
    prog_a1 = (0.66 - da1) / 1.32
    prog_a2 = (0.66 - da2) / 1.32
    pa1 = env_a1[:, None] * (0.40 + 1.15 * np.exp(-(((u_nodes[None, :] - prog_a1[:, None]) / 0.25) ** 2)))
    pa2 = env_a2[:, None] * (0.40 + 1.15 * np.exp(-(((u_nodes[None, :] - prog_a2[:, None]) / 0.25) ** 2)))
    pulse_amber = np.maximum(pa1, pa2)

    u_c1 = (-t_sec * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
    u_c2 = (u_c1 + TWO_PI) % FOUR_PI
    env_c = np.maximum(np.exp(-((_ang_diff_4pi(u, u_c1) / 0.54) ** 2)), np.exp(-((_ang_diff_4pi(u, u_c2) / 0.54) ** 2)))
    u_climb = 0.5 + 0.5 * np.cos(u_nodes[None, :] * 4.4 - t_sec * 5.2 + u[:, None] * 2.0)
    pulse_cyan = env_c[:, None] * (0.40 + 1.12 * u_climb)
    pulse_signed = np.clip(pulse_amber - pulse_cyan, -1.75, 1.75)

    dirs = (
        fib["base_dirs"]
        + (q_t[:, None] * s_profile[None, :])[:, :, None] * fib["t_dir"][:, None, :]
        + (q_w[:, None] * s_profile[None, :])[:, :, None] * fib["w_dir"][:, None, :]
    )
    d_unit = dirs / np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))
    n_face = fib["n_face"]
    dot_n = np.sum(d_unit * n_face[:, None, :], axis=2)
    min_dot = 0.54
    need_lift = dot_n < min_dot
    if np.any(need_lift):
        tang_part = d_unit - dot_n[:, :, None] * n_face[:, None, :]
        t_norm = np.maximum(1.0e-12, np.linalg.norm(tang_part, axis=2, keepdims=True))
        lifted = min_dot * n_face[:, None, :] + math.sqrt(1.0 - min_dot * min_dot) * (tang_part / t_norm)
        d_unit = np.where(need_lift[:, :, None], lifted, d_unit)
        d_unit /= np.maximum(1.0e-12, np.linalg.norm(d_unit, axis=2, keepdims=True))

    roots = fib["roots"]
    seg_lens = fib["seg_lens"]
    pos = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum(d_unit * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    core_h = np.sum((pos[:, 1:, :] - roots[:, None, :]) * n_face[:, None, :], axis=2)
    max_core_pen = float(max(0.0, np.max(-core_h)))
    min_y_mm = float(np.min(pos[:, :, 1]))
    max_floor_pen = float(max(0.0, -min_y_mm))

    xyzt = np.empty((N_TOTAL, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = pulse_signed.astype(np.float32)
    return xyzt, max_arc_err, max_core_pen, max_floor_pen, min_y_mm


def _detect_collision_times(sim_t_curve: np.ndarray, fps: float) -> list[float]:
    hits: list[float] = []
    prev_min: float | None = None
    for i, ts in enumerate(sim_t_curve):
        ua1 = (ts * OMEGA_AMBER) % FOUR_PI
        uc1 = (-ts * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
        uc2 = (uc1 + TWO_PI) % FOUR_PI
        d_a = min(abs(((ua1 - uc1 + TWO_PI) % FOUR_PI) - TWO_PI), abs(((ua1 - uc2 + TWO_PI) % FOUR_PI) - TWO_PI))
        if prev_min is not None and prev_min >= 0.0 and d_a < 0.14:
            if not hits or (i / fps - hits[-1]) > 0.85:
                hits.append(round(i / float(fps), 4))
        prev_min = d_a
    return hits


def bake_mobius_assets(force: bool = False, lookdev: bool = False) -> tuple[Path, Path, Path, Path, Path, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "mobius_field.bin"
    nodes_path = CACHE_DIR / ("mobius_field_lookdev.nodes" if lookdev else "mobius_field.nodes")
    hdri_path = DEFAULT_HDRI
    meta_path = CACHE_DIR / ("mobius_meta_lookdev.json" if lookdev else "mobius_meta.json")
    tel_path = CACHE_DIR / "mobius_telemetry.npz"
    tex_dir = generate_floor_pbr(TEX_DIR, force=force)

    have_all = (
        not force
        and bin_path.is_file()
        and nodes_path.is_file()
        and hdri_path.is_file()
        and meta_path.is_file()
        and (lookdev or tel_path.is_file())
    )
    if have_all:
        print(f"[cache] Reusing cached V2 Mobius assets in {CACHE_DIR}", flush=True)
        return bin_path, nodes_path, hdri_path, tex_dir, tel_path, json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[1/3] Generating 17-strip studio lighting dome (2048x1024 HDRI)...", flush=True)
    generate_mobius_hdri(hdri_path, width=2048, height=1024)

    print("[2/3] Building floor, brutalist gallery pavilion, stator plinth, dual-rail core & 36,000 glass fibers...", flush=True)
    floor_mesh = _build_gallery_floor()
    core_mesh = _build_mobius_core(n_u=320)
    plinth_mesh = _build_stator_plinth()
    metal_mesh = _merge_meshes([core_mesh, plinth_mesh])
    pavilion_mesh, softbox_mesh = _build_gallery_pavilion()
    fib = _build_mobius_fibers(seed=6209)
    if N_TOTAL * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total vertices {N_TOTAL * 12} exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(f, 2, floor_mesh["positions_mm"], floor_mesh["normals"], floor_mesh["tangents"], floor_mesh["colors"], floor_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 5, metal_mesh["positions_mm"], metal_mesh["normals"], metal_mesh["tangents"], metal_mesh["colors"], metal_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 6, pavilion_mesh["positions_mm"], pavilion_mesh["normals"], pavilion_mesh["tangents"], pavilion_mesh["colors"], pavilion_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 7, softbox_mesh["positions_mm"], softbox_mesh["normals"], softbox_mesh["tangents"], softbox_mesh["colors"], softbox_mesh["indices"], SCALE, ORIGIN)
        _write_mobius_fibers_chunk(f, 3, fib["rest_paths"], fib["organs_fine"], SCALE, ORIGIN)
        _write_mobius_fibers_chunk(f, 4, fib["rest_paths"], fib["organs_hero"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"fibers={N_TOTAL}, fine=pages1, hero=pages2) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    n_out = 1 if lookdev else TOTAL_FRAMES
    sim_t_curve = np.array([2.25], dtype=np.float64) if lookdev else pchip_speed_ramp(TOTAL_FRAMES, FPS, PCHIP_ANCHORS)
    print(f"[3/3] Baking {n_out} 72 Hz 2nd-order elastic cantilever ODE frame(s) (1.5s warm-up)...", flush=True)
    t1 = time.perf_counter()

    omega2 = fib["omega0"] ** 2
    damp2 = 2.0 * fib["zeta"] * fib["omega0"]
    q_t = np.zeros(N_TOTAL, dtype=np.float64)
    q_w = np.zeros(N_TOTAL, dtype=np.float64)
    v_t = np.zeros(N_TOTAL, dtype=np.float64)
    v_w = np.zeros(N_TOTAL, dtype=np.float64)

    def step_ode(t_start: float, t_end: float, n_sub: int) -> None:
        nonlocal q_t, q_w, v_t, v_w
        dt = (t_end - t_start) / float(n_sub)
        if dt <= 0.0:
            return
        for s_i in range(n_sub):
            ts = t_start + (s_i + 1) * dt
            ft, fw, *_ = _wave_forcing(fib, ts)
            at = omega2 * (ft - q_t) - damp2 * v_t
            aw = omega2 * (fw - q_w) - damp2 * v_w
            v_t += at * dt
            v_w += aw * dt
            q_t += v_t * dt
            q_w += v_w * dt

    # 1.5s organic warm-up so frame 0 opens mid-motion with secondary cantilever lag
    warmup_start = float(sim_t_curve[0]) - 1.50
    step_ode(warmup_start, float(sim_t_curve[0]), n_sub=108)

    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.28
    worst_arc, worst_core, worst_floor, min_y_all = 0.0, 0.0, 0.0, 1.0e9
    bend_e = np.zeros(n_out, dtype=np.float64)
    tip_spd = np.zeros(n_out, dtype=np.float64)
    u_a1_arr = np.zeros(n_out, dtype=np.float64)
    u_c1_arr = np.zeros(n_out, dtype=np.float64)

    prev_ts = float(sim_t_curve[0])
    with nodes_path.open("wb") as nf:
        for f_idx in range(n_out):
            ts = float(sim_t_curve[f_idx])
            if f_idx > 0:
                step_ode(prev_ts, ts, n_sub=3)
            prev_ts = ts
            xyzt, arc_err, core_pen, floor_pen, min_y = _eval_ode_frame(fib, q_t, q_w, ts, u_nodes, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_core = max(worst_core, core_pen)
            worst_floor = max(worst_floor, floor_pen)
            min_y_all = min(min_y_all, min_y)
            bend_e[f_idx] = float(np.mean(q_t * q_t + q_w * q_w))
            tip_spd[f_idx] = float(np.mean(np.hypot(v_t, v_w)))
            u_a1_arr[f_idx] = (ts * OMEGA_AMBER) % FOUR_PI
            u_c1_arr[f_idx] = (-ts * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if n_out > 1 and (f_idx == 0 or (f_idx + 1) % 90 == 0 or f_idx == n_out - 1):
                print(
                    f"    [bake f={f_idx:3d}/{n_out}] sim_t={ts:.2f}s arc_err={worst_arc:.2e} "
                    f"core_pen={worst_core:.3f}mm floor_pen={worst_floor:.3f}mm min_y={min_y_all:.1f}mm",
                    flush=True,
                )

    print(
        f"    Baked {n_out} ODE frame(s) in {time.perf_counter() - t1:.2f}s | "
        f"arc_err={worst_arc:.2e}, core_pen={worst_core:.3f}mm, floor_pen={worst_floor:.3f}mm, min_tip_y={min_y_all:.1f}mm",
        flush=True,
    )
    if not np.isfinite(worst_arc) or worst_arc > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: {worst_arc}")
    if worst_core >= 0.01:
        raise RuntimeError(f"Core penetration violation: {worst_core:.3f} mm")
    if worst_floor >= 0.01 or min_y_all < 80.0:
        raise RuntimeError(f"Floor clearance violation: min_y={min_y_all:.1f}mm pen={worst_floor:.3f}mm")

    collisions = _detect_collision_times(sim_t_curve, FPS) if not lookdev else []
    if not lookdev:
        np.savez(
            tel_path,
            sim_t=sim_t_curve,
            bend_energy=bend_e,
            tip_speed=tip_spd,
            u_a1=u_a1_arr,
            u_c1=u_c1_arr,
            collision_times=np.asarray(collisions, dtype=np.float64),
        )
        print(f"    Detected {len(collisions)} 4*pi wave collisions at video_t={collisions}", flush=True)

    meta = {
        "version": 2,
        "total_frames": n_out,
        "fps": FPS,
        "total_fibers": N_TOTAL,
        "fine_fibers": N_FINE,
        "hero_relays": N_HERO,
        "max_arc_length_rel_err": worst_arc,
        "worst_core_pen_mm": worst_core,
        "worst_floor_pen_mm": worst_floor,
        "min_y_mm": min_y_all,
        "collision_times": collisions,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tex_dir, tel_path, meta


# ==============================================================================
# Cameras (Continuous Orbit + Editorial Inset Feeds w/ Organic Gimbal Drift)
# ==============================================================================

def _gimbal_drift(t_sec: float, amp: float = 0.004) -> tuple[float, float, float]:
    return (
        amp * math.sin(0.83 * t_sec + 0.4),
        amp * 0.7 * math.sin(1.17 * t_sec + 1.9),
        amp * math.cos(0.67 * t_sec + 0.8),
    )


def _camera_for_channel(
    channel: str, u: float, t_sec: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float, float, float]:
    """Return (pos, tgt, focal_mm, fstop, focus_dist, env_int, ev)."""
    s = smooth01(u)
    dx, dy, dz = _gimbal_drift(t_sec)
    if channel in ("orbit", "mobius_reveal", "clay"):
        # Strictly inside the r=7.72m inner pilaster ring for all s in [0,1] (max rad=7.00m).
        ang = -1.05 + 1.48 * s
        rad = 6.75 - 0.65 * math.sin(math.pi * s) + 0.25 * s
        pos = (ORIGIN_X + rad * math.sin(ang) + dx, 2.55 + 0.62 * math.sin(math.pi * s) + 0.90 * (s ** 1.6) + dy, rad * math.cos(ang) + dz)
        tgt = (ORIGIN_X, 2.22, 0.0)
        return pos, tgt, 26.0, 3.2, math.dist(pos, tgt) * 0.96, 3050.0, 0.50

    if channel in ("twist", "twist_archway"):
        ang = -1.76 + 0.58 * s
        rad = 5.05 - 0.42 * s
        pos = (ORIGIN_X + rad * math.cos(ang) + dx, 2.40 + 0.22 * s + dy, rad * math.sin(ang) + dz)
        tgt = _mobius_world_pt(math.pi * 0.92, 0.0)
        return pos, tgt, 36.0, 2.8, math.dist(pos, tgt) * 0.95, 2900.0, 0.46

    if channel in ("macro", "optic_macro_twist"):
        # Grazing macro across cleaved optical star tips & dual-rail titanium/copper edge near live crest.
        u_focus = -0.02 * math.pi + 0.72 * s
        tgt = _mobius_world_pt(u_focus, 22.0)
        wn = _mobius_world_dir(u_focus, "normal")
        ww = _mobius_world_dir(u_focus, "width")
        wt = _mobius_world_dir(u_focus, "tangent")
        dw, dn, dt = 1.56, 0.78, -0.78
        pos = (
            tgt[0] + dw * ww[0] + dn * wn[0] + dt * wt[0] + dx * 0.4,
            tgt[1] + dw * ww[1] + dn * wn[1] + dt * wt[1] + dy * 0.4,
            tgt[2] + dw * ww[2] + dn * wn[2] + dt * wt[2] + dz * 0.4,
        )
        return pos, tgt, 48.0, 2.8, math.dist(pos, tgt) * 0.96, 3400.0, 0.56

    if channel in ("floor", "floor_reflection_orbit"):
        # Strictly inside r=7.72m pilasters (rad=6.50..6.95m) catching Mobius + plinth + floor reflection.
        ang = -2.35 + 0.48 * s
        rad = 6.95 - 0.45 * s
        pos = (ORIGIN_X + rad * math.sin(ang) + dx, 1.32 - 0.14 * s + dy, rad * math.cos(ang) + dz)
        tgt = (ORIGIN_X, 1.62, 0.0)
        return pos, tgt, 23.0, 3.2, math.dist(pos, tgt) * 0.94, 3300.0, 0.58

    # zenith_infinity (lookdev only, strictly inside pilasters)
    ang = -2.35 + 0.70 * s
    rad = 6.00 + 0.95 * s
    pos = (ORIGIN_X + rad * math.cos(ang) + dx, 4.95 + 1.25 * s + dy, rad * math.sin(ang) + dz)
    tgt = (ORIGIN_X, 2.25, 0.0)
    return pos, tgt, 24.0, 4.0, math.dist(pos, tgt) * 0.95, 3350.0, 0.58


def _format_track_line(label: str, cam, frame_idx: int, sim_t: float, clay: bool = False) -> str:
    pos, tgt, focal, fstop, focus, env_int, ev = cam
    if clay:
        return (
            f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
            f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} 0.180 "
            f"0.3500 0.8500 0.3800 65000.0 1.000 1.000 1.000 3200.0 0.00"
        )
    return (
        f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
        f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} {ev:.3f} "
        f"0.3000 0.8500 0.4200 0.0 1.000 1.000 1.000 {env_int:.1f} 0.00"
    )


def run_renderer(
    track_path: Path,
    rgba_path: Path,
    bin_path: Path,
    nodes_path: Path,
    hdri_path: Path,
    tex_dir: Path,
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
        "mobius",
        "--bounces",
        str(bounces),
        "--tex-dir",
        str(tex_dir),
        "--direct-frame",
        "--no-tiling",
    ]
    if clay:
        cmd.append("--clay")
    print(f"[render] {track_path.name} ({width}x{height} scale={scale:.2f} b={bounces} clay={int(clay)})", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ADAPTER_EXE.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "CYBER_TEXTURES", "DLSS_CAPS", "[VRAM]", "ERROR")):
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
    sheet = np.full((rows * th, cols * tw, 3), 8, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (6, 10, 18), -1)
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (218, 240, 250), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _active_ranges_for_inset(key: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for a, _b, _c, d, _side, top_k, bot_k in DEFAULT_FOCUS_PAIRS:
        if key in (top_k, bot_k):
            f0 = max(0, int(math.floor(a * FPS)) - 1)
            f1 = min(TOTAL_FRAMES - 1, int(math.ceil(d * FPS)) + 1)
            ranges.append((f0, f1))
    return ranges


def _render_inset_channel(
    key: str,
    sim_t_curve: np.ndarray,
    bin_path: Path,
    nodes_path: Path,
    hdri_path: Path,
    tex_dir: Path,
    upscaler: str,
    scale: float,
    bounces: int,
    encode_only: bool,
) -> tuple[dict[int, int], Path, int]:
    """Render only active frames of an inset camera feed at 960x540."""
    ranges = _active_ranges_for_inset(key)
    track_p = CACHE_DIR / f"track_inset_{key}.txt"
    rgba_p = CACHE_DIR / f"frames_inset_{key}.rgba"
    lines: list[str] = []
    frame_to_slot: dict[int, int] = {}
    slot = 0
    for r_i, (f0, f1) in enumerate(ranges):
        c0 = _camera_for_channel(key, f0 / max(1, TOTAL_FRAMES - 1), f0 / FPS)
        for _ in range(PREROLL_FRAMES):
            lines.append(_format_track_line(f"PREROLL_{key}_{r_i}", c0, f0, float(sim_t_curve[f0]), clay=(key == "clay")))
            slot += 1
        for fi in range(f0, f1 + 1):
            cam = _camera_for_channel(key, fi / max(1, TOTAL_FRAMES - 1), fi / FPS)
            lines.append(_format_track_line(f"{key}_{r_i}", cam, fi, float(sim_t_curve[fi]), clay=(key == "clay")))
            frame_to_slot[fi] = slot
            slot += 1

    expected_bytes = slot * INSET_W * INSET_H * 4
    track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if encode_only and rgba_p.is_file() and rgba_p.stat().st_size == expected_bytes:
        print(f"[encode-only] Reusing inset {key} ({slot} slots)", flush=True)
    else:
        ms = run_renderer(
            track_p, rgba_p, bin_path, nodes_path, hdri_path, tex_dir,
            INSET_W, INSET_H, upscaler, scale, bounces, clay=(key == "clay"),
        )
        if rgba_p.stat().st_size != expected_bytes:
            raise RuntimeError(f"Inset {key} size mismatch: {rgba_p.stat().st_size} != {expected_bytes}")
        if ms:
            print(f"    Inset {key}: {slot} slots, avg {np.mean(ms):.1f} ms ({1000.0 / np.mean(ms):.2f} fps)", flush=True)
    return frame_to_slot, rgba_p, slot


def _audit_loudness(mp4_path: Path) -> str:
    cmd = ["ffmpeg", "-nostats", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    summary = []
    for line in res.stdout.splitlines():
        if any(k in line for k in ("I:", "LRA:", "Peak:")) and ("LUFS" in line or "LU" in line or "dBFS" in line):
            summary.append(line.strip())
    return " | ".join(summary[-3:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("lookdev", "master"), default="lookdev")
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--bounces", type=int, default=4)
    ap.add_argument("--hdri", type=Path, default=DEFAULT_HDRI)
    ap.add_argument("--audio-stems", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--bake-only", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    width, height = 1920, 1080
    if not args.bake_only and not ADAPTER_EXE.is_file():
        print(f"Adapter binary not found: {ADAPTER_EXE}. Run integrations/cybrvybe/build_adapter.py first.", file=sys.stderr)
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, hdri_path, tex_dir, tel_path, meta = bake_mobius_assets(
        force=args.rebuild, lookdev=(args.mode == "lookdev")
    )
    if args.bake_only:
        return 0
    if args.hdri != DEFAULT_HDRI:
        hdri_path = args.hdri

    if args.mode == "lookdev":
        track_p = CACHE_DIR / "track_lookdev.txt"
        rgba_p = CACHE_DIR / "frames_lookdev.rgba"
        lines, keep_mask, labels = [], [], []
        for s_name in LOOKDEV_SHOTS:
            cam = _camera_for_channel(s_name, 0.45, 2.25)
            for _ in range(PREROLL_FRAMES):
                lines.append(_format_track_line(f"PREROLL_{s_name}", cam, 0, 2.25))
                keep_mask.append(False)
                labels.append(s_name)
            lines.append(_format_track_line(s_name, cam, 0, 2.25))
            keep_mask.append(True)
            labels.append(s_name)
        track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        ms = run_renderer(track_p, rgba_p, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces)
        avg_ms = float(np.mean(ms)) if ms else 0.0
        p95_ms = float(np.percentile(ms, 95)) if ms else 0.0
        print(
            f"    Lookdev complete: {len(lines)} frames @ {width}x{height} scale={args.scale:.2f} b={args.bounces} "
            f"(avg {avg_ms:.2f} ms / {1000.0 / max(1e-3, avg_ms):.2f} fps GPU, p95 {p95_ms:.2f} ms, wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        raw = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), height, width, 4))
        sub_dir = OUT_DIR / "lookdev"
        sub_dir.mkdir(parents=True, exist_ok=True)
        tiles: list[tuple[str, np.ndarray]] = []
        for idx, (keep, lbl) in enumerate(zip(keep_mask, labels)):
            if not keep:
                continue
            bgr = cv2.cvtColor(np.array(raw[idx, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sub_dir / f"{lbl}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            tiles.append((lbl, bgr))

        clay_track = CACHE_DIR / "track_clay_lookdev.txt"
        clay_rgba = CACHE_DIR / "frames_clay_lookdev.rgba"
        cam_c = _camera_for_channel("mobius_reveal", 0.45, 2.25)
        cl = [_format_track_line("PREROLL_clay", cam_c, 0, 2.25, clay=True) for _ in range(PREROLL_FRAMES)]
        cl.append(_format_track_line("clay", cam_c, 0, 2.25, clay=True))
        clay_track.write_text("\n".join(cl) + "\n", encoding="utf-8")
        run_renderer(clay_track, clay_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces, clay=True)
        c_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(cl), height, width, 4))
        c_bgr = cv2.cvtColor(np.array(c_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(sub_dir / "clay_mobius.jpg"), c_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_mobius", c_bgr))
        make_contact_sheet(tiles, sub_dir / "lookdev_sheet.jpg", cols=3)
        print(f"Saved V2 lookdev stills + sheet to {sub_dir}", flush=True)
        return 0

    # Master multi-pass V2 render + Cinema + Focus editorial cuts + physics-locked soundtracks
    tel_npz = np.load(tel_path)
    sim_t_curve = tel_npz["sim_t"].astype(np.float64)
    u_a1_arr = tel_npz["u_a1"].astype(np.float64)
    u_c1_arr = tel_npz["u_c1"].astype(np.float64)
    speed_mult = np.gradient(sim_t_curve) * float(FPS)

    # 1. Primary continuous 1920x1080 orbit pass (360 delivered frames + 6 preroll = 366 slots)
    orbit_track = CACHE_DIR / "track_orbit_master.txt"
    orbit_rgba = CACHE_DIR / "frames_orbit_master.rgba"
    lines = []
    cam0 = _camera_for_channel("orbit", 0.0, 0.0)
    for _ in range(PREROLL_FRAMES):
        lines.append(_format_track_line("PREROLL_orbit", cam0, 0, float(sim_t_curve[0])))
    amber_pan = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_pan = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_dist = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_dist = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    for fi in range(TOTAL_FRAMES):
        cam = _camera_for_channel("orbit", fi / max(1, TOTAL_FRAMES - 1), fi / FPS)
        lines.append(_format_track_line("orbit", cam, fi, float(sim_t_curve[fi])))
        pa = _mobius_world_pt(float(u_a1_arr[fi]), 28.0)
        pc = _mobius_world_pt(float(u_c1_arr[fi]), 28.0)
        _, _, da, xa = project_world_to_screen(pa, cam[0], cam[1], cam[2], width, height)
        _, _, dc, xc = project_world_to_screen(pc, cam[0], cam[1], cam[2], width, height)
        amber_pan[fi], amber_dist[fi] = xa, da
        cyan_pan[fi], cyan_dist[fi] = xc, dc

    orbit_track.write_text("\n".join(lines) + "\n", encoding="utf-8")
    expected_orbit_bytes = len(lines) * width * height * 4
    t_r0 = time.perf_counter()
    if args.encode_only and orbit_rgba.is_file() and orbit_rgba.stat().st_size == expected_orbit_bytes:
        print(f"[encode-only] Reusing primary orbit render ({len(lines)} frames)", flush=True)
        avg_ms, p95_ms = 0.0, 0.0
    else:
        ms = run_renderer(orbit_track, orbit_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces)
        if orbit_rgba.stat().st_size != expected_orbit_bytes:
            raise RuntimeError(f"Orbit size mismatch: {orbit_rgba.stat().st_size} != {expected_orbit_bytes}")
        avg_ms = float(np.mean(ms)) if ms else 0.0
        p95_ms = float(np.percentile(ms, 95)) if ms else 0.0
        print(
            f"    Primary orbit complete: {len(lines)} frames @ {width}x{height} scale={args.scale:.2f} b={args.bounces} "
            f"(avg {avg_ms:.2f} ms / {1000.0 / max(1e-3, avg_ms):.2f} fps GPU, p95 {p95_ms:.2f} ms, wall {time.perf_counter() - t_r0:.1f}s)",
            flush=True,
        )

    # 2. Synchronized 960x540 editorial inset passes (only active windows rendered!)
    inset_maps: dict[str, tuple[dict[int, int], np.memmap]] = {}
    for key in ("twist", "macro", "floor", "clay"):
        slot_map, rgba_p, total_slots = _render_inset_channel(
            key, sim_t_curve, bin_path, nodes_path, hdri_path, tex_dir,
            args.upscaler, args.scale, args.bounces, args.encode_only,
        )
        inset_maps[key] = (slot_map, np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(total_slots, INSET_H, INSET_W, 4)))

    # 3. Synthesize physics-locked 48 kHz stereo soundtracks (Cinema + Focus w/ shutter foley)
    telemetry = {
        "bend_energy": tel_npz["bend_energy"],
        "tip_speed": tel_npz["tip_speed"],
        "amber_pan": amber_pan,
        "cyan_pan": cyan_pan,
        "amber_dist": amber_dist,
        "cyan_dist": cyan_dist,
        "collision_times": tel_npz["collision_times"],
    }
    cinema_wav = CACHE_DIR / "mobius_cinema.wav"
    focus_wav = CACHE_DIR / "mobius_focus.wav"
    c_stats = synthesize_mobius_soundtrack(telemetry, DURATION_S, cinema_wav, pane_cues=(), stems_dir=args.audio_stems)
    f_stats = synthesize_mobius_soundtrack(telemetry, DURATION_S, focus_wav, pane_cues=focus_pane_cues(), stems_dir=args.audio_stems)
    print(f"    Audio Cinema: {c_stats}", flush=True)
    print(f"    Audio Focus : {f_stats}", flush=True)

    # 4. Stream Cinema + Focus MP4 deliverables w/ optical halation & Codex Breath-Focus compositor
    orbit_mm = np.memmap(orbit_rgba, dtype=np.uint8, mode="r", shape=(len(lines), height, width, 4))
    cinema_mp4 = OUT_DIR / "cybr_grass_mobius_v2_cinema.mp4"
    focus_mp4 = OUT_DIR / "cybr_grass_mobius_v2_focus.mp4"
    sample_idx = (18, 72, 118, 178, 256, 336)
    cinema_tiles: list[tuple[str, np.ndarray]] = []
    focus_tiles: list[tuple[str, np.ndarray]] = []

    def cinema_gen():
        for fi in range(TOTAL_FRAMES):
            rgb = np.array(orbit_mm[PREROLL_FRAMES + fi, :, :, :3], copy=True)
            bgr = apply_cinema_halation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if fi in sample_idx:
                cinema_tiles.append((f"f={fi:03d} ({fi / FPS:.2f}s · {speed_mult[fi]:.2f}x)", bgr.copy()))
            yield bgr

    from cybr_grass.motion_design import _load_mono_font

    font_sm = _load_mono_font(max(12, int(round(19 * height / 1080.0))))
    font_xs = _load_mono_font(max(10, int(round(14 * height / 1080.0))))

    def focus_gen():
        for fi in range(TOTAL_FRAMES):
            rgb = np.array(orbit_mm[PREROLL_FRAMES + fi, :, :, :3], copy=True)
            main_bgr = apply_cinema_halation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            insets_now: dict[str, np.ndarray] = {}
            for k, (slot_map, mm) in inset_maps.items():
                if fi in slot_map:
                    in_rgb = np.array(mm[slot_map[fi], :, :, :3], copy=True)
                    in_bgr = cv2.cvtColor(in_rgb, cv2.COLOR_RGB2BGR)
                    insets_now[k] = in_bgr if k == "clay" else apply_cinema_halation(in_bgr, strength=0.18, streak_strength=0.05)
            comp = compose_focus_frame(
                main_bgr, insets_now, fi, TOTAL_FRAMES, FPS,
                amber_pan=float(amber_pan[fi]), cyan_pan=float(cyan_pan[fi]),
                sim_t=float(sim_t_curve[fi]), speed_mult=float(speed_mult[fi]),
                font_sm=font_sm, font_xs=font_xs,
            )
            if fi in sample_idx:
                focus_tiles.append((f"f={fi:03d} ({fi / FPS:.2f}s · {speed_mult[fi]:.2f}x)", comp.copy()))
            yield comp

    print("[encode] Encoding cybr_grass_mobius_v2_cinema.mp4...", flush=True)
    encode_muxed_video(cinema_gen(), cinema_wav, cinema_mp4, width, height, FPS, crf=15)
    print("[encode] Encoding cybr_grass_mobius_v2_focus.mp4...", flush=True)
    encode_muxed_video(focus_gen(), focus_wav, focus_mp4, width, height, FPS, crf=15)

    cinema_sheet = OUT_DIR / "cybr_grass_mobius_v2_cinema_sheet.jpg"
    focus_sheet = OUT_DIR / "cybr_grass_mobius_v2_focus_sheet.jpg"
    make_contact_sheet(cinema_tiles, cinema_sheet, cols=3)
    make_contact_sheet(focus_tiles, focus_sheet, cols=3)

    print(f"    Cinema MP4: {cinema_mp4.stat().st_size / (1024 * 1024):.1f} MiB | {_audit_loudness(cinema_mp4)}", flush=True)
    print(f"    Focus  MP4: {focus_mp4.stat().st_size / (1024 * 1024):.1f} MiB | {_audit_loudness(focus_mp4)}", flush=True)
    print(f"    Saved contact sheets: {cinema_sheet.name}, {focus_sheet.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
