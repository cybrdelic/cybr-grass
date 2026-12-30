"""1080p 24 fps Cybernetic Fiber-Optic / Neural Pulse Field Showcase (RT + DLSS 4.5 RR).

Plays directly to cybr-grass's native strength: 18,200 slender elastic optical
filaments swaying collectively under coupled travelling wavefronts while real HDR
synaptic light pulses race up each fiber core and ignite micro-lens tips —
rendered in CybrVybe Engine Hardware RT + NVIDIA DLSS 4.5 Ray Reconstruction:
  - 17,200 sleek obsidian-carbon optical filaments (mat 3) + 1,000 taller hero
    relay spires with flared brushed champagne-gold ferrule bands (mat 4)
  - Continuous dark honed-basalt / brushed-titanium gallery floor (1024x1024 PBR
    albedo/normal/ORM + 0.80m machined panel seams) with a recessed circular
    socket basin & beveled anodized-titanium containment ring (mat 5)
  - Live animated emission in BOTH primary hits and indirect ray-traced floor
    reflections / GI bounces (tag 41u via origin.w travelling pulse encoding)
  - Coupled elastic-rod + travelling pulse solver: molten amber-gold synaptic
    wavefronts colliding with cool cryo-cyan electromagnetic dipole ripples
  - Physical ACES grading, volumetric gallery haze, 7-blade optical bokeh DoF,
    restrained bloom, subtle sensor grain & synchronized dynamic pulse lights

Usage:
    python examples/09_cybernetic_fiber_optic_field.py --mode lookdev --rebuild --bake-only
    python examples/09_cybernetic_fiber_optic_field.py --mode lookdev --bounces 3
    python examples/09_cybernetic_fiber_optic_field.py --mode master --rebuild --bake-only
    python examples/09_cybernetic_fiber_optic_field.py --mode master --upscaler rr --scale 0.50 --bounces 3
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

from cybr_grass import pack_cybrvybe_nodes, unit
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _write_chunk, _write_grass_chunks

SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
FPS = 24
SHOT_FRAMES = 72
NUM_SHOTS = 5
PREROLL_PER_SHOT = 6

# Shared closed-form wave constants (mirrored bit-for-bit in integrations/cybrvybe/film_grass.cpp:updateCyberLights).
_W_NORM = math.hypot(0.82, 0.57)
WAVE_DX = 0.82 / _W_NORM
WAVE_DZ = 0.57 / _W_NORM
WAVE_SPEED_MM_S = 155.0
WAVE_PERIOD_MM = 840.0

BASIN_R_MM = 355.0
BASIN_FLOOR_Y_MM = -14.0
FIBER_FIELD_R_MM = 338.0
N_FINE = 17200
N_HERO = 1000
N_TOTAL = N_FINE + N_HERO

ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
OUT_DIR = ROOT / "out" / "cyber_kino"
CACHE_DIR = OUT_DIR / "cache"
TEX_DIR = CACHE_DIR / "textures"
DEFAULT_HDRI = CACHE_DIR / "cyber_studio_2k.hdr"

SHOT_ORDER = (
    "synapse_horizon",
    "optic_macro_bokeh",
    "dipole_parting",
    "floor_reflection_glide",
    "sanctuary_zenith",
)


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


# ==============================================================================
# Synthesized 1024x1024 Dark Brushed-Titanium / Honed-Basalt Gallery Floor PBR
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


def generate_cyber_floor_pbr(tex_dir: Path, force: bool = False, size: int = 1024) -> Path:
    """Generate seamless 1024x1024 honed-basalt / dark brushed-titanium PBR maps."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    alb_p = tex_dir / "cyber_floor_albedo.png"
    nrm_p = tex_dir / "cyber_floor_normal.png"
    orm_p = tex_dir / "cyber_floor_orm.png"
    if not force and alb_p.is_file() and nrm_p.is_file() and orm_p.is_file():
        print(f"[cache] Reusing PBR floor texture set in {tex_dir}", flush=True)
        return tex_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(4109)
    n_macro = _periodic_fbm(size, size, rng, (3.0, 7.0, 15.0), (1.0, 0.55, 0.28))
    n_mineral = _periodic_fbm(size, size, rng, (36.0, 82.0, 160.0), (0.65, 0.45, 0.25))
    # Fine anisotropic brushed grain along X catching crisp elongated gallery streaks.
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
    # Silky mirror-honed zones mixed with satin brushed streaks (0.14..0.32).
    rough = np.clip(0.14 + 0.13 * n_macro + 0.08 * (1.0 - brush) + 0.07 * pit, 0.12, 0.36)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)

    cv2.imwrite(str(alb_p), _lin_to_srgb_u8(alb)[:, :, ::-1])
    cv2.imwrite(str(nrm_p), np.clip(np.rint(nrm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    cv2.imwrite(str(orm_p), np.clip(np.rint(orm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    print(f"    Synthesized cyber floor PBR maps in {time.perf_counter() - t0:.2f}s -> {tex_dir}", flush=True)
    return tex_dir


def generate_cyber_hdri(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Dark obsidian architectural studio hall with two crisp overhead light strips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    elev = 90.0 - 180.0 * v[:, None]
    az = (u[None, :] * 2.0 * math.pi).astype(np.float32)

    # Very subtle obsidian hall gradient so dark fibers read sharply against deep space.
    horizon_glow = np.exp(-((elev / 20.0) ** 2))
    rgb = (
        np.array([0.008, 0.011, 0.018], dtype=np.float32)[None, None, :]
        + horizon_glow[..., None] * np.array([0.016, 0.022, 0.036], dtype=np.float32)[None, None, :]
    )

    # Strip 1: cool slate-blue architectural overhead softbox (back-left)
    ang1 = np.abs(np.arctan2(np.sin(az - 2.35), np.cos(az - 2.35)))
    s1_az = np.clip(1.0 - (ang1 / 0.85) ** 2, 0.0, 1.0) ** 2.2
    s1_el = np.exp(-(((elev - 48.0) / 8.5) ** 2))
    rgb = rgb + (s1_az * s1_el)[..., None] * np.array([0.95, 1.45, 2.20], dtype=np.float32)

    # Strip 2: warm tungsten-amber architectural rim strip (front-right high)
    ang2 = np.abs(np.arctan2(np.sin(az - 5.45), np.cos(az - 5.45)))
    s2_az = np.clip(1.0 - (ang2 / 0.72) ** 2, 0.0, 1.0) ** 2.2
    s2_el = np.exp(-(((elev - 42.0) / 7.5) ** 2))
    rgb = rgb + (s2_az * s2_el)[..., None] * np.array([1.85, 1.38, 0.90], dtype=np.float32)

    # Subtle nadir bounce darkening
    rgb = np.where(elev[..., None] < -4.0, rgb * 0.15, rgb)

    bgr = rgb[:, :, ::-1].astype(np.float32)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


# ==============================================================================
# Precision Gallery Stage Geometry & 18,200 Optical Filaments
# ==============================================================================

def _build_cyber_stage() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build honed-basalt gallery floor w/ recessed circular socket basin (mat 2) & anodized ring (mat 5)."""
    # 1. Floor mesh: radial polar skirt transitioning seamlessly to wide square hall (-2400..+2400 mm).
    n_th = 160
    thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)

    # Rings from center of basin (r=0) up vertical wall into expansive gallery floor.
    ring_specs = [
        (0.0, BASIN_FLOOR_Y_MM),
        (160.0, BASIN_FLOOR_Y_MM),
        (338.0, BASIN_FLOOR_Y_MM),
        (BASIN_R_MM, BASIN_FLOOR_Y_MM),
        (BASIN_R_MM + 0.5, 0.0),
        (460.0, 0.0),
        (780.0, 0.0),
        (1350.0, 0.0),
        (2400.0, 0.0),
    ]
    verts_l, nrms_l, tris_l = [], [], []
    verts_l.append([0.0, BASIN_FLOOR_Y_MM, 0.0])
    nrms_l.append([0.0, 1.0, 0.0])

    ring_starts = []
    for r_mm, y_mm in ring_specs[1:]:
        ring_starts.append(len(verts_l))
        # Subtle upward normal on horizontal rings, inward normal on basin wall lip.
        is_wall = (r_mm == BASIN_R_MM + 0.5)
        for k in range(n_th):
            verts_l.append([r_mm * ct[k], y_mm, r_mm * st[k]])
            if is_wall:
                nrms_l.append([-0.35 * ct[k], 0.936, -0.35 * st[k]])
            else:
                nrms_l.append([0.0, 1.0, 0.0])

    # Center fan
    r0 = ring_starts[0]
    for k in range(n_th):
        kn = (k + 1) % n_th
        tris_l.extend([0, r0 + kn, r0 + k])
    # Quad rings
    for ri in range(len(ring_starts) - 1):
        a0, b0 = ring_starts[ri], ring_starts[ri + 1]
        for k in range(n_th):
            kn = (k + 1) % n_th
            tris_l.extend([a0 + k, a0 + kn, b0 + kn, a0 + k, b0 + kn, b0 + k])

    pos_f = np.asarray(verts_l, dtype=np.float32)
    nrm_f = unit(np.asarray(nrms_l, dtype=np.float32))
    tan_f = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos_f.shape).copy()
    col_f = np.ones_like(pos_f)
    floor_mesh = {
        "positions_mm": pos_f,
        "normals": nrm_f,
        "tangents": tan_f,
        "colors": col_f,
        "indices": np.asarray(tris_l, dtype=np.uint32),
    }

    # 2. Machined beveled anodized-titanium containment ring framing the basin (mat 5).
    profile = np.array(
        [
            (BASIN_R_MM - 13.0, BASIN_FLOOR_Y_MM),
            (BASIN_R_MM - 13.0, 4.5),
            (BASIN_R_MM - 7.0, 9.5),
            (BASIN_R_MM + 15.0, 9.5),
            (BASIN_R_MM + 28.0, 2.5),
            (BASIN_R_MM + 32.0, -0.5),
            (BASIN_R_MM - 13.0, -0.5),
        ],
        dtype=np.float64,
    )
    # Build flat-chamfered crisp normals along each profile facet (splits vertices per facet for razor highlights!).
    rv, rn, rt, ri_l = [], [], [], []
    n_seg = len(profile) - 1
    for si in range(n_seg):
        r_a, y_a = profile[si]
        r_b, y_b = profile[si + 1]
        dr, dy = r_b - r_a, y_b - y_a
        ln = max(1.0e-8, math.hypot(dr, dy))
        nr, ny = -dy / ln, dr / ln
        base_i = len(rv)
        for k in range(n_th):
            c, s = ct[k], st[k]
            rv.append([r_a * c, y_a, r_a * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rv.append([r_b * c, y_b, r_b * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
        for k in range(n_th):
            kn = (k + 1) % n_th
            a0, a1 = base_i + 2 * k, base_i + 2 * k + 1
            b0, b1 = base_i + 2 * kn, base_i + 2 * kn + 1
            ri_l.extend([a0, b0, b1, a0, b1, a1])

    pos_r = np.asarray(rv, dtype=np.float32)
    ring_mesh = {
        "positions_mm": pos_r,
        "normals": unit(np.asarray(rn, dtype=np.float32)),
        "tangents": unit(np.asarray(rt, dtype=np.float32)),
        "colors": np.ones_like(pos_r),
        "indices": np.asarray(ri_l, dtype=np.uint32),
    }
    return floor_mesh, ring_mesh


def _generate_jittered_hex_roots(n_target: int, radius_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Deterministic blue-noise-like jittered hexagonal lattice strictly inside r <= radius_mm."""
    area = math.pi * radius_mm * radius_mm
    spacing = math.sqrt((area / (n_target * 1.03)) / 0.8660254)
    dy = spacing * 0.8660254
    rows = int(math.ceil((2.0 * radius_mm) / dy)) + 2
    cols = int(math.ceil((2.0 * radius_mm) / spacing)) + 2
    pts = []
    for ri in range(-rows // 2, rows // 2 + 1):
        y = ri * dy
        x_off = (0.5 * spacing) if (ri & 1) else 0.0
        xs = np.arange(-cols // 2, cols // 2 + 1, dtype=np.float64) * spacing + x_off
        ys = np.full_like(xs, y)
        jx = rng.uniform(-0.26 * spacing, 0.26 * spacing, xs.shape)
        jy = rng.uniform(-0.26 * spacing, 0.26 * spacing, ys.shape)
        px = xs + jx
        py = ys + jy
        keep = (px * px + py * py) <= (radius_mm * radius_mm)
        if np.any(keep):
            pts.append(np.stack([px[keep], py[keep]], axis=1))
    all_pts = np.concatenate(pts, axis=0)
    rng.shuffle(all_pts)
    if len(all_pts) < n_target:
        raise RuntimeError(f"Hex lattice generated only {len(all_pts)} < {n_target} roots!")
    return all_pts[:n_target]


def _build_cyber_fibers(seed: int = 4201) -> dict[str, np.ndarray]:
    """Generate 17,200 sleek optical filaments (mat 3) + 1,000 hero relay spires (mat 4), species=9, pages=2."""
    rng = np.random.default_rng(seed)
    xz = _generate_jittered_hex_roots(N_TOTAL, FIBER_FIELD_R_MM, rng)
    rx, rz = xz[:, 0], xz[:, 1]
    rr_norm = np.hypot(rx, rz) / FIBER_FIELD_R_MM

    # First N_FINE = fine filaments, last N_HERO = taller hero relay conductors (distributed evenly across disc).
    is_hero = np.zeros(N_TOTAL, dtype=bool)
    is_hero[N_FINE:] = True

    # Sculptural architectural amphitheater height envelope (gentle swells + tapered edge).
    edge_taper = 1.0 - 0.34 * (rr_norm ** 2.1)
    ripple_h = 0.08 * np.cos(rr_norm * 2.0 * math.pi * 1.4) + 0.06 * np.sin(rx * 0.015 + rz * 0.012)
    h_fine = rng.uniform(102.0, 198.0, N_TOTAL) * (edge_taper + ripple_h)
    h_hero = rng.uniform(158.0, 236.0, N_TOTAL) * (edge_taper + 0.6 * ripple_h)
    heights = np.where(is_hero, h_hero, h_fine)

    w_mm = np.where(is_hero, rng.uniform(0.78, 1.05, N_TOTAL), rng.uniform(0.45, 0.70, N_TOTAL))
    age = np.where(is_hero, 0.85, 0.20)
    seeds = rng.random(N_TOTAL)
    az = rng.uniform(0.0, 2.0 * math.pi, N_TOTAL)

    # Slight organic resting cant radiating gracefully outward from sanctuary axis.
    lean_mag = 0.06 + 0.14 * (rr_norm ** 1.3)
    lean_ang = np.arctan2(rz, rx) + rng.normal(0.0, 0.38, N_TOTAL)
    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0
    curve = s_seg[None, :] ** 1.45
    dx = np.cos(lean_ang)[:, None] * (lean_mag[:, None] * curve) + rng.normal(0.0, 0.025, (N_TOTAL, 11)) * curve
    dz = np.sin(lean_ang)[:, None] * (lean_mag[:, None] * curve) + rng.normal(0.0, 0.025, (N_TOTAL, 11)) * curve
    dy = np.ones((N_TOTAL, 11), dtype=np.float64)
    dirs = np.stack([dx, dy, dz], axis=-1)
    dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    roots = np.stack([rx, np.full(N_TOTAL, BASIN_FLOOR_Y_MM, dtype=np.float64), rz], axis=1)
    seg_lens = np.broadcast_to((heights / 11.0)[:, None], (N_TOTAL, 11)).copy()
    rest_paths = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    rest_paths[:, 0, :] = roots
    rest_paths[:, 1:, :] = roots[:, None, :] + np.cumsum(dirs * seg_lens[:, :, None], axis=1)

    offsets = np.arange(N_TOTAL, dtype=np.float32) * 12.0
    organs = np.zeros((N_TOTAL, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = w_mm.astype(np.float32)
    organs[:, 2] = 9.0  # species = cyber optical filament
    organs[:, 3] = 2.0  # pages = 2 (12x12 silky closed-dome tube)
    organs[:, 4:7] = 1.0
    organs[:, 7] = age.astype(np.float32)
    organs[:, 8] = az.astype(np.float32)
    organs[:, 9] = -1001.0
    organs[:, 10] = 0.0
    organs[:, 11] = seeds.astype(np.float32)

    print(
        f"    Generated {N_FINE} fine + {N_HERO} hero optical filaments "
        f"(total={N_TOTAL}, pages=2, world radius={FIBER_FIELD_R_MM * SCALE:.2f}m)",
        flush=True,
    )
    return {
        "roots": roots,
        "base_dirs": dirs,
        "seg_lens": seg_lens,
        "r_mm": w_mm,
        "rest_paths": rest_paths.astype(np.float32),
        "organs_fine": organs[:N_FINE],
        "organs_hero": organs[N_FINE:],
        "phase": seeds * (2.0 * math.pi),
    }


def _solve_cyber_frame(fib: dict, t_sec: float, u_nodes: np.ndarray, s_profile: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Vectorized float64 elastic-rod wave + electromagnetic dipole parting + travelling light-pulse solver."""
    roots = fib["roots"]
    rx = roots[:, 0]
    rz = roots[:, 2]
    dirs = fib["base_dirs"].copy()
    seg_lens = fib["seg_lens"]
    r_mm = fib["r_mm"]
    ph = fib["phase"]

    # 1. Molten amber-gold synaptic wavefront (exact phase sync with film_grass.cpp:updateCyberLights).
    c1 = ((t_sec * WAVE_SPEED_MM_S + 420.0) % WAVE_PERIOD_MM) - 420.0
    c2 = ((t_sec * WAVE_SPEED_MM_S) % WAVE_PERIOD_MM) - 420.0
    s_along = rx * WAVE_DX + rz * WAVE_DZ
    d1 = s_along - c1
    d2 = s_along - c2
    env1 = np.exp(-((d1 / 66.0) ** 2))
    env2 = 0.85 * np.exp(-((d2 / 66.0) ** 2))
    w_amber = np.maximum(env1, env2)
    bend_amber = (0.34 * env1 + 0.28 * env2)[:, None] * s_profile[None, :]
    dirs[:, :, 0] += WAVE_DX * bend_amber
    dirs[:, :, 2] += WAVE_DZ * bend_amber

    # Pulse bead climbs swiftly from node 0 -> node 11 as each filament rides the golden crest.
    prog1 = (c1 - s_along + 85.0) / 170.0
    prog2 = (c2 - s_along + 85.0) / 170.0
    p1 = env1[:, None] * (0.38 + 1.05 * np.exp(-(((u_nodes[None, :] - prog1[:, None]) / 0.28) ** 2)))
    p2 = env2[:, None] * (0.34 + 0.96 * np.exp(-(((u_nodes[None, :] - prog2[:, None]) / 0.28) ** 2)))
    pulse_amber = np.maximum(p1, p2)

    # 2. Moving electromagnetic dipole parting fibers radially + cryo-cyan concentric interference ripples.
    dx_mm = 190.0 * math.sin(t_sec * 0.62)
    dz_mm = 145.0 * math.sin(t_sec * 1.24 + 0.45)
    vx, vz = rx - dx_mm, rz - dz_mm
    r_d = np.hypot(vx, vz)
    inv_rd = 1.0 / np.maximum(1.0e-6, r_d)
    nx_d, nz_d = vx * inv_rd, vz * inv_rd
    part_amp = (0.82 * np.exp(-((r_d / 68.0) ** 2)) * (r_d / (r_d + 16.0)))[:, None] * s_profile[None, :]
    dirs[:, :, 0] += nx_d[:, None] * part_amp
    dirs[:, :, 2] += nz_d[:, None] * part_amp

    # Subtle ambient harmonic breeze ripple so dark fibers breathe coherently.
    breeze = 0.045 * np.sin(1.4 * t_sec + rx * 0.014 - rz * 0.011 + ph)
    dirs[:, :, 0] += breeze[:, None] * s_profile[None, :]
    dirs[:, :, 2] += (0.032 * np.cos(1.1 * t_sec + rz * 0.016 + ph))[:, None] * s_profile[None, :]

    # Cryo-cyan dipole interference ring + trailing wake.
    r_d2 = np.hypot(rx + 0.65 * dx_mm, rz + 0.65 * dz_mm)
    ring_env = np.exp(-(((r_d - 56.0) / 68.0) ** 2)) + 0.72 * np.exp(-(((r_d - 134.0) / 50.0) ** 2))
    ring_wave = 0.52 + 0.48 * np.cos(r_d * 0.092 - t_sec * 4.6)
    wake_env = 0.68 * np.exp(-((r_d2 / 86.0) ** 2)) * (0.55 + 0.45 * np.cos(r_d2 * 0.085 - t_sec * 3.8))
    u_climb = 0.5 + 0.5 * np.cos(u_nodes[None, :] * 4.2 - t_sec * 5.2 + r_d[:, None] * 0.055)
    pulse_cyan = np.maximum(ring_env * ring_wave, wake_env)[:, None] * (0.36 + 0.96 * u_climb)

    # Signed interference signal carried straight into Hermite-interpolated origin.w.
    pulse_signed = np.clip(pulse_amber - pulse_cyan, -1.65, 1.65)

    # Exact forward arc-length projection + floor clearance clamping.
    norms = np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))
    pos = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum((dirs / norms) * seg_lens[:, :, None], axis=1)

    min_y = BASIN_FLOOR_Y_MM + r_mm[:, None]
    below = pos[:, 1:, 1] < min_y
    if np.any(below):
        pos[:, 1:, 1] = np.where(below, min_y, pos[:, 1:, 1])
        # Re-project arc length after lift.
        v_re = np.diff(pos, axis=1)
        n_re = np.maximum(1.0e-12, np.linalg.norm(v_re, axis=2, keepdims=True))
        pos[:, 1:, :] = roots[:, None, :] + np.cumsum((v_re / n_re) * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    max_floor_pen = float(max(0.0, np.max(min_y - pos[:, 1:, 1])))

    xyzt = np.empty((N_TOTAL, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = pulse_signed.astype(np.float32)
    return xyzt, max_arc_err, max_floor_pen


def bake_cyber_assets(force: bool = False, lookdev: bool = False) -> tuple[Path, Path, Path, Path, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "cyber_field.bin"
    nodes_path = CACHE_DIR / ("cyber_field_lookdev.nodes" if lookdev else "cyber_field.nodes")
    hdri_path = DEFAULT_HDRI
    meta_path = CACHE_DIR / ("cyber_meta_lookdev.json" if lookdev else "cyber_meta.json")
    tex_dir = generate_cyber_floor_pbr(TEX_DIR, force=force)

    if not force and bin_path.is_file() and nodes_path.is_file() and hdri_path.is_file() and meta_path.is_file():
        print(f"[cache] Reusing cached {bin_path.name}, {nodes_path.name} & {hdri_path.name}", flush=True)
        return bin_path, nodes_path, hdri_path, tex_dir, json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[1/3] Generating obsidian gallery studio HDRI (cyber_studio_2k.hdr)...", flush=True)
    generate_cyber_hdri(hdri_path, width=1024, height=512)

    print("[2/3] Building gallery floor, anodized containment ring & 18,200 optical filaments...", flush=True)
    floor_mesh, ring_mesh = _build_cyber_stage()
    fib = _build_cyber_fibers(seed=4201)
    if N_TOTAL * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total vertices {N_TOTAL * 12} exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(
            f, 2, floor_mesh["positions_mm"], floor_mesh["normals"], floor_mesh["tangents"],
            floor_mesh["colors"], floor_mesh["indices"], SCALE, ORIGIN,
        )
        _write_chunk(
            f, 5, ring_mesh["positions_mm"], ring_mesh["normals"], ring_mesh["tangents"],
            ring_mesh["colors"], ring_mesh["indices"], SCALE, ORIGIN,
        )
        _write_grass_chunks(f, 3, fib["rest_paths"], fib["organs_fine"], SCALE, ORIGIN)
        _write_grass_chunks(f, 4, fib["rest_paths"], fib["organs_hero"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"fibers={N_TOTAL}, pages=2) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    total_frames = 1 if lookdev else (NUM_SHOTS * SHOT_FRAMES)
    print(f"[3/3] Baking {total_frames} vectorized coupled-wave & pulse frame(s)...", flush=True)
    t1 = time.perf_counter()
    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.32
    worst_arc = 0.0
    worst_floor = 0.0
    shot_starts = {s: (0 if lookdev else i * SHOT_FRAMES) for i, s in enumerate(SHOT_ORDER)}

    with nodes_path.open("wb") as nf:
        for f_idx in range(total_frames):
            t_sec = f_idx / FPS
            xyzt, arc_err, floor_pen = _solve_cyber_frame(fib, t_sec, u_nodes, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_floor = max(worst_floor, floor_pen)
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if total_frames > 1 and (f_idx == 0 or (f_idx + 1) % 90 == 0 or f_idx == total_frames - 1):
                print(
                    f"    [bake f={f_idx:3d}/{total_frames}] t={t_sec:.2f}s arc_err={worst_arc:.2e} floor_pen={worst_floor:.3f}mm",
                    flush=True,
                )

    print(
        f"    Baked {total_frames} frame(s) in {time.perf_counter() - t1:.2f}s | "
        f"arc_err={worst_arc:.2e}, floor_pen={worst_floor:.3f}mm",
        flush=True,
    )
    if not np.isfinite(worst_arc) or worst_arc > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: {worst_arc}")
    if worst_floor >= 0.05:
        raise RuntimeError(f"Floor penetration violation: {worst_floor:.3f} mm")

    meta = {
        "total_frames": total_frames,
        "shot_starts": shot_starts,
        "shot_frames": SHOT_FRAMES,
        "fps": FPS,
        "total_fibers": N_TOTAL,
        "fine_fibers": N_FINE,
        "hero_relays": N_HERO,
        "max_arc_length_rel_err": worst_arc,
        "worst_floor_pen_mm": worst_floor,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tex_dir, meta


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    # Pure dark architectural studio (sunInt=0) so HDRI strips, rim spotlights & glowing fiber pulses own every pixel.
    if shot_name == "synapse_horizon":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2150.0, 0.0, 0.36)
    if shot_name == "optic_macro_bokeh":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 1950.0, 0.0, 0.14)
    if shot_name == "dipole_parting":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2050.0, 0.0, 0.24)
    if shot_name == "floor_reflection_glide":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2550.0, 0.0, 0.42)
    return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2850.0, 0.0, 0.58)


def _camera_for_frame(
    shot_name: str, u: float, t_sec: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    s = smooth01(u)
    if shot_name == "synapse_horizon":
        # Low rim-hugging glide showing the anodized containment ring & glowing amber/cyan waves.
        ang = -0.35 + 0.52 * s
        rad = 5.35 - 0.55 * s
        pos = (ORIGIN_X + rad * math.sin(ang), 0.78 + 0.14 * s, rad * math.cos(ang))
        tgt = (ORIGIN_X - 0.12, 0.74, -0.25)
        return pos, tgt, 35.0, 2.8, math.dist(pos, tgt) * 0.90

    if shot_name == "optic_macro_bokeh":
        # Intimate 85mm f/2.4 macro grazing glowing micro-lens tips & brushed-gold ferrules with rich amber/cyan color.
        ang = 0.22 + 0.34 * s
        rad = 3.72 - 0.28 * s
        pos = (ORIGIN_X + rad * math.cos(ang), 1.44 + 0.06 * s, rad * math.sin(ang))
        tgt = (ORIGIN_X + 0.12, 1.18, 0.10)
        return pos, tgt, 85.0, 2.4, 2.75

    if shot_name == "dipole_parting":
        # Elevated 3/4 glide tracking the live electromagnetic dipole eye parting dark rods.
        dx = ORIGIN_X + SCALE * 190.0 * math.sin(t_sec * 0.62)
        dz = SCALE * 145.0 * math.sin(t_sec * 1.24 + 0.45)
        ang = -0.78 + 0.58 * s
        rad = 4.05 - 0.30 * s
        pos = (dx + rad * math.sin(ang), 2.95 + 0.18 * s, dz + rad * math.cos(ang))
        tgt = (dx, 0.88, dz)
        return pos, tgt, 40.0, 2.8, math.dist(pos, tgt) * 0.95

    if shot_name == "floor_reflection_glide":
        # Low diagonal glide framed to showcase mirror-slick honed-basalt floor panel reflections in lower 40%.
        ang = 2.02 + 0.42 * s
        rad = 6.35 - 0.65 * s
        pos = (ORIGIN_X + rad * math.cos(ang), 0.72 - 0.14 * s, rad * math.sin(ang))
        tgt = (ORIGIN_X, 0.38, 0.0)
        return pos, tgt, 38.0, 3.2, math.dist(pos, tgt) * 0.90

    # sanctuary_zenith: sweeping 24mm crane pullback revealing the circular anodized sanctuary & obsidian gallery.
    ang = -2.25 + 0.68 * s
    rad = 5.65 + 1.85 * s
    pos = (ORIGIN_X + rad * math.cos(ang), 3.35 + 1.55 * s, rad * math.sin(ang))
    tgt = (ORIGIN_X, 0.58, 0.0)
    return pos, tgt, 24.0, 4.0, math.dist(pos, tgt) * 0.94


def write_track(track_path: Path, shot_starts: dict[str, int], mode: str) -> tuple[list[bool], list[str]]:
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

    if mode == "lookdev":
        for shot_name in SHOT_ORDER:
            lit = _shot_lighting(shot_name)
            pos, tgt, focal, fstop, focus = _camera_for_frame(shot_name, 0.50, 0.0)
            for _ in range(PREROLL_PER_SHOT):
                emit(f"PREROLL_{shot_name}", pos, tgt, focal, fstop, focus, 0, lit, False)
            emit(shot_name, pos, tgt, focal, fstop, focus, 0, lit, True)
    else:
        for shot_name in SHOT_ORDER:
            start = shot_starts[shot_name]
            lit = _shot_lighting(shot_name)
            p0, t0, fl0, fs0, fd0 = _camera_for_frame(shot_name, 0.0, start / FPS)
            for _ in range(PREROLL_PER_SHOT):
                emit(f"PREROLL_{shot_name}", p0, t0, fl0, fs0, fd0, start, lit, False)
            for f_local in range(SHOT_FRAMES):
                u = f_local / max(1, SHOT_FRAMES - 1)
                f_idx = start + f_local
                pos, tgt, focal, fstop, focus = _camera_for_frame(shot_name, u, f_idx / FPS)
                emit(shot_name, pos, tgt, focal, fstop, focus, f_idx, lit, True)

    track_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return keep_mask, labels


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
        "cyber",
        "--bounces",
        str(bounces),
        "--tex-dir",
        str(tex_dir),
        "--direct-frame",
        "--no-tiling",
    ]
    if clay:
        cmd.append("--clay")
    print(f"[render] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ADAPTER_EXE.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "CYBER_TEXTURES", "DLSS_CAPS", "[DLSS]", "[Accel]", "[VRAM]", "[Renderer]", "[HeadlessSession]", "ERROR")):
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
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (218, 240, 250), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("lookdev", "master"), default="lookdev")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.50)
    ap.add_argument("--bounces", type=int, default=3)
    ap.add_argument("--hdri", type=Path, default=DEFAULT_HDRI)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--bake-only", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    width = args.width or 1920
    height = args.height or 1080
    if not args.bake_only and not ADAPTER_EXE.is_file():
        print(f"Adapter binary not found: {ADAPTER_EXE}. Run integrations/cybrvybe/build_adapter.py first.", file=sys.stderr)
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, hdri_path, tex_dir, meta = bake_cyber_assets(
        force=args.rebuild, lookdev=(args.mode == "lookdev")
    )
    if args.bake_only:
        return 0
    if args.hdri != DEFAULT_HDRI:
        hdri_path = args.hdri

    track_path = CACHE_DIR / f"track_{args.mode}.txt"
    rgba_path = CACHE_DIR / f"frames_{args.mode}.rgba"
    keep_mask, labels = write_track(track_path, meta["shot_starts"], args.mode)

    frame_bytes = width * height * 4
    expected_frames = len(keep_mask)
    t_render0 = time.perf_counter()
    if args.encode_only and rgba_path.is_file() and rgba_path.stat().st_size == expected_frames * frame_bytes:
        print(f"[encode-only] Reusing rendered {rgba_path.name} ({expected_frames} frames)", flush=True)
    else:
        ms_list = run_renderer(
            track_path, rgba_path, bin_path, nodes_path, hdri_path, tex_dir, width, height,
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

    if args.mode == "lookdev":
        raw = np.memmap(rgba_path, dtype=np.uint8, mode="r", shape=(expected_frames, height, width, 4))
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
        pos, tgt, focal, fstop, focus = _camera_for_frame("dipole_parting", 0.50, 0.0)
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} 0 0.0 0.100 0.3500 0.8500 0.3800 65000.0 1.000 1.000 1.000 3200.0 0.00"
            for _ in range(PREROLL_PER_SHOT)
        ]
        clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
        clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
        run_renderer(
            clay_track, clay_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height,
            args.upscaler, args.scale, args.bounces, clay=True,
        )
        clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
        clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(sub_dir / "clay_cyber.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_cyber", clay_bgr))
        make_contact_sheet(tiles, sub_dir / "lookdev_sheet.jpg", cols=3)
        print(f"Saved lookdev stills + sheet to {sub_dir}", flush=True)
        return 0

    mp4_path = OUT_DIR / "cybr_grass_cyber_rt_rr_showcase.mp4"
    ff_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-crf", "16", "-preset", "fast",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(mp4_path),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None
    kept = 0
    shot_counts: dict[str, int] = {}
    hero_frames: dict[str, np.ndarray] = {}
    hero_targets = {s: int(round(0.55 * (SHOT_FRAMES - 1))) for s in SHOT_ORDER}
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

    clay_jpg = OUT_DIR / "hero_06_clay_cyber.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"]["dipole_parting"] + hero_targets["dipole_parting"]
    pos, tgt, focal, fstop, focus = _camera_for_frame(
        "dipole_parting", hero_targets["dipole_parting"] / max(1, SHOT_FRAMES - 1), f_clay / FPS
    )
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 0.100 0.3500 0.8500 0.3800 65000.0 1.000 1.000 1.000 3200.0 0.00"
        for _ in range(PREROLL_PER_SHOT)
    ]
    clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
    clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
    run_renderer(
        clay_track, clay_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height,
        args.upscaler, args.scale, args.bounces, clay=True,
    )
    clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
    clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(clay_jpg), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    hero_tiles.append(("06 clay_cyber", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_cyber_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
