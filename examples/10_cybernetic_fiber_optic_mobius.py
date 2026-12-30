"""1080p 24 fps Cybernetic Fiber-Optic Mobius Strip Showcase (RT + DLSS 4.5 RR).

Mounts 18,200 slender elastic optical filaments across the full continuous 4*pi
single-sided surface of a tilted, hovering anodized-titanium Mobius strip above
a honed-basalt gallery floor & beveled levitation ring:
  - Watertight 2-manifold beveled anodized-titanium Mobius core (mat 5) verified
    at bake time to have exact edge incidence 2 (0 boundary edges)
  - 17,200 fine obsidian-carbon optical filaments (mat 3) + 1,000 taller hero
    relay spires with brushed champagne-gold ferrule bands (mat 4)
  - Area-preserving blue-noise jittered hex planting via exact Mobius Jacobian
    J(u, v) = sqrt((R + v cos(u/2))^2 + v^2 / 4) across u in [0, 4*pi)
  - Singularity-free static 3D per-fiber reference frames in culm.glsl supporting
    full upside-down orientations on the Mobius underside without bowtie pinches
  - Twin counter-propagating molten amber-gold & cryo-cyan travelling wave pulses
    synchronized bit-for-bit with film_grass.cpp:updateMobiusLights

Usage:
    python examples/10_cybernetic_fiber_optic_mobius.py --mode lookdev --rebuild --bake-only
    python examples/10_cybernetic_fiber_optic_mobius.py --mode lookdev --upscaler rr --scale 0.50 --bounces 3
    python examples/10_cybernetic_fiber_optic_mobius.py --mode master --bake-only
    python examples/10_cybernetic_fiber_optic_mobius.py --mode master --upscaler rr --scale 0.50 --bounces 3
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

from cybr_grass import pack_cybrvybe_nodes, unit
from cybr_grass.export import CYBRVYBE_META_BASE, _write_chunk, _write_grass_chunks

SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
FPS = 24
SHOT_FRAMES = 72
NUM_SHOTS = 5
PREROLL_PER_SHOT = 6

# Shared closed-form Mobius geometry & wave constants (mirrored in film_grass.cpp:updateMobiusLights).
MOBIUS_R_MM = 235.0          # 1.88 m world radius
MOBIUS_W_MM = 64.0           # 0.512 m half-width (1.024 m full width)
MOBIUS_PAD_MM = 5.0          # keeps chamfered titanium edge rails visibly framed
MOBIUS_H_MM = 7.0            # 0.056 m core half-thickness
MOBIUS_CHAMFER_MM = 3.5      # crisp beveled outer edge rail
MOBIUS_CENTER_Y_MM = 315.0   # 2.52 m world hover center height
MOBIUS_TILT_X_RAD = math.radians(24.0)
MOBIUS_CT = math.cos(MOBIUS_TILT_X_RAD)
MOBIUS_ST = math.sin(MOBIUS_TILT_X_RAD)

TWO_PI = 2.0 * math.pi
FOUR_PI = 4.0 * math.pi
OMEGA_AMBER = FOUR_PI / 7.5
OMEGA_CYAN = FOUR_PI / 6.0

N_FINE = 17200
N_HERO = 1000
N_TOTAL = N_FINE + N_HERO

ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
OUT_DIR = ROOT / "out" / "cyber_mobius"
CACHE_DIR = OUT_DIR / "cache"
TEX_DIR = CACHE_DIR / "textures"
SHARED_TEX_DIR = ROOT / "out" / "cyber_kino" / "cache" / "textures"
DEFAULT_HDRI = CACHE_DIR / "mobius_studio_2k.hdr"

SHOT_ORDER = (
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


def generate_floor_pbr(tex_dir: Path, force: bool = False, size: int = 1024) -> Path:
    """Reuse or synthesize seamless 1024x1024 honed-basalt / brushed-titanium floor PBR maps."""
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


def generate_mobius_hdri(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Dark obsidian architectural gallery HDRI with crisp overhead rim softboxes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    elev = 90.0 - 180.0 * v[:, None]
    az = (u[None, :] * 2.0 * math.pi).astype(np.float32)

    horizon_glow = np.exp(-((elev / 22.0) ** 2))
    rgb = (
        np.array([0.010, 0.013, 0.022], dtype=np.float32)[None, None, :]
        + horizon_glow[..., None] * np.array([0.020, 0.028, 0.044], dtype=np.float32)[None, None, :]
    )

    # Cool architectural overhead strip
    ang1 = np.abs(np.arctan2(np.sin(az - 2.30), np.cos(az - 2.30)))
    s1_az = np.clip(1.0 - (ang1 / 0.85) ** 2, 0.0, 1.0) ** 2.2
    s1_el = np.exp(-(((elev - 50.0) / 8.5) ** 2))
    rgb = rgb + (s1_az * s1_el)[..., None] * np.array([1.05, 1.55, 2.35], dtype=np.float32)

    # Warm tungsten-champagne rim strip
    ang2 = np.abs(np.arctan2(np.sin(az - 5.42), np.cos(az - 5.42)))
    s2_az = np.clip(1.0 - (ang2 / 0.72) ** 2, 0.0, 1.0) ** 2.2
    s2_el = np.exp(-(((elev - 40.0) / 7.5) ** 2))
    rgb = rgb + (s2_az * s2_el)[..., None] * np.array([1.95, 1.44, 0.94], dtype=np.float32)

    # Soft low cyan horizon kiss behind the underside twist for dramatic metallic edge read
    ang3 = np.abs(np.arctan2(np.sin(az - 0.75), np.cos(az - 0.75)))
    s3_az = np.clip(1.0 - (ang3 / 0.65) ** 2, 0.0, 1.0) ** 2.0
    s3_el = np.exp(-(((elev - 12.0) / 7.0) ** 2))
    rgb = rgb + (s3_az * s3_el)[..., None] * np.array([0.22, 0.56, 0.85], dtype=np.float32)

    rgb = np.where(elev[..., None] < -4.0, rgb * 0.18, rgb)
    if not cv2.imwrite(str(path), rgb[:, :, ::-1].astype(np.float32)):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


# ==============================================================================
# Stage Geometry: Gallery Floor, Watertight Mobius Core & Floor Levitation Ring
# ==============================================================================

def _build_gallery_floor() -> dict[str, np.ndarray]:
    """Continuous dark honed-basalt architectural gallery floor at y=0 (mat 2)."""
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    radii = (0.0, 140.0, 290.0, 480.0, 820.0, 1400.0, 2400.0)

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
    nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pos.shape).copy()
    tan = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos.shape).copy()
    return {
        "positions_mm": pos,
        "normals": nrm,
        "tangents": tan,
        "colors": np.ones_like(pos),
        "indices": np.asarray(tris_l, dtype=np.uint32),
    }


def _build_mobius_core(n_u: int = 320) -> dict[str, np.ndarray]:
    """Watertight 2-manifold beveled anodized-titanium Mobius core (mat 5)."""
    w = MOBIUS_W_MM
    h = MOBIUS_H_MM
    c = MOBIUS_CHAMFER_MM
    # 16-point antipodally symmetric CCW chamfered rectangle in (w, n): (a_{k+8}, b_{k+8}) == (-a_k, -b_k).
    half_loop = [
        (w - c, h),
        (0.45 * w, h),
        (0.0, h),
        (-0.45 * w, h),
        (-w + c, h),
        (-w, h - c),
        (-w, 0.0),
        (-w, -h + c),
    ]
    profile = np.asarray(half_loop + [(-a, -b) for a, b in half_loop], dtype=np.float64)
    m = len(profile)  # 16
    half_m = m // 2   # 8

    # Verify strict antipodal symmetry
    assert np.max(np.abs(profile[half_m:] + profile[:half_m])) < 1.0e-12

    us = np.linspace(0.0, TWO_PI, n_u, endpoint=False, dtype=np.float64)
    cu, su = np.cos(us), np.sin(us)
    ch, sh = np.cos(0.5 * us), np.sin(0.5 * us)

    # Local frames: centerline C, width unit vector w(u), normal unit vector n0(u), tangent t_c(u).
    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_vec = np.stack([ch * cu, sh, ch * su], axis=1)
    n_vec = np.stack([-sh * cu, ch, -sh * su], axis=1)
    t_vec = np.stack([-su, np.zeros_like(su), cu], axis=1)

    a = profile[None, :, 0]
    b = profile[None, :, 1]
    pts_local = c_pos[:, None, :] + a[:, :, None] * w_vec[:, None, :] + b[:, :, None] * n_vec[:, None, :]
    pts = _tilt_points(pts_local).reshape(-1, 3)
    tans = np.broadcast_to(_tilt_dirs(t_vec)[:, None, :], (n_u, m, 3)).reshape(-1, 3)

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
            # Outward CCW winding: (v3 - v0) x (v1 - v0) == (-w) x t_c == +n0 on top face.
            tris.extend([v0, v3, v2, v0, v2, v1])

    idx = np.asarray(tris, dtype=np.uint32).reshape(-1, 3)

    # Topological watertight 2-manifold check: every undirected edge must appear in EXACTLY 2 triangles.
    edge_counts: Counter[tuple[int, int]] = Counter()
    for t0, t1, t2 in idx.tolist():
        for ea, eb in ((t0, t1), (t1, t2), (t2, t0)):
            edge_counts[(ea, eb) if ea < eb else (eb, ea)] += 1
    non_manifold = sum(1 for cnt in edge_counts.values() if cnt != 2)
    if non_manifold != 0:
        raise RuntimeError(f"Mobius core is NOT watertight 2-manifold: {non_manifold} bad edges!")

    # Compute smooth area-weighted vertex normals (keeps flat bearing faces crisp & bevels gleaming).
    v0p = pts[idx[:, 0]]
    v1p = pts[idx[:, 1]]
    v2p = pts[idx[:, 2]]
    fn = np.cross(v1p - v0p, v2p - v0p)
    nrms = np.zeros_like(pts, dtype=np.float64)
    np.add.at(nrms, idx[:, 0], fn)
    np.add.at(nrms, idx[:, 1], fn)
    np.add.at(nrms, idx[:, 2], fn)
    nrms = unit(nrms)

    # Sanity-check outward orientation on u=0 top face (k=2 -> (0, +H)).
    top_idx = 2
    ref_n = _tilt_dirs(np.array([0.0, 1.0, 0.0], dtype=np.float64))
    if float(np.dot(nrms[top_idx], ref_n)) < 0.90:
        raise RuntimeError(f"Mobius core normal inverted at top face: dot={np.dot(nrms[top_idx], ref_n):.3f}")

    # Verify seam geometric closure gap == 0.0 mm
    seam_gap = float(np.max(np.linalg.norm(
        pts[(n_u - 1) * m + np.arange(m)] - pts[0 * m + ((np.arange(m) + half_m) % m)],
        axis=1,
    )))
    print(
        f"    Built watertight Mobius core: verts={len(pts)}, tris={len(idx)}, "
        f"bad_edges=0, u_step_seam_mm={seam_gap:.2f}",
        flush=True,
    )
    pos_f = pts.astype(np.float32)
    return {
        "positions_mm": pos_f,
        "normals": nrms.astype(np.float32),
        "tangents": unit(tans.astype(np.float32)),
        "colors": np.ones_like(pos_f),
        "indices": idx.reshape(-1),
    }


def _build_levitation_ring() -> dict[str, np.ndarray]:
    """Low-profile beveled anodized-titanium floor ring directly beneath the hovering Mobius (mat 5)."""
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    profile = np.array(
        [
            (248.0, -0.5),
            (248.0, 3.0),
            (256.0, 9.5),
            (284.0, 9.5),
            (296.0, 2.5),
            (300.0, -0.5),
            (248.0, -0.5),
        ],
        dtype=np.float64,
    )
    rv, rn, rt, ri_l = [], [], [], []
    for si in range(len(profile) - 1):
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
    return {
        "positions_mm": pos_r,
        "normals": unit(np.asarray(rn, dtype=np.float32)),
        "tangents": unit(np.asarray(rt, dtype=np.float32)),
        "colors": np.ones_like(pos_r),
        "indices": np.asarray(ri_l, dtype=np.uint32),
    }


def _merge_meshes(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    off = np.uint32(len(a["positions_mm"]))
    return {
        "positions_mm": np.concatenate([a["positions_mm"], b["positions_mm"]], axis=0),
        "normals": np.concatenate([a["normals"], b["normals"]], axis=0),
        "tangents": np.concatenate([a["tangents"], b["tangents"]], axis=0),
        "colors": np.concatenate([a["colors"], b["colors"]], axis=0),
        "indices": np.concatenate([a["indices"], b["indices"] + off], axis=0),
    }


# ==============================================================================
# Area-Preserving Blue-Noise Optical Filaments Across Full 4*pi Mobius Circuit
# ==============================================================================

def _generate_mobius_uv_blue_noise(n_target: int, v_lim: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Periodic staggered hex lattice over [0, 4*pi) x [-v_lim, +v_lim] filtered by exact Jacobian J(u,v)."""
    # Target ~1.45x candidates after Jacobian acceptance (mean J/J_max ~ 0.80 -> ~26k accepted).
    mean_circ = FOUR_PI * MOBIUS_R_MM
    height_v = 2.0 * v_lim
    area = mean_circ * height_v
    n_cand_est = int(n_target * 1.65)
    spacing_mm = math.sqrt((area / n_cand_est) / 0.8660254)
    du_step = spacing_mm / MOBIUS_R_MM
    dv_step = spacing_mm * 0.8660254

    n_rows = max(4, int(round(height_v / dv_step)))
    dv_exact = height_v / n_rows
    n_cols = max(16, int(round(FOUR_PI / du_step)))
    du_exact = FOUR_PI / n_cols

    u_list, v_list = [], []
    for ri in range(n_rows):
        v_base = -v_lim + (ri + 0.5) * dv_exact
        u_off = 0.5 * du_exact if (ri & 1) else 0.0
        us = (np.arange(n_cols, dtype=np.float64) * du_exact + u_off)
        vs = np.full_like(us, v_base)
        us = (us + rng.uniform(-0.28 * du_exact, 0.28 * du_exact, us.shape)) % FOUR_PI
        vs = np.clip(vs + rng.uniform(-0.28 * dv_exact, 0.28 * dv_exact, vs.shape), -v_lim, v_lim)
        u_list.append(us)
        v_list.append(vs)

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    j = np.sqrt((MOBIUS_R_MM + v_all * np.cos(0.5 * u_all)) ** 2 + 0.25 * v_all * v_all)
    j_max = math.hypot(MOBIUS_R_MM + v_lim, 0.5 * v_lim)
    accept = rng.random(len(u_all)) < (j / j_max)
    u_acc = u_all[accept]
    v_acc = v_all[accept]
    if len(u_acc) < n_target:
        raise RuntimeError(f"Mobius UV sampler accepted only {len(u_acc)} < {n_target} roots!")
    perm = rng.permutation(len(u_acc))[:n_target]
    return u_acc[perm], v_acc[perm]


def _build_mobius_fibers(seed: int = 5109) -> dict[str, np.ndarray]:
    """Generate 17,200 fine optical filaments (mat 3) + 1,000 hero relays (mat 4) over [0, 4*pi)."""
    rng = np.random.default_rng(seed)
    v_lim = MOBIUS_W_MM - MOBIUS_PAD_MM  # 59.0 mm
    u, v = _generate_mobius_uv_blue_noise(N_TOTAL, v_lim, rng)

    cu, su = np.cos(u), np.sin(u)
    ch, sh = np.cos(0.5 * u), np.sin(0.5 * u)

    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_loc = np.stack([ch * cu, sh, ch * su], axis=1)
    n0_loc = np.stack([-sh * cu, ch, -sh * su], axis=1)
    tc_loc = np.stack([-su, np.zeros_like(su), cu], axis=1)

    # Exact surface normal & unit ribbon tangent on tilted Mobius strip.
    dS_du_loc = (MOBIUS_R_MM + v * ch)[:, None] * tc_loc + (0.5 * v)[:, None] * n0_loc
    t_loc = unit(dS_du_loc)
    n_exact_loc = unit((MOBIUS_R_MM + v * ch)[:, None] * n0_loc - (0.5 * v)[:, None] * tc_loc)

    # Root seated flush on flat +/-H top/bottom core faces (v in [-59, +59] inside flat [-60.5, +60.5]).
    roots_loc = c_pos + v[:, None] * w_loc + MOBIUS_H_MM * n0_loc
    roots = _tilt_points(roots_loc)
    n_face = unit(_tilt_dirs(n0_loc))
    n_surf = unit(_tilt_dirs(n_exact_loc))
    t_dir = unit(_tilt_dirs(t_loc))
    w_dir = unit(_tilt_dirs(w_loc))

    is_hero = np.zeros(N_TOTAL, dtype=bool)
    is_hero[N_FINE:] = True

    # Sculptural thickness profile: tall glowing spine tapering cleanly toward beveled edge rails.
    vn = v / v_lim
    edge_taper = 0.78 + 0.22 * (1.0 - vn * vn)
    wave_h = 0.08 * np.cos(u * 1.5) + 0.05 * np.sin(u * 3.0)
    h_fine = rng.uniform(46.0, 74.0, N_TOTAL) * (edge_taper + wave_h)
    h_hero = rng.uniform(68.0, 92.0, N_TOTAL) * (edge_taper + 0.6 * wave_h)
    heights = np.where(is_hero, h_hero, h_fine)

    w_mm = np.where(is_hero, rng.uniform(0.76, 1.02, N_TOTAL), rng.uniform(0.44, 0.68, N_TOTAL))
    age = np.where(is_hero, 0.85, 0.20)
    seeds = rng.random(N_TOTAL)

    # Static per-fiber reference vector W_i packed into (az=organs[:,8], twist=organs[:,10]) for culm.glsl.
    az = np.arctan2(w_dir[:, 2], w_dir[:, 0]).astype(np.float32)
    twist = np.clip(w_dir[:, 1], -0.999, 0.999).astype(np.float32)

    # Gentle resting fan along ribbon width & slight organic noise, strictly outward along n_face.
    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0
    curve = s_seg[None, :] ** 1.35
    fan_w = (0.12 * vn + rng.normal(0.0, 0.035, N_TOTAL))[:, None] * curve
    fan_t = rng.normal(0.0, 0.032, (N_TOTAL, 11)) * curve
    dirs = n_face[:, None, :] + fan_w[:, :, None] * w_dir[:, None, :] + fan_t[:, :, None] * t_dir[:, None, :]
    dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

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
    organs[:, 8] = az
    organs[:, 9] = -1001.0
    organs[:, 10] = twist
    organs[:, 11] = seeds.astype(np.float32)

    print(
        f"    Generated {N_FINE} fine + {N_HERO} hero Mobius optical filaments "
        f"(total={N_TOTAL}, pages=2, world R={MOBIUS_R_MM * SCALE:.2f}m, center y={MOBIUS_CENTER_Y_MM * SCALE:.2f}m)",
        flush=True,
    )
    return {
        "u": u,
        "v": v,
        "roots": roots,
        "n_face": n_face,
        "n_surf": n_surf,
        "t_dir": t_dir,
        "w_dir": w_dir,
        "base_dirs": dirs,
        "seg_lens": seg_lens,
        "r_mm": w_mm,
        "rest_paths": rest_paths.astype(np.float32),
        "organs_fine": organs[:N_FINE],
        "organs_hero": organs[N_FINE:],
        "phase": seeds * TWO_PI,
    }


def _ang_diff_4pi(u: np.ndarray, center: float) -> np.ndarray:
    return ((u - center + TWO_PI) % FOUR_PI) - TWO_PI


def _solve_mobius_frame(
    fib: dict, t_sec: float, u_nodes: np.ndarray, s_profile: np.ndarray
) -> tuple[np.ndarray, float, float, float, float]:
    """Vectorized float64 twin counter-propagating 4*pi wave & synaptic pulse solver."""
    u = fib["u"]
    v = fib["v"]
    roots = fib["roots"]
    n_face = fib["n_face"]
    t_dir = fib["t_dir"]
    w_dir = fib["w_dir"]
    dirs = fib["base_dirs"].copy()
    seg_lens = fib["seg_lens"]
    ph = fib["phase"]

    # 1. Twin molten amber-gold synaptic wavefronts marching forward around full 4*pi circuit.
    u_a1 = (t_sec * OMEGA_AMBER) % FOUR_PI
    u_a2 = (u_a1 + TWO_PI) % FOUR_PI
    da1 = _ang_diff_4pi(u, u_a1)
    da2 = _ang_diff_4pi(u, u_a2)
    env_a1 = np.exp(-((da1 / 0.62) ** 2))
    env_a2 = np.exp(-((da2 / 0.62) ** 2))

    bend_t = (0.54 * (env_a1 + env_a2))[:, None] * s_profile[None, :]
    prog_a1 = (0.68 - da1) / 1.36
    prog_a2 = (0.68 - da2) / 1.36
    pa1 = env_a1[:, None] * (0.42 + 1.08 * np.exp(-(((u_nodes[None, :] - prog_a1[:, None]) / 0.28) ** 2)))
    pa2 = env_a2[:, None] * (0.42 + 1.08 * np.exp(-(((u_nodes[None, :] - prog_a2[:, None]) / 0.28) ** 2)))
    pulse_amber = np.maximum(pa1, pa2)

    # 2. Twin counter-propagating cryo-cyan helical waves marching in reverse around 4*pi circuit.
    u_c1 = (-t_sec * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
    u_c2 = (u_c1 + TWO_PI) % FOUR_PI
    dc1 = _ang_diff_4pi(u, u_c1)
    dc2 = _ang_diff_4pi(u, u_c2)
    env_c1 = np.exp(-((dc1 / 0.56) ** 2))
    env_c2 = np.exp(-((dc2 / 0.56) ** 2))
    env_c = np.maximum(env_c1, env_c2)

    bend_w = (0.42 * env_c * np.sin(v * 0.045 + u * 1.5 - t_sec * 3.2))[:, None] * s_profile[None, :]
    bend_t -= (0.28 * env_c)[:, None] * s_profile[None, :]
    u_climb = 0.5 + 0.5 * np.cos(u_nodes[None, :] * 4.4 - t_sec * 5.2 + u[:, None] * 2.0)
    pulse_cyan = env_c[:, None] * (0.42 + 1.02 * u_climb)

    # 3. Subtle dark-state harmonic breath so unlit titanium-carbon arcs stay organic & alive.
    breath_t = (0.06 * np.sin(1.4 * t_sec + u * 2.0 + ph))[:, None] * s_profile[None, :]
    breath_w = (0.045 * np.cos(1.1 * t_sec + u * 3.0 + v * 0.04 + ph))[:, None] * s_profile[None, :]

    dirs += (bend_t + breath_t)[:, :, None] * t_dir[:, None, :]
    dirs += (bend_w + breath_w)[:, :, None] * w_dir[:, None, :]

    # Signed interference signal carried straight into Hermite-interpolated origin.w.
    pulse_signed = np.clip(pulse_amber - pulse_cyan, -1.65, 1.65)

    # Normalize and enforce strict outward clearance above flat core face: dot(d_unit, n_face) >= 0.56.
    norms = np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))
    d_unit = dirs / norms
    dot_n = np.sum(d_unit * n_face[:, None, :], axis=2)
    min_dot = 0.56
    need_lift = dot_n < min_dot
    if np.any(need_lift):
        tang_part = d_unit - dot_n[:, :, None] * n_face[:, None, :]
        t_norm = np.maximum(1.0e-12, np.linalg.norm(tang_part, axis=2, keepdims=True))
        target_t = math.sqrt(1.0 - min_dot * min_dot)
        lifted = min_dot * n_face[:, None, :] + target_t * (tang_part / t_norm)
        d_unit = np.where(need_lift[:, :, None], lifted, d_unit)
        d_unit /= np.maximum(1.0e-12, np.linalg.norm(d_unit, axis=2, keepdims=True))

    pos = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum(d_unit * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    # Height above core flat face along n_face (strictly >= 0 everywhere).
    core_h = np.sum((pos[:, 1:, :] - roots[:, None, :]) * n_face[:, None, :], axis=2)
    max_core_pen = float(max(0.0, np.max(-core_h)))
    min_y_mm = float(np.min(pos[:, :, 1]))
    max_floor_pen = float(max(0.0, -min_y_mm))

    xyzt = np.empty((N_TOTAL, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = pulse_signed.astype(np.float32)
    return xyzt, max_arc_err, max_core_pen, max_floor_pen, min_y_mm


def bake_mobius_assets(force: bool = False, lookdev: bool = False) -> tuple[Path, Path, Path, Path, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "mobius_field.bin"
    nodes_path = CACHE_DIR / ("mobius_field_lookdev.nodes" if lookdev else "mobius_field.nodes")
    hdri_path = DEFAULT_HDRI
    meta_path = CACHE_DIR / ("mobius_meta_lookdev.json" if lookdev else "mobius_meta.json")
    tex_dir = generate_floor_pbr(TEX_DIR, force=force)

    if not force and bin_path.is_file() and nodes_path.is_file() and hdri_path.is_file() and meta_path.is_file():
        print(f"[cache] Reusing cached {bin_path.name}, {nodes_path.name} & {hdri_path.name}", flush=True)
        return bin_path, nodes_path, hdri_path, tex_dir, json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[1/3] Generating dark gallery studio HDRI (mobius_studio_2k.hdr)...", flush=True)
    generate_mobius_hdri(hdri_path, width=1024, height=512)

    print("[2/3] Building honed-basalt floor, watertight Mobius core, levitation ring & 18,200 filaments...", flush=True)
    floor_mesh = _build_gallery_floor()
    core_mesh = _build_mobius_core(n_u=320)
    ring_mesh = _build_levitation_ring()
    metal_mesh = _merge_meshes(core_mesh, ring_mesh)
    fib = _build_mobius_fibers(seed=5109)
    if N_TOTAL * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total vertices {N_TOTAL * 12} exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(
            f, 2, floor_mesh["positions_mm"], floor_mesh["normals"], floor_mesh["tangents"],
            floor_mesh["colors"], floor_mesh["indices"], SCALE, ORIGIN,
        )
        _write_chunk(
            f, 5, metal_mesh["positions_mm"], metal_mesh["normals"], metal_mesh["tangents"],
            metal_mesh["colors"], metal_mesh["indices"], SCALE, ORIGIN,
        )
        _write_grass_chunks(f, 3, fib["rest_paths"], fib["organs_fine"], SCALE, ORIGIN)
        _write_grass_chunks(f, 4, fib["rest_paths"], fib["organs_hero"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"fibers={N_TOTAL}, pages=2) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    total_frames = 1 if lookdev else (NUM_SHOTS * SHOT_FRAMES)
    print(f"[3/3] Baking {total_frames} vectorized 4*pi Mobius wave & pulse frame(s)...", flush=True)
    t1 = time.perf_counter()
    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.28
    worst_arc = 0.0
    worst_core = 0.0
    worst_floor = 0.0
    min_y_all = 1.0e9
    shot_starts = {s: (0 if lookdev else i * SHOT_FRAMES) for i, s in enumerate(SHOT_ORDER)}

    with nodes_path.open("wb") as nf:
        for f_idx in range(total_frames):
            t_sec = f_idx / FPS
            xyzt, arc_err, core_pen, floor_pen, min_y = _solve_mobius_frame(fib, t_sec, u_nodes, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_core = max(worst_core, core_pen)
            worst_floor = max(worst_floor, floor_pen)
            min_y_all = min(min_y_all, min_y)
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if total_frames > 1 and (f_idx == 0 or (f_idx + 1) % 90 == 0 or f_idx == total_frames - 1):
                print(
                    f"    [bake f={f_idx:3d}/{total_frames}] t={t_sec:.2f}s arc_err={worst_arc:.2e} "
                    f"core_pen={worst_core:.3f}mm floor_pen={worst_floor:.3f}mm min_y={min_y_all:.1f}mm",
                    flush=True,
                )

    print(
        f"    Baked {total_frames} frame(s) in {time.perf_counter() - t1:.2f}s | "
        f"arc_err={worst_arc:.2e}, core_pen={worst_core:.3f}mm, floor_pen={worst_floor:.3f}mm, min_tip_y={min_y_all:.1f}mm",
        flush=True,
    )
    if not np.isfinite(worst_arc) or worst_arc > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: {worst_arc}")
    if worst_core >= 0.01:
        raise RuntimeError(f"Mobius core penetration violation: {worst_core:.3f} mm")
    if worst_floor >= 0.01 or min_y_all < 50.0:
        raise RuntimeError(f"Floor clearance violation: min_y={min_y_all:.1f}mm pen={worst_floor:.3f}mm")

    meta = {
        "total_frames": total_frames,
        "shot_starts": shot_starts,
        "shot_frames": SHOT_FRAMES,
        "fps": FPS,
        "total_fibers": N_TOTAL,
        "fine_fibers": N_FINE,
        "hero_relays": N_HERO,
        "max_arc_length_rel_err": worst_arc,
        "worst_core_pen_mm": worst_core,
        "worst_floor_pen_mm": worst_floor,
        "min_y_mm": min_y_all,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tex_dir, meta


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    # Pure dark studio hall (sunInt=0) letting rim spotlights, HDRI strips & 4*pi fiber pulses own every pixel.
    if shot_name == "mobius_reveal":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2750.0, 0.0, 0.46)
    if shot_name == "twist_archway":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2550.0, 0.0, 0.36)
    if shot_name == "optic_macro_twist":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 2400.0, 0.0, 0.28)
    if shot_name == "floor_reflection_orbit":
        return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 3100.0, 0.0, 0.54)
    return (0.30, 0.85, 0.42, 0.0, 1.0, 1.0, 1.0, 3150.0, 0.0, 0.56)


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


def _camera_for_frame(
    shot_name: str, u: float, t_sec: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    s = smooth01(u)
    if shot_name == "mobius_reveal":
        # Wide 3/4 establishing glide with clean obsidian margins around the entire glowing Mobius halo.
        ang = -0.92 + 0.48 * s
        rad = 6.95 - 0.60 * s
        pos = (ORIGIN_X + rad * math.sin(ang), 2.85 + 0.30 * s, rad * math.cos(ang))
        tgt = (ORIGIN_X, 2.30, 0.0)
        return pos, tgt, 30.0, 3.2, math.dist(pos, tgt) * 0.96

    if shot_name == "twist_archway":
        # Dramatic glide framing the vertical 90-degree twist neck around u ~ pi where fibers fan horizontally.
        ang = -1.78 + 0.62 * s
        rad = 4.95 - 0.45 * s
        pos = (ORIGIN_X + rad * math.cos(ang), 2.35 + 0.25 * s, rad * math.sin(ang))
        tgt = _mobius_world_pt(math.pi * 0.92, 0.0)
        return pos, tgt, 36.0, 2.8, math.dist(pos, tgt) * 0.94

    if shot_name == "optic_macro_twist":
        # Intimate 55mm macro skimming along the glowing outer titanium bevel & lit amber/cyan micro-lens tips.
        u_focus = -0.06 * math.pi + 0.42 * s
        tgt = _mobius_world_pt(u_focus, 28.0)
        wn = _mobius_world_dir(u_focus, "normal")
        ww = _mobius_world_dir(u_focus, "width")
        wt = _mobius_world_dir(u_focus, "tangent")
        dist_w, dist_n, dist_t = 1.65, 0.92, -0.82
        pos = (
            tgt[0] + dist_w * ww[0] + dist_n * wn[0] + dist_t * wt[0],
            tgt[1] + dist_w * ww[1] + dist_n * wn[1] + dist_t * wt[1],
            tgt[2] + dist_w * ww[2] + dist_n * wn[2] + dist_t * wt[2],
        )
        return pos, tgt, 55.0, 2.8, math.dist(pos, tgt) * 0.96

    if shot_name == "floor_reflection_orbit":
        # Low diagonal 3/4 glide revealing BOTH the glowing Mobius opening and its floor reflection & ring.
        ang = -2.35 + 0.48 * s
        rad = 7.45 - 0.60 * s
        pos = (ORIGIN_X + rad * math.sin(ang), 1.05 - 0.16 * s, rad * math.cos(ang))
        tgt = (ORIGIN_X, 1.55, 0.0)
        return pos, tgt, 26.0, 3.2, math.dist(pos, tgt) * 0.94

    # zenith_infinity: sweeping 24mm crane pullback framing the complete infinity circuit in obsidian space.
    ang = -2.35 + 0.70 * s
    rad = 5.45 + 1.55 * s
    pos = (ORIGIN_X + rad * math.cos(ang), 4.75 + 1.50 * s, rad * math.sin(ang))
    tgt = (ORIGIN_X, 2.30, 0.0)
    return pos, tgt, 24.0, 4.0, math.dist(pos, tgt) * 0.95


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
    bin_path, nodes_path, hdri_path, tex_dir, meta = bake_mobius_assets(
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
        pos, tgt, focal, fstop, focus = _camera_for_frame("mobius_reveal", 0.50, 0.0)
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} 0 0.0 0.150 0.3500 0.8500 0.3800 65000.0 1.000 1.000 1.000 3200.0 0.00"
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
        cv2.imwrite(str(sub_dir / "clay_mobius.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_mobius", clay_bgr))
        make_contact_sheet(tiles, sub_dir / "lookdev_sheet.jpg", cols=3)
        print(f"Saved lookdev stills + sheet to {sub_dir}", flush=True)
        return 0

    mp4_path = OUT_DIR / "cybr_grass_mobius_rt_rr_showcase.mp4"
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

    clay_jpg = OUT_DIR / "hero_06_clay_mobius.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"]["mobius_reveal"] + hero_targets["mobius_reveal"]
    pos, tgt, focal, fstop, focus = _camera_for_frame(
        "mobius_reveal", hero_targets["mobius_reveal"] / max(1, SHOT_FRAMES - 1), f_clay / FPS
    )
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 0.150 0.3500 0.8500 0.3800 65000.0 1.000 1.000 1.000 3200.0 0.00"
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
    hero_tiles.append(("06 clay_mobius", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_mobius_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
