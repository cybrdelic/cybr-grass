"""1080p 24 fps Photoreal Underwater Coral Reef & Sea Anemone Showcase.

Engineered from real underwater photographs (Heteractis magnifica, Entacmaea
quadricolor morphs, Anemonia viridis) and CybrVybe Engine's physically based
2-ray Bernoulli-stratified Random-Walk SSS + Beer-Lambert water optics:
  - 6 strictly non-overlapping anemones (~1,940 pages=15 tentacles, 36x30
    silky closed-dome tubes) exported into dedicated per-species SSS materials
  - Overhanging billowing H. magnifica canopies wrapping over plump fleshy
    carmine/magenta columns; mixed-size/morph BTAs nestled inside rocky
    crevices with zero bare flat disc floors
  - Continuous dual-resolution encrusted karst coral-reef drop-off wall with
    terraced Montipora plates, branching Acropora staghorn thickets, pitted
    Porites boulder heads, and calcareous ivory sand pockets
  - Per-frame float64 PBD collision + analytical column SDF + rock clearance +
    exact forward arc-length solver (0 cross overlaps, <0.5% deep overlaps)
  - Luminous sunlit tropical reef HDRI, soft overhead skylight + dual warm
    underwater dive strobes + SSS backlight

Usage:
    python examples/08_abyssal_cilia_anemones.py --mode scout --bounces 3
    python examples/08_abyssal_cilia_anemones.py --mode master --bounces 3
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from cybr_grass import (
    SiteData,
    build_soil_mesh,
    generate_soil_bed,
    pack_cybrvybe_nodes,
    sample_grid,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _write_chunk, _write_grass_chunks

SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
HALF_EXTENT_MM = 720.0
GRID_N = 385
PREROLL_PER_SHOT = 6
FPS = 24
SHOT_FRAMES = 72
NUM_SHOTS = 5

ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
OUT_DIR = ROOT / "out" / "abyssal_kino"
CACHE_DIR = OUT_DIR / "cache"
DEFAULT_HDRI = CACHE_DIR / "ocean_water_2k.hdr"

SHOT_ORDER = (
    "magnifica_dropoff",
    "bta_emerald_macro",
    "bta_crimson_nook",
    "bta_golden_macro",
    "coral_reef_wide",
)

# Plump bulbous H. magnifica column profile curving softly inward into pillowy lobes (skirt buried -0.72*H).
COL_PROFILE_MAG = np.array(
    [
        (0.000, -0.72, 0.00, 18.00),
        (0.920, -0.72, 0.00, 18.01),
        (1.020, -0.05, 0.08, 18.07),
        (1.100,  0.12, 0.18, 18.16),
        (1.135,  0.30, 0.30, 18.28),
        (1.120,  0.48, 0.44, 18.42),
        (1.075,  0.66, 0.62, 18.58),
        (1.030,  0.82, 0.80, 18.74),
        (1.015,  0.94, 0.94, 18.85),
        (0.990,  1.01, 1.00, 18.92),
        (0.920,  1.03, 0.98, 18.96),
        (0.815,  1.01, 0.88, 19.92),
        (0.660,  0.97, 0.68, 19.72),
        (0.490,  0.93, 0.46, 19.52),
        (0.320,  0.89, 0.28, 19.32),
        (0.155,  0.86, 0.12, 19.15),
        (0.000,  0.84, 0.00, 19.00),
    ],
    dtype=np.float64,
)

# Compact low buried BTA basal plug fully concealed inside rocky crevices (no exposed saucer rim).
COL_PROFILE_BTA = np.array(
    [
        (0.000, -0.70, 0.00, 18.00),
        (0.860, -0.70, 0.00, 18.01),
        (0.930,  0.00, 0.10, 18.08),
        (0.960,  0.18, 0.20, 18.20),
        (0.975,  0.38, 0.34, 18.36),
        (0.965,  0.56, 0.50, 18.52),
        (0.945,  0.72, 0.66, 18.68),
        (0.930,  0.84, 0.80, 18.80),
        (0.905,  0.93, 0.90, 18.89),
        (0.865,  0.99, 0.96, 18.95),
        (0.790,  1.00, 0.92, 19.95),
        (0.650,  0.96, 0.72, 19.74),
        (0.480,  0.92, 0.50, 19.52),
        (0.310,  0.88, 0.30, 19.32),
        (0.145,  0.86, 0.12, 19.15),
        (0.000,  0.84, 0.00, 19.00),
    ],
    dtype=np.float64,
)


def _sdf_for_kind(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prof = COL_PROFILE_MAG if kind == "magnifica" else COL_PROFILE_BTA
    end = 11 if kind == "magnifica" else 10
    return prof[2:end, 1], prof[2:end, 0], prof[2:end, 2]


@dataclass
class AnemoneSpec:
    name: str
    kind: str  # "magnifica" | "bubbletip" | "snakelocks"
    mat_id: int
    x_mm: float
    y_mm: float
    z_mm: float
    radius_mm: float
    height_mm: float
    tilt_x_rad: float
    tilt_z_rad: float
    yaw_rad: float
    col_rgb: tuple[float, float, float]
    tent_rgb: tuple[float, float, float]
    n_tentacles: int
    n_lobes: int
    lobe_amp: float
    lobe_phase: float
    morph: float
    canopy_r_mm: float
    phase: float

    def basis(self) -> np.ndarray:
        cx, sx = math.cos(self.tilt_x_rad), math.sin(self.tilt_x_rad)
        cz, sz = math.cos(self.tilt_z_rad), math.sin(self.tilt_z_rad)
        cy, sy = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        return rx @ rz @ ry


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def world_pt(x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float, float]:
    return (ORIGIN_X + SCALE * x_mm, SCALE * y_mm, SCALE * z_mm)


def bta_radius_exact(u: np.ndarray | float, morph: float) -> np.ndarray | float:
    """Exact Python mirror of shaders/culm.glsl:btaRadius."""
    bulb_pos = 0.84 + (0.56 - 0.84) * morph
    bulb_sigma = 0.28 + (0.155 - 0.28) * morph
    bulb = np.exp(-(((u - bulb_pos) / bulb_sigma) ** 2))
    neck = morph * np.exp(-(((u - 0.80) / 0.072) ** 2))
    knob = morph * np.exp(-(((u - 1.0) / 0.098) ** 2))
    return (0.54 + (0.50 - 0.54) * u) + 1.16 * bulb - 0.36 * neck + 0.42 * knob


def generate_ocean_hdri(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Generate a luminous sunlit tropical diving-water HDRI with Snell's window & sunbeams."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    elev_deg = 90.0 - 180.0 * v[:, None]
    az = (u[None, :] * 2.0 * math.pi).astype(np.float32)

    ripple = (
        0.55
        + 0.25 * np.sin(az * 7.0 + elev_deg * 0.22)
        + 0.20 * np.cos(az * 13.0 - elev_deg * 0.30)
    )

    abyss_col = np.array([0.004, 0.042, 0.165], dtype=np.float32)
    dive_blue = np.array([0.018, 0.190, 0.540], dtype=np.float32)
    turquoise = np.array([0.068, 0.480, 0.880], dtype=np.float32)
    snell_col = np.array([0.62, 1.65, 2.25], dtype=np.float32)

    t_low = np.clip((elev_deg + 58.0) / 46.0, 0.0, 1.0)[..., None]
    t_mid = np.clip((elev_deg + 14.0) / 48.0, 0.0, 1.0)[..., None]
    t_snell = np.clip((elev_deg - 38.0) / 26.0, 0.0, 1.0)[..., None]
    t_snell = t_snell * t_snell * (3.0 - 2.0 * t_snell)

    col_lower = abyss_col + (t_low ** 1.05) * (dive_blue - abyss_col)
    col_mid = dive_blue + (t_mid ** 1.08) * (turquoise - dive_blue)
    rgb = np.where(elev_deg[..., None] < -14.0, col_lower, col_mid)

    # Diagonal sunlit crepuscular sunbeams descending cleanly across the reef drop-off.
    s_rise = np.clip((elev_deg + 12.0) / 36.0, 0.0, 1.0)
    s_rise = s_rise * s_rise * (3.0 - 2.0 * s_rise)
    s_fall = np.clip((elev_deg - 46.0) / 22.0, 0.0, 1.0)
    s_fall = 1.0 - s_fall * s_fall * (3.0 - 2.0 * s_fall)
    shaft = ((0.5 + 0.5 * np.sin(az * 7.0 + elev_deg * 0.14)) ** 3.8) * s_rise * s_fall
    rgb = rgb + shaft[..., None] * np.array([0.11, 0.42, 0.64], dtype=np.float32)

    snell_rgb = snell_col[None, None, :] * (0.85 + 0.28 * ripple[..., None])
    rgb = rgb * (1.0 - t_snell) + snell_rgb * t_snell

    bgr = rgb[:, :, ::-1].astype(np.float32)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


def _write_mesh_chunk_uv(
    f,
    material: int,
    pos_mm: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    tangents: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
) -> None:
    n = len(pos_mm)
    v = np.ones((n, 16), dtype=np.float32)
    v[:, :3] = pos_mm.astype(np.float32) * np.float32(SCALE) + ORIGIN
    v[:, 3] = uvs[:, 0].astype(np.float32)
    v[:, 4:7] = unit(normals)
    v[:, 7] = uvs[:, 1].astype(np.float32)
    v[:, 8:11] = unit(tangents)
    v[:, 11] = 1.0
    v[:, 12:15] = np.clip(colors.astype(np.float32), 0.0, 1.0)
    v[:, 15] = 1.0
    idx = np.asarray(indices, dtype=np.uint32)
    f.write(_CHUNK_HEADER.pack(int(material), n, idx.size))
    v.astype("<f4").tofile(f)
    idx.tofile(f)


def _merge_meshes(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    pos_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], []
    v_off = 0
    for p in parts:
        if len(p["positions_mm"]) == 0:
            continue
        pos_l.append(p["positions_mm"])
        nrm_l.append(p["normals"])
        tan_l.append(p["tangents"])
        col_l.append(p["colors"])
        idx_l.append(p["indices"] + v_off)
        v_off += len(p["positions_mm"])
    if not pos_l:
        z3 = np.empty((0, 3), dtype=np.float32)
        return {"positions_mm": z3, "normals": z3, "tangents": z3, "colors": z3, "indices": np.empty(0, dtype=np.uint32)}
    return {
        "positions_mm": np.concatenate(pos_l, axis=0),
        "normals": np.concatenate(nrm_l, axis=0),
        "tangents": np.concatenate(tan_l, axis=0),
        "colors": np.concatenate(col_l, axis=0),
        "indices": np.concatenate(idx_l, axis=0),
    }


def _layout_defs() -> list[dict]:
    """Fixed positions & geometry for 6 strictly non-overlapping anemones (separate SSS material IDs)."""
    return [
        # Hero H. magnifica #1 (magnifica2.jpg): golden-ochre overhanging canopy over glowing carmine column.
        dict(
            name="mag1", kind="magnifica", mat_id=3, x=-85.0, z=-70.0, r=58.0, h=42.0,
            tilt=(16.0, 14.0), col_rgb=(0.94, 0.06, 0.14), tent_rgb=(0.76, 0.56, 0.24),
            n_tent=800, n_lobes=6, lobe_amp=0.26, morph=0.0, canopy_r=126.0,
        ),
        # Companion H. magnifica #2 (magnifica.jpg): muted sage-cream overhang over vibrant rose-magenta column.
        dict(
            name="mag2", kind="magnifica", mat_id=4, x=260.0, z=-90.0, r=54.0, h=38.0,
            tilt=(10.0, -14.0), col_rgb=(0.95, 0.10, 0.36), tent_rgb=(0.36, 0.42, 0.32),
            n_tent=640, n_lobes=6, lobe_amp=0.24, morph=0.0, canopy_r=118.0,
        ),
        # Emerald-Tip ampulla BTA (bta_bulb.jpg): mixed-size/morph cluster deeply nestled in rocky crevice.
        dict(
            name="bta_em", kind="bubbletip", mat_id=6, x=-170.0, z=235.0, r=46.0, h=20.0,
            tilt=(4.0, 2.0), col_rgb=(0.24, 0.11, 0.13), tent_rgb=(0.20, 0.72, 0.24),
            n_tent=140, n_lobes=5, lobe_amp=0.14, morph=0.88, canopy_r=82.0,
        ),
        # Golden-Olive striated BTA (bta1.jpg): plump mixed-size cushions with rose tips.
        dict(
            name="bta_gold", kind="bubbletip", mat_id=8, x=55.0, z=265.0, r=45.0, h=20.0,
            tilt=(3.0, -2.0), col_rgb=(0.28, 0.16, 0.08), tent_rgb=(0.74, 0.58, 0.28),
            n_tent=130, n_lobes=5, lobe_amp=0.14, morph=0.86, canopy_r=80.0,
        ),
        # Rose-Crimson globe BTA (bta_red.jpg): tightly domed ruby pillows nestled in sand-dusted crevice.
        dict(
            name="bta_red", kind="bubbletip", mat_id=7, x=265.0, z=220.0, r=45.0, h=19.0,
            tilt=(2.0, -1.0), col_rgb=(0.36, 0.04, 0.05), tent_rgb=(0.94, 0.06, 0.07),
            n_tent=70, n_lobes=4, lobe_amp=0.12, morph=0.18, canopy_r=72.0,
        ),
        # Anemonia viridis snakelocks (snakelocks.jpg) on sunlit western karst ridge.
        dict(
            name="snk", kind="snakelocks", mat_id=9, x=-360.0, z=40.0, r=34.0, h=18.0,
            tilt=(14.0, 16.0), col_rgb=(0.18, 0.22, 0.16), tent_rgb=(0.22, 0.28, 0.18),
            n_tent=160, n_lobes=4, lobe_amp=0.14, morph=0.0, canopy_r=94.0,
        ),
    ]


def _make_sphere_mesh(n_lat: int, n_lon: int) -> tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(0.0, math.pi, n_lat, dtype=np.float64)
    lon = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False, dtype=np.float64)
    slat, clat = np.sin(lat)[:, None], np.cos(lat)[:, None]
    slon, clon = np.sin(lon)[None, :], np.cos(lon)[None, :]
    pts = np.stack([slat * clon, np.broadcast_to(clat, (n_lat, n_lon)), slat * slon], axis=-1).reshape(-1, 3)
    tris: list[int] = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = i * n_lon + j, (i + 1) * n_lon + j
            c, d = i * n_lon + jn, (i + 1) * n_lon + jn
            if i > 0:
                tris.extend([a, c, b])
            if i < n_lat - 2:
                tris.extend([c, d, b])
    return pts, np.asarray(tris, dtype=np.uint32)


def _clear_of_anemones(x: float, z: float, defs: list[dict], mult: float = 1.48) -> bool:
    return all((x - d["x"]) ** 2 + (z - d["z"]) ** 2 >= (mult * d["r"]) ** 2 for d in defs)


def _build_outer_dropoff_wall(inner_ground: np.ndarray, seed: int = 9103) -> dict[str, np.ndarray]:
    """Build a continuous receding karst reef wall & slope (-2400..+2400 mm) so the reef never floats."""
    n = 161
    outer_half = 2400.0
    coords = np.linspace(-outer_half, outer_half, n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)

    # Steep natural coral-reef wall plunging down on left (-X) and rear (-Z) into cobalt abyss.
    crest = 152.0 * np.exp(-(((xx - 90.0) / 560.0) ** 2 + ((zz - 80.0) / 540.0) ** 2))
    t_left = np.clip((-220.0 - xx) / 1450.0, 0.0, 1.0)
    t_rear = np.clip((-180.0 - zz) / 1500.0, 0.0, 1.0)
    wall_drop = -1080.0 * np.maximum(t_left ** 1.18, t_rear ** 1.24)
    # Distant flanking coral buttresses framing the deep blue water corridor.
    butt1 = 220.0 * np.exp(-(((xx + 1080.0) / 480.0) ** 2 + ((zz + 780.0) / 620.0) ** 2))
    butt2 = 190.0 * np.exp(-(((xx - 1150.0) / 520.0) ** 2 + ((zz + 1150.0) / 460.0) ** 2))
    ridge1 = 1.0 - np.abs(np.sin(xx * 0.0055 + 0.6 * np.cos(zz * 0.0048)))
    ridge2 = 1.0 - np.abs(np.cos(zz * 0.011 - xx * 0.009))
    crag = (48.0 * (ridge1 ** 1.4) + 22.0 * (ridge2 ** 1.5) + 12.0 * np.sin(xx * 0.022 + zz * 0.019)).astype(np.float32)

    yy = (crest + wall_drop + butt1 + butt2 + crag - 38.0).astype(np.float32)
    # Seamlessly blend inner border under hero shelf edge (-4 mm tuck) so zero sky seam ever shows.
    d_inner = np.maximum(np.abs(xx), np.abs(zz))
    blend = np.clip((d_inner - (HALF_EXTENT_MM - 60.0)) / 240.0, 0.0, 1.0)
    inner_edge = sample_grid(
        inner_ground,
        np.clip(xx, -HALF_EXTENT_MM, HALF_EXTENT_MM),
        np.clip(zz, -HALF_EXTENT_MM, HALF_EXTENT_MM),
        HALF_EXTENT_MM,
    ).astype(np.float32)
    yy = inner_edge * (1.0 - blend) + yy * blend - (6.0 * (1.0 - blend))

    pos = np.stack([xx, yy, zz], axis=-1)
    dx = np.gradient(pos, axis=1)
    dz = np.gradient(pos, axis=0)
    nrm = unit(np.cross(dz, dx).reshape(-1, 3))
    tan = unit(dx.reshape(-1, 3))
    col = np.full((n * n, 3), [0.16, 0.14, 0.11], dtype=np.float32)

    # Skip quads completely buried inside the hero shelf (keep 1-ring overlap for watertightness).
    j_idx = np.arange(n - 1, dtype=np.uint32)[:, None]
    i_idx = np.arange(n - 1, dtype=np.uint32)[None, :]
    cx_q = 0.5 * (xx[:-1, :-1] + xx[1:, 1:])
    cz_q = 0.5 * (zz[:-1, :-1] + zz[1:, 1:])
    keep = (np.abs(cx_q) > HALF_EXTENT_MM - 75.0) | (np.abs(cz_q) > HALF_EXTENT_MM - 75.0)
    a = j_idx * n + i_idx
    b = (j_idx + 1) * n + i_idx
    c = j_idx * n + (i_idx + 1)
    d = (j_idx + 1) * n + (i_idx + 1)
    tris = np.stack([a, b, c, c, b, d], axis=-1)[keep].reshape(-1)
    return {
        "positions_mm": pos.reshape(-1, 3).astype(np.float32),
        "normals": nrm.astype(np.float32),
        "tangents": tan.astype(np.float32),
        "colors": col,
        "indices": tris,
    }


def _build_acropora_thickets(ground: np.ndarray, defs: list[dict], seed: int = 9411) -> dict[str, np.ndarray]:
    """Build tapered branching Acropora staghorn coral thickets along the karst ridge & drop-off."""
    rng = np.random.default_rng(seed)
    n_sides = 8
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False, dtype=np.float64)
    ca, sa = np.cos(angles), np.sin(angles)

    parts: list[dict[str, np.ndarray]] = []
    palette = [
        (0.58, 0.44, 0.28),  # warm tan staghorn
        (0.68, 0.42, 0.30),  # peach-rose acropora
        (0.46, 0.52, 0.30),  # reef olive staghorn
        (0.58, 0.36, 0.48),  # mauve-violet branching tip
    ]

    def add_tube(p0: np.ndarray, d_vec: np.ndarray, length: float, r0: float, r1: float, rgb: np.ndarray) -> np.ndarray:
        u = d_vec / max(1.0e-8, float(np.linalg.norm(d_vec)))
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(u, ref)
        t1 /= max(1.0e-8, float(np.linalg.norm(t1)))
        t2 = np.cross(u, t1)
        rings = 7
        verts = []
        nrms = []
        for ri in range(rings):
            s = ri / (rings - 1)
            center = p0 + u * (length * s)
            rad = max(0.45, r0 * (1.0 - s) + r1 * s)
            curve = 0.08 * length * math.sin(s * math.pi) * t1
            if ri == rings - 1:
                rad = r1 * 0.55
            for k in range(n_sides):
                radial = ca[k] * t1 + sa[k] * t2
                verts.append(center + curve + radial * rad)
                nrms.append(radial * 0.86 + u * (0.50 if ri == rings - 1 else 0.04))
        verts.append(p0 + u * (length + r1 * 0.48))
        nrms.append(u)
        apex_i = rings * n_sides
        tris = []
        for ri in range(rings - 1):
            for k in range(n_sides):
                kn = (k + 1) % n_sides
                a, b = ri * n_sides + k, (ri + 1) * n_sides + k
                c, d = ri * n_sides + kn, (ri + 1) * n_sides + kn
                tris.extend([a, c, b, c, d, b])
        last_base = (rings - 1) * n_sides
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            tris.extend([last_base + k, last_base + kn, apex_i])
        nrm_arr = unit(np.asarray(nrms, dtype=np.float32))
        tan_arr = unit(np.broadcast_to(t1.astype(np.float32)[None, :], (len(verts), 3)).copy())
        col_arr = np.empty((len(verts), 3), dtype=np.float32)
        for ri in range(rings):
            s = ri / (rings - 1)
            col_arr[ri * n_sides : (ri + 1) * n_sides] = np.clip(rgb * (0.78 + 0.42 * s), 0.06, 0.92)
        col_arr[apex_i] = np.clip(rgb * 1.25 + np.array([0.12, 0.10, 0.08]), 0.10, 0.96)
        parts.append({
            "positions_mm": np.asarray(verts, dtype=np.float32),
            "normals": nrm_arr,
            "tangents": tan_arr,
            "colors": col_arr,
            "indices": np.asarray(tris, dtype=np.uint32),
        })
        return p0 + u * (length * 0.92)

    placed = 0
    for _ in range(280):
        if placed >= 34:
            break
        cx = float(rng.uniform(-580.0, 560.0))
        cz = float(rng.uniform(-500.0, 480.0))
        if not _clear_of_anemones(cx, cz, defs, mult=1.72):
            continue
        yg = float(sample_grid(ground, cx, cz, HALF_EXTENT_MM))
        base_col = np.asarray(palette[placed % len(palette)], dtype=np.float32) * float(rng.uniform(0.85, 1.12))
        n_stems = int(rng.integers(3, 6))
        for _st in range(n_stems):
            ang = float(rng.uniform(0.0, 6.283))
            tilt = float(rng.uniform(0.28, 0.72))
            d0 = np.array([math.cos(ang) * math.sin(tilt), math.cos(tilt), math.sin(ang) * math.sin(tilt)])
            p0 = np.array([cx + rng.uniform(-6.0, 6.0), yg - 4.0, cz + rng.uniform(-6.0, 6.0)])
            l0 = float(rng.uniform(32.0, 58.0))
            r0 = float(rng.uniform(3.8, 6.2))
            tip = add_tube(p0, d0, l0, r0, r0 * 0.68, base_col)
            for _br in range(int(rng.integers(2, 4))):
                b_ang = ang + float(rng.uniform(-1.35, 1.35))
                b_tilt = float(rng.uniform(0.22, 0.85))
                db = np.array([math.cos(b_ang) * math.sin(b_tilt), math.cos(b_tilt), math.sin(b_ang) * math.sin(b_tilt)])
                lb = l0 * float(rng.uniform(0.45, 0.72))
                rb = r0 * 0.64
                add_tube(tip, db, lb, rb, rb * 0.56, base_col * 1.08)
        placed += 1
    return _merge_meshes(parts)


def _build_montipora_plates(ground: np.ndarray, defs: list[dict], seed: int = 9517) -> dict[str, np.ndarray]:
    """Build closed watertight ruffled Montipora plate corals (no center holes!) clearing all anemones."""
    rng = np.random.default_rng(seed)
    n_r, n_th = 6, 36
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
    rr_f = np.linspace(0.08, 1.0, n_r, dtype=np.float64)
    parts: list[dict[str, np.ndarray]] = []
    palette = [
        (0.48, 0.29, 0.22),  # terracotta plate
        (0.32, 0.42, 0.26),  # olive whorl coral
        (0.48, 0.30, 0.44),  # dusty plum montipora
        (0.56, 0.48, 0.34),  # warm mustard shelf
    ]

    placed = 0
    for _ in range(320):
        if placed >= 18:
            break
        cx = float(rng.uniform(-620.0, 560.0))
        cz = float(rng.uniform(-520.0, 440.0))
        if not _clear_of_anemones(cx, cz, defs, mult=2.45):
            continue
        yg = float(sample_grid(ground, cx, cz, HALF_EXTENT_MM))
        rad = float(rng.uniform(42.0, 78.0))
        thick = float(rng.uniform(4.2, 6.2))
        ruff_ph = float(rng.uniform(0.0, 6.283))
        n_wave = int(rng.integers(4, 7))
        base_col = np.asarray(palette[placed % len(palette)], dtype=np.float32)

        top_v, bot_v = [], []
        top_n, bot_n = [], []
        for ri, rf in enumerate(rr_f):
            for k, ang in enumerate(th):
                lobe = 1.0 + 0.10 * rf * math.sin(n_wave * ang + ruff_ph)
                r_cur = rad * rf * lobe
                y_cup = 0.15 * rad * (rf ** 1.6) + 0.05 * rad * (rf ** 1.4) * math.cos((n_wave + 1) * ang + ruff_ph)
                px, pz = cx + r_cur * math.cos(ang), cz + r_cur * math.sin(ang)
                top_v.append([px, yg + 5.0 + y_cup + thick * 0.5, pz])
                bot_v.append([px, yg + 5.0 + y_cup - thick * (0.72 - 0.35 * rf), pz])
                top_n.append([-0.14 * math.cos(ang), 1.0, -0.14 * math.sin(ang)])
                bot_n.append([0.14 * math.cos(ang), -1.0, 0.14 * math.sin(ang)])
        n_half = len(top_v)
        c_top_i = 2 * n_half
        c_bot_i = 2 * n_half + 1
        top_c = [cx, yg + 5.0 + thick * 0.5, cz]
        bot_c = [cx, yg + 5.0 - thick * 0.72, cz]
        verts = np.asarray(top_v + bot_v + [top_c, bot_c], dtype=np.float32)
        nrms = unit(np.asarray(top_n + bot_n + [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32))
        tans = unit(np.cross(np.array([0.0, 1.0, 0.0])[None, :], nrms) + np.array([1.0e-3, 0.0, 0.0])[None, :])
        cols = np.empty((len(verts), 3), dtype=np.float32)
        for ri in range(n_r):
            edge = ri / (n_r - 1)
            rim_col = np.clip(base_col * (0.85 + 0.45 * edge) + np.array([0.12, 0.11, 0.08]) * (edge ** 2), 0.06, 0.94)
            cols[ri * n_th : (ri + 1) * n_th] = rim_col
            cols[n_half + ri * n_th : n_half + (ri + 1) * n_th] = base_col * 0.55
        cols[c_top_i] = base_col * 0.85
        cols[c_bot_i] = base_col * 0.55

        tris: list[int] = []
        for k in range(n_th):
            kn = (k + 1) % n_th
            tris.extend([c_top_i, k, kn])
            tris.extend([c_bot_i, n_half + kn, n_half + k])
        for ri in range(n_r - 1):
            for k in range(n_th):
                kn = (k + 1) % n_th
                a, b = ri * n_th + k, (ri + 1) * n_th + k
                c, d = ri * n_th + kn, (ri + 1) * n_th + kn
                tris.extend([a, b, c, c, b, d])
                ab, bb, cb, db = a + n_half, b + n_half, c + n_half, d + n_half
                tris.extend([ab, cb, bb, cb, db, bb])
        outer_r = (n_r - 1) * n_th
        for k in range(n_th):
            kn = (k + 1) % n_th
            t0, t1 = outer_r + k, outer_r + kn
            b0, b1 = n_half + t0, n_half + t1
            tris.extend([t0, b0, t1, t1, b0, b1])
        parts.append({
            "positions_mm": verts,
            "normals": nrms,
            "tangents": tans,
            "colors": cols,
            "indices": np.asarray(tris, dtype=np.uint32),
        })
        placed += 1
    return _merge_meshes(parts)


def _build_karst_and_porites(
    ground: np.ndarray, defs: list[dict], seed: int = 9613
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build angular karst limestone outcrops (mat 2) & pitted Porites boulder coral heads (mat 10)."""
    rng = np.random.default_rng(seed)
    unit_s, base_idx = _make_sphere_mesh(9, 14)
    n_v = len(unit_s)

    karst_parts: list[dict[str, np.ndarray]] = []
    porites_parts: list[dict[str, np.ndarray]] = []
    porites_pal = [(0.52, 0.44, 0.24), (0.36, 0.44, 0.28), (0.48, 0.34, 0.30)]

    def add_crag(target_list: list, count: int, r_range: tuple[float, float], is_porites: bool) -> None:
        placed = 0
        for _ in range(count * 5):
            if placed >= count:
                break
            cx = float(rng.uniform(-640.0, 620.0))
            cz = float(rng.uniform(-540.0, 560.0))
            if not _clear_of_anemones(cx, cz, defs, mult=1.50):
                continue
            rad = float(rng.uniform(r_range[0], r_range[1]))
            yg = float(sample_grid(ground, cx, cz, HALF_EXTENT_MM))
            sx, sy, sz = rng.uniform(0.82, 1.42), rng.uniform(0.42, 0.78), rng.uniform(0.82, 1.42)
            ph = rng.uniform(0.0, 6.283, 4)
            if is_porites:
                disp = (
                    1.0
                    + 0.14 * np.sin(unit_s[:, 0] * 4.2 + ph[0]) * np.cos(unit_s[:, 2] * 4.0 + ph[1])
                    + 0.09 * np.cos(unit_s[:, 1] * 5.6 + ph[2])
                )
                rgb = np.asarray(porites_pal[placed % len(porites_pal)], dtype=np.float32) * float(rng.uniform(0.86, 1.12))
            else:
                # Sharp karst ridge displacement instead of soft rounded river cobbles.
                ridge = 1.0 - np.abs(np.sin(unit_s[:, 0] * 3.4 + ph[0]) * np.cos(unit_s[:, 2] * 3.1 + ph[1]))
                disp = 0.80 + 0.36 * (ridge ** 1.3) + 0.10 * np.abs(np.sin(unit_s[:, 1] * 5.2 + ph[2]))
                rgb = np.array([0.19, 0.17, 0.13], dtype=np.float32) * float(rng.uniform(0.82, 1.18))
            p_loc = unit_s * (rad * disp[:, None]) * np.array([sx, sy, sz])[None, :]
            yaw = float(rng.uniform(0.0, 6.283))
            cy, syaw = math.cos(yaw), math.sin(yaw)
            rot = np.array([[cy, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cy]], dtype=np.float64)
            p_w = p_loc @ rot.T + np.array([cx, yg + rad * sy * 0.10, cz])[None, :]
            n_loc = unit(p_loc / np.array([sx * sx, sy * sy, sz * sz])[None, :])
            n_w = unit(n_loc @ rot.T)
            t_w = unit(np.cross(np.array([0.0, 1.0, 0.0])[None, :], n_w) + np.array([1.0e-3, 0.0, 0.0])[None, :])
            target_list.append({
                "positions_mm": p_w.astype(np.float32),
                "normals": n_w.astype(np.float32),
                "tangents": t_w.astype(np.float32),
                "colors": np.broadcast_to(np.clip(rgb, 0.04, 0.85), (n_v, 3)).astype(np.float32),
                "indices": base_idx.copy(),
            })
            placed += 1

    add_crag(karst_parts, 260, (6.0, 15.0), is_porites=False)
    add_crag(karst_parts, 95, (14.0, 26.0), is_porites=False)
    add_crag(porites_parts, 28, (18.0, 34.0), is_porites=True)
    return _merge_meshes(karst_parts), _merge_meshes(porites_parts)


def _build_coral_sand_pockets(ground: np.ndarray, defs: list[dict]) -> dict[str, np.ndarray]:
    """Build calcareous ivory coral sand patches nestled around bta_red & reef hollows (mat 11)."""
    pockets = [
        (265.0, 220.0, 98.0, 92.0, -2.0),   # bta_red sandy coral-rock crevice (bta_red.jpg)
        (-28.0, 145.0, 82.0, 68.0, -1.5),   # central hollow sand drift
        (-260.0, 210.0, 74.0, 64.0, -1.5),  # western pocket
    ]
    parts: list[dict[str, np.ndarray]] = []
    n_g = 24
    for cx, cz, rx, rz, y_off in pockets:
        xs = np.linspace(cx - rx, cx + rx, n_g, dtype=np.float32)
        zs = np.linspace(cz - rz, cz + rz, n_g, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs)
        rr = np.hypot((xx - cx) / rx, (zz - cz) / rz)
        yg = sample_grid(ground, xx, zz, HALF_EXTENT_MM).astype(np.float32)
        dome = np.clip(1.0 - rr * rr, 0.0, 1.0)
        yy = yg + (y_off + 2.8 * (dome ** 1.4)) - 5.5 * np.clip(rr - 0.85, 0.0, 1.0)
        pos = np.stack([xx, yy, zz], axis=-1)
        dx = np.gradient(pos, axis=1)
        dz = np.gradient(pos, axis=0)
        nrm = unit(np.cross(dz, dx).reshape(-1, 3))
        tan = unit(dx.reshape(-1, 3))
        col = np.full((n_g * n_g, 3), [0.46, 0.42, 0.34], dtype=np.float32)
        j_idx = np.arange(n_g - 1, dtype=np.uint32)[:, None]
        i_idx = np.arange(n_g - 1, dtype=np.uint32)[None, :]
        a = j_idx * n_g + i_idx
        b = (j_idx + 1) * n_g + i_idx
        c = j_idx * n_g + (i_idx + 1)
        d = (j_idx + 1) * n_g + (i_idx + 1)
        keep = rr[:-1, :-1] < 0.96
        tris = np.stack([a, b, c, c, b, d], axis=-1)[keep].reshape(-1)
        parts.append({
            "positions_mm": pos.reshape(-1, 3).astype(np.float32),
            "normals": nrm.astype(np.float32),
            "tangents": tan.astype(np.float32),
            "colors": col,
            "indices": tris,
        })
    return _merge_meshes(parts)


def _build_reef_limestone(
    defs: list[dict], seed: int = 9103
) -> tuple[SiteData, list[dict], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate dual-res karst reef limestone, stony corals & calcareous sand pockets."""
    soil = generate_soil_bed(seed=seed, grid_n=GRID_N, half_extent_mm=HALF_EXTENT_MM)
    coords = np.linspace(-HALF_EXTENT_MM, HALF_EXTENT_MM, GRID_N, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)

    crest = 152.0 * np.exp(-(((xx - 90.0) / 340.0) ** 2 + ((zz - 75.0) / 320.0) ** 2))
    mag1_pad = 30.0 * np.exp(-(((xx + 85.0) / 108.0) ** 2 + ((zz + 70.0) / 104.0) ** 2))
    mag2_pad = 32.0 * np.exp(-(((xx - 260.0) / 102.0) ** 2 + ((zz + 90.0) / 100.0) ** 2))

    # Diagonal coral-reef drop-off along left & rear into deep blue ocean wall.
    t_left = np.clip((-295.0 - xx) / 320.0, 0.0, 1.0)
    t_rear = np.clip((-185.0 - zz) / 330.0, 0.0, 1.0)
    dropoff = -275.0 * np.maximum(t_left ** 1.32, t_rear ** 1.38)

    # Sharp karst ridges (1 - |sin|) replacing soft sinusoidal Play-Doh mounds.
    r1 = 1.0 - np.abs(np.sin(xx * 0.017 + 0.55 * np.cos(zz * 0.015)))
    r2 = 1.0 - np.abs(np.cos(zz * 0.028 - xx * 0.023))
    r3 = 1.0 - np.abs(np.sin(xx * 0.062 + zz * 0.056))
    crag = (22.0 * (r1 ** 1.35) + 11.0 * (r2 ** 1.5) + 5.0 * r3 + 2.8 * np.sin(xx * 0.14 - zz * 0.13)).astype(np.float32)
    ground = (soil.height * 1.15 + crest + mag1_pad + mag2_pad + dropoff + crag).astype(np.float32)

    # Sculpt level rocky crevices cradling the 3 BTAs so bare columns & rims stay concealed.
    for d in defs:
        if d["kind"] != "bubbletip":
            continue
        rr = np.hypot(xx - d["x"], zz - d["z"])
        rc = d["r"]
        yg_loc = float(sample_grid(ground, d["x"], d["z"], HALF_EXTENT_MM))
        terrace = np.exp(-((rr / (2.30 * rc)) ** 2))
        ground = (ground * (1.0 - 0.90 * terrace) + yg_loc * (0.90 * terrace)).astype(np.float32)
        dip = -6.5 * np.exp(-((rr / (0.92 * rc)) ** 2))
        rim = 8.0 * np.exp(-(((rr - 2.02 * rc) / (0.44 * rc)) ** 2))
        ground += (dip + rim).astype(np.float32)

    albedo = np.full((*ground.shape, 3), [0.19, 0.17, 0.13], dtype=np.float32)
    site = SiteData(
        ground=ground,
        xy=np.empty((0, 2), dtype=np.float32),
        species=np.empty((0,), dtype=np.int32),
        age=np.empty((0,), dtype=np.int32),
        energy=np.empty((0,), dtype=np.float32),
        light=np.empty((0,), dtype=np.float32),
        wet=np.empty((0,), dtype=np.float32),
        humus=np.zeros((64, 64), dtype=np.float32),
        dead=np.empty((0, 2), dtype=np.float32),
        albedo=albedo,
        soil=soil,
    )
    soil_patches = build_soil_mesh(site, fine_center=False, seed=seed)

    outer_wall = _build_outer_dropoff_wall(ground, seed=seed)
    karst_rocks, porites_heads = _build_karst_and_porites(ground, defs, seed=seed + 510)
    acropora = _build_acropora_thickets(ground, defs, seed=seed + 308)
    montipora = _build_montipora_plates(ground, defs, seed=seed + 414)
    sand_pockets = _build_coral_sand_pockets(ground, defs)

    static_rock = _merge_meshes([outer_wall, karst_rocks])
    static_corals = _merge_meshes([acropora, montipora, porites_heads])
    return site, soil_patches, static_rock, static_corals, sand_pockets


def _layout_anemones(ground: np.ndarray, defs: list[dict], seed: int = 9241) -> list[AnemoneSpec]:
    rng = np.random.default_rng(seed)
    specs: list[AnemoneSpec] = []
    for d in defs:
        yg = float(sample_grid(ground, d["x"], d["z"], HALF_EXTENT_MM))
        y_base = yg + (2.0 if d["kind"] == "bubbletip" else 1.5)
        specs.append(
            AnemoneSpec(
                name=d["name"],
                kind=d["kind"],
                mat_id=d["mat_id"],
                x_mm=d["x"],
                y_mm=y_base,
                z_mm=d["z"],
                radius_mm=d["r"],
                height_mm=d["h"],
                tilt_x_rad=math.radians(d["tilt"][0]),
                tilt_z_rad=math.radians(d["tilt"][1]),
                yaw_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                col_rgb=d["col_rgb"],
                tent_rgb=d["tent_rgb"],
                n_tentacles=d["n_tent"],
                n_lobes=d["n_lobes"],
                lobe_amp=d["lobe_amp"],
                lobe_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                morph=d["morph"],
                canopy_r_mm=d["canopy_r"],
                phase=float(rng.uniform(0.0, 2.0 * math.pi)),
            )
        )

    min_ratio = 999.0
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            a, b = specs[i], specs[j]
            dist = math.hypot(a.x_mm - b.x_mm, a.z_mm - b.z_mm)
            ratio = dist / (a.canopy_r_mm + b.canopy_r_mm)
            min_ratio = min(min_ratio, ratio)
            if ratio < 1.18:
                raise RuntimeError(
                    f"Anemones {a.name} & {b.name} too close: dist={dist:.1f} < 1.18*({a.canopy_r_mm}+{b.canopy_r_mm})"
                )
    print(f"    Verified 6 strictly non-overlapping anemones (min spacing ratio={min_ratio:.2f}x canopies)", flush=True)
    return specs


def _oral_disc_point(r_frac: float, theta: float, sp: AnemoneSpec) -> tuple[float, float, float]:
    ruff_scale = 0.24 if sp.kind == "magnifica" else 0.14
    lobe = 1.0 + sp.lobe_amp * (r_frac ** 1.12) * math.cos(sp.n_lobes * theta + sp.lobe_phase)
    ruffle = ruff_scale * sp.height_mm * (r_frac ** 1.35) * math.sin(sp.n_lobes * theta + sp.lobe_phase * 0.7)
    rr = sp.radius_mm * r_frac * lobe * (0.94 if sp.kind == "magnifica" else 0.88)
    yy = sp.height_mm * (0.84 + 0.18 * math.sin(r_frac * math.pi * 0.65)) + ruffle
    return (rr * math.cos(theta), yy, rr * math.sin(theta))


def _build_anemone_column_mesh(specs: list[AnemoneSpec]) -> dict[str, np.ndarray]:
    """Build plump bulbous fleshy H. magnifica cushions & tucked BTA basal plugs (mat 5)."""
    n_theta = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta + 1, dtype=np.float64)
    u_row = (thetas / (2.0 * math.pi)).astype(np.float32)
    cos_t = np.cos(thetas)[None, :]
    sin_t = np.sin(thetas)[None, :]

    pos_l, uv_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], [], []
    v_off = 0
    for sp in specs:
        prof = COL_PROFILE_MAG if sp.kind == "magnifica" else COL_PROFILE_BTA
        n_prof = len(prof)
        n_col = n_theta + 1
        j_idx = np.arange(n_prof - 1, dtype=np.uint32)[:, None]
        i_idx = np.arange(n_theta, dtype=np.uint32)[None, :]
        a = j_idx * n_col + i_idx
        b = (j_idx + 1) * n_col + i_idx
        c = j_idx * n_col + (i_idx + 1)
        d = (j_idx + 1) * n_col + (i_idx + 1)
        base_tris = np.stack([a, b, c, c, b, d], axis=-1).reshape(-1)

        lobe_wave = np.cos(sp.n_lobes * thetas + sp.lobe_phase)[None, :]
        pleat = 0.032 * np.sin((sp.n_lobes * 2 + 2) * thetas + sp.phase)[None, :]
        ruffle_wave = np.sin(sp.n_lobes * thetas + sp.lobe_phase * 0.7)[None, :]
        ruff_scale = 0.24 if sp.kind == "magnifica" else 0.14
        env = prof[:, 2:3]
        rr = prof[:, 0:1] * sp.radius_mm * (1.0 + sp.lobe_amp * env * lobe_wave + pleat * np.sqrt(env))
        yy = prof[:, 1:2] * sp.height_mm + (ruff_scale * sp.height_mm * (env ** 1.3) * ruffle_wave)
        rr[0, :] = 0.0
        rr[-1, :] = 0.0

        local_p = np.stack([rr * cos_t, yy, rr * sin_t], axis=-1)
        rot = sp.basis()
        world_p = local_p @ rot.T + np.array([sp.x_mm, sp.y_mm, sp.z_mm], dtype=np.float64)[None, None, :]

        d_prof = np.gradient(local_p, axis=0)
        d_theta = np.gradient(local_p, axis=1)
        local_n = np.cross(d_prof, d_theta)
        local_n[0, :] = [0.0, -1.0, 0.0]
        local_n[-1, :] = [0.0, 1.0, 0.0]
        world_n = unit((local_n @ rot.T).reshape(-1, 3))
        local_t = d_theta.copy()
        local_t[0, :] = [1.0, 0.0, 0.0]
        local_t[-1, :] = [1.0, 0.0, 0.0]
        world_t = unit((local_t @ rot.T).reshape(-1, 3))

        uv_g = np.empty((n_prof, n_col, 2), dtype=np.float32)
        uv_g[:, :, 0] = u_row[None, :]
        uv_g[:, :, 1] = prof[:, 3:4].astype(np.float32)
        cols = np.broadcast_to(np.asarray(sp.col_rgb, dtype=np.float32)[None, :], (n_prof * n_col, 3)).copy()

        pos_l.append(world_p.reshape(-1, 3).astype(np.float32))
        uv_l.append(uv_g.reshape(-1, 2))
        nrm_l.append(world_n)
        tan_l.append(world_t)
        col_l.append(cols)
        idx_l.append(base_tris + v_off)
        v_off += n_prof * n_col

    pos_all = np.concatenate(pos_l, axis=0)
    idx_all = np.concatenate(idx_l, axis=0)
    print(f"    Built {len(specs)} bulbous pleated columns ({len(pos_all)} verts, {idx_all.size // 3} tris)", flush=True)
    return {
        "positions_mm": pos_all,
        "uvs": np.concatenate(uv_l, axis=0),
        "normals": np.concatenate(nrm_l, axis=0),
        "tangents": np.concatenate(tan_l, axis=0),
        "colors": np.concatenate(col_l, axis=0),
        "indices": idx_all,
    }


def _poisson_disc_anchors(sp: AnemoneSpec, min_dist: float, rng: np.random.Generator) -> list[tuple[float, float]]:
    pts_xy: list[tuple[float, float]] = []
    out: list[tuple[float, float]] = []
    r_min = 0.06
    r_max = 0.96
    min_d2 = min_dist * min_dist

    for relax in (1.0, 0.88, 0.78, 0.68):
        cur_d2 = min_d2 * (relax * relax)
        tries = 0
        max_tries = sp.n_tentacles * 56
        while len(out) < sp.n_tentacles and tries < max_tries:
            tries += 1
            rf = r_min + (r_max - r_min) * math.sqrt(float(rng.random()))
            th = float(rng.uniform(0.0, 2.0 * math.pi))
            lobe = 1.0 + sp.lobe_amp * (rf ** 1.12) * math.cos(sp.n_lobes * th + sp.lobe_phase)
            px = sp.radius_mm * rf * lobe * math.cos(th)
            pz = sp.radius_mm * rf * lobe * math.sin(th)
            ok = True
            for qx, qz in pts_xy:
                dx, dz = px - qx, pz - qz
                if dx * dx + dz * dz < cur_d2:
                    ok = False
                    break
            if ok:
                pts_xy.append((px, pz))
                out.append((rf, th))
        if len(out) >= sp.n_tentacles:
            break
    return out


def _build_anemone_tentacles(sp: AnemoneSpec, species_code: float, start_offset: int, seed: int) -> dict[str, np.ndarray]:
    """Build Poisson-spaced overhanging billowing pages=15 tentacles for ONE anemone."""
    rng = np.random.default_rng(seed)
    rot = sp.basis()
    up = rot[:, 1]
    base_pos = np.array([sp.x_mm, sp.y_mm, sp.z_mm], dtype=np.float64)
    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0
    flow_world = np.array([0.80, 0.0, 0.60], dtype=np.float64)
    flow_world /= np.linalg.norm(flow_world)

    if sp.kind == "magnifica":
        w_range = (1.28, 1.56)
        min_d = 3.05
    elif sp.kind == "bubbletip":
        if sp.morph < 0.45:
            w_range = (3.20, 3.80)
            min_d = 8.4
        elif sp.name == "bta_gold":
            w_range = (2.38, 2.98)
            min_d = 6.2
        else:
            w_range = (2.15, 2.90)
            min_d = 6.0
    else:
        w_range = (1.65, 2.10)
        min_d = 3.90

    anchors = _poisson_disc_anchors(sp, min_d, rng)
    n = len(anchors)
    if n < int(sp.n_tentacles * 0.85):
        raise RuntimeError(f"Poisson disc placed only {n}/{sp.n_tentacles} tentacles on {sp.name}")

    rest_list = np.empty((n, 12, 3), dtype=np.float64)
    base_dirs = np.empty((n, 11, 3), dtype=np.float64)
    seg_lens = np.empty((n, 11), dtype=np.float64)
    r_phys = np.empty((n, 12), dtype=np.float64)
    organs = np.empty((n, 12), dtype=np.float32)
    az_arr = np.empty(n, dtype=np.float64)
    phase_arr = np.empty(n, dtype=np.float64)

    for k, (r_frac, theta) in enumerate(anchors):
        ax, ay, az_y = _oral_disc_point(r_frac, theta, sp)
        anchor_local = np.array([ax, ay - 2.0, az_y], dtype=np.float64)
        anchor_world = rot @ anchor_local + base_pos

        rad_local = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float64)
        tang_local = np.array([-math.sin(theta), 0.0, math.cos(theta)], dtype=np.float64)
        rad_world = rot @ rad_local
        tang_world = rot @ tang_local
        w_mm = float(rng.uniform(w_range[0], w_range[1]))
        morph_k = sp.morph

        if sp.kind == "magnifica":
            length_mm = sp.radius_mm * (0.86 + 0.56 * (r_frac ** 1.05)) * float(rng.uniform(0.78, 1.24))
            if r_frac > 0.60:
                # Overhanging billowing drape wrapping outward & downward over the plump crimson cushion.
                drape = (r_frac - 0.60) / 0.40
                out_r = 0.62 + 0.58 * drape + 0.14 * np.sin(s_seg * math.pi)
                up_c = (0.42 - 0.24 * drape) - (0.78 + 0.36 * drape) * (s_seg ** 1.28)
                sweep = 0.42 * (s_seg ** 1.35)
                sinu = 0.18 * np.sin(math.pi * 1.55 * s_seg + float(rng.uniform(0.0, 6.283)))
            else:
                # Inner billowing cohesive S-curved tufts rising & gently cascading in current.
                out_r = 0.12 + 0.58 * (r_frac ** 1.15)
                up_c = 1.02 - 0.68 * (s_seg ** 1.25)
                sweep = 0.64 * (s_seg ** 1.35) + 0.20 * (s_seg ** 2.0)
                sinu = 0.20 * np.sin(math.pi * 1.65 * s_seg + float(rng.uniform(0.0, 6.283)))
            dirs = (
                rad_world[None, :] * np.broadcast_to(out_r, s_seg.shape)[:, None]
                + up[None, :] * np.broadcast_to(up_c, s_seg.shape)[:, None]
                + flow_world[None, :] * sweep[:, None]
                + tang_world[None, :] * sinu[:, None]
            )
            r_prof = w_mm * (1.0 + 0.10 * np.clip((u_nodes - 0.55) / 0.45, 0.0, 1.0))
        elif sp.kind == "bubbletip":
            if sp.name == "bta_red":
                morph_k = float(rng.uniform(0.10, 0.26))
                length_mm = sp.radius_mm * (0.76 + 0.34 * r_frac) * float(rng.uniform(0.84, 1.16))
                out_r = 0.30 + 1.22 * (r_frac ** 0.96)
                up_c = 0.96 - 0.88 * (r_frac ** 1.05) - 0.18 * (s_seg ** 1.4)
                sweep = 0.06 * (s_seg ** 1.5)
            elif sp.name == "bta_gold":
                morph_k = float(rng.uniform(0.76, 0.94))
                length_mm = sp.radius_mm * (0.86 + 0.38 * r_frac) * float(rng.uniform(0.80, 1.20))
                out_r = 0.24 + 1.12 * (r_frac ** 1.02)
                up_c = 1.02 - 0.64 * r_frac + 0.10 * (s_seg ** 1.6)
                sweep = 0.14 * (s_seg ** 1.4)
            else:
                morph_k = float(rng.uniform(0.70, 0.98))
                length_mm = sp.radius_mm * (0.94 + 0.44 * r_frac) * float(rng.uniform(0.78, 1.26))
                out_r = 0.20 + 1.05 * (r_frac ** 1.05)
                up_c = 1.05 - 0.56 * r_frac + 0.14 * (s_seg ** 1.6)
                sweep = 0.20 * (s_seg ** 1.4)
            sinu = 0.10 * np.sin(math.pi * 1.15 * s_seg + float(rng.uniform(0.0, 6.283)))
            dirs = (
                rad_world[None, :] * np.broadcast_to(out_r, s_seg.shape)[:, None]
                + up[None, :] * np.broadcast_to(up_c, s_seg.shape)[:, None]
                + flow_world[None, :] * sweep[:, None]
                + tang_world[None, :] * sinu[:, None]
            )
            r_prof = w_mm * np.maximum(0.32, bta_radius_exact(u_nodes, morph_k))
        else:
            length_mm = sp.radius_mm * float(rng.uniform(1.85, 2.55))
            out_r = 0.26 + 0.98 * (r_frac ** 1.08)
            up_c = 0.94 - 0.78 * (s_seg ** 1.3)
            sweep = 0.56 * (s_seg ** 1.4)
            sinu = 0.34 * np.sin(math.pi * 2.1 * s_seg + float(rng.uniform(0.0, 6.283)))
            dirs = (
                rad_world[None, :] * out_r
                + up[None, :] * np.broadcast_to(up_c, s_seg.shape)[:, None]
                + flow_world[None, :] * sweep[:, None]
                + tang_world[None, :] * sinu[:, None]
            )
            r_prof = w_mm * (1.0 - 0.52 * u_nodes)

        dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=1, keepdims=True))
        sl = np.full(11, length_mm / 11.0, dtype=np.float64)
        rest_list[k, 0] = anchor_world
        rest_list[k, 1:] = anchor_world[None, :] + np.cumsum(dirs * sl[:, None], axis=0)
        base_dirs[k] = dirs
        seg_lens[k] = sl
        r_phys[k] = r_prof
        az_arr[k] = theta
        phase_arr[k] = sp.phase + float(rng.uniform(0.0, 1.4))

        jit = rng.uniform(0.95, 1.05, 3).astype(np.float32)
        t_rgb = np.clip(np.asarray(sp.tent_rgb, dtype=np.float32) * jit, 0.02, 1.0)
        organs[k] = [
            float(start_offset + k * 12),
            float(w_mm),
            float(species_code),
            15.0,
            float(t_rgb[0]),
            float(t_rgb[1]),
            float(t_rgb[2]),
            float(morph_k),
            float(theta),
            -1001.0,
            0.0,
            float(rng.random()),
        ]

    print(f"    [{sp.name}] placed {n}/{sp.n_tentacles} Poisson tentacles (pages=15, mat={sp.mat_id})", flush=True)
    return {
        "spec": sp,
        "rot": rot,
        "rot_T": rot.T,
        "base_pos": base_pos,
        "roots": rest_list[:, 0, :].copy(),
        "rest_paths": rest_list.astype(np.float32),
        "base_dirs": base_dirs,
        "seg_lens": seg_lens,
        "r_phys": r_phys,
        "organs": organs,
        "az": az_arr,
        "phase": phase_arr,
        "tent_ids": np.repeat(np.arange(n, dtype=np.int32), 12),
        "node_ids": np.tile(np.arange(12, dtype=np.int32), n),
        "r_flat": r_phys.reshape(-1),
    }


def _project_arc_length(pos: np.ndarray, roots: np.ndarray, seg_lens: np.ndarray) -> np.ndarray:
    vecs = np.diff(pos, axis=1)
    norms = np.maximum(1.0e-12, np.linalg.norm(vecs, axis=2, keepdims=True))
    unit_v = vecs / norms
    out = np.empty_like(pos)
    out[:, 0, :] = roots
    out[:, 1:, :] = roots[:, None, :] + np.cumsum(unit_v * seg_lens[:, :, None], axis=1)
    return out


def _solve_pbd_anemone(
    g: dict,
    target_pos: np.ndarray,
    prev_pos: np.ndarray | None,
    ground: np.ndarray,
    iters: int = 8,
    margin_mm: float = 0.55,
    audit: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    sp: AnemoneSpec = g["spec"]
    roots = g["roots"]
    seg_lens = g["seg_lens"]
    r_phys = g["r_phys"]
    r_flat = g["r_flat"]
    tent_ids = g["tent_ids"]
    node_ids = g["node_ids"]
    n_t = len(roots)
    rot_T = g["rot_T"]
    rot = g["rot"]
    base_pos = g["base_pos"]
    sdf_y, sdf_r, sdf_env = _sdf_for_kind(sp.kind)
    flow_search_r = float(2.0 * r_flat.max() + margin_mm + 0.05)
    broad_r = flow_search_r + 3.0

    pos = target_pos.copy() if prev_pos is None else (0.34 * prev_pos + 0.66 * target_pos)
    pos[:, 0, :] = roots
    pa_cand = np.empty(0, dtype=np.intp)
    pb_cand = np.empty(0, dtype=np.intp)

    for _it in range(iters):
        flat = pos.reshape(-1, 3)
        if _it % 4 == 0:
            tree = cKDTree(flat, leafsize=32, balanced_tree=False, compact_nodes=False)
            pairs = tree.query_pairs(r=broad_r, output_type="ndarray")
            if len(pairs) > 0:
                pa0, pb0 = pairs[:, 0], pairs[:, 1]
                valid = (tent_ids[pa0] != tent_ids[pb0]) | (np.abs(node_ids[pa0] - node_ids[pb0]) >= 3)
                pa_cand, pb_cand = pa0[valid], pb0[valid]
            else:
                pa_cand = np.empty(0, dtype=np.intp)
                pb_cand = np.empty(0, dtype=np.intp)
        if len(pa_cand) > 0:
            diff = flat[pb_cand] - flat[pa_cand]
            dist = np.linalg.norm(diff, axis=1)
            min_d = r_flat[pa_cand] + r_flat[pb_cand] + margin_mm
            hit = dist < min_d
            if np.any(hit):
                pa_h, pb_h = pa_cand[hit], pb_cand[hit]
                dh = diff[hit]
                ds = np.maximum(1.0e-6, dist[hit])
                pen = np.minimum(3.5, min_d[hit] - ds)
                wa = np.where(node_ids[pa_h] == 0, 0.0, 1.0)
                wb = np.where(node_ids[pb_h] == 0, 0.0, 1.0)
                wsum = np.maximum(1.0e-6, wa + wb)
                corr = (dh / ds[:, None]) * pen[:, None]
                np.add.at(flat, pa_h, -corr * (wa / wsum)[:, None])
                np.add.at(flat, pb_h, corr * (wb / wsum)[:, None])

        # Analytical radial column SDF pushout (strictly below oral disc: ly < 0.72 * H).
        local_p = (pos[:, 2:, :] - base_pos[None, None, :]) @ rot
        ly = local_p[:, :, 1]
        in_col_y = (ly > -2.0) & (ly < 0.72 * sp.height_mm)
        if np.any(in_col_y):
            lx, lz = local_p[:, :, 0], local_p[:, :, 2]
            lr = np.hypot(lx, lz)
            y_norm = np.clip(ly / sp.height_mm, sdf_y[0], sdf_y[-1])
            r_base = np.interp(y_norm, sdf_y, sdf_r) * sp.radius_mm
            env = np.interp(y_norm, sdf_y, sdf_env)
            th = np.arctan2(lz, lx)
            lobe = 1.0 + sp.lobe_amp * env * np.cos(sp.n_lobes * th + sp.lobe_phase)
            r_req = r_base * lobe + r_phys[:, 2:] + 1.5
            hit_c = in_col_y & (lr < r_req)
            if np.any(hit_c):
                scale_r = r_req[hit_c] / np.maximum(1.0e-6, lr[hit_c])
                local_p[hit_c, 0] = lx[hit_c] * scale_r
                local_p[hit_c, 2] = lz[hit_c] * scale_r
                pos[:, 2:, :] = local_p @ rot_T + base_pos[None, None, :]

        # Rock terrain clearance (y >= ground(x,z) + r_node + 2.0 mm).
        yg = sample_grid(ground, pos[:, 1:, 0], pos[:, 1:, 2], HALF_EXTENT_MM)
        pos[:, 1:, 1] = np.maximum(pos[:, 1:, 1], yg + r_phys[:, 1:] + 2.0)

        pos[:, 1:-1, :] = 0.92 * pos[:, 1:-1, :] + 0.04 * (pos[:, :-2, :] + pos[:, 2:, :])
        pos = _project_arc_length(pos, roots, seg_lens)

    # Final exact arc-length-preserving column + terrain clearance loop (guarantees col_pen==0, rock_pen==0, arc_err<1e-13).
    for _fix in range(8):
        any_col = False
        local_p = (pos[:, 2:, :] - base_pos[None, None, :]) @ rot
        ly = local_p[:, :, 1]
        in_col_y = (ly > -2.0) & (ly < 0.72 * sp.height_mm)
        if np.any(in_col_y):
            lx, lz = local_p[:, :, 0], local_p[:, :, 2]
            lr = np.hypot(lx, lz)
            y_norm = np.clip(ly / sp.height_mm, sdf_y[0], sdf_y[-1])
            r_base = np.interp(y_norm, sdf_y, sdf_r) * sp.radius_mm
            env = np.interp(y_norm, sdf_y, sdf_env)
            th = np.arctan2(lz, lx)
            lobe = 1.0 + sp.lobe_amp * env * np.cos(sp.n_lobes * th + sp.lobe_phase)
            r_req = r_base * lobe + r_phys[:, 2:] + 2.0
            hit_c = in_col_y & (lr < r_req)
            if np.any(hit_c):
                any_col = True
                scale_r = r_req[hit_c] / np.maximum(1.0e-6, lr[hit_c])
                local_p[hit_c, 0] = lx[hit_c] * scale_r
                local_p[hit_c, 2] = lz[hit_c] * scale_r
                pos[:, 2:, :] = local_p @ rot_T + base_pos[None, None, :]
                pos = _project_arc_length(pos, roots, seg_lens)

        any_lift = False
        for k_node in range(1, 12):
            seg_l = seg_lens[:, k_node - 1]
            prev_p = pos[:, k_node - 1, :]
            cur_p = pos[:, k_node, :]
            yg_k = sample_grid(ground, cur_p[:, 0], cur_p[:, 2], HALF_EXTENT_MM)
            min_y_k = yg_k + r_phys[:, k_node] + 0.50
            need = cur_p[:, 1] < min_y_k
            if np.any(need):
                any_lift = True
                d_vec = cur_p[need] - prev_p[need]
                req_dy = np.minimum(seg_l[need] * 0.995, min_y_k[need] - prev_p[need, 1])
                req_dy = np.maximum(d_vec[:, 1], req_dy)
                dxz = d_vec[:, [0, 2]]
                dxz_len = np.maximum(1.0e-9, np.linalg.norm(dxz, axis=1))
                rem_xz = np.sqrt(np.maximum(0.0, seg_l[need] ** 2 - req_dy ** 2))
                new_dxz = dxz * (rem_xz / dxz_len)[:, None]
                pos[need, k_node, 0] = prev_p[need, 0] + new_dxz[:, 0]
                pos[need, k_node, 1] = prev_p[need, 1] + req_dy
                pos[need, k_node, 2] = prev_p[need, 2] + new_dxz[:, 1]
                if k_node < 11:
                    pos[need, k_node + 1 :, :] = _project_arc_length(
                        pos[need, k_node:, :], pos[need, k_node, :], seg_lens[need, k_node:]
                    )[:, 1:, :]
        if not any_col and not any_lift:
            break

    flat = pos.reshape(-1, 3)
    deep_cnt = 0
    total_checked = len(flat)
    if audit:
        tree = cKDTree(flat, leafsize=32, balanced_tree=False, compact_nodes=False)
        pairs = tree.query_pairs(r=float(2.0 * r_flat.max()), output_type="ndarray")
        if len(pairs) > 0:
            pa, pb = pairs[:, 0], pairs[:, 1]
            valid = (tent_ids[pa] != tent_ids[pb]) | (np.abs(node_ids[pa] - node_ids[pb]) >= 3)
            if np.any(valid):
                pa, pb = pa[valid], pb[valid]
                dist = np.linalg.norm(flat[pb] - flat[pa], axis=1)
                deep_cnt = int(np.sum(((r_flat[pa] + r_flat[pb]) - dist) > 0.5))

    local_p = (pos[:, 2:, :] - base_pos[None, None, :]) @ rot
    ly = local_p[:, :, 1]
    in_col_y = (ly > -2.0) & (ly < 0.72 * sp.height_mm)
    max_col_pen = 0.0
    if np.any(in_col_y):
        lr = np.hypot(local_p[:, :, 0], local_p[:, :, 2])
        y_norm = np.clip(ly / sp.height_mm, sdf_y[0], sdf_y[-1])
        r_base = np.interp(y_norm, sdf_y, sdf_r) * sp.radius_mm
        env = np.interp(y_norm, sdf_y, sdf_env)
        th = np.arctan2(local_p[:, :, 2], local_p[:, :, 0])
        r_req = r_base * (1.0 + sp.lobe_amp * env * np.cos(sp.n_lobes * th + sp.lobe_phase)) + r_phys[:, 2:]
        max_col_pen = float(max(0.0, np.max(np.where(in_col_y, r_req - lr, 0.0))))

    yg = sample_grid(ground, pos[:, 1:, 0], pos[:, 1:, 2], HALF_EXTENT_MM)
    max_rock_pen = float(max(0.0, np.max((yg + r_phys[:, 1:]) - pos[:, 1:, 1])))
    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    return pos, {
        "deep_cnt": deep_cnt,
        "nodes": max(1, total_checked or n_t * 12),
        "max_col_pen": max_col_pen,
        "max_rock_pen": max_rock_pen,
        "max_arc_err": max_arc_err,
    }


def _target_surge_positions(g: dict, t_sec: float, surge_amp: float, sway_amp: float, st_profile: np.ndarray) -> np.ndarray:
    roots = g["roots"]
    base_dirs = g["base_dirs"]
    seg_lens = g["seg_lens"]
    ph = g["phase"][:, None]
    az = g["az"][:, None]
    s = st_profile[None, :]
    wave_p = 1.35 * t_sec - (roots[:, 0:1] * 0.0085 + roots[:, 2:3] * 0.0055) - s * 2.2
    sx = surge_amp * (0.76 * np.sin(wave_p) + 0.24 * np.cos(0.9 * wave_p + 0.7)) * s
    sz = surge_amp * (0.52 * np.cos(wave_p * 0.92) + 0.20 * np.sin(1.1 * wave_p)) * s
    sy = surge_amp * 0.14 * np.sin(wave_p + 0.5) * s
    meta = np.sin(1.9 * t_sec - az * 2.0 + ph + s * 1.9)
    dirs = base_dirs.copy()
    dirs[:, :, 0] += sx + sway_amp * meta * s
    dirs[:, :, 2] += sz + sway_amp * 0.8 * np.cos(1.6 * t_sec + az * 1.5 - ph) * s
    dirs[:, :, 1] += sy + sway_amp * 0.12 * meta * s
    norms = np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))
    out = np.empty((len(roots), 12, 3), dtype=np.float64)
    out[:, 0, :] = roots
    out[:, 1:, :] = roots[:, None, :] + np.cumsum((dirs / norms) * seg_lens[:, :, None], axis=1)
    return out


def bake_reef_assets(force: bool = False) -> tuple[Path, Path, Path, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "anemone_reef.bin"
    nodes_path = CACHE_DIR / "anemone_reef.nodes"
    hdri_path = DEFAULT_HDRI
    ground_path = CACHE_DIR / "ground.npy"
    meta_path = CACHE_DIR / "reef_meta.json"

    if (
        not force
        and bin_path.is_file()
        and nodes_path.is_file()
        and hdri_path.is_file()
        and ground_path.is_file()
        and meta_path.is_file()
    ):
        print("[cache] Reusing cached anemone_reef.bin, anemone_reef.nodes & ocean_water_2k.hdr", flush=True)
        return bin_path, nodes_path, hdri_path, json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[1/3] Generating luminous tropical diving-water HDRI (ocean_water_2k.hdr)...", flush=True)
    generate_ocean_hdri(hdri_path, width=1024, height=512)

    print("[2/3] Building continuous karst coral-reef wall, stony corals & 6 SSS anemones...", flush=True)
    defs = _layout_defs()
    site, soil_patches, static_rock, static_corals, sand_pockets = _build_reef_limestone(defs, seed=9103)
    np.save(ground_path, site.ground)
    anemones = _layout_anemones(site.ground, defs, seed=9241)
    columns = _build_anemone_column_mesh(anemones)

    groups: list[dict] = []
    cur_off = 0
    for idx_sp, sp in enumerate(anemones):
        code = 6.0 if sp.kind == "magnifica" else (7.0 if sp.kind == "bubbletip" else 8.0)
        g = _build_anemone_tentacles(sp, code, cur_off, seed=9300 + idx_sp * 17)
        groups.append(g)
        cur_off += len(g["roots"]) * 12

    total_paths = sum(len(g["roots"]) for g in groups)
    if total_paths * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total paths {total_paths} exceed CYBRVYBE_META_BASE slot cap!")

    all_rest = np.concatenate([g["rest_paths"] for g in groups], axis=0)
    with bin_path.open("wb") as f:
        for patch in soil_patches:
            _write_chunk(
                f, 2, patch["positions_mm"], patch["normals"], patch["tangents"], patch["colors"], patch["indices"], SCALE, ORIGIN
            )
        _write_chunk(
            f, 2, static_rock["positions_mm"], static_rock["normals"], static_rock["tangents"], static_rock["colors"], static_rock["indices"], SCALE, ORIGIN
        )
        _write_chunk(
            f, 10, static_corals["positions_mm"], static_corals["normals"], static_corals["tangents"], static_corals["colors"], static_corals["indices"], SCALE, ORIGIN
        )
        _write_chunk(
            f, 11, sand_pockets["positions_mm"], sand_pockets["normals"], sand_pockets["tangents"], sand_pockets["colors"], sand_pockets["indices"], SCALE, ORIGIN
        )
        _write_mesh_chunk_uv(
            f, 5, columns["positions_mm"], columns["uvs"], columns["normals"], columns["tangents"], columns["colors"], columns["indices"]
        )
        # Export separate per-species Random-Walk SSS dynamic chunks (mats 3, 4, 6, 8, 7, 9).
        for g in groups:
            _write_grass_chunks(f, g["spec"].mat_id, all_rest, g["organs"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"paths={total_paths} pages=15, corals={static_corals['indices'].size // 3} tris, "
        f"sand={sand_pockets['indices'].size // 3} tris) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    print("[3/3] Running float64 PBD collision-free solver across 360 frames (anemone_reef.nodes)...", flush=True)
    t1 = time.perf_counter()
    st_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.25
    shot_starts: dict[str, int] = {}
    total_frames = NUM_SHOTS * SHOT_FRAMES
    prev_by_an: list[np.ndarray | None] = [None] * len(groups)
    sample_frames = {0, 72, 144, 216, 288, 359}
    worst_arc = 0.0
    worst_col = 0.0
    worst_rock = 0.0
    worst_deep_pct = 0.0
    cross_overlaps = 0

    with nodes_path.open("wb") as nf:
        g_idx = 0
        for shot_name in SHOT_ORDER:
            shot_starts[shot_name] = g_idx
            for f_local in range(SHOT_FRAMES):
                u = f_local / max(1, SHOT_FRAMES - 1)
                t_sec = g_idx / FPS

                if shot_name == "magnifica_dropoff":
                    surge, sway = 0.34 + 0.14 * math.sin(u * math.pi), 0.11
                elif shot_name == "bta_emerald_macro":
                    surge, sway = 0.10 + 0.06 * math.sin(u * math.pi), 0.08
                elif shot_name == "bta_crimson_nook":
                    surge, sway = 0.08 + 0.05 * math.sin(u * math.pi), 0.06
                elif shot_name == "bta_golden_macro":
                    surge, sway = 0.10 + 0.05 * math.sin(u * math.pi), 0.07
                else:
                    surge, sway = 0.38 + 0.16 * math.sin(u * math.pi), 0.12

                solved_list: list[np.ndarray] = []
                frame_deep = 0
                frame_nodes = 0
                do_audit = (g_idx in sample_frames) or (g_idx % 36 == 0)
                for ai, g in enumerate(groups):
                    sp = g["spec"]
                    amp_mul = 0.42 if sp.kind == "bubbletip" else (1.15 if sp.kind == "snakelocks" else 1.0)
                    tgt = _target_surge_positions(g, t_sec, surge * amp_mul, sway * amp_mul, st_profile)
                    n_iters = 12 if prev_by_an[ai] is None else 6
                    solved, met = _solve_pbd_anemone(
                        g, tgt, prev_by_an[ai], site.ground, iters=n_iters, margin_mm=0.65, audit=do_audit
                    )
                    prev_by_an[ai] = solved
                    solved_list.append(solved)
                    if met["max_col_pen"] >= 0.05 or met["max_rock_pen"] >= 0.05:
                        print(
                            f"    [WARN f={g_idx:3d} {sp.name}] col_pen={met['max_col_pen']:.3f}mm rock_pen={met['max_rock_pen']:.3f}mm",
                            flush=True,
                        )
                    worst_arc = max(worst_arc, met["max_arc_err"])
                    worst_col = max(worst_col, met["max_col_pen"])
                    worst_rock = max(worst_rock, met["max_rock_pen"])
                    frame_deep += met["deep_cnt"]
                    frame_nodes += met["nodes"]

                if do_audit and g_idx not in sample_frames:
                    deep_pct = 100.0 * frame_deep / max(1, frame_nodes)
                    worst_deep_pct = max(worst_deep_pct, deep_pct)
                    print(
                        f"    [PBD f={g_idx:3d}] deep_overlap={deep_pct:.3f}% "
                        f"col_pen={worst_col:.3f}mm rock_pen={worst_rock:.3f}mm ({time.perf_counter() - t1:.1f}s)",
                        flush=True,
                    )

                if g_idx in sample_frames:
                    deep_pct = 100.0 * frame_deep / max(1, frame_nodes)
                    worst_deep_pct = max(worst_deep_pct, deep_pct)
                    all_pts = np.concatenate([s.reshape(-1, 3) for s in solved_list], axis=0)
                    all_rad = np.concatenate([g["r_flat"] for g in groups], axis=0)
                    all_aid = np.concatenate([np.full(len(g["r_flat"]), ai, dtype=np.int32) for ai, g in enumerate(groups)])
                    cp = cKDTree(all_pts, leafsize=32, balanced_tree=False, compact_nodes=False).query_pairs(
                        r=float(2.0 * all_rad.max()), output_type="ndarray"
                    )
                    if len(cp) > 0:
                        ca, cb = cp[:, 0], cp[:, 1]
                        diff_an = all_aid[ca] != all_aid[cb]
                        if np.any(diff_an):
                            d = np.linalg.norm(all_pts[cb[diff_an]] - all_pts[ca[diff_an]], axis=1)
                            cross_overlaps += int(np.sum(d < (all_rad[ca[diff_an]] + all_rad[cb[diff_an]])))
                    print(
                        f"    [PBD f={g_idx:3d}] deep_overlap={deep_pct:.3f}% "
                        f"col_pen={worst_col:.3f}mm rock_pen={worst_rock:.3f}mm cross={cross_overlaps}",
                        flush=True,
                    )

                all_xyzt = np.zeros((total_paths, 12, 4), dtype=np.float32)
                off = 0
                for s_arr in solved_list:
                    all_xyzt[off : off + len(s_arr), :, :3] = s_arr.astype(np.float32)
                    off += len(s_arr)
                pack_cybrvybe_nodes(all_xyzt).tofile(nf)
                g_idx += 1

    print(
        f"    Baked {total_frames} PBD frames in {time.perf_counter() - t1:.2f}s | "
        f"cross={cross_overlaps}, deep_pct={worst_deep_pct:.3f}%, "
        f"col_pen={worst_col:.3f}mm, rock_pen={worst_rock:.3f}mm, arc_err={worst_arc:.2e}",
        flush=True,
    )
    if cross_overlaps > 0:
        raise RuntimeError(f"Cross-anemone collision violation: {cross_overlaps} overlaps!")
    if worst_deep_pct >= 0.5:
        raise RuntimeError(f"Intra-anemone deep overlap violation: {worst_deep_pct:.3f}% >= 0.5%")
    if worst_col >= 0.05:
        raise RuntimeError(f"Column penetration violation: {worst_col:.3f} mm >= 0.05 mm")
    if worst_rock >= 0.05:
        raise RuntimeError(f"Rock penetration violation: {worst_rock:.3f} mm >= 0.05 mm")
    if not np.isfinite(worst_arc) or worst_arc > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: max_rel_err={worst_arc}")

    out_meta = {
        "total_frames": total_frames,
        "shot_starts": shot_starts,
        "shot_frames": SHOT_FRAMES,
        "fps": FPS,
        "n_anemones": len(anemones),
        "total_tentacles": total_paths,
        "cross_anemone_overlaps": cross_overlaps,
        "worst_deep_overlap_pct": worst_deep_pct,
        "worst_column_pen_mm": worst_col,
        "worst_rock_pen_mm": worst_rock,
        "max_arc_length_rel_err": worst_arc,
        "ground_npy": str(ground_path),
    }
    meta_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, out_meta


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    """Soft underwater sunlight so area strobes & SSS wrap dominate without desert shadows."""
    if shot_name == "magnifica_dropoff":
        return (0.28, 0.88, 0.36, 22000.0, 0.78, 0.94, 1.00, 2250.0, 0.0, 0.44)
    if shot_name == "bta_emerald_macro":
        return (0.24, 0.86, 0.42, 11500.0, 0.88, 0.96, 1.00, 2000.0, 0.0, 0.48)
    if shot_name == "bta_crimson_nook":
        return (0.26, 0.86, 0.40, 12000.0, 0.94, 0.95, 0.98, 2050.0, 0.0, 0.48)
    if shot_name == "bta_golden_macro":
        return (0.26, 0.86, 0.42, 11500.0, 0.94, 0.96, 0.98, 2050.0, 0.0, 0.48)
    return (0.26, 0.89, 0.38, 24000.0, 0.72, 0.92, 1.00, 2400.0, 0.0, 0.40)


def _camera_for_frame(
    shot_name: str, u: float, ground: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    s = smooth01(u)
    if shot_name == "magnifica_dropoff":
        # Unobstructed 30mm glide facing Hero H. magnifica #1 crimson cushion & ochre cascade (clear of mag2 & foreground coral).
        yg = float(sample_grid(ground, -85.0, -70.0, HALF_EXTENT_MM)) * SCALE
        mx, _, mz = world_pt(-85.0, 0.0, -70.0)
        ang = 0.14 + 0.24 * s
        rad = 2.02 - 0.12 * s
        pos = (mx + rad * math.cos(ang), yg + 0.68 + 0.10 * s, mz + rad * math.sin(ang))
        tgt = (mx + 0.04, yg + 0.32, mz)
        return pos, tgt, 30.0, 6.3, math.dist(pos, tgt)

    if shot_name == "bta_emerald_macro":
        # Crisp diagonal 85mm f/6.3 macro across packed pearly-stippled emerald bulbs (bta_bulb.jpg).
        yg = float(sample_grid(ground, -170.0, 235.0, HALF_EXTENT_MM)) * SCALE
        bx, _, bz = world_pt(-170.0, 0.0, 235.0)
        ang = -0.28 + 0.46 * s
        rad = 1.72 - 0.14 * s
        pos = (bx + rad * math.sin(ang), yg + 0.54 - 0.04 * s, bz + rad * math.cos(ang))
        tgt = (bx + 0.02, yg + 0.34, bz)
        return pos, tgt, 85.0, 6.3, math.dist(pos, tgt) * 0.94

    if shot_name == "bta_crimson_nook":
        # Intimate 65mm f/7.1 portrait of velvety ruby-crimson globe cushion nestled in sand-dusted crevice (bta_red.jpg).
        yg = float(sample_grid(ground, 265.0, 220.0, HALF_EXTENT_MM)) * SCALE
        bx, _, bz = world_pt(265.0, 0.0, 220.0)
        ang = -0.42 + 0.48 * s
        rad = 1.56 - 0.12 * s
        pos = (bx + rad * math.sin(ang), yg + 0.78 - 0.06 * s, bz + rad * math.cos(ang))
        tgt = (bx, yg + 0.28, bz)
        return pos, tgt, 65.0, 7.1, math.dist(pos, tgt) * 0.96

    if shot_name == "bta_golden_macro":
        # Tight 85mm f/6.3 macro glide across feathery honey-gold striated cushions & rose tips (bta1.jpg).
        yg = float(sample_grid(ground, 55.0, 265.0, HALF_EXTENT_MM)) * SCALE
        bx, _, bz = world_pt(55.0, 0.0, 265.0)
        ang = -0.22 + 0.44 * s
        rad = 1.74 - 0.14 * s
        pos = (bx + rad * math.sin(ang), yg + 0.64 - 0.05 * s, bz + rad * math.cos(ang))
        tgt = (bx, yg + 0.30, bz)
        return pos, tgt, 85.0, 6.3, math.dist(pos, tgt) * 0.94

    # coral_reef_wide: sweeping 24mm pullback across encrusted coral reef & receding drop-off wall.
    yg = float(sample_grid(ground, 40.0, 30.0, HALF_EXTENT_MM)) * SCALE
    pos = (44.05 - 1.55 * s, yg + 1.05 + 0.68 * s, -0.75 - 2.15 * s)
    tgt = (48.45, yg + 0.22, 0.55)
    return pos, tgt, 24.0, 6.3, math.dist(pos, tgt) * 0.92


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
        sample_us = (0.20, 0.80)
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
        "abyssal",
        "--bounces",
        str(bounces),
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
    ap.add_argument("--mode", choices=("scout", "master"), default="scout")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.50)
    ap.add_argument("--bounces", type=int, default=3)
    ap.add_argument("--hdri", type=Path, default=DEFAULT_HDRI)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    width = args.width or 1920
    height = args.height or 1080
    if not ADAPTER_EXE.is_file():
        print(f"Adapter binary not found: {ADAPTER_EXE}. Run integrations/cybrvybe/build_adapter.py first.", file=sys.stderr)
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, hdri_path, meta = bake_reef_assets(force=args.rebuild)
    if args.hdri != DEFAULT_HDRI:
        hdri_path = args.hdri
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
            track_path, rgba_path, bin_path, nodes_path, hdri_path, width, height,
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
        f_clay = meta["shot_starts"]["magnifica_dropoff"] + int(round(0.50 * (SHOT_FRAMES - 1)))
        pos, tgt, focal, fstop, focus = _camera_for_frame("magnifica_dropoff", 0.50, ground)
        sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("magnifica_dropoff")
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev + 0.30:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint * 2.2:.1f} 1.000 1.000 1.000 {eint * 1.4:.1f} {erot:.2f}"
            for _ in range(PREROLL_PER_SHOT)
        ]
        clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
        clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
        run_renderer(
            clay_track, clay_rgba, bin_path, nodes_path, hdri_path, width, height,
            args.upscaler, args.scale, args.bounces, clay=True,
        )
        clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
        clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(scout_dir / "clay_reef.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_reef", clay_bgr))
        make_contact_sheet(tiles, scout_dir / "scout_sheet.jpg", cols=3)
        print(f"Saved scout stills + sheet to {scout_dir}", flush=True)
        return 0

    mp4_path = OUT_DIR / "cybr_grass_abyssal_rt_rr_showcase.mp4"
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

    clay_jpg = OUT_DIR / "hero_06_clay_reef.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"]["magnifica_dropoff"] + hero_targets["magnifica_dropoff"]
    pos, tgt, focal, fstop, focus = _camera_for_frame(
        "magnifica_dropoff", hero_targets["magnifica_dropoff"] / max(1, SHOT_FRAMES - 1), ground
    )
    sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("magnifica_dropoff")
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev + 0.30:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint * 2.2:.1f} 1.000 1.000 1.000 {eint * 1.4:.1f} {erot:.2f}"
        for _ in range(PREROLL_PER_SHOT)
    ]
    clay_lines.append(clay_lines[0].replace("PREROLL_clay", "clay"))
    clay_track.write_text("\n".join(clay_lines) + "\n", encoding="utf-8")
    run_renderer(
        clay_track, clay_rgba, bin_path, nodes_path, hdri_path, width, height,
        args.upscaler, args.scale, args.bounces, clay=True,
    )
    clay_raw = np.memmap(clay_rgba, dtype=np.uint8, mode="r", shape=(len(clay_lines), height, width, 4))
    clay_bgr = cv2.cvtColor(np.array(clay_raw[-1, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(clay_jpg), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    hero_tiles.append(("06 clay_reef", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_abyssal_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
