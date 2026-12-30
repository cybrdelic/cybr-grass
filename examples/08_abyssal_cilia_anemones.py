"""1080p 24 fps Biologically Authentic Underwater Sea Anemone Reef Showcase.

Modeled directly against real underwater macro photographs (Heteractis magnifica,
Entacmaea quadricolor bubble-tip morphs, and Anemonia sulcata snakelocks):
  - Craggy coral-reef bommie & steep underwater drop-off rock wall (mat 2, --no-tiling)
  - Procedural Snell's-window underwater ocean-water HDRI (ocean_water_2k.hdr)
  - 17 ruffled, lobed smooth muscular sea-anemone columns (mat 5, static UV mesh)
  - 4 giant H. magnifica with golden-spiral soft finger-tentacle carpets (mat 3, sp=6)
  - 7 E. quadricolor with true ampulla/bottle & globe bubble-tip bulbs (mat 6, sp=7)
  - 6 Anemonia snakelocks with long sinuous jade-to-violet tentacles (mat 4, sp=8)

Zero grass, zero reeds, zero bald daisy centers, zero tiled lawn horizon.
All ~9,260 tentacles use pages=6 (24x18) closed-dome tubes animated via exact
float64 arc-length-preserving coherent underwater ocean surge & eddy flow.

Usage:
    python examples/08_abyssal_cilia_anemones.py --mode scout
    python examples/08_abyssal_cilia_anemones.py --mode master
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from cybr_grass import (
    SiteData,
    build_soil_mesh,
    generate_rock_fragments,
    generate_soil_bed,
    pack_cybrvybe_nodes,
    sample_grid,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _write_chunk, _write_grass_chunks

SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
HALF_EXTENT_MM = 650.0
GRID_N = 385
PREROLL_PER_SHOT = 6
FPS = 24
SHOT_FRAMES = 72
NUM_SHOTS = 5
TOTAL_SLOTS = 95985 * 6

ADAPTER_EXE = ROOT / "integrations" / "cybrvybe" / "film-grass.exe"
OUT_DIR = ROOT / "out" / "abyssal_kino"
CACHE_DIR = OUT_DIR / "cache"
DEFAULT_HDRI = CACHE_DIR / "ocean_water_2k.hdr"

SHOT_ORDER = (
    "magnifica_crest",
    "bubble_tip_macro",
    "reef_surge",
    "vortex_eddy",
    "deep_reef_dropoff",
)

# Focal anchors (mm) matching bommie placement below.
HERO_MAG_MM = (45.0, -35.0)
HERO_BTA_MM = (-24.0, 198.0)
BOMMIE_CENTER_MM = (70.0, 40.0)


@dataclass
class AnemoneSpec:
    kind: str  # "magnifica" | "bubbletip" | "snakelocks"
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
    morph: float  # BTA morph: ~0.95 bottle-ampulla, ~0.35 fat globe
    phase: float

    def basis(self) -> np.ndarray:
        """3x3 local-to-world rotation matrix (column 1 is tilted up axis)."""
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


def generate_ocean_hdri(path: Path, width: int = 1024, height: int = 512) -> Path:
    """Generate a procedural Snell's-window underwater equirectangular HDRI (BGR float32)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    elev_deg = 90.0 - 180.0 * v[:, None]  # +90 zenith, 0 horizon, -90 nadir
    az = (u[None, :] * 2.0 * math.pi).astype(np.float32)

    # Gentle water-surface wave ripples inside overhead Snell's window cone.
    ripple = (
        0.55
        + 0.25 * np.sin(az * 7.0 + elev_deg * 0.22)
        + 0.20 * np.cos(az * 13.0 - elev_deg * 0.31)
    )

    rgb = np.zeros((height, width, 3), dtype=np.float32)
    # Abyssal depths (elev < -12): rich deep midnight sapphire.
    deep_col = np.array([0.0005, 0.007, 0.046], dtype=np.float32)
    # Mid-water horizon (-12..38): vivid tropical underwater cobalt-sapphire gradient.
    mid_low = np.array([0.0012, 0.024, 0.165], dtype=np.float32)
    mid_high = np.array([0.007, 0.120, 0.480], dtype=np.float32)
    # Overhead Snell's window (elev > 38): crisp aquatic turquoise-cyan sunlight.
    zenith_col = np.array([0.34, 1.32, 2.05], dtype=np.float32)

    t_low = np.clip((elev_deg + 55.0) / 43.0, 0.0, 1.0)[..., None]
    t_mid = np.clip((elev_deg + 12.0) / 50.0, 0.0, 1.0)[..., None]
    t_snell = np.clip((elev_deg - 38.0) / 28.0, 0.0, 1.0)[..., None]
    t_snell = t_snell * t_snell * (3.0 - 2.0 * t_snell)

    col_lower = deep_col + t_low * (mid_low - deep_col)
    col_mid = mid_low + (t_mid ** 1.25) * (mid_high - mid_low)
    rgb = np.where(elev_deg[..., None] < -12.0, col_lower, col_mid)

    # Subtle diagonal sunlit underwater light-shaft bands descending from Snell's window.
    s_rise = np.clip((elev_deg - 2.0) / 32.0, 0.0, 1.0)
    s_rise = s_rise * s_rise * (3.0 - 2.0 * s_rise)
    s_fall = np.clip((elev_deg - 42.0) / 23.0, 0.0, 1.0)
    s_fall = 1.0 - s_fall * s_fall * (3.0 - 2.0 * s_fall)
    shaft = ((0.5 + 0.5 * np.sin(az * 9.0 + elev_deg * 0.11)) ** 4) * s_rise * s_fall
    rgb = rgb + shaft[..., None] * np.array([0.06, 0.28, 0.46], dtype=np.float32)

    snell_rgb = zenith_col[None, None, :] * (0.82 + 0.34 * ripple[..., None])
    rgb = rgb * (1.0 - t_snell) + snell_rgb * t_snell

    # OpenCV expects BGR channel order for float32 Radiance .hdr output.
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
    """Write a static CybrVybe mesh chunk preserving vertex UVs (slots 3 and 7)."""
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


def _build_reef_bommie(seed: int = 8107) -> tuple[SiteData, list[dict], dict]:
    """Generate craggy coral-reef bommie crest & steep underwater drop-off wall (mat 2)."""
    soil = generate_soil_bed(seed=seed, grid_n=GRID_N, half_extent_mm=HALF_EXTENT_MM)
    coords = np.linspace(-HALF_EXTENT_MM, HALF_EXTENT_MM, GRID_N, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)

    # Elevated craggy bommie crest on center/front-right (+95..+165 mm).
    crest = 152.0 * np.exp(-(((xx - 92.0) / 215.0) ** 2 + ((zz - 52.0) / 205.0) ** 2))
    mag_shoulder = 44.0 * np.exp(-(((xx - HERO_MAG_MM[0]) / 98.0) ** 2 + ((zz - HERO_MAG_MM[1]) / 92.0) ** 2))
    bta_ledge = 72.0 * np.exp(-(((xx - HERO_BTA_MM[0]) / 128.0) ** 2 + ((zz - HERO_BTA_MM[1]) / 112.0) ** 2))
    east_spur = 96.0 * np.exp(-(((xx - 255.0) / 145.0) ** 2 + ((zz - 135.0) / 140.0) ** 2))

    # Dramatic steep underwater drop-off plunging down -240 mm across rear/left into cobalt water.
    t_left = np.clip((-115.0 - xx) / 310.0, 0.0, 1.0)
    t_rear = np.clip((-125.0 - zz) / 300.0, 0.0, 1.0)
    dropoff = -245.0 * np.maximum(t_left**1.45, t_rear**1.55)
    # Extra corner plunge behind magnifica_crest for clean deep-blue open water backdrop.
    dropoff -= 55.0 * np.clip((-90.0 - xx - zz) / 360.0, 0.0, 1.0) ** 1.3

    # Multi-octave rocky crags & coral terrace steps.
    crag = (
        19.0 * np.sin(xx * 0.015 + 0.6 * np.cos(zz * 0.013)) * np.cos(zz * 0.016 - 0.3)
        + 9.5 * np.sin(xx * 0.036 - zz * 0.029)
        + 5.2 * np.cos(xx * 0.068 + zz * 0.058)
        + 2.8 * np.sin(xx * 0.12 - zz * 0.11)
    )
    ground = (soil.height * 1.45 + crest + mag_shoulder + bta_ledge + east_spur + dropoff + crag).astype(np.float32)
    albedo = np.full((*ground.shape, 3), [0.028, 0.035, 0.046], dtype=np.float32)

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

    # Combine 3 boulder scale tiers (2,400 total rugged coral-reef rubble fragments).
    r_small, _ = generate_rock_fragments(ground, count=1500, seed=seed, scale=0.78, half_extent_mm=HALF_EXTENT_MM)
    r_med, _ = generate_rock_fragments(ground, count=720, seed=seed + 31, scale=1.45, half_extent_mm=HALF_EXTENT_MM)
    r_big, _ = generate_rock_fragments(ground, count=180, seed=seed + 79, scale=2.35, half_extent_mm=HALF_EXTENT_MM)

    def merge_meshes(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        v_off = 0
        pos_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], []
        for p in parts:
            pos_l.append(p["positions_mm"])
            nrm_l.append(p["normals"])
            tan_l.append(p["tangents"])
            col_l.append(p["colors"])
            idx_l.append(p["indices"] + v_off)
            v_off += len(p["positions_mm"])
        return {
            "positions_mm": np.concatenate(pos_l, axis=0),
            "normals": np.concatenate(nrm_l, axis=0),
            "tangents": np.concatenate(tan_l, axis=0),
            "colors": np.concatenate(col_l, axis=0),
            "indices": np.concatenate(idx_l, axis=0),
        }

    rocks = merge_meshes([r_small, r_med, r_big])
    return site, soil_patches, rocks


def _layout_anemones(ground: np.ndarray, seed: int = 8231) -> list[AnemoneSpec]:
    """Place 17 biologically authentic sea anemones across the reef bommie & rocky ledges."""
    rng = np.random.default_rng(seed)
    specs: list[AnemoneSpec] = []

    def make_spec(
        kind: str,
        x: float,
        z: float,
        r: float,
        h: float,
        tilt_deg: tuple[float, float],
        col_rgb: tuple[float, float, float],
        tent_rgb: tuple[float, float, float],
        n_tent: int,
        n_lobes: int,
        lobe_amp: float,
        morph: float = 0.0,
    ) -> AnemoneSpec:
        yg = float(sample_grid(ground, x, z, HALF_EXTENT_MM))
        return AnemoneSpec(
            kind=kind,
            x_mm=x,
            y_mm=yg,
            z_mm=z,
            radius_mm=r,
            height_mm=h,
            tilt_x_rad=math.radians(tilt_deg[0]),
            tilt_z_rad=math.radians(tilt_deg[1]),
            yaw_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            col_rgb=col_rgb,
            tent_rgb=tent_rgb,
            n_tentacles=n_tent,
            n_lobes=n_lobes,
            lobe_amp=lobe_amp,
            lobe_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
            morph=morph,
            phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        )

    # 4 Giant Heteractis magnifica (exposed smooth vibrant muscular columns + billowing finger carpets!).
    # Tilt centerpiece outward toward open drop-off (-X/-Z side) so Shot 1 showcases column + overhang!
    specs.extend(
        [
            make_spec(
                "magnifica", HERO_MAG_MM[0], HERO_MAG_MM[1], 60.0, 78.0, (16.0, 18.0),
                col_rgb=(0.92, 0.12, 0.48), tent_rgb=(0.54, 0.74, 0.62),  # Fuchsia column + seafoam-cream fingers (magnifica.jpg)
                n_tent=1100, n_lobes=5, lobe_amp=0.19,
            ),
            make_spec(
                "magnifica", 208.0, -24.0, 54.0, 68.0, (-8.0, -14.0),
                col_rgb=(0.86, 0.08, 0.16), tent_rgb=(0.78, 0.58, 0.30),  # Deep crimson column + golden-tan fingers (magnifica2.jpg)
                n_tent=1000, n_lobes=6, lobe_amp=0.18,
            ),
            make_spec(
                "magnifica", -88.0, 80.0, 48.0, 62.0, (14.0, 20.0),
                col_rgb=(0.74, 0.14, 0.62), tent_rgb=(0.38, 0.76, 0.68),  # Magenta-plum column + seafoam-teal fingers
                n_tent=950, n_lobes=5, lobe_amp=0.17,
            ),
            make_spec(
                "magnifica", 232.0, 148.0, 46.0, 58.0, (10.0, -12.0),
                col_rgb=(0.90, 0.14, 0.44), tent_rgb=(0.78, 0.48, 0.54),  # Fuchsia column + soft rose-ivory fingers
                n_tent=900, n_lobes=4, lobe_amp=0.16,
            ),
        ]
    )

    # 7 Entacmaea quadricolor (Bubble-Tip Anemones): foreground rocky pocket + bommie crevices.
    # Morph values match grass_microdetail.glsl detection:
    #   Emerald-Tip: g > r && g > b (0.18, 0.85, 0.25), morph=0.95 (bottle-ampulla, bta_bulb.jpg)
    #   Rose-Crimson: r > 0.80 && g < 0.25 && b < 0.25 (0.94, 0.10, 0.12), morph=0.35 (fat globe, bta_red.jpg)
    #   Golden-Rose: else (0.72, 0.56, 0.28), morph=0.92 (creamy radial stripes + rose dot, bta1.jpg)
    specs.extend(
        [
            make_spec(
                "bubbletip", -24.0, 166.0, 40.0, 30.0, (16.0, 2.0),
                col_rgb=(0.48, 0.16, 0.24), tent_rgb=(0.18, 0.85, 0.25),  # Hero Emerald-Tip bottle BTA
                n_tent=520, n_lobes=4, lobe_amp=0.12, morph=0.95,
            ),
            make_spec(
                "bubbletip", 48.0, 206.0, 37.0, 28.0, (14.0, -10.0),
                col_rgb=(0.56, 0.10, 0.10), tent_rgb=(0.94, 0.10, 0.12),  # Hero Rose-Crimson globe BTA
                n_tent=460, n_lobes=4, lobe_amp=0.10, morph=0.35,
            ),
            make_spec(
                "bubbletip", -92.0, 222.0, 38.0, 29.0, (15.0, 12.0),
                col_rgb=(0.42, 0.24, 0.14), tent_rgb=(0.72, 0.56, 0.28),  # Hero Golden-Rose striated BTA
                n_tent=480, n_lobes=5, lobe_amp=0.11, morph=0.92,
            ),
            make_spec(
                "bubbletip", -26.0, 266.0, 31.0, 24.0, (18.0, 2.0),
                col_rgb=(0.40, 0.22, 0.12), tent_rgb=(0.72, 0.56, 0.28),  # Foreground Golden-Rose BTA
                n_tent=400, n_lobes=4, lobe_amp=0.10, morph=0.92,
            ),
            make_spec(
                "bubbletip", 118.0, 88.0, 38.0, 29.0, (10.0, -6.0),
                col_rgb=(0.46, 0.14, 0.20), tent_rgb=(0.18, 0.85, 0.25),  # Mid-bommie Emerald-Tip BTA
                n_tent=450, n_lobes=5, lobe_amp=0.11, morph=0.95,
            ),
            make_spec(
                "bubbletip", 156.0, 186.0, 36.0, 28.0, (12.0, -10.0),
                col_rgb=(0.54, 0.08, 0.10), tent_rgb=(0.94, 0.10, 0.12),  # Lower-right Crimson BTA
                n_tent=440, n_lobes=4, lobe_amp=0.10, morph=0.35,
            ),
            make_spec(
                "bubbletip", 122.0, -98.0, 31.0, 23.0, (-10.0, -8.0),
                col_rgb=(0.44, 0.16, 0.22), tent_rgb=(0.18, 0.85, 0.25),  # Rear crevice Emerald-Tip BTA
                n_tent=400, n_lobes=4, lobe_amp=0.10, morph=0.95,
            ),
        ]
    )

    # 6 Anemonia sulcata (Snakelocks): placed cleanly clear of BTA crowns along rocky ledges.
    snakelocks_coords = [
        (-168.0, 142.0, 32.0, 24.0, (14.0, 18.0), 360),
        (-52.0, 42.0, 29.0, 22.0, (10.0, 12.0), 340),
        (116.0, 256.0, 35.0, 28.0, (14.0, -6.0), 380),
        (228.0, 56.0, 34.0, 26.0, (8.0, -14.0), 380),
        (158.0, -18.0, 31.0, 25.0, (6.0, -10.0), 360),
        (-74.0, -138.0, 28.0, 22.0, (-12.0, 16.0), 340),
    ]
    for sx, sz, sr, sh, tilt, nt in snakelocks_coords:
        specs.append(
            make_spec(
                "snakelocks", sx, sz, sr, sh, tilt,
                col_rgb=(0.16, 0.26, 0.20), tent_rgb=(0.12, 0.22, 0.16),
                n_tent=nt, n_lobes=4, lobe_amp=0.12,
            )
        )

    total_t = sum(s.n_tentacles for s in specs)
    print(f"    Placed {len(specs)} authentic sea anemones (total tentacles={total_t})", flush=True)
    return specs


def _oral_disc_point(r_frac: float, theta: float, sp: AnemoneSpec) -> tuple[float, float, float]:
    """Local (x, y, z) on the undulating lobed oral disc matching the column mesh."""
    lobe = 1.0 + sp.lobe_amp * (r_frac ** 1.2) * math.cos(sp.n_lobes * theta + sp.lobe_phase)
    # Secondary gentle ruffle along outer mantle margin for natural magnifica folding.
    ruffle = 0.085 * sp.height_mm * (r_frac ** 1.5) * math.sin(sp.n_lobes * theta + sp.lobe_phase * 0.7)
    rr = sp.radius_mm * r_frac * lobe
    # Shallow fleshy saucer rising smoothly from center mouth (0.86*H) to rolled crown rim (1.01*H).
    yy = sp.height_mm * (0.86 + 0.15 * math.sin(r_frac * math.pi * 0.65)) + ruffle
    return (rr * math.cos(theta), yy, rr * math.sin(theta))


def _build_anemone_column_mesh(specs: list[AnemoneSpec]) -> dict[str, np.ndarray]:
    """Build smooth plump lobed muscular anemone columns + folded oral mantle (mat 5).

    Profile runs from embedded pedal foot center (r=0, y=-0.16*H) -> flared pedal base ->
    plump smooth muscular column -> broad undulating lobed mantle lip overhanging the column ->
    gently cupped oral disc -> closed center (r=0). Single consistent outward winding.
    """
    n_theta = 40
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta + 1, dtype=np.float64)
    u_row = (thetas / (2.0 * math.pi)).astype(np.float32)

    # (r_norm, y_norm, lobe_env, uv_y). Column: [18.0, 18.92]; Oral mantle: [19.95 -> 19.00].
    profile = np.array(
        [
            (0.000, -0.16, 0.00, 18.00),
            (0.800, -0.16, 0.00, 18.02),
            (1.160, -0.05, 0.08, 18.06),  # flared pedal disc gripping reef rock
            (1.100,  0.06, 0.12, 18.12),
            (0.940,  0.18, 0.16, 18.21),
            (0.885,  0.32, 0.22, 18.32),  # plump muscular column body
            (0.895,  0.46, 0.30, 18.44),
            (0.940,  0.60, 0.42, 18.56),
            (1.010,  0.73, 0.56, 18.67),
            (1.075,  0.84, 0.72, 18.77),  # upper swelling column under mantle
            (1.115,  0.93, 0.88, 18.85),  # rolled overhanging parapet
            (1.080,  1.00, 1.00, 18.91),
            (1.005,  1.02, 1.00, 18.94),
            (0.920,  1.00, 0.92, 19.95),  # outer oral disc margin
            (0.760,  0.98, 0.76, 19.78),
            (0.580,  0.95, 0.56, 19.58),
            (0.400,  0.92, 0.36, 19.38),
            (0.220,  0.89, 0.18, 19.20),
            (0.085,  0.87, 0.06, 19.07),
            (0.000,  0.86, 0.00, 19.00),
        ],
        dtype=np.float64,
    )
    n_prof = len(profile)
    n_col = n_theta + 1

    j_idx = np.arange(n_prof - 1, dtype=np.uint32)[:, None]
    i_idx = np.arange(n_theta, dtype=np.uint32)[None, :]
    a = j_idx * n_col + i_idx
    b = (j_idx + 1) * n_col + i_idx
    c = j_idx * n_col + (i_idx + 1)
    d = (j_idx + 1) * n_col + (i_idx + 1)
    base_tris = np.stack([a, b, c, c, b, d], axis=-1).reshape(-1)

    cos_t = np.cos(thetas)[None, :]
    sin_t = np.sin(thetas)[None, :]

    pos_list, uv_list, nrm_list, tan_list, col_list, idx_list = [], [], [], [], [], []
    v_offset = 0
    for sp in specs:
        lobe_wave = np.cos(sp.n_lobes * thetas + sp.lobe_phase)[None, :]
        ruffle_wave = np.sin(sp.n_lobes * thetas + sp.lobe_phase * 0.7)[None, :]
        env = profile[:, 2:3]
        # Subtle fleshy muscular undulation on column + broad overhanging mantle lobes.
        rr = profile[:, 0:1] * sp.radius_mm * (1.0 + sp.lobe_amp * env * lobe_wave)
        yy = profile[:, 1:2] * sp.height_mm + (0.085 * sp.height_mm * (env ** 1.3) * ruffle_wave)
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

        uv_grid = np.empty((n_prof, n_col, 2), dtype=np.float32)
        uv_grid[:, :, 0] = u_row[None, :]
        uv_grid[:, :, 1] = profile[:, 3:4].astype(np.float32)

        cols = np.broadcast_to(np.asarray(sp.col_rgb, dtype=np.float32)[None, :], (n_prof * n_col, 3)).copy()
        pos_list.append(world_p.reshape(-1, 3).astype(np.float32))
        uv_list.append(uv_grid.reshape(-1, 2))
        nrm_list.append(world_n)
        tan_list.append(world_t)
        col_list.append(cols)
        idx_list.append(base_tris + v_offset)
        v_offset += n_prof * n_col

    pos_all = np.concatenate(pos_list, axis=0)
    idx_all = np.concatenate(idx_list, axis=0)
    # Verify outward normals on mid-column (row 6) and upward normals on oral disc (row 16).
    first_nrm = nrm_list[0].reshape(n_prof, n_col, 3)[6, :n_theta]
    first_pos = pos_list[0].reshape(n_prof, n_col, 3)[6, :n_theta]
    c0 = first_pos.mean(axis=0)
    outward_dot = float(np.mean(np.sum(first_nrm * unit(first_pos - c0[None, :]), axis=1)))
    oral_nrm = nrm_list[0].reshape(n_prof, n_col, 3)[16, :n_theta]
    oral_up = float(np.mean(oral_nrm @ specs[0].basis()[:, 1]))
    if outward_dot < 0.7 or oral_up < 0.5:
        raise RuntimeError(f"Column normal check failed: outward_dot={outward_dot:.3f}, oral_up={oral_up:.3f}")

    print(
        f"    Built {len(specs)} smooth lobed anemone columns "
        f"({len(pos_all)} verts, {idx_all.size // 3} tris, col_dot={outward_dot:.3f}, oral_up={oral_up:.3f})",
        flush=True,
    )
    return {
        "positions_mm": pos_all,
        "uvs": np.concatenate(uv_list, axis=0),
        "normals": np.concatenate(nrm_list, axis=0),
        "tangents": np.concatenate(tan_list, axis=0),
        "colors": np.concatenate(col_list, axis=0),
        "indices": idx_all,
    }


def _build_species_tentacles(
    specs: list[AnemoneSpec],
    kind: str,
    species_code: float,
    start_offset: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Seed tentacles across the ENTIRE lobed oral disc via golden-angle Vogel spiral (ZERO bald center!)."""
    rng = np.random.default_rng(seed)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0

    rest_list: list[np.ndarray] = []
    organ_list: list[list[float]] = []
    base_dir_list: list[np.ndarray] = []
    seg_lens_list: list[np.ndarray] = []
    roots_list: list[np.ndarray] = []
    r_frac_list: list[float] = []
    az_list: list[float] = []
    phase_list: list[float] = []

    offset = start_offset
    for sp in specs:
        if sp.kind != kind:
            continue
        rot = sp.basis()
        up = rot[:, 1]
        base_pos = np.array([sp.x_mm, sp.y_mm, sp.z_mm], dtype=np.float64)
        n = sp.n_tentacles
        r_min = 0.07 if kind == "magnifica" else (0.06 if kind == "bubbletip" else 0.08)
        r_max = 0.98 if kind == "magnifica" else 0.96

        for k in range(n):
            frac_i = (k + 0.5) / n
            r_frac = r_min + (r_max - r_min) * math.sqrt(frac_i)
            theta = k * golden_angle + sp.yaw_rad + float(rng.normal(0.0, 0.06))
            ax, ay, az_y = _oral_disc_point(r_frac, theta, sp)
            # Embed 2.5-4 mm into the fleshy oral disc so zero roots float.
            anchor_local = np.array([ax, ay - 3.2, az_y], dtype=np.float64)
            anchor_world = rot @ anchor_local + base_pos

            rad_local = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float64)
            tang_local = np.array([-math.sin(theta), 0.0, math.cos(theta)], dtype=np.float64)
            rad_world = rot @ rad_local
            tang_world = rot @ tang_local

            if kind == "magnifica":
                # Soft uniform-diameter finger carpet: slightly shorter center, lush billowing rim overhang!
                length_mm = sp.radius_mm * (0.98 + 0.56 * (r_frac ** 1.1)) * float(rng.uniform(0.88, 1.14))
                w_mm = float(rng.uniform(2.0, 2.7)) * (0.92 + 0.14 * (sp.radius_mm / 60.0))
                out_flare = 0.14 + 1.02 * (r_frac ** 1.35)
                up_base = 1.05 - 0.54 * (r_frac ** 1.4)
                droop = 0.34 * (r_frac ** 1.8) * (s_seg ** 1.7)
                curl_up = 0.28 * (s_seg ** 2.3)
                sinuous = 0.16 * np.sin(math.pi * 1.4 * s_seg + float(rng.uniform(0.0, 6.283)))
            elif kind == "bubbletip":
                # Tightly packed shoulder-to-shoulder ampulla/globe bubble-tips fanning softly outward!
                length_mm = sp.radius_mm * (0.85 + 0.36 * r_frac) * float(rng.uniform(0.86, 1.16))
                if sp.morph < 0.6:
                    # Globe morph (bta_red.jpg): shorter plumper packed balloons.
                    length_mm *= 0.80
                    w_mm = float(rng.uniform(3.2, 3.8))
                else:
                    w_mm = float(rng.uniform(2.7, 3.5))
                out_flare = 0.12 + 0.88 * (r_frac ** 1.2)
                up_base = 1.02 - 0.42 * r_frac
                droop = 0.12 * r_frac * s_seg
                curl_up = 0.24 * (s_seg ** 2.0)
                sinuous = 0.10 * np.sin(math.pi * s_seg + float(rng.uniform(0.0, 6.283)))
            else:
                # Anemonia snakelocks: long sinuous flowing jade-to-violet tuft!
                length_mm = sp.radius_mm * float(rng.uniform(2.2, 3.0))
                w_mm = float(rng.uniform(1.6, 2.2))
                out_flare = 0.18 + 1.08 * (r_frac ** 1.1)
                up_base = 0.96 - 0.46 * r_frac
                droop = 0.28 * (s_seg ** 1.5)
                curl_up = 0.40 * np.sin(math.pi * 1.3 * s_seg)
                sinuous = 0.36 * np.sin(math.pi * 2.1 * s_seg + float(rng.uniform(0.0, 6.283)))

            seg_l = np.full(11, length_mm / 11.0, dtype=np.float64)
            r_comp = out_flare * (0.55 + 0.65 * s_seg)
            y_comp = up_base - droop + curl_up
            dirs = (
                rad_world[None, :] * r_comp[:, None]
                + up[None, :] * y_comp[:, None]
                + tang_world[None, :] * sinuous[:, None]
            )
            dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=1, keepdims=True))

            rest_pts = np.empty((12, 3), dtype=np.float64)
            rest_pts[0] = anchor_world
            rest_pts[1:] = anchor_world[None, :] + np.cumsum(dirs * seg_l[:, None], axis=0)
            rest_list.append(rest_pts.astype(np.float32))

            # Subtle jitter (keep well inside BTA morph detection thresholds!).
            jit = rng.uniform(0.96, 1.04, 3).astype(np.float32)
            t_rgb = np.clip(np.asarray(sp.tent_rgb, dtype=np.float32) * jit, 0.02, 1.0)
            # Stalk layout: [offset, w, species, pages, r, g, b, age(morph), az, tag, twist, seed]
            organ_list.append(
                [
                    float(offset),
                    float(w_mm),
                    float(species_code),
                    6.0,  # ALL ~9,260 tentacles use lush 24x18 closed-dome tubes!
                    float(t_rgb[0]),
                    float(t_rgb[1]),
                    float(t_rgb[2]),
                    float(sp.morph),
                    float(theta),
                    -1001.0,
                    0.0,
                    float(rng.random()),
                ]
            )
            roots_list.append(anchor_world)
            base_dir_list.append(dirs)
            seg_lens_list.append(seg_l)
            r_frac_list.append(r_frac)
            az_list.append(theta)
            phase_list.append(sp.phase + float(rng.uniform(0.0, 1.2)))
            offset += 12

    print(f"    Built {len(rest_list)} {kind} tentacles (species={int(species_code)}, pages=6)", flush=True)
    return {
        "rest_paths": np.asarray(rest_list, dtype=np.float32),
        "organs": np.asarray(organ_list, dtype=np.float32),
        "roots": np.asarray(roots_list, dtype=np.float64),
        "base_dirs": np.asarray(base_dir_list, dtype=np.float64),
        "seg_lens": np.asarray(seg_lens_list, dtype=np.float64),
        "r_frac": np.asarray(r_frac_list, dtype=np.float64),
        "az": np.asarray(az_list, dtype=np.float64),
        "phase": np.asarray(phase_list, dtype=np.float64),
    }


def _integrate_arc_length(roots: np.ndarray, dirs: np.ndarray, seg_lens: np.ndarray) -> np.ndarray:
    """Integrate normalized segment directions in float64 preserving exact segment lengths."""
    norm = np.linalg.norm(dirs, axis=2, keepdims=True)
    unit_d = dirs / np.maximum(1.0e-12, norm)
    out = np.empty((len(roots), 12, 3), dtype=np.float64)
    out[:, 0, :] = roots
    out[:, 1:, :] = roots[:, None, :] + np.cumsum(unit_d * seg_lens[:, :, None], axis=1)
    return out


def _surge_frame(
    group: dict[str, np.ndarray],
    t_sec: float,
    surge_amp: float,
    sway_amp: float,
    eddy_mix: float,
    st_profile: np.ndarray,
) -> np.ndarray:
    """Coherent rolling underwater ocean-surge wave with inertial base-to-tip lag + optional eddy."""
    roots = group["roots"]
    base_dirs = group["base_dirs"]
    seg_lens = group["seg_lens"]
    ph = group["phase"][:, None]
    az = group["az"][:, None]
    s = st_profile[None, :]

    rx = roots[:, 0:1] - BOMMIE_CENTER_MM[0]
    rz = roots[:, 2:3] - BOMMIE_CENTER_MM[1]

    # Coherent ocean surge sweeping smoothly across the entire reef bommie with silky tip lag.
    wave_p = 1.45 * t_sec - (rx * 0.0085 + rz * 0.0055) - s * 2.4
    sx = surge_amp * (0.72 * np.sin(wave_p) + 0.28 * np.cos(0.9 * wave_p + 0.7)) * s
    sz = surge_amp * (0.52 * np.cos(wave_p * 0.92) + 0.22 * np.sin(1.1 * wave_p)) * s
    sy = surge_amp * 0.14 * np.sin(wave_p + 0.5) * s

    # Gentle individual metachronal breathing ripple.
    meta = np.sin(2.1 * t_sec - az * 2.0 + ph + s * 2.0)
    meta2 = np.cos(1.7 * t_sec + az * 1.5 - ph * 0.7 + s * 2.5)
    dirs = base_dirs.copy()
    dirs[:, :, 0] += sx + sway_amp * meta * s
    dirs[:, :, 2] += sz + sway_amp * meta2 * s
    dirs[:, :, 1] += sy + sway_amp * 0.16 * meta * s

    if eddy_mix > 0.0:
        r = np.maximum(22.0, np.hypot(rx, rz))
        tx = -rz / r
        tz = rx / r
        ring = np.exp(-((r - 145.0) / 170.0) ** 2)
        swirl = eddy_mix * (0.45 + 0.85 * ring) * s
        dirs[:, :, 0] += tx * swirl
        dirs[:, :, 2] += tz * swirl

    # Keep overhangs natural without poking back through the column.
    dirs[:, :, 1] = np.maximum(-0.34, dirs[:, :, 1])
    return _integrate_arc_length(roots, dirs, seg_lens)


def _build_marine_snow(
    ground: np.ndarray,
    start_offset: int,
    count: int = 420,
    seed: int = 8461,
) -> dict[str, np.ndarray]:
    """Generate 3D drifting marine snow micro-flakes (species=9, pages=2, mat=4) clear of all cameras."""
    rng = np.random.default_rng(seed)
    cam_pts_mm: list[tuple[float, float, float]] = []
    for shot_name in SHOT_ORDER:
        for k in range(20):
            pos, *_ = _camera_for_frame(shot_name, k / 19.0, ground)
            cam_pts_mm.append(((pos[0] - ORIGIN_X) / SCALE, pos[1] / SCALE, pos[2] / SCALE))
    cam_arr = np.asarray(cam_pts_mm, dtype=np.float64)
    min_clear2 = 105.0 * 105.0  # >= 0.84 m (>0.72 m + drift margin) clearance from every camera pose

    centers: list[list[float]] = []
    while len(centers) < count:
        x = float(rng.uniform(-520.0, 520.0))
        z = float(rng.uniform(-520.0, 520.0))
        yg = float(sample_grid(ground, x, z, HALF_EXTENT_MM))
        y = float(yg + rng.uniform(35.0, 340.0))
        d2 = np.sum((cam_arr - np.array([x, y, z], dtype=np.float64)) ** 2, axis=1)
        if np.any(d2 < min_clear2):
            continue
        centers.append([x, y, z])

    c_arr = np.asarray(centers, dtype=np.float64)
    # Tiny non-degenerate vertical offset on spine slots 0..11 so culm.glsl axis is finite (0,1,0).
    spine_dz = (np.arange(12, dtype=np.float64) * 0.01)[None, :, None]
    up_off = np.zeros((1, 12, 3), dtype=np.float64)
    up_off[:, :, 1] = spine_dz[:, :, 0]
    rest = (c_arr[:, None, :] + up_off).astype(np.float32)

    offsets = start_offset + np.arange(count, dtype=np.float32) * 12.0
    organs = np.empty((count, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = rng.uniform(0.34, 0.78, count).astype(np.float32)
    organs[:, 2] = 9.0      # species == 9 -> marine snow micro-flake in culm.glsl
    organs[:, 3] = 2.0      # 12x12 sphere flake mesh
    organs[:, 4:7] = np.array([0.75, 0.90, 1.00], dtype=np.float32)
    organs[:, 7] = 0.0
    organs[:, 8] = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
    organs[:, 9] = -1001.0
    organs[:, 10] = 0.0
    organs[:, 11] = rng.random(count).astype(np.float32)

    print(f"    Built {count} 3D drifting marine snow motes (species=9, pages=2, mat=4)", flush=True)
    return {
        "rest_paths": rest,
        "organs": organs,
        "centers": c_arr,
        "phase": rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float64),
        "speed": rng.uniform(0.65, 1.35, count).astype(np.float64),
        "up_off": up_off,
    }


def _mote_frame(motes: dict[str, np.ndarray], t_sec: float, surge_amp: float) -> np.ndarray:
    """Gentle 3D underwater drift + slow thermal vertical oscillation for marine snow."""
    c = motes["centers"].copy()
    ph = motes["phase"]
    sp = motes["speed"]
    c[:, 0] += (10.0 * surge_amp + 4.5) * np.sin(0.55 * t_sec * sp + ph) + 1.8 * t_sec * (sp - 1.0)
    c[:, 2] += (8.5 * surge_amp + 4.0) * np.cos(0.48 * t_sec * sp + ph * 1.3)
    c[:, 1] += 6.5 * np.sin(0.38 * t_sec * sp + ph * 0.7)
    return (c[:, None, :] + motes["up_off"]).astype(np.float32)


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
    print("[1/3] Generating procedural Snell's-window ocean HDRI (ocean_water_2k.hdr)...", flush=True)
    generate_ocean_hdri(hdri_path, width=1024, height=512)

    print("[2/3] Building craggy reef bommie & authentic sea-anemone colony (anemone_reef.bin)...", flush=True)
    site, soil_patches, rocks = _build_reef_bommie(seed=8107)
    np.save(ground_path, site.ground)

    anemones = _layout_anemones(site.ground, seed=8231)
    columns = _build_anemone_column_mesh(anemones)

    mag_g = _build_species_tentacles(anemones, "magnifica", 6.0, 0, seed=8311)
    n_mag = len(mag_g["rest_paths"])
    bta_g = _build_species_tentacles(anemones, "bubbletip", 7.0, n_mag * 12, seed=8329)
    n_bta = len(bta_g["rest_paths"])
    snk_g = _build_species_tentacles(anemones, "snakelocks", 8.0, (n_mag + n_bta) * 12, seed=8353)
    n_snk = len(snk_g["rest_paths"])
    motes = _build_marine_snow(site.ground, (n_mag + n_bta + n_snk) * 12, count=420, seed=8461)
    n_motes = len(motes["rest_paths"])

    total_paths = n_mag + n_bta + n_snk + n_motes
    if total_paths * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total paths {total_paths} exceed CYBRVYBE_META_BASE slot cap!")

    all_rest = np.concatenate(
        [mag_g["rest_paths"], bta_g["rest_paths"], snk_g["rest_paths"], motes["rest_paths"]], axis=0
    )
    with bin_path.open("wb") as f:
        for patch in soil_patches:
            _write_chunk(
                f, 2, patch["positions_mm"], patch["normals"], patch["tangents"], patch["colors"], patch["indices"], SCALE, ORIGIN
            )
        _write_chunk(
            f, 2, rocks["positions_mm"], rocks["normals"], rocks["tangents"], rocks["colors"], rocks["indices"], SCALE, ORIGIN
        )
        # Smooth plump lobed muscular anemone columns + oral mantle (mat 5, static UV mesh).
        _write_mesh_chunk_uv(
            f, 5, columns["positions_mm"], columns["uvs"], columns["normals"], columns["tangents"], columns["colors"], columns["indices"]
        )
        # Dynamic pages=6 (24x18) tentacle meshes matching culm.glsl species 6, 7, 8 + pages=2 marine snow motes (sp=9).
        _write_grass_chunks(f, 3, all_rest, mag_g["organs"], SCALE, ORIGIN)
        _write_grass_chunks(f, 6, all_rest, bta_g["organs"], SCALE, ORIGIN)
        _write_grass_chunks(f, 4, all_rest, snk_g["organs"], SCALE, ORIGIN)
        _write_grass_chunks(f, 4, all_rest, motes["organs"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"paths={total_paths}: {n_mag} magnifica + {n_bta} bubbletip + {n_snk} snakelocks + {n_motes} motes) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    print("[3/3] Baking 360 float64 arc-length-preserving surge & eddy frames (anemone_reef.nodes)...", flush=True)
    t1 = time.perf_counter()
    st_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.25
    shot_starts: dict[str, int] = {}
    max_rel_err = 0.0
    total_frames = NUM_SHOTS * SHOT_FRAMES

    with nodes_path.open("wb") as nf:
        g_idx = 0
        for shot_name in SHOT_ORDER:
            shot_starts[shot_name] = g_idx
            for f_local in range(SHOT_FRAMES):
                u = f_local / max(1, SHOT_FRAMES - 1)
                t_sec = g_idx / FPS

                if shot_name == "magnifica_crest":
                    surge, sway, eddy = 0.36 + 0.14 * math.sin(u * math.pi), 0.12, 0.0
                elif shot_name == "bubble_tip_macro":
                    surge, sway, eddy = 0.16 + 0.08 * math.sin(u * math.pi), 0.14, 0.0
                elif shot_name == "reef_surge":
                    surge, sway, eddy = 0.52 + 0.24 * math.sin(u * math.pi), 0.14, 0.0
                elif shot_name == "vortex_eddy":
                    surge, sway, eddy = 0.18, 0.12, 0.92 * smooth01(u * 1.15)
                else:
                    surge, sway, eddy = 0.34 + 0.10 * math.sin(u * math.pi), 0.12, 0.28 * (1.0 - u)

                m_xyz = _surge_frame(mag_g, t_sec, surge * 1.05, sway, eddy, st_profile)
                b_xyz = _surge_frame(bta_g, t_sec, surge * 0.58, sway * 0.85, eddy * 0.65, st_profile)
                s_xyz = _surge_frame(snk_g, t_sec, surge * 1.25, sway * 1.20, eddy * 1.05, st_profile)

                if g_idx in (0, 120, 250):
                    for xyz, lens in ((m_xyz, mag_g["seg_lens"]), (b_xyz, bta_g["seg_lens"]), (s_xyz, snk_g["seg_lens"])):
                        dl = np.linalg.norm(np.diff(xyz, axis=1), axis=2)
                        err = float(np.max(np.abs(dl - lens) / lens))
                        max_rel_err = max(max_rel_err, err)

                all_xyzt = np.zeros((total_paths, 12, 4), dtype=np.float32)
                all_xyzt[:n_mag, :, :3] = m_xyz.astype(np.float32)
                all_xyzt[n_mag : n_mag + n_bta, :, :3] = b_xyz.astype(np.float32)
                all_xyzt[n_mag + n_bta : n_mag + n_bta + n_snk, :, :3] = s_xyz.astype(np.float32)
                all_xyzt[n_mag + n_bta + n_snk :, :, :3] = _mote_frame(motes, t_sec, surge)
                pack_cybrvybe_nodes(all_xyzt).tofile(nf)
                g_idx += 1

    if not np.isfinite(max_rel_err) or max_rel_err > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: max_rel_err={max_rel_err}")

    out_meta = {
        "total_frames": total_frames,
        "shot_starts": shot_starts,
        "shot_frames": SHOT_FRAMES,
        "fps": FPS,
        "n_anemones": len(anemones),
        "n_magnifica": n_mag,
        "n_bubbletip": n_bta,
        "n_snakelocks": n_snk,
        "n_motes": n_motes,
        "max_arc_length_rel_err": max_rel_err,
        "ground_npy": str(ground_path),
    }
    meta_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(
        f"    Baked {total_frames} frames ({nodes_path.stat().st_size / (1024**3):.2f} GiB) "
        f"in {time.perf_counter() - t1:.2f}s (max_rel_err={max_rel_err:.2e})",
        flush=True,
    )
    return bin_path, nodes_path, hdri_path, out_meta


def _shot_lighting(shot_name: str) -> tuple[float, ...]:
    """Return (sunX, sunY, sunZ, sunInt, sunR, sunG, sunB, envInt, envRotDeg, ev)."""
    if shot_name == "magnifica_crest":
        return (0.26, 0.88, 0.40, 46000.0, 0.12, 0.64, 1.00, 1450.0, 0.0, 0.36)
    if shot_name == "bubble_tip_macro":
        return (0.22, 0.86, 0.46, 48000.0, 0.58, 0.88, 1.00, 1350.0, 0.0, 0.34)
    if shot_name == "reef_surge":
        return (0.30, 0.88, 0.36, 48000.0, 0.12, 0.64, 1.00, 1450.0, 0.0, 0.36)
    if shot_name == "vortex_eddy":
        return (0.18, 0.92, 0.34, 52000.0, 0.12, 0.64, 1.00, 1500.0, 0.0, 0.40)
    # deep_reef_dropoff
    return (0.28, 0.88, 0.38, 46000.0, 0.12, 0.64, 1.00, 1450.0, 0.0, 0.30)


def _camera_for_frame(
    shot_name: str, u: float, ground: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]:
    """Return (pos_xyz, target_xyz, focal_mm, f_stop, focus_dist_m)."""
    s = smooth01(u)
    if shot_name == "magnifica_crest":
        # Unobstructed hero arc from the wide-open cobalt drop-off side showing smooth fuchsia column + rounded canopy!
        yg = float(sample_grid(ground, HERO_MAG_MM[0], HERO_MAG_MM[1], HALF_EXTENT_MM)) * SCALE
        mx, _, mz = world_pt(HERO_MAG_MM[0], 0.0, HERO_MAG_MM[1])
        ang = -2.85 + 0.60 * s
        rad = 3.25 - 0.35 * s
        pos = (mx + rad * math.cos(ang), yg + 0.54 + 0.26 * s, mz + rad * math.sin(ang))
        tgt = (mx + 0.04, yg + 0.50, mz)
        return pos, tgt, 38.0, 5.0, math.dist(pos, tgt)

    if shot_name == "bubble_tip_macro":
        # Crisp f/6.3 macro centered on the non-overlapping 3-morph trio: Golden-Rose, Emerald-Tip & Rose-Crimson globe!
        yg = float(sample_grid(ground, HERO_BTA_MM[0], HERO_BTA_MM[1], HALF_EXTENT_MM)) * SCALE
        bx, _, bz = world_pt(HERO_BTA_MM[0], 0.0, HERO_BTA_MM[1])
        ang = -0.34 + 0.58 * s
        rad = 2.48 - 0.30 * s
        pos = (bx + rad * math.sin(ang), yg + 1.50 - 0.14 * s, bz + rad * math.cos(ang))
        tgt = (bx, yg + 0.22, bz)
        return pos, tgt, 46.0, 6.3, math.dist(pos, tgt) * 0.96

    if shot_name == "reef_surge":
        # Sweeping reef-wall tracking pass capturing all three species billowing together over craggy rock.
        yg = float(sample_grid(ground, BOMMIE_CENTER_MM[0], BOMMIE_CENTER_MM[1], HALF_EXTENT_MM)) * SCALE
        pos = (46.15 + 1.45 * s, yg + 1.15 - 0.12 * s, 3.35 - 0.45 * s)
        tgt = (48.55 + 0.25 * s, yg + 0.28, 0.35)
        return pos, tgt, 38.0, 5.0, math.dist(pos, tgt) * 0.94

    if shot_name == "vortex_eddy":
        # Overhead-to-3/4 crane shot over the dense velvety anemone colony swirling in a deep-sea eddy.
        yg = float(sample_grid(ground, BOMMIE_CENTER_MM[0], BOMMIE_CENTER_MM[1], HALF_EXTENT_MM)) * SCALE
        cx, _, cz = world_pt(BOMMIE_CENTER_MM[0], 0.0, BOMMIE_CENTER_MM[1])
        pos = (cx - 0.65 + 0.55 * s, yg + 2.45 + 1.05 * s, cz + 3.25 - 0.75 * s)
        tgt = (cx, yg + 0.18, cz + 0.12)
        return pos, tgt, 35.0, 5.6, math.dist(pos, tgt)

    # deep_reef_dropoff: dramatic pullback into open deep cobalt ocean water revealing the bommie silhouette.
    yg = float(sample_grid(ground, BOMMIE_CENTER_MM[0], BOMMIE_CENTER_MM[1], HALF_EXTENT_MM)) * SCALE
    pos = (46.40 - 1.65 * s, yg + 0.95 + 0.85 * s, -0.85 - 2.35 * s)
    tgt = (48.62, yg + 0.16, 0.42)
    return pos, tgt, 32.0, 5.6, math.dist(pos, tgt) * 0.94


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
    ap.add_argument("--bounces", type=int, default=2)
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
        f_clay = meta["shot_starts"]["vortex_eddy"] + int(round(0.75 * (SHOT_FRAMES - 1)))
        pos, tgt, focal, fstop, focus = _camera_for_frame("vortex_eddy", 0.75, ground)
        sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("vortex_eddy")
        clay_lines = [
            f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
            f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev + 0.35:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint * 2.2:.1f} 1.000 1.000 1.000 {eint * 2.8:.1f} {erot:.2f}"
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
        cv2.imwrite(str(scout_dir / "clay_vortex_eddy.jpg"), clay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        tiles.append(("clay_vortex_eddy", clay_bgr))
        make_contact_sheet(tiles, scout_dir / "scout_sheet.jpg", cols=3)
        print(f"Saved scout stills + sheet to {scout_dir}", flush=True)
        return 0

    mp4_path = OUT_DIR / "cybr_grass_abyssal_rt_rr_showcase.mp4"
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

    clay_jpg = OUT_DIR / "hero_06_clay_vortex_eddy.jpg"
    clay_track = CACHE_DIR / "track_clay_master.txt"
    clay_rgba = CACHE_DIR / "frames_clay_master.rgba"
    f_clay = meta["shot_starts"]["vortex_eddy"] + hero_targets["vortex_eddy"]
    pos, tgt, focal, fstop, focus = _camera_for_frame(
        "vortex_eddy", hero_targets["vortex_eddy"] / max(1, SHOT_FRAMES - 1), ground
    )
    sx, sy, sz, sint, sr, sg, sb, eint, erot, ev = _shot_lighting("vortex_eddy")
    clay_lines = [
        f"PREROLL_clay {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} {tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {f_clay} 0.0 {ev + 0.35:.3f} {sx:.4f} {sy:.4f} {sz:.4f} {sint * 2.2:.1f} 1.000 1.000 1.000 {eint * 2.8:.1f} {erot:.2f}"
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
    hero_tiles.append(("06 clay vortex eddy", clay_bgr))

    sheet_path = OUT_DIR / "cybr_grass_abyssal_contact_sheet.jpg"
    make_contact_sheet(hero_tiles, sheet_path, cols=3)
    print(f"Encoded {kept} frames -> {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"Saved contact sheet -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
