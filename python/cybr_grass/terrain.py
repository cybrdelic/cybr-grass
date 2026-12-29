"""Soil relief, hydrological competition, rock fragments, and root strands.

All coordinates are in millimetres (Y-up). The default terrain domain is a
1 m x 1 m patch spanning [-500, 500] mm in X and Z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class SoilBed:
    """Initial authored soil bed before seasonal ecological simulation."""

    height: np.ndarray
    compaction: np.ndarray
    moisture: np.ndarray
    albedo: np.ndarray
    half_extent_mm: float = 500.0

    @property
    def grid_n(self) -> int:
        return int(self.height.shape[0])


@dataclass
class SiteData:
    """Ecological site state after running the daily hydrological season model."""

    ground: np.ndarray
    xy: np.ndarray
    species: np.ndarray
    age: np.ndarray
    energy: np.ndarray
    light: np.ndarray
    wet: np.ndarray
    humus: np.ndarray
    dead: np.ndarray
    albedo: np.ndarray
    soil: SoilBed

    @property
    def half_extent_mm(self) -> float:
        return self.soil.half_extent_mm

    @property
    def grid_n(self) -> int:
        return int(self.ground.shape[0])

    @property
    def living_count(self) -> int:
        return int(len(self.xy))


def unit(v: np.ndarray) -> np.ndarray:
    """Normalize vectors along the last axis with zero-length protection."""
    arr = np.asarray(v, dtype=np.float32)
    denom = np.maximum(1.0e-10, np.linalg.norm(arr, axis=-1, keepdims=True))
    return arr / denom


def grid_indices(n: int, m: int, count: int = 1, close: bool = False) -> np.ndarray:
    """Generate triangle indices for a stack of (n, m) vertex grids."""
    ix = np.arange(n * m * count, dtype=np.int32).reshape(count, n, m)[:, :-1]
    a = ix if close else ix[:, :, :-1]
    b = np.roll(ix, -1, axis=-1) if close else a + 1
    return np.stack([a, a + m, b, b, a + m, b + m], axis=-1).reshape(-1).astype(np.uint32)


def sample_grid(
    array: np.ndarray,
    x: np.ndarray | float,
    z: np.ndarray | float,
    half_extent_mm: float = 500.0,
) -> np.ndarray:
    """Nearest-sample a square height/field grid in millimetre coordinates."""
    n = array.shape[0]
    scale = (n - 1) / (2.0 * half_extent_mm)
    xi = np.clip(np.rint((np.asarray(x) + half_extent_mm) * scale).astype(int), 0, n - 1)
    zi = np.clip(np.rint((np.asarray(z) + half_extent_mm) * scale).astype(int), 0, n - 1)
    return array[zi, xi]


def _variation(rng: np.random.Generator, freq: int, grid_n: int) -> np.ndarray:
    k = max(2, int(freq))
    return cv2.resize(
        rng.standard_normal((k, k), dtype=np.float32),
        (grid_n, grid_n),
        interpolation=cv2.INTER_CUBIC,
    )


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def generate_soil_bed(
    seed: int = 8317,
    grid_n: int = 1001,
    half_extent_mm: float = 500.0,
) -> SoilBed:
    """Generate a deterministic loam soil bed with a compacted depression."""
    rng = np.random.default_rng(seed)
    coords = np.linspace(-half_extent_mm, half_extent_mm, grid_n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)
    fscale = grid_n / 1001.0

    ridge = _variation(rng, 5, grid_n) * 7.0 + _variation(rng, 14, grid_n) * 2.4
    r = np.hypot((xx - 27.0 + 0.35 * zz) / 134.0, (zz - 43.0) / 97.0)
    path = np.exp(-np.maximum(0.0, r - 0.29) ** 2 * 2.52)
    compact = np.clip(
        path * 1.11
        + 0.19 * _variation(rng, 12, grid_n)
        + 0.09 * _variation(rng, 40, grid_n),
        0.0,
        1.0,
    )
    h = (
        ridge
        + _variation(rng, 30, grid_n) * 1.32
        + _variation(rng, 72, grid_n) * 0.84
        - 10.0 * path
    )
    moist = np.clip(
        0.44 - 0.03 * h + 0.17 * _variation(rng, 9, grid_n) - 0.32 * compact,
        0.0,
        1.0,
    )
    grain = _variation(rng, max(4, round(404 * fscale)), grid_n)
    clod = np.maximum(0.0, _variation(rng, max(4, round(163 * fscale)), grid_n) + 0.32 * grain)
    h = (
        h
        + clod * 1.6
        + 0.54 * grain
        + 0.23 * _variation(rng, max(4, round(909 * fscale)), grid_n)
    )
    bright = np.exp(
        0.21 * _variation(rng, 43, grid_n) + 0.3 * grain + 0.2 * clod - 0.75 * moist
    )
    rgb = bright[:, :, None] * np.array([0.116, 0.060, 0.029], dtype=np.float32)
    rgb[:, :, 1] *= 1.0 + 0.29 * moist
    rgb[:, :, 2] *= 1.0 + 0.39 * moist
    return SoilBed(
        height=h.astype(np.float32),
        compaction=compact.astype(np.float32),
        moisture=moist.astype(np.float32),
        albedo=rgb.astype(np.float32),
        half_extent_mm=float(half_extent_mm),
    )


def simulate_season(
    soil: SoilBed | None = None,
    days: int = 56,
    initial_sites: int = 1640,
    seed: int = 9274,
    sim_res: int = 128,
    survival_threshold: float = 0.11,
) -> SiteData:
    """Run the daily reduced hydrological, shading, and clonal competition model."""
    if soil is None:
        soil = generate_soil_bed()

    rng = np.random.default_rng(seed)
    half = soil.half_extent_mm
    span = 2.0 * half
    u = rng.uniform

    def down(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, (sim_res, sim_res), interpolation=cv2.INTER_AREA)

    def up(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, soil.height.shape, interpolation=cv2.INTER_CUBIC)

    z = down(soil.height).astype(np.float32)
    wear = down(soil.compaction).astype(np.float32)
    capacity = 9.0 + 14.0 * down(soil.moisture) - 4.0 * wear
    soil_water = capacity * 0.62
    nutrient_var = cv2.resize(
        rng.standard_normal((19, 19), dtype=np.float32),
        (sim_res, sim_res),
        interpolation=cv2.INTER_CUBIC,
    )
    nutrient = np.clip(0.84 + 0.19 * nutrient_var, 0.25, 1.0).astype(np.float32)
    humus = np.zeros_like(z)
    water = np.zeros_like(z)
    edge = np.zeros_like(z)
    edge[[0, -1], :] = 1.0
    edge[:, [0, -1]] = 1.0
    light = np.ones_like(z)
    layer = np.zeros_like(z)

    margin = half * 0.978
    loc = rng.uniform(-margin, margin, (initial_sites, 2))
    gene = rng.choice(3, len(loc), p=[0.43, 0.34, 0.23])
    mass = rng.uniform(0.045, 0.19, len(loc))
    birth = np.zeros(len(loc), dtype=int)
    vigor = rng.lognormal(0.0, 0.136, len(loc))

    rain = u(0.0, 1.0, days)
    rain = np.where(rain < 0.26, u(2.0, 14.0, days), 0.03)
    spread_days = {8, 16, 24, 32, 40}
    inv_span = sim_res / span

    x_idx = np.clip(((loc[:, 0] + half) * inv_span).astype(int), 0, sim_res - 1)
    y_idx = np.clip(((loc[:, 1] + half) * inv_span).astype(int), 0, sim_res - 1)

    for day in range(days):
        water += rain[day]
        soak = np.minimum(water, np.minimum(np.maximum(0.0, capacity - soil_water), 4.6 - 3.8 * wear))
        water -= soak
        soil_water += soak

        # Downslope runoff carries fine sediment and deposits in low hollows.
        for _ in range(3):
            level = z + water
            runoff = np.zeros_like(z)
            delta = np.zeros_like(z)
            for ax in (0, 1):
                for k in (-1, 1):
                    q = np.maximum(level - np.roll(level, k, axis=ax), 0.0)
                    flux = np.minimum(0.16 * q, 0.24 * water) * (1.0 - edge)
                    runoff += np.roll(flux, -k, axis=ax) - flux
                    sediment = flux * 0.017 / (1.0 + layer)
                    delta += np.roll(sediment, -k, axis=ax) - sediment
            water = (water + runoff) * (1.0 - edge)
            z += delta
        water *= 0.75

        if day in spread_days:
            choices = np.flatnonzero(mass > 0.14)
            if len(choices) >= 3:
                parent = rng.choice(choices, len(choices) // 3, replace=False)
                spread_sigma = np.choose(gene[parent], [10.0, 23.0, 16.0])[:, None]
                xy_new = loc[parent] + rng.normal(size=(len(parent), 2)) * spread_sigma
                d = cKDTree(loc).query(xy_new)[0]
                ok = (np.abs(xy_new).max(1) < half * 0.984) & (d > 6.0)
                if np.any(ok):
                    parent = parent[ok]
                    k = len(parent)
                    loc = np.vstack([loc, xy_new[ok]])
                    birth = np.r_[birth, np.full(k, day, dtype=int)]
                    gene = np.r_[gene, gene[parent]]
                    mass = np.r_[mass, np.full(k, 0.046)]
                    vigor = np.r_[vigor, vigor[parent] * rng.lognormal(0.0, 0.08, k)]

        x_idx = np.clip(((loc[:, 0] + half) * inv_span).astype(int), 0, sim_res - 1)
        y_idx = np.clip(((loc[:, 1] + half) * inv_span).astype(int), 0, sim_res - 1)

        def density(w: np.ndarray) -> np.ndarray:
            return np.bincount(
                y_idx * sim_res + x_idx, weights=w, minlength=sim_res * sim_res
            ).reshape(sim_res, sim_res)

        layer = _blur(density(mass), 1.54) * 3.1
        light = np.exp(-0.82 * layer - 0.37 * np.roll(layer, (2, 1), axis=(0, 1)))
        uptake = _blur(density(mass * 0.93), 1.4)
        soil_water = np.clip(soil_water - uptake - 0.48 - 0.58 * light, 0.0, capacity)
        mineralized = humus * 0.032
        humus -= mineralized
        nutrient = np.clip(nutrient + mineralized - 0.036 * uptake, 0.06, 1.2)
        food = (soil_water / np.maximum(1.0e-5, capacity))[y_idx, x_idx]
        tough = np.choose(gene, [0.77, 1.21, 1.02])
        growth = light[y_idx, x_idx] * np.minimum(1.0, food * tough * 2.9) * nutrient[y_idx, x_idx] * vigor
        damage = 0.018 + wear[y_idx, x_idx] * 0.18 + 0.043 * np.maximum(0.0, 0.3 - food)
        old = mass.copy()
        mass = np.clip(mass + mass * (0.24 * growth * (1.0 - mass / 1.22) - damage), 0.0, 1.25)
        humus += _blur(density(old * damage * 0.53), 0.74)

    wet_grid = np.clip(0.78 * soil_water / np.maximum(1.0e-5, capacity) + 0.22 * down(soil.moisture), 0.0, 1.0)
    h = soil.height + up(z - down(soil.height))
    hum = np.clip(up(humus) * 6.0, 0.0, 1.0)
    moisture = np.clip(up(wet_grid), 0.0, 1.0)
    fscale = soil.grid_n / 1001.0
    crumbs = np.maximum(
        0.0,
        _variation(rng, max(4, round(295 * fscale)), soil.grid_n)
        + 0.16 * _variation(rng, max(4, round(860 * fscale)), soil.grid_n),
    )
    h = _blur(h, 0.88) + crumbs * (0.16 + 0.35 * hum)
    albedo = np.exp(
        0.18 * _variation(rng, 40, soil.grid_n)
        + 0.31 * _variation(rng, max(4, round(529 * fscale)), soil.grid_n)
        - 0.91 * moisture
        - 0.49 * hum
    )
    rgb = albedo[:, :, None] * np.array([0.124, 0.067, 0.032], dtype=np.float32)

    alive = mass > survival_threshold
    return SiteData(
        ground=h.astype(np.float32),
        xy=loc[alive].astype(np.float32),
        species=gene[alive].astype(np.int32),
        age=(days - birth[alive]).astype(np.int32),
        energy=mass[alive].astype(np.float32),
        light=light[y_idx, x_idx][alive].astype(np.float32),
        wet=wet_grid[y_idx, x_idx][alive].astype(np.float32),
        humus=humus.astype(np.float32),
        dead=loc[~alive].astype(np.float32),
        albedo=rgb.astype(np.float32),
        soil=soil,
    )


def build_soil_mesh(
    site: SiteData,
    fine_center: bool = True,
    seed: int = 9274,
) -> list[dict[str, np.ndarray]]:
    """Build soil heightfield mesh patch(es) in millimetre coordinates.

    Returns a list of dicts containing ``positions_mm``, ``normals``,
    ``tangents``, ``colors``, and ``indices``.
    """
    h = site.ground
    n = site.grid_n
    half = site.half_extent_mm
    step = (2.0 * half) / max(1, n - 1)
    coords = np.linspace(-half, half, n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)
    dz, dx = np.gradient(h, step)
    pos = np.stack([xx, h, zz], axis=-1).reshape(-1, 3)
    norm = unit(np.stack([-dx, np.ones_like(xx), -dz], axis=-1)).reshape(-1, 3)
    tan = unit(np.stack([np.ones_like(xx), dx, np.zeros_like(xx)], axis=-1)).reshape(-1, 3)
    col = site.albedo.reshape(-1, 3).astype(np.float32)

    patches: list[dict[str, np.ndarray]] = []
    if not fine_center or n != 1001:
        patches.append(
            {
                "positions_mm": pos.astype(np.float32),
                "normals": norm.astype(np.float32),
                "tangents": tan.astype(np.float32),
                "colors": col,
                "indices": grid_indices(n, n),
            }
        )
        return patches

    # Outer coarse ring excluding the subdivided central closeup bed.
    mesh = grid_indices(n, n).reshape(n - 1, n - 1, 6)
    outer = np.ones((n - 1, n - 1), dtype=bool)
    outer[400:660, 340:660] = False
    patches.append(
        {
            "positions_mm": pos.astype(np.float32),
            "normals": norm.astype(np.float32),
            "tangents": tan.astype(np.float32),
            "colors": col,
            "indices": mesh[outer].reshape(-1).astype(np.uint32),
        }
    )

    # Fine 0.333 mm central soil bed matching coarse boundary heights.
    rng = np.random.default_rng(seed + 101)
    zz_f, xx_f = np.mgrid[400:660:781j, 340:660:961j].astype(np.float32)

    def remap(a: np.ndarray) -> np.ndarray:
        return cv2.remap(a.astype(np.float32), xx_f, zz_f, cv2.INTER_LINEAR)

    grit = rng.normal(0.0, 1.0, xx_f.shape).astype(np.float32)
    bank = np.clip(np.minimum(160.0 - np.abs(xx_f - 500.0), 130.0 - np.abs(zz_f - 530.0)), 0.0, 1.0)
    bump = bank * (0.078 * grit + 0.44 * np.maximum(0.0, _blur(grit, 0.76) - 0.17))
    fine_h = remap(h) + bump
    dz_f, dx_f = np.gradient(fine_h, step / 3.0)
    fine_col = remap(site.albedo) * np.exp(0.24 * grit + 0.87 * bump)[:, :, None]
    patches.append(
        {
            "positions_mm": np.stack([(xx_f - 500.0) * step, fine_h, (zz_f - 500.0) * step], axis=-1)
            .reshape(-1, 3)
            .astype(np.float32),
            "normals": unit(np.stack([-dx_f, np.ones_like(xx_f), -dz_f], axis=-1))
            .reshape(-1, 3)
            .astype(np.float32),
            "tangents": unit(np.stack([np.ones_like(xx_f), dx_f, np.zeros_like(xx_f)], axis=-1))
            .reshape(-1, 3)
            .astype(np.float32),
            "colors": fine_col.reshape(-1, 3).astype(np.float32),
            "indices": grid_indices(*xx_f.shape),
        }
    )
    return patches


def generate_rock_fragments(
    ground: np.ndarray,
    count: int = 9800,
    seed: int = 8317,
    scale: float = 0.61,
    half_extent_mm: float = 500.0,
) -> Tuple[dict[str, np.ndarray], np.ndarray]:
    """Generate partially embedded mineral aggregates and soil clods."""
    rng = np.random.default_rng(seed + 7)
    bound = half_extent_mm * 0.996
    x, z = rng.uniform(-bound, bound, (2, count))
    cluster = min(count, 2800)
    if cluster > 0:
        x[:cluster], z[:cluster] = rng.normal([30.0, 50.0], [92.0, 77.0], (cluster, 2)).T
    radius = np.minimum(11.0, rng.lognormal(0.32, 0.75, count))
    if count >= 4:
        radius[:4] = [14.0, 19.0, 11.0, 8.0]
        x[:4] = [22.0, 104.0, -4.0, -32.0]
        z[:4] = [61.0, 4.0, 75.0, 114.0]
    radius *= scale

    n, m = 6, 9
    a = rng.uniform(-3.0, 3.0, (count, 1, 1)) + np.arange(m) * np.pi * 2.0 / m + rng.normal(0.0, 0.092, (count, 1, m))
    r = radius[:, None, None]
    outline = rng.uniform(0.74, 1.25, (count, 1, m)) * rng.uniform(0.89, 1.11, (count, n, m))
    outline *= np.array([0.49, 0.95, 1.0, 0.86, 0.57, 0.025])[None, :, None]
    xx = r * np.cos(a) * outline
    zz = r * rng.uniform(0.51, 1.19, (count, 1, 1)) * np.sin(a) * outline
    yy = r * (
        np.array([-0.88, -0.34, 0.02, 0.32, 0.55, 0.64])[None, :, None]
        + rng.normal(0.0, 0.071, (count, n, m))
    )
    yy = yy * rng.uniform(0.47, 1.49, (count, 1, 1)) + xx * rng.uniform(-0.24, 0.24, (count, 1, 1))
    base = sample_grid(ground, x, z, half_extent_mm=half_extent_mm)
    p = np.stack([xx, yy, zz], axis=-1) + np.stack([x, base - 0.24, z], axis=-1)[:, None, None]
    tangent = np.roll(p, -1, axis=2) - np.roll(p, 1, axis=2)
    norm = np.cross(np.gradient(p, axis=1), tangent)
    mineral = rng.random(count)[:, None, None, None] ** 3
    pigment = (1.0 - mineral) * np.array([0.075, 0.039, 0.018]) + mineral * np.array([0.246, 0.188, 0.137])
    pigment = pigment * rng.lognormal(-0.13, 0.54, (count, 1, 1, 1)) * rng.uniform(0.71, 1.28, (count, n, m, 1))

    mesh = {
        "positions_mm": p.reshape(-1, 3).astype(np.float32),
        "normals": unit(norm).reshape(-1, 3).astype(np.float32),
        "tangents": unit(tangent).reshape(-1, 3).astype(np.float32),
        "colors": pigment.reshape(-1, 3).astype(np.float32),
        "indices": grid_indices(n, m, count, close=True),
    }
    centers = np.stack([x, z, radius], axis=1).astype(np.float32)
    return mesh, centers


def generate_root_strands(
    roots_mm: np.ndarray,
    max_x: float = 256.0,
    max_z: float = 192.0,
    seed: int = 7713,
) -> dict[str, np.ndarray] | None:
    """Generate tapered branching visual root strands from tiller bases."""
    rng = np.random.default_rng(seed + 99)
    u = rng.uniform
    strands = []
    sizes = []
    t = np.linspace(0.0, 1.0, 18)
    for start in np.asarray(roots_mm, dtype=np.float32):
        x, y, z = float(start[0]), float(start[1]), float(start[2])
        if abs(x) > max_x or abs(z) > max_z:
            continue
        for j in range(3):
            head = start if j < 2 else strands[-1][5]
            theta = u(-np.pi, np.pi) + np.cumsum(rng.normal(0.0, 0.25, 18))
            reach = u(17.0, 46.0) / 17.0
            dx = np.cos(theta) * reach
            dz = np.sin(theta) * reach
            xx = np.cumsum(dx) - dx[0] + head[0]
            zz = np.cumsum(dz) - dz[0] + head[2]
            yy = (
                head[1]
                + np.sin(np.pi * t) * u(1.0, 4.0)
                - t**1.45 * u(4.0, 14.0)
                + np.cumsum(rng.normal(0.0, 0.16, 18))
            )
            strands.append(np.stack([xx, yy, zz], axis=1))
            sizes.append(u(0.28, 0.76) * (1.0 - 0.96 * t) * (0.46 if j == 2 else 1.0))

    if not strands:
        return None
    p = np.stack(strands)
    tang = unit(np.gradient(p, axis=1))
    across = unit(np.cross(tang, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
    radial = np.cross(tang, across)
    a = np.arange(7)[None, None, :, None] * (2.0 * np.pi / 7.0)
    norm = np.cos(a) * across[:, :, None] + np.sin(a) * radial[:, :, None]
    pos = p[:, :, None] + norm * np.stack(sizes)[:, :, None, None]
    col = np.array([0.244, 0.142, 0.057], dtype=np.float32) * rng.uniform(0.41, 1.09, (len(p), 1, 1, 1))
    return {
        "positions_mm": pos.reshape(-1, 3).astype(np.float32),
        "normals": unit(norm).reshape(-1, 3).astype(np.float32),
        "tangents": np.broadcast_to(tang[:, :, None], norm.shape).reshape(-1, 3).astype(np.float32),
        "colors": np.broadcast_to(col, pos.shape).reshape(-1, 3).astype(np.float32),
        "indices": grid_indices(18, 7, len(p), close=True),
    }
