"""Closed 2-manifold grass blades, flowering culms, clover, and wildflowers.

All positions are in millimetres (Y-up). Each blade, sheath, glume, and leaf
litter path is represented by a 12-point deformation spine paired with a
12-float Stalk organ record compatible with ``shaders/culm.glsl`` and our
pure-NumPy CPU evaluator ``evaluate_closed_blade_mesh``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .terrain import SiteData, grid_indices, sample_grid, unit

# LOD tiers: pages -> (longitudinal stations n, perimeter samples m).
LOD_RES: dict[int, tuple[int, int]] = {
    2: (12, 12),
    6: (24, 18),
    15: (36, 30),
    30: (40, 54),
}


def ring_indices(n: int, m: int, verify: bool = True) -> np.ndarray:
    """Build closed 2-manifold triangle indices for a folded grass cross-section.

    Seals both ends between matching adaxial/abaxial margins so every edge is
    shared by exactly two triangles with opposite winding.
    """
    if m < 4 or m % 2 != 0:
        raise ValueError(f"Perimeter count m must be even and >= 4, got {m}")
    sides = grid_indices(n, m, count=1, close=True).reshape(-1, 3)
    b = np.arange(m // 2 - 1)
    end = np.stack(
        [b, b + 1, m - 1 - b, b + 1, m - 2 - b, m - 1 - b], axis=1
    ).reshape(-1, 3)
    tri = np.vstack([sides, end, end[:, ::-1] + (n - 1) * m]).astype(np.int32)
    if verify:
        pairs = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        _, freq = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
        if not np.all(freq == 2) or len(tri) != 2 * n * m - 4:
            raise AssertionError("Closed blade topology failed 2-manifold edge check")
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise AssertionError("Duplicate directed half-edge detected")
    return tri.astype(np.uint32).ravel()


@dataclass
class MeadowData:
    """Complete procedural meadow geometry descriptors and ecological metadata."""

    rest_paths: np.ndarray  # (N, 12, 3) float32, mm
    elastic: np.ndarray  # (N, 3) float32: (flex, width, species)
    organs: np.ndarray  # (M, 12) float32 Stalk descriptors
    roots: np.ndarray  # (R, 3) float32 tiller base positions, mm
    grass_count: int
    site: SiteData
    clover_records: np.ndarray = field(default_factory=lambda: np.empty((0, 12), dtype=np.float32))
    flower_paths: np.ndarray = field(default_factory=lambda: np.empty((0, 12, 3), dtype=np.float32))
    flower_records: np.ndarray = field(default_factory=lambda: np.empty((0, 12), dtype=np.float32))
    flower_centers: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))

    @property
    def path_count(self) -> int:
        return int(len(self.rest_paths))

    @property
    def organ_count(self) -> int:
        return int(len(self.organs))


class MeadowBuilder:
    """Deterministic multi-species turfgrass, litter, clover, and wildflower builder."""

    def __init__(
        self,
        site: SiteData,
        seed: int = 7713,
        focus_points: Sequence[tuple[float, float]] = ((-82.0, 48.0), (86.0, 8.0)),
    ) -> None:
        self.site = site
        self.rng = np.random.default_rng(seed)
        self.focus_points = tuple(focus_points)
        self.paths: list[np.ndarray] = []
        self.motion: list[tuple[float, float, int]] = []
        self.fields: list[list[float]] = []
        self.roots: list[np.ndarray] = []
        self.grass_count = 0
        self.clover_records: list[list[float]] = []
        self.flower_paths: list[np.ndarray] = []
        self.flower_records: list[list[float]] = []
        self.flower_centers: list[list[float]] = []

    def floor(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        return sample_grid(self.site.ground, x, z, half_extent_mm=self.site.half_extent_mm)

    def _lod_pages(self, x: float, z: float) -> int:
        dist = min(float(np.hypot(x - fx, z - fz)) for fx, fz in self.focus_points)
        if dist < 42.0:
            return 30
        if dist < 88.0:
            return 15
        if dist < 147.0:
            return 6
        return 2

    def append(
        self,
        path: np.ndarray,
        kind: int,
        w: float,
        az: float,
        age: float,
        tone: np.ndarray | Sequence[float],
        twist: float,
        flex: float,
        pages: int,
        tag: float = -1001.0,
    ) -> int:
        i = len(self.paths)
        self.paths.append(np.asarray(path, dtype=np.float32))
        self.motion.append((float(flex), float(w), int(kind)))
        self.fields.append(
            [
                float(i * 12),
                float(w),
                float(kind),
                float(pages),
                float(tone[0]),
                float(tone[1]),
                float(tone[2]),
                float(age),
                float(az),
                float(tag),
                float(twist),
                float(self.rng.uniform(0.001, 0.999)),
            ]
        )
        return i

    def shoot(
        self,
        x: float,
        z: float,
        species: int,
        length_mm: float,
        width_mm: float,
        angle: float,
        leaf_count: int,
        dry: float,
        young: bool,
        pages: int | None = None,
        include_seed_heads: bool = True,
        tag: float = -1001.0,
    ) -> None:
        u = self.rng.uniform
        terrain = float(self.floor(x, z))
        lean = u(0.01, 0.25)
        base = np.array([x, terrain - 1.68, z], dtype=np.float32)
        self.roots.append(base)
        lod = self._lod_pages(x, z) if pages is None else pages
        light = u(0.75, 1.15)
        palette = np.array(
            [
                [0.047, 0.149, 0.016],
                [0.036, 0.113, 0.024],
                [0.086, 0.165, 0.033],
            ],
            dtype=np.float32,
        )
        col = palette[species] * light * np.array([1.0 + 0.57 * dry, 1.0 - 0.21 * dry, 1.0 - 0.34 * dry])
        t = np.linspace(0.5 / 11.0, 1.0 - 0.5 / 11.0, 11)
        for j in range(leaf_count):
            age = float(np.clip((j + u(0.01, 0.42)) / leaf_count + 0.14 * dry, 0.02, 0.995))
            az = angle + pi * j + u(-0.23, 0.23) + j * 0.1
            length = length_mm * (0.52 + 0.54 * sin(pi * age**0.81)) * u(0.84, 1.18)
            wd = width_mm * (0.57 + 0.57 * age**0.59) * u(0.87, 1.19)
            collar = 0.33 - 0.19 * age
            q = np.clip((t - collar) / (1.0 - collar), 0.0, 1.0)
            theta = lean * 0.46 + q**0.84 * (0.045 + 2.41 * age**1.72) * u(0.78, 1.36)
            theta += q * u(-0.41, 0.23) + np.minimum(1.0, q * 6.0) * age * 0.33
            if age > 0.62 and self.rng.random() < 0.27:
                theta += u(0.56, 1.4) * (q > u(0.36, 0.78))
            heading = az + q * u(-0.74, 0.74) + np.cumsum(self.rng.normal(0.0, 0.05, 11)) * q
            v = np.stack(
                [np.cos(heading) * np.sin(theta), np.cos(theta), np.sin(heading) * np.sin(theta)],
                axis=1,
            )
            v[q == 0.0] = [lean * cos(angle), 1.0, lean * sin(angle)]
            points = base + np.vstack([np.zeros(3), np.cumsum(unit(v), axis=0) * (length / 11.0)])
            points[1:, 1] = np.maximum(points[1:, 1], self.floor(points[1:, 0], points[1:, 2]) + 0.71)
            self.append(
                points,
                species,
                wd,
                az,
                age,
                col * u(0.78, 1.17),
                float(self.rng.normal(0.13, 0.89)),
                u(0.77, 1.18),
                lod,
                tag=tag,
            )
        if young or not include_seed_heads:
            return
        if species == 0 and self.rng.random() < 0.105:
            r = length_mm * u(1.24, 1.68)
            p = np.linspace(0.0, 1.0, 12)
            a = angle + 1.0
            drift = lean * p + 0.11 * p * p
            points = base + np.stack([r * drift * cos(a), r * p, r * drift * sin(a)], axis=1)
            idx = self.append(points, 4, 0.56, a, 0.39, col * 1.1, 0.0, 0.49, min(6, lod), tag=tag)
            for m in range(11):
                for side in range(2):
                    self.fields.append(
                        [
                            float(idx * 12),
                            float(u(0.42, 0.68)),
                            5.0,
                            2.0,
                            *(col * u(1.34, 2.32)).tolist(),
                            0.755 + 0.021 * m,
                            angle + m * pi + side * 0.53,
                            float(tag),
                            float(u(4.1, 7.4)),
                            float(u(0.02, 0.99)),
                        ]
                    )

    def grow(
        self,
        include_litter: bool = True,
        include_seed_heads: bool = True,
        max_sites: int | None = None,
        tag: float = -1001.0,
    ) -> "MeadowBuilder":
        u = self.rng.uniform
        s = self.site
        n_sites = len(s.xy) if max_sites is None else min(int(max_sites), len(s.xy))
        for i in range(n_sites):
            x, z = float(s.xy[i, 0]), float(s.xy[i, 1])
            k = int(s.species[i])
            age = int(s.age[i])
            mass = float(s.energy[i])
            light = float(s.light[i])
            wet = float(s.wet[i])
            growth = float(np.clip(0.44 + 0.56 * mass + 0.28 * (0.7 - light), 0.22, 1.21))
            length = float(np.clip([112.0, 94.0, 81.0][k] * growth * self.rng.lognormal(0.0, 0.21), 29.0, 178.0))
            dry = float(np.clip(0.96 - wet + 0.19 * (1.0 - mass) + u(-0.1, 0.16), 0.0, 1.0))
            a = u(-pi, pi)
            w = float([1.71, 0.63, 1.41][k] * u(0.78, 1.17))
            self.shoot(
                x,
                z,
                k,
                length,
                w,
                a,
                3 + int(2.86 * mass),
                dry,
                age < 32,
                include_seed_heads=include_seed_heads,
                tag=tag,
            )
            if mass > 0.6 and self.rng.random() < 0.4:
                self.shoot(
                    x + 3.3 * cos(a),
                    z + 3.3 * sin(a),
                    k,
                    length * 0.79,
                    w * 0.91,
                    a + 1.36,
                    3,
                    dry,
                    True,
                    include_seed_heads=include_seed_heads,
                    tag=tag,
                )

        self.grass_count = len(self.paths)
        if include_litter:
            litter_sources = s.dead
            if len(s.xy):
                litter_sources = np.vstack([s.dead, s.xy[:n_sites:4]]) if len(s.dead) else s.xy[:n_sites:4]
            if max_sites is not None and len(litter_sources) > max_sites:
                litter_sources = litter_sources[:max_sites]
            for x, z in litter_sources:
                xf, zf = float(x), float(z)
                a = u(0.0, 6.28) + np.cumsum(self.rng.normal(0.0, 0.27, 12))
                d = u(16.0, 94.0) / 11.0
                xx = xf + np.cumsum(np.cos(a) * d)
                zz = zf + np.cumsum(np.sin(a) * d)
                ground = self.floor(xx, zz)
                y = (
                    np.maximum(
                        ground - 0.16,
                        np.convolve(np.pad(ground, 2, "edge"), [0.09, 0.22, 0.38, 0.22, 0.09], "valid"),
                    )
                    + u(-0.15, 0.82)
                    + u(0.42, 2.3) * np.sin(np.linspace(0.0, 2.0 * pi, 12))
                )
                lod = 6 if abs(xf) < 150.0 and abs(zf) < 140.0 else 2
                self.append(
                    np.stack([xx, y, zz], axis=1),
                    3,
                    u(0.45, 1.74),
                    float(a[0]),
                    0.98,
                    [0.197, 0.109, 0.033],
                    u(-1.0, 1.0),
                    0.0,
                    lod,
                    tag=tag,
                )
        return self

    def add_understory(self, count: int = 5760, seed: int = 2371, tag: float = -1001.0) -> "MeadowBuilder":
        """Add short dense understory shoots across the central meadow patch."""
        rng = np.random.default_rng(seed)
        u = rng.uniform
        hx = self.site.half_extent_mm * 0.90
        hz = self.site.half_extent_mm * 0.552
        for x, z in u([-hx, -hz], [hx, hz], (count, 2)):
            if u() < 0.06 + 0.14 * cos(float(x) * 0.022 + float(z) * 0.009) ** 4:
                continue
            k = int(u() < 0.21)
            self.shoot(
                float(x),
                float(z),
                k,
                float(u(32.0, 61.0) * (1.0 + 0.13 * sin(float(x) * 0.03 + float(z) * 0.044))),
                float(u(1.02, 1.85) * (1.0 - 0.32 * k)),
                float(u(0.0, 2.0 * pi)),
                3,
                float(u(0.06, 0.72)),
                True,
                pages=2,
                include_seed_heads=False,
                tag=tag,
            )
        return self

    def add_clover_colonies(
        self,
        colonies: int = 136,
        mask_sdf: np.ndarray | None = None,
        seed: int = 55913,
    ) -> "MeadowBuilder":
        """Attach stolon-connected white clover (Trifolium repens) clusters."""
        if not self.paths:
            return self
        rng = np.random.default_rng(seed)
        u = rng.uniform
        rest = np.asarray(self.paths, dtype=np.float32)
        elastic = np.asarray(self.motion, dtype=np.float32)
        choose = elastic[:, 0] > 0.01
        if mask_sdf is not None:
            dvals = sample_grid(mask_sdf, rest[:, 0, 0], rest[:, 0, 2], self.site.half_extent_mm)
            choose &= dvals < -16.0
        idx = np.flatnonzero(choose)
        if not len(idx):
            return self
        tree = cKDTree(rest[idx, 0, ::2])
        half = self.site.half_extent_mm
        hx, hz = half * 0.886, half * 0.49
        centers = u([-hx, -hz], [hx, hz], (colonies, 2))
        for cx, cz in centers:
            bearing = float(u(0.0, 6.28))
            for _ in range(int(rng.integers(2, 7))):
                bearing += float(u(-0.52, 0.52))
                cx += float(np.cos(bearing) * u(6.0, 12.0))
                cz += float(np.sin(bearing) * u(6.0, 12.0))
                if abs(cx) > half * 0.88 or abs(cz) > half * 0.472:
                    continue
                if mask_sdf is not None and float(sample_grid(mask_sdf, cx, cz, half)) > -12.0:
                    continue
                for _ in range(int(rng.integers(1, 4))):
                    x = float(cx + u(-2.0, 2.0))
                    z = float(cz + u(-2.0, 2.0))
                    dist, who = tree.query([x, z])
                    if dist > 18.0:
                        continue
                    offset = int(idx[who]) * 12
                    m = float(u(0.68, 1.23))
                    start = [
                        x,
                        float(self.floor(x, z)) - 0.86,
                        z,
                        float(offset),
                        float(u(0.0, 6.28)),
                        float(u(4.0, 12.0)),
                        m * float(u(6.1, 11.8)),
                        m * float(u(17.0, 44.0)),
                    ]
                    clover_seed = float(u(0.01, 0.99))
                    for part in range(4):
                        for page in range(4):
                            self.clover_records.append([*start, float(part), -1006.0, clover_seed, float(page)])
        return self

    def add_wildflowers(
        self,
        centers: Sequence[tuple[float, float, float]] | None = None,
        count: int = 120,
        mask_sdf: np.ndarray | None = None,
        seed: int = 2371,
    ) -> "MeadowBuilder":
        """Place wildflower heads (stems, sepals, ray & disc florets)."""
        rng = np.random.default_rng(seed + 41)
        u = rng.uniform
        half = self.site.half_extent_mm
        flowers: list[list[float]] = []

        if centers is not None:
            flowers = [[float(x), float(z), float(r)] for x, z, r in centers]
        elif mask_sdf is not None:
            loc = np.argwhere(mask_sdf > 1.9)
            rng.shuffle(loc)
            used = np.zeros_like(mask_sdf, dtype=np.float32)
            n = mask_sdf.shape[0]
            scale = (2.0 * half) / max(1, n - 1)
            for zi, xi in loc:
                if used[zi, xi] > 0.0:
                    continue
                radius = min(float(u(5.7, 10.3)), float(mask_sdf[zi, xi]) + 2.0)
                if radius < 3.9:
                    continue
                cv2.circle(used, (int(xi), int(zi)), max(1, int((radius * 1.42 + 1.6) / scale)), 1.0, -1)
                flowers.append([xi * scale - half, zi * scale - half, radius])
                if len(flowers) >= count:
                    break
        else:
            placed: list[tuple[float, float]] = []
            for _ in range(count * 20):
                if len(flowers) >= count:
                    break
                x = float(u(-half * 0.85, half * 0.85))
                z = float(u(-half * 0.85, half * 0.85))
                r = float(u(5.7, 10.3))
                if any(np.hypot(x - px, z - pz) < 16.0 for px, pz in placed):
                    continue
                placed.append((x, z))
                flowers.append([x, z, r])

        base = len(self.paths)
        t = np.linspace(0.0, 1.0, 12)
        for k, (x, z, r) in enumerate(flowers):
            az = float(u(-pi, pi))
            length = float(u(72.0, 89.0) + 5.0 * sin(x * 0.058 + z * 0.014))
            shift = sin(az) * 3.0 * np.sin(3.9 * t)
            y0 = float(self.floor(x, z)) - 1.8
            p = np.stack([x + shift, y0 + t * length, z + 4.0 * cos(az) * np.sin(t * 3.6)], axis=1)
            self.flower_paths.append(p.astype(np.float32))
            self.flower_centers.append([x, z, r])

            def _part(kind: int, sz: float, direction: float, tilt: float, col: Sequence[float], delay: float) -> None:
                self.flower_records.append(
                    [
                        float((k + base) * 12),
                        float(sz),
                        float(kind),
                        0.0,
                        float(col[0]),
                        float(col[1]),
                        float(col[2]),
                        float(delay),
                        float(direction),
                        -1003.0,
                        float(tilt),
                        float(u(0.01, 0.99)),
                    ]
                )

            _part(4, 0.49, az, 0.0, [0.046, 0.125, 0.012], 0.0)
            n_rays = int(u(13, 19))
            amber = bool(u() < 0.14)
            for j in range(n_rays):
                color = np.array([0.94, 0.526, 0.067] if amber else [0.905, 0.84, 0.687]) * u(0.82, 1.07)
                _part(7, r * u(0.81, 1.02), az + j * 2.39996 + u(-0.06, 0.06), u(-0.26, 0.19) + 0.18 * (j % 2), color, 0.31 * (j % 2) + u(0.0, 0.18))
            for j in range(18):
                _part(8, r * 0.257, az + j * 2.39996, float(np.sqrt(j / 18.0)), [0.93, float(u(0.28, 0.53)), 0.025], 0.3)
            for j in range(6):
                _part(9, r * 0.47, az + j * pi / 3.0, -0.51, [0.073, 0.192, 0.027], 0.0)
        return self

    def build(self) -> MeadowData:
        return MeadowData(
            rest_paths=np.asarray(self.paths, dtype=np.float32) if self.paths else np.empty((0, 12, 3), dtype=np.float32),
            elastic=np.asarray(self.motion, dtype=np.float32) if self.motion else np.empty((0, 3), dtype=np.float32),
            organs=np.asarray(self.fields, dtype=np.float32) if self.fields else np.empty((0, 12), dtype=np.float32),
            roots=np.asarray(self.roots, dtype=np.float32) if self.roots else np.empty((0, 3), dtype=np.float32),
            grass_count=self.grass_count,
            site=self.site,
            clover_records=(
                np.asarray(self.clover_records, dtype=np.float32)
                if self.clover_records
                else np.empty((0, 12), dtype=np.float32)
            ),
            flower_paths=(
                np.asarray(self.flower_paths, dtype=np.float32)
                if self.flower_paths
                else np.empty((0, 12, 3), dtype=np.float32)
            ),
            flower_records=(
                np.asarray(self.flower_records, dtype=np.float32)
                if self.flower_records
                else np.empty((0, 12), dtype=np.float32)
            ),
            flower_centers=(
                np.asarray(self.flower_centers, dtype=np.float32)
                if self.flower_centers
                else np.empty((0, 3), dtype=np.float32)
            ),
        )


def initial_blade_surface(
    rest_paths: np.ndarray,
    organs: np.ndarray,
    n: int,
    m: int,
) -> np.ndarray:
    """Fast non-degenerate initial closed-blade vertex cloud in millimetres."""
    center = rest_paths[(organs[:, 0].astype(np.int32)) // 12]
    az = organs[:, 8]
    w = organs[:, 1, None, None, None]
    side = np.stack([-np.sin(az), np.zeros_like(az), np.cos(az)], axis=1)[:, None, None]
    axis = unit(np.gradient(center, axis=1))
    row = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :]
    glume = organs[:, 2] == 5
    s = np.where(glume[:, None], organs[:, 7, None], row) * 11.0
    i = np.minimum(10, s.astype(np.int32))
    j = np.arange(len(i))[:, None]

    def interp(points: np.ndarray) -> np.ndarray:
        return (points[j, i] + (s - i)[:, :, None] * (points[j, i + 1] - points[j, i]))[:, :, None, :].astype(np.float32)

    base = interp(center)
    up = interp(axis)
    inward = unit(np.cross(side, up))
    travel = (glume * organs[:, 10])[:, None, None, None] * row[:, :, None, None]
    base = base + travel * unit(up - inward * 0.51)
    x = np.linspace(-1.0, 1.0, m // 2, dtype=np.float32)
    x = np.r_[x, x[::-1]][None, None, :, None]
    skin = np.repeat(np.array([0.06, -0.06], dtype=np.float32), m // 2)[None, None, :, None]
    d = w * (1.0 - 0.975 * row[:, :, None, None] ** 3)
    return (base + x * d * side + (np.abs(x) * d * 0.48 + skin) * inward).astype(np.float32)


def _catmull_rom_batch(rods: np.ndarray, offsets: np.ndarray, along: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Catmull-Rom evaluation matching ``shaders/culm.glsl``.

    rods: (P, 12, 4) float32 (x, y, z, twist)
    offsets: (B,) int32 base index into flat rods array (multiple of 12)
    along: (B, V) float32 in [0, 1]
    """
    q = np.clip(along, 0.0, 1.0) * 11.0
    k = np.minimum(10, np.floor(q).astype(np.int32))
    r = q - k
    s = 1.0 - r
    spine_id = offsets[:, None] // 12
    p0 = rods[spine_id, k]
    p1 = rods[spine_id, k + 1]
    km1 = np.maximum(0, k - 1)
    kp2 = np.minimum(11, k + 2)
    d0 = np.where((k == 0)[..., None], p1 - p0, 0.5 * (p1 - rods[spine_id, km1]))
    d1 = np.where((k == 10)[..., None], p1 - p0, 0.5 * (rods[spine_id, kp2] - p0))
    smooth = r * r * (3.0 - 2.0 * r)
    pos_tw = p0 + smooth[..., None] * (p1 - p0) + (r * s)[..., None] * (s[..., None] * d0 - r[..., None] * d1)
    deriv = (
        (p1[..., :3] - p0[..., :3]) * (6.0 * r * s)[..., None]
        + d0[..., :3] * (s * (1.0 - 3.0 * r))[..., None]
        + d1[..., :3] * (r * (3.0 * r - 2.0))[..., None]
    )
    return pos_tw, unit(deriv)


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(1.0e-8, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def evaluate_closed_blade_mesh(
    paths_xyzt: np.ndarray,
    organs: np.ndarray,
    pages: int = 2,
    max_organs: int | None = None,
) -> dict[str, np.ndarray]:
    """Pure-NumPy CPU port of ``shaders/culm.glsl:shootSurface``.

    Evaluates closed 2-manifold grass blades (wrapped sheath, collar lip,
    folded V-section, midrib, parallel vascular grooves, split tips, and
    senescence pigment) straight from 12-point deformation spines.
    """
    if paths_xyzt.ndim != 3 or paths_xyzt.shape[1] != 12:
        raise ValueError(f"Expected paths shape (N, 12, 3|4), got {paths_xyzt.shape}")
    if paths_xyzt.shape[2] == 3:
        rods = np.zeros((paths_xyzt.shape[0], 12, 4), dtype=np.float32)
        rods[:, :, :3] = paths_xyzt
    else:
        rods = paths_xyzt.astype(np.float32, copy=False)

    sel = np.asarray(organs, dtype=np.float32)
    if max_organs is not None:
        sel = sel[:max_organs]
    # Keep blade, litter, shaft, and glume organs whose spine index is in range.
    valid = (sel[:, 0].astype(np.int32) // 12) < len(rods)
    sel = sel[valid]
    if len(sel) == 0:
        return {
            "positions_mm": np.empty((0, 3), dtype=np.float32),
            "normals": np.empty((0, 3), dtype=np.float32),
            "colors": np.empty((0, 3), dtype=np.float32),
            "uvs": np.empty((0, 2), dtype=np.float32),
            "indices": np.empty((0,), dtype=np.uint32),
        }

    if pages not in LOD_RES:
        raise ValueError(f"pages must be one of {sorted(LOD_RES)}, got {pages}")
    rows, width = LOD_RES[pages]
    half_n = width // 2
    v_count = rows * width
    v_idx = np.arange(v_count, dtype=np.int32)
    col_idx = v_idx % width
    t = (v_idx // width).astype(np.float32) / float(rows - 1)
    skin = np.where(col_idx < half_n, 1.0, -1.0).astype(np.float32)
    x = np.where(col_idx < half_n, col_idx, width - 1 - col_idx).astype(np.float32) / float(half_n - 1)
    u = x * 2.0 - 1.0
    a = np.abs(u)

    b_count = len(sel)
    offsets = np.rint(sel[:, 0]).astype(np.int32)
    w_base = sel[:, 1:2]
    species = np.rint(sel[:, 2]).astype(np.int32)[:, None]
    albedo_in = sel[:, 4:7]
    age = sel[:, 7:8]
    az = sel[:, 8:9]
    twist = sel[:, 10:11]
    seed = sel[:, 11:12]

    dead = species == 3
    ear = species == 5
    shaft = species == 4
    collar = 0.33 - 0.19 * age

    t2 = np.broadcast_to(t[None, :], (b_count, v_count))
    u2 = np.broadcast_to(u[None, :], (b_count, v_count))
    a2 = np.broadcast_to(a[None, :], (b_count, v_count))
    x2 = np.broadcast_to(x[None, :], (b_count, v_count))
    skin2 = np.broadcast_to(skin[None, :], (b_count, v_count))

    seam = (np.floor(seed * 19.0) - 9.0) / 21.0
    crack = np.exp(-np.abs((u2 - seam) * float(half_n - 1) * 0.54) ** 2)
    damaged = ((age >= 0.54) & (seed >= 0.5)).astype(np.float32)
    split = damaged * (0.12 * crack + 0.042 * (1.0 + np.sin(u2 * 9.0 + seed * 14.0)))
    along = t2 - split * (t2**4)
    along = np.where(ear, age, along)
    along = np.where(shaft, t2, along)

    origin_tw, axis = _catmull_rom_batch(rods, offsets, along)
    origin = origin_tw[..., :3]
    origin_w = origin_tw[..., 3]

    radial = np.concatenate([np.cos(az), np.zeros_like(az), np.sin(az)], axis=1)[:, None, :]
    side0 = np.concatenate([-np.sin(az), np.zeros_like(az), np.cos(az)], axis=1)[:, None, :]
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    vrot = np.cross(up_world, axis)
    side = unit(
        side0
        + np.cross(vrot, side0)
        + np.cross(vrot, np.cross(vrot, side0)) / np.maximum(1.0e-5, 1.0 + axis[..., 1:2])
    )
    face = unit(np.cross(side, axis))

    p = origin.copy()
    n_out = face.copy()
    albedo = np.broadcast_to(albedo_in[:, None, :], (b_count, v_count, 3)).copy()
    uv_v = t2.copy()

    # Non-glume, non-shaft grass blades & litter
    leaf_mask = ~((ear | shaft)[:, 0])
    if np.any(leaf_mask):
        free_leaf = np.where(dead, 1.0, _smoothstep(collar - 0.06, collar + 0.11, t2))
        dist_up = np.where(dead, t2, np.clip((t2 - collar) / np.maximum(1.0e-5, 1.0 - collar), 0.0, 1.0))
        tilt = origin_w + twist * dist_up * (0.39 + 0.61 * dist_up)
        tilt += free_leaf * (0.097 * np.sin(seed * 67.0 + t2 * 9.0) + 0.039 * np.sin(26.0 * t2 + twist))
        tilt = np.where(dead, tilt + 0.64 * np.sin(12.0 * t2 + seed * 6.28), tilt)
        ct, st = np.cos(tilt)[..., None], np.sin(tilt)[..., None]
        r_vec = side * ct + face * st
        b_vec = face * ct - side * st
        fade = 1.0 - np.power(np.clip(dist_up, 0.0, 1.0), 2.08 + seed * 2.24)
        lip = np.exp(-np.abs(t2 - collar) * 52.0)
        rx = rods[offsets // 12, 0, 0:1]
        rz = rods[offsets // 12, 0, 2:3]
        drought = np.sin(0.023 * rx + 0.041 * rz + 0.6 * np.sin(0.052 * rx))
        taper = 0.61 + 0.42 * _smoothstep(0.12, 0.86, seed)
        blade = w_base * taper * (0.9 + 0.1 * np.sin(5.0 * t2 + twist)) * (0.009 + 0.991 * fade)
        mottled = np.sin(51.0 * t2 + seed * 129.0 + 5.0 * np.sign(u2))
        blade *= 1.0 - (0.03 + 0.16 * age * age) * np.maximum(0.0, mottled) ** 5 * free_leaf
        blade *= 1.0 + free_leaf * (0.071 * u2 * np.sin(9.0 * t2 + seed * 61.0) - 0.068 * drought + 0.077 * np.sin(t2 * 8.0 + seed * 712.0))
        angular = np.where(species == 1, 1.29, np.where(species == 2, 0.78, 0.47))
        curl = angular * (1.0 - 0.39 * age) * (0.77 + 0.31 * np.sin(seed * 17.0 + t2 * 5.0)) + 0.61 * (1.0 - free_leaf)
        curl *= 1.0 + free_leaf * (0.215 * drought + 0.119 * np.sin(11.0 * t2 + seed * 71.0))
        phi = np.where(species == 2, 1.28, np.where(species == 1, 0.84, 0.48))
        d = 1.0 - 0.48 * a2
        rib = np.exp(-a2 * 17.0)
        thick = np.where(species == 1, 0.057, 0.083) * d * (1.0 + 1.05 * rib) * (0.19 + 0.81 * fade)
        groove = np.sin(21.991 * u2)
        z_prof = blade * (curl * (np.sqrt(0.004 + u2 * u2) - 0.061) + 0.071 * phi * u2 * u2 + 0.013 * groove)
        slope = curl * u2 / np.sqrt(0.004 + u2 * u2) + 0.142 * phi * u2 + 0.096 * np.cos(21.991 * u2)
        norm_leaf = unit(b_vec - slope[..., None] * r_vec)
        top = r_vec * (u2 * blade)[..., None] + b_vec * z_prof[..., None] + norm_leaf * (skin2 * thick)[..., None]

        arc = 2.76 + 0.22 * np.sin(2.4 * seed) - 0.29 * t2
        radius = (0.205 + 0.527 * age) * (0.76 + 0.34 * w_base)
        wrap = r_vec * np.sin(u2 * arc)[..., None] - b_vec * np.cos(u2 * arc)[..., None]
        sheath = (radius - skin2 * 0.052 + lip * 0.16)[..., None] * wrap
        sheath += axis * (lip * (0.13 + 0.83 * (a2**4)))[..., None]

        p_leaf = origin + sheath + free_leaf[..., None] * (top - sheath)
        n_leaf = unit((-wrap + free_leaf[..., None] * (norm_leaf + wrap)) * skin2[..., None])

        sen = _smoothstep(0.91, 1.17, age + 0.22 * t2 + 0.084 * np.sin(seed * 584.0) + 0.061 * u2)
        sen = np.where(dead, 1.0, sen)
        straw = np.array([0.122, 0.073, 0.026]) + seed[..., None] * np.array([0.302, 0.213, 0.077])
        base_col = np.array([0.20, 0.198, 0.074]) + (0.15 + 0.84 * seed)[..., None] * np.array([-0.145, -0.071, -0.050])
        base_col = base_col + (0.68 * _smoothstep(0.62, 0.94, age))[..., None] * (np.array([0.32, 0.127, 0.067]) - base_col)
        col_leaf = base_col + free_leaf[..., None] * (albedo - base_col)
        sen = np.maximum(sen, _smoothstep(0.8, 1.23, t2 + 0.13 * drought + 0.24 * age + 0.091 * np.sin(seed * 355.0)) * 0.71)
        col_leaf = col_leaf + sen[..., None] * (straw - col_leaf)
        tint_d = np.array([0.92, 1.025, 1.07]) + (0.5 + 0.5 * drought)[..., None] * np.array([0.31, -0.057, -0.19])
        col_leaf *= tint_d * (0.81 + 0.19 * free_leaf + 0.28 * rib + 0.21 * lip + 0.05 * skin2)[..., None]

        p[leaf_mask] = p_leaf[leaf_mask]
        n_out[leaf_mask] = n_leaf[leaf_mask]
        albedo[leaf_mask] = np.clip(col_leaf[leaf_mask], 0.0, 1.0)
        uv_v[leaf_mask] = t2[leaf_mask] + np.where(skin2[leaf_mask] > 0.0, 14.0, 16.0)

    # Flowering stems and lateral glumes
    tube_mask = (ear | shaft)[:, 0]
    if np.any(tube_mask):
        angle = np.broadcast_to((col_idx.astype(np.float32) * (2.0 * pi / width))[None, :], (b_count, v_count))
        ca, sa = np.cos(angle)[..., None], np.sin(angle)[..., None]
        is_ear = np.broadcast_to(ear, (b_count, v_count))
        p_t = origin.copy()
        l_dir = unit(axis + radial * (0.29 + 0.42 * t2 + 0.16 * seed)[..., None])
        p_t = np.where(is_ear[..., None], p_t + (twist * t2)[..., None] * l_dir, p_t)
        ax_t = np.where(is_ear[..., None], l_dir, axis)
        side_t = np.where(is_ear[..., None], unit(side - np.sum(side * l_dir, axis=-1, keepdims=True) * l_dir), side)
        face_t = np.where(is_ear[..., None], np.cross(side_t, l_dir), face)
        w_ear = w_base * np.maximum(0.013, 0.51 * (1.0 - t2) + np.sin(pi * np.power(np.clip(t2, 0.0, 1.0), 0.58)) * 0.87)
        w_shaft = w_base * (1.0 - 0.71 * t2)
        w_t = np.where(is_ear, w_ear * (0.88 + 0.12 * np.cos(3.0 * angle)), w_shaft)
        n_t = unit(ca * side_t + sa * face_t)
        p_t = p_t + w_t[..., None] * n_t
        c_ear = albedo + np.clip(0.46 * t2 + 0.32 * seed, 0.0, 1.0)[..., None] * (np.array([0.394, 0.266, 0.073]) - albedo)
        p[tube_mask] = p_t[tube_mask]
        n_out[tube_mask] = n_t[tube_mask]
        albedo[tube_mask] = np.clip(np.where(is_ear[..., None], c_ear, albedo)[tube_mask], 0.0, 1.0)
        uv_v[tube_mask] = (t2 + np.where(is_ear, 6.0, 4.0))[tube_mask]

    tri = ring_indices(rows, width, verify=True)
    idx_out = (tri[None, :] + np.arange(b_count, dtype=np.uint32)[:, None] * v_count).reshape(-1)
    uvs = np.stack([x2, uv_v], axis=-1).reshape(-1, 2).astype(np.float32)
    return {
        "positions_mm": p.reshape(-1, 3).astype(np.float32),
        "normals": unit(n_out).reshape(-1, 3).astype(np.float32),
        "colors": albedo.reshape(-1, 3).astype(np.float32),
        "uvs": uvs,
        "indices": idx_out.astype(np.uint32),
    }
