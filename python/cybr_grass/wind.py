"""72 Hz reduced-order elastic wind solver, generic SDF lodging, and bank warp.

All positions are in millimetres (Y-up); time is in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, sin, sqrt
from typing import Sequence

import cv2
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .terrain import sample_grid, unit


def _smoothstep(x: np.ndarray | float) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


@njit(cache=True)
def advance_wind(
    rest: np.ndarray,
    props: np.ndarray,
    ground: np.ndarray,
    pos: np.ndarray,
    modes: np.ndarray,
    rates: np.ndarray,
    contact: np.ndarray,
    keyset: np.ndarray,
    chain: np.ndarray,
    time: float,
    dt: float,
    wind_scale: float = 1.0,
    wind_angle_offset: float = 0.0,
    half_extent_mm: float = 500.0,
) -> int:
    """Advance reduced bending/torsion beams with 3D spatial-hash contact.

    Root nodes (``pos[:, 0]``) remain strictly pinned to ``rest[:, 0]`` and rest
    segment lengths are preserved analytically via rotational arc bending.
    """
    n = len(rest)
    grid_n = ground.shape[0]
    grid_scale = float(grid_n - 1) / (2.0 * half_extent_mm)
    max_idx = grid_n - 1

    for i in range(n):
        flex = props[i, 0]
        if flex == 0.0:
            continue
        x = rest[i, 0, 0] * 0.001
        z = rest[i, 0, 2] * 0.001
        length = 0.0
        for j in range(1, 12):
            dx0 = rest[i, j, 0] - rest[i, j - 1, 0]
            dy0 = rest[i, j, 1] - rest[i, j - 1, 1]
            dz0 = rest[i, j, 2] - rest[i, j - 1, 2]
            length += sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
        length = max(1.0, length)
        h = max(0.08, (pos[i, 10, 1] - rest[i, 0, 1]) / 140.0)
        phase = time - 1.02 * x - 0.54 * z + 0.09 * sin(z * 11.0 + time * 2.0)

        flow = (
            0.33
            + 0.89 * exp(-(((phase - 1.21) / 0.43) ** 2))
            + 0.74 * exp(-(((phase - 3.95) / 0.64) ** 2))
            + 0.97 * exp(-(((phase - 6.40) / 0.53) ** 2))
            + 0.68 * exp(-(((phase - 8.86) / 0.94) ** 2))
            + 0.83 * exp(-(((phase - 11.78) / 0.68) ** 2))
            + 0.67 * exp(-(((phase - 14.37) / 0.82) ** 2))
            + 0.79 * exp(-(((phase - 16.51) / 0.66) ** 2))
            + 0.92 * exp(-(((phase - 19.31) / 0.91) ** 2))
        )
        pulse = (
            0.21 * sin(14.0 * phase + 11.0 * z)
            + 0.14 * sin(22.0 * phase - 15.0 * z)
            + 0.11 * sin(32.0 * phase + 38.0 * x + 26.0 * z)
        )
        wind = max(0.02, flow * (1.0 + pulse) * wind_scale)
        angle = 0.26 + wind_angle_offset + 0.5 * sin(4.6 * phase - 2.0 * z) + 0.27 * sin(9.0 * phase - 12.0 * z)
        fx = cos(angle)
        fz = sin(angle)

        strength = min(0.91, 0.72 * flex * ((length / 125.0) ** 1.32) * sqrt(h) * wind * wind)
        omega = min(39.0, max(12.0, 18.0 * ((105.0 / length) ** 0.78)))
        for k in range(3):
            if k == 0:
                target = strength * fx + contact[i, 0]
            elif k == 1:
                target = strength * fz + contact[i, 1]
            else:
                target = 0.42 * strength * sin(16.0 * phase + 1.71 * i)
            freq = omega * (1.47 if k == 2 else 1.0)
            accel = (target - modes[i, k]) * freq * freq - 1.19 * freq * rates[i, k]
            rates[i, k] += dt * accel
            modes[i, k] += dt * rates[i, k]

        disp = sqrt(modes[i, 0] * modes[i, 0] + modes[i, 1] * modes[i, 1]) + 1.0e-10
        bx = modes[i, 0] / disp
        bz = modes[i, 1] / disp
        for j in range(1, 12):
            t = (j - 0.5) / 11.0
            dx = rest[i, j, 0] - rest[i, j - 1, 0]
            dy = rest[i, j, 1] - rest[i, j - 1, 1]
            dz = rest[i, j, 2] - rest[i, j - 1, 2]
            c = cos(disp * t * (1.96 - 0.94 * t))
            s = sin(disp * t * (1.96 - 0.94 * t))
            along = dx * bx + dz * bz
            delta = (c - 1.0) * along + s * dy
            xx = pos[i, j - 1, 0] + dx + bx * delta
            zz = pos[i, j - 1, 2] + dz + bz * delta
            yy = pos[i, j - 1, 1] + dy * c - along * s
            gi = min(max_idx, max(0, int((zz + half_extent_mm) * grid_scale + 0.5)))
            gj = min(max_idx, max(0, int((xx + half_extent_mm) * grid_scale + 0.5)))
            low = ground[gi, gj]
            pos[i, j, 0] = xx
            pos[i, j, 2] = zz
            pos[i, j, 1] = max(low + 0.34, yy)
            pos[i, j, 3] = modes[i, 2] * t * t

    # Linked spatial hash with cycling half-cell offsets for blade-to-blade contact.
    contact[:] = 0.0
    keyset[:] = -1
    pairs = 0
    step = int(time * 72.0 + 7200.5)
    ox = 3.0 * (step % 2)
    oz = 3.0 * ((step // 2) % 2)
    oy = 3.0 * ((step // 4) % 2)
    hash_len = len(keyset)
    for i in range(n):
        if props[i, 0] == 0.0:
            continue
        for j in range(4, 12, 2):
            p = pos[i, j]
            ix = int((p[0] + 768.0 + ox) / 6.0)
            iz = int((p[2] + 768.0 + oz) / 6.0)
            iy = int((p[1] + 48.0 + oy) / 6.0)
            key = ix + 256 * iz + 65536 * iy
            entry = i * 12 + j
            index = (key * 2654435761) % hash_len
            tail = keyset[index]
            chain[entry] = tail
            keyset[index] = entry
            while tail >= 0:
                other = tail // 12
                if other != i:
                    p2 = pos[other, tail % 12]
                    dx = p[0] - p2[0]
                    dy = p[1] - p2[1]
                    dz = p[2] - p2[2]
                    dd = dx * dx + dy * dy + dz * dz
                    reach = 0.83 * (props[i, 1] + props[other, 1])
                    if dd < reach * reach and dd > 0.00001:
                        torque = 0.073 * (reach / sqrt(dd) - 1.0) * j / 11.0
                        contact[i, 0] += dx * torque
                        contact[i, 1] += dz * torque
                        contact[other, 0] -= dx * torque
                        contact[other, 1] -= dz * torque
                        pairs += 1
                tail = chain[tail]
    return pairs


@dataclass
class WindStats:
    """Summary diagnostics from a wind simulation run."""

    frames: int
    median_contacts: float
    max_p95_tip_disp_mm: float
    peak_tip_disp_mm: float
    max_segment_rel_error: float


class WindSolver:
    """Stateful wrapper around the 72 Hz Numba reduced-order wind solver."""

    def __init__(
        self,
        rest_paths: np.ndarray,
        elastic: np.ndarray,
        ground: np.ndarray,
        dt: float = 1.0 / 72.0,
        wind_scale: float = 1.0,
        wind_angle_offset: float = 0.0,
        half_extent_mm: float = 500.0,
        hash_size: int = 262147,
    ) -> None:
        self.rest = np.ascontiguousarray(rest_paths, dtype=np.float32)
        self.props = np.ascontiguousarray(elastic, dtype=np.float32)
        self.ground = np.ascontiguousarray(ground, dtype=np.float32)
        self.dt = float(dt)
        self.wind_scale = float(wind_scale)
        self.wind_angle_offset = float(wind_angle_offset)
        self.half_extent_mm = float(half_extent_mm)

        n = len(self.rest)
        self.pos = np.zeros((n, 12, 4), dtype=np.float32)
        self.pos[:, :, :3] = self.rest
        self.modes = np.zeros((n, 3), dtype=np.float32)
        self.rates = np.zeros((n, 3), dtype=np.float32)
        self.contact = np.zeros((n, 3), dtype=np.float32)
        self.keyset = np.full(hash_size, -1, dtype=np.int32)
        self.chain = np.empty(max(1, n * 12), dtype=np.int32)
        self.rest_lengths = np.linalg.norm(np.diff(self.rest, axis=1), axis=2)

    def step(self, time: float) -> int:
        return int(
            advance_wind(
                self.rest,
                self.props,
                self.ground,
                self.pos,
                self.modes,
                self.rates,
                self.contact,
                self.keyset,
                self.chain,
                float(time),
                self.dt,
                self.wind_scale,
                self.wind_angle_offset,
                self.half_extent_mm,
            )
        )

    def warmup(self, steps: int = 30, start_time: float = -10.0 / 24.0) -> None:
        for s in range(steps):
            self.step(start_time + s * self.dt)

    def simulate_frames(
        self,
        num_frames: int,
        fps: float = 24.0,
        substeps: int = 3,
        warmup_frames: int = 10,
    ) -> tuple[np.ndarray, WindStats]:
        self.dt = 1.0 / (fps * substeps)
        n = len(self.rest)
        frames = np.empty((num_frames, n, 12, 4), dtype=np.float32)
        contacts: list[int] = []
        p95_list: list[float] = []
        peak = 0.0
        max_len_err = 0.0
        moving = self.props[:, 0] > 0.0

        for i in range(-warmup_frames, num_frames):
            pairs = 0
            for sub in range(substeps):
                pairs = self.step((i + sub / substeps) / fps)
            if i < 0:
                continue
            if not np.all(np.isfinite(self.pos)):
                raise RuntimeError(f"Non-finite vertex state at frame {i}")
            if n and not np.array_equal(self.pos[:, 0, :3], self.rest[:, 0]):
                raise RuntimeError(f"Root anchor drifted at frame {i}")
            frames[i] = self.pos
            contacts.append(pairs)
            if np.any(moving):
                disp = np.linalg.norm(self.pos[moving, -1, :3] - self.rest[moving, -1], axis=1)
                p95_list.append(float(np.percentile(disp, 95)))
                peak = max(peak, float(disp.max()))
                cur_len = np.linalg.norm(np.diff(self.pos[moving, :, :3], axis=1), axis=2)
                rel = np.abs(cur_len - self.rest_lengths[moving]) / np.maximum(1.0e-4, self.rest_lengths[moving])
                max_len_err = max(max_len_err, float(rel.max()))

        stats = WindStats(
            frames=num_frames,
            median_contacts=float(np.median(contacts)) if contacts else 0.0,
            max_p95_tip_disp_mm=max(p95_list) if p95_list else 0.0,
            peak_tip_disp_mm=peak,
            max_segment_rel_error=max_len_err,
        )
        return frames, stats


def make_sdf_from_mask(mask_bool: np.ndarray, half_extent_mm: float = 500.0) -> np.ndarray:
    """Compute signed Euclidean distance transform in mm (positive inside mask)."""
    mask = np.asarray(mask_bool, dtype=bool).astype(np.uint8)
    n = mask.shape[0]
    mm_per_px = (2.0 * half_extent_mm) / max(1, n - 1)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    return ((inside - outside) * mm_per_px).astype(np.float32)


def make_circle_sdf(
    radius_mm: float = 180.0,
    ring_width_mm: float | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    grid_n: int = 1001,
    half_extent_mm: float = 500.0,
) -> np.ndarray:
    """Procedural circular disc or crop-ring SDF in millimetres (positive inside)."""
    coords = np.linspace(-half_extent_mm, half_extent_mm, grid_n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)
    dist = np.hypot(xx - center[0], zz - center[1])
    if ring_width_mm is None:
        return (radius_mm - dist).astype(np.float32)
    return (0.5 * ring_width_mm - np.abs(dist - radius_mm)).astype(np.float32)


def make_trail_sdf(
    points_mm: Sequence[tuple[float, float]],
    width_mm: float = 90.0,
    grid_n: int = 1001,
    half_extent_mm: float = 500.0,
) -> np.ndarray:
    """Procedural winding footpath / tire-track SDF in millimetres."""
    mask = np.zeros((grid_n, grid_n), dtype=np.uint8)
    scale = (grid_n - 1) / (2.0 * half_extent_mm)
    pts = np.array(
        [[(x + half_extent_mm) * scale, (z + half_extent_mm) * scale] for x, z in points_mm],
        dtype=np.int32,
    )
    thickness = max(1, int(round(width_mm * scale)))
    cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness, lineType=cv2.LINE_AA)
    return make_sdf_from_mask(mask > 0, half_extent_mm=half_extent_mm)


@njit(cache=True)
def comb_blades(
    rest: np.ndarray,
    lengths: np.ndarray,
    sdf: np.ndarray,
    ground: np.ndarray,
    active: np.ndarray,
    headings: np.ndarray,
    half_extent_mm: float = 500.0,
) -> np.ndarray:
    """Steer active blades along an SDF interior while preserving arc length."""
    out = rest.copy()
    grid_n = ground.shape[0]
    sdf_n = sdf.shape[0]
    grid_scale = float(grid_n - 1) / (2.0 * half_extent_mm)
    sdf_scale = float(sdf_n - 1) / (2.0 * half_extent_mm)
    max_g = grid_n - 1
    max_s = sdf_n - 1

    for i in range(len(rest)):
        if not active[i]:
            continue
        x = rest[i, 0, 0]
        z = rest[i, 0, 2]
        angle = headings[i]
        for j in range(1, 12):
            ds = lengths[i, j - 1]
            best = -1.0e9
            heading = angle
            step_delta = 0.33 if j == 1 else 0.147
            for k in range(-9, 10):
                phi = angle + k * step_delta
                vx = cos(phi)
                vz = sin(phi)
                score = 0.0
                for r in range(1, 4):
                    a = min(max_s, max(0, int((x + half_extent_mm + vx * ds * r) * sdf_scale + 0.5)))
                    b = min(max_s, max(0, int((z + half_extent_mm + vz * ds * r) * sdf_scale + 0.5)))
                    value = sdf[b, a]
                    score += min(6.0, value) * (0.9 / r)
                score += 1.32 * cos(phi - angle) + 0.58 * cos(phi - headings[i])
                if score > best:
                    heading = phi
                    best = score
            angle = heading
            x += ds * 0.96 * cos(angle)
            z += ds * 0.96 * sin(angle)
            gx = min(max_g, max(0, int((x + half_extent_mm) * grid_scale + 0.5)))
            gz = min(max_g, max(0, int((z + half_extent_mm) * grid_scale + 0.5)))
            gy = ground[gz, gx]
            y = gy + (0.44 + min(1.0, j * 0.38) * (4.6 + 1.9 * cos(i * 5.127 + 0.25 * j) + 1.65 * sin(i * 1.63)))
            out[i, j, 0] = x
            out[i, j, 1] = y
            out[i, j, 2] = z
    return out


def settle_lodged_blades(
    rest: np.ndarray,
    elastic: np.ndarray,
    active: np.ndarray,
    sdf: np.ndarray,
    ground: np.ndarray,
    half_extent_mm: float = 500.0,
    seed: int = 7798,
    iterations: int = 16,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute lodged blade geometry with neighbor separation and length projection."""
    ids = np.flatnonzero(active)
    if not len(ids):
        return rest.copy(), {"active": 0.0, "residual_pairs": 0.0, "median_len_err_mm": 0.0, "p95_len_err_mm": 0.0}

    p = np.asarray(rest, dtype=np.float32)
    q = p[ids].copy()
    k = len(ids)
    radius = np.minimum(elastic[ids, 1], 2.3)
    x, _, z = q[:, 0].T
    rng = np.random.default_rng(seed)
    length = np.linalg.norm(np.diff(q, axis=1), axis=2)

    grad = np.gradient(gaussian_filter(sdf.astype(np.float32), 2.6))

    def slope(sx: np.ndarray, sz: np.ndarray) -> np.ndarray:
        return unit(
            np.stack(
                [
                    sample_grid(grad[1], sx, sz, half_extent_mm),
                    sample_grid(grad[0], sx, sz, half_extent_mm),
                ],
                axis=-1,
            )
        )

    across = unit(q[:, 8, ::2] - q[:, 0, ::2])
    phi = 0.57 * np.sin(0.081 * x - 0.032 * z) + 0.28 * np.sin(0.113 * z + 0.045 * x) + rng.normal(0.0, 0.36, k)
    target = unit(np.stack([0.35 + np.sin(phi), np.cos(phi)], axis=1) + 0.59 * across)
    vel = target
    flex = rng.uniform(-1.0, 1.0, k)
    arch = rng.uniform(1.55, 8.0, k)

    for i in range(1, 12):
        ds = length[:, i - 1]
        ahead = q[:, i - 1, ::2] + vel * ds[:, None] * 1.6
        nor = slope(ahead[:, 0], ahead[:, 1])
        edge = np.clip((3.0 - sample_grid(sdf, ahead[:, 0], ahead[:, 1], half_extent_mm)) / 6.0, 0.0, 1.0)
        turn = np.sum(nor * vel, axis=1)
        steer = nor * (edge * (0.29 - np.minimum(0.0, turn)))[:, None]
        side = np.stack([-vel[:, 1], vel[:, 0]], axis=1)
        vel = unit(0.74 * vel + 0.26 * target + steer + side * (0.23 * flex * np.sin(i * 0.87 + z * 0.29))[:, None])
        v = q[:, i - 1, ::2] + vel * ds[:, None]
        lift = sample_grid(ground, v[:, 0], v[:, 1], half_extent_mm) + 0.48 + arch * np.sin(0.206 * i) + 0.88 * np.sin(i * 0.82 + x)
        q[:, i, 1] = lift
        q[:, i, ::2] = v

    knot = np.arange(12, dtype=np.float32) / 11.0
    width = (radius[:, None] * (1.0 - 0.82 * knot**3)).ravel()
    l_idx = np.empty(0, dtype=np.int32)
    r_idx = np.empty(0, dtype=np.int32)
    penetration = np.empty(0, dtype=np.float32)

    for it in range(iterations):
        xyz = q.reshape(-1, 3)
        if it % 2 == 0:
            pairs = cKDTree(xyz).query_pairs(2.7, output_type="ndarray")
            if len(pairs):
                l_all, r_all = pairs.T
                sel = (l_all // 12) != (r_all // 12)
                l_idx, r_idx = l_all[sel], r_all[sel]
            else:
                l_idx = np.empty(0, dtype=np.int32)
                r_idx = np.empty(0, dtype=np.int32)
        if len(l_idx):
            rel = xyz[l_idx] - xyz[r_idx]
            dist = np.linalg.norm(rel, axis=1)
            penetration = np.maximum(0.0, 0.59 * (width[l_idx] + width[r_idx]) - dist)
            repel = 0.29 * unit(rel) * penetration[:, None]
            delta = np.zeros_like(xyz)
            np.add.at(delta, l_idx, repel)
            np.add.at(delta, r_idx, -repel)
            q[:, 1:] += delta.reshape(q.shape)[:, 1:]
        else:
            penetration = np.empty(0, dtype=np.float32)

        for j in (0, 1):
            a0 = q[:, j:-1:2]
            a1 = q[:, j + 1 :: 2]
            d = a1 - a0
            error = d - unit(d) * length[:, j::2, None]
            a1 -= 0.56 * error
            if j == 0:
                a1[:, 0] -= 0.44 * error[:, 0]
                a0[:, 1:] += 0.44 * error[:, 1:]
            else:
                a0 += 0.44 * error
        q[:, 1:, 1] = np.maximum(q[:, 1:, 1], sample_grid(ground, q[:, 1:, 0], q[:, 1:, 2], half_extent_mm) + 0.3)

    if not (np.array_equal(q[:, 0], p[ids, 0]) and np.isfinite(q).all()):
        raise AssertionError("Lodging solver lost root pinning or produced non-finite positions")
    out = p.copy()
    out[ids] = q
    len_err = np.abs(np.linalg.norm(np.diff(q, axis=1), axis=2) - length)
    med_err, p95_err = np.percentile(len_err, [50, 95])
    metrics = {
        "active": float(k),
        "residual_pairs": float((penetration > 0.35).sum()) if len(penetration) else 0.0,
        "median_len_err_mm": float(med_err),
        "p95_len_err_mm": float(p95_err),
    }
    return out, metrics


@njit(cache=True)
def press_path_step(
    src: np.ndarray,
    dst: np.ndarray,
    lodged: np.ndarray,
    active: np.ndarray,
    fringe: np.ndarray,
    toward: np.ndarray,
    phase: np.ndarray,
    dist: np.ndarray,
    ground: np.ndarray,
    reach_bias: float = 0.0,
    half_extent_mm: float = 500.0,
) -> None:
    """Blend active blades toward lodged profiles with an upward arc and fringe parting."""
    grid_n = ground.shape[0]
    grid_scale = float(grid_n - 1) / (2.0 * half_extent_mm)
    max_g = grid_n - 1
    for i in range(len(src)):
        if not active[i] and not fringe[i]:
            continue
        for j in range(1, 12):
            q = min(1.0, max(0.0, (phase[i] - 0.14 * (j / 11.0)) / 0.86))
            v = q * q * (3.0 - 2.0 * q)
            if v == 0.0:
                continue
            if active[i]:
                ax = src[i, j, 0] - src[i, j - 1, 0]
                ay = src[i, j, 1] - src[i, j - 1, 1]
                az = src[i, j, 2] - src[i, j - 1, 2]
                bx = lodged[i, j, 0] - lodged[i, j - 1, 0]
                by = lodged[i, j, 1] - lodged[i, j - 1, 1]
                bz = lodged[i, j, 2] - lodged[i, j - 1, 2]
                la = sqrt(ax * ax + ay * ay + az * az) + 1.0e-5
                lb = sqrt(bx * bx + by * by + bz * bz) + 1.0e-5
                rx = (1.0 - v) * ax / la + v * bx / lb
                ry = (1.0 - v) * ay / la + v * by / lb + 0.53 * v * (1.0 - v)
                rz = (1.0 - v) * az / la + v * bz / lb
                scale = (la + v * (lb - la)) / (sqrt(rx * rx + ry * ry + rz * rz) + 1.0e-5)
                nx = dst[i, j - 1, 0] + rx * scale
                ny = dst[i, j - 1, 1] + ry * scale
                nz = dst[i, j - 1, 2] + rz * scale
                gx = min(max_g, max(0, int((nx + half_extent_mm) * grid_scale + 0.5)))
                gz = min(max_g, max(0, int((nz + half_extent_mm) * grid_scale + 0.5)))
                dst[i, j, 0] = nx
                dst[i, j, 1] = max(ground[gz, gx] + 0.23, ny)
                dst[i, j, 2] = nz
                dst[i, j, 3] *= 1.0 - 0.91 * v
            else:
                dx = src[i, j, 0] - src[i, 0, 0]
                dz = src[i, j, 2] - src[i, 0, 2]
                tx = toward[i, 0]
                tz = toward[i, 1]
                k = max(0.0, 1.0 + dist[i] / 41.0)
                reach = max(0.0, (5.5 + 3.0 * reach_bias) * j / 11.0 - (dx * tx + dz * tz))
                dst[i, j, 0] += tx * v * k * reach
                dst[i, j, 2] += tz * v * k * reach


class LodgingSolver:
    """Generic SDF-driven grass combing, settling, and progressive press solver."""

    def __init__(
        self,
        rest_paths: np.ndarray,
        elastic: np.ndarray,
        ground: np.ndarray,
        sdf: np.ndarray,
        half_extent_mm: float = 500.0,
        seed: int = 2371,
    ) -> None:
        self.rest = np.asarray(rest_paths, dtype=np.float32)
        self.elastic = np.asarray(elastic, dtype=np.float32)
        self.ground = np.asarray(ground, dtype=np.float32)
        self.sdf = np.asarray(sdf, dtype=np.float32)
        self.half_extent_mm = float(half_extent_mm)
        self.rng = np.random.default_rng(seed)

        x, z = self.rest[:, 0, 0], self.rest[:, 0, 2]
        self.d = sample_grid(self.sdf, x, z, half_extent_mm).astype(np.float32)
        self.live = self.elastic[:, 0] > 0.0
        self.active = (self.d > -0.74) & self.live
        self.fringe = (self.d < 0.0) & (self.d > -41.0) & (~self.active) & self.live
        dz, dx = np.gradient(gaussian_filter(self.sdf, 3.3))
        self.toward = unit(
            np.stack(
                [
                    -sample_grid(dx, x, z, half_extent_mm),
                    -sample_grid(dz, x, z, half_extent_mm),
                ],
                axis=1,
            )
        ).astype(np.float32)

    def comb(self, base_angle: float = 1.30) -> np.ndarray:
        x, z = self.rest[:, 0, 0], self.rest[:, 0, 2]
        ang = (
            base_angle
            + 0.49 * np.sin(x * 0.047 + z * 0.024)
            + 0.23 * self.rng.standard_normal(len(self.rest))
        ).astype(np.float32)
        lengths = np.linalg.norm(np.diff(self.rest, axis=1), axis=2).astype(np.float32)
        return comb_blades(self.rest, lengths, self.sdf, self.ground, self.active, ang, self.half_extent_mm)

    def settle(self, iterations: int = 16, seed: int = 7798) -> tuple[np.ndarray, dict[str, float]]:
        return settle_lodged_blades(
            self.rest,
            self.elastic,
            self.active,
            self.sdf,
            self.ground,
            half_extent_mm=self.half_extent_mm,
            seed=seed,
            iterations=iterations,
        )

    def apply_press(
        self,
        wind_frame_xyzt: np.ndarray,
        lodged_paths: np.ndarray,
        phase: np.ndarray,
        reach_bias: float = 0.0,
    ) -> np.ndarray:
        dst = np.array(wind_frame_xyzt, dtype=np.float32, copy=True)
        press_path_step(
            np.ascontiguousarray(wind_frame_xyzt, dtype=np.float32),
            dst,
            np.ascontiguousarray(lodged_paths, dtype=np.float32),
            self.active,
            self.fringe,
            self.toward,
            np.ascontiguousarray(phase, dtype=np.float32),
            self.d,
            self.ground,
            float(reach_bias),
            self.half_extent_mm,
        )
        return dst


def warp_curved_bank(
    points_mm: np.ndarray,
    radius_neg: float = 148.0,
    radius_pos: float = 970.0,
    split_z: float = -140.0,
    yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arc-length-preserving continuous curved bank surface transform.

    Returns ``(warped_points, sin_theta, cos_theta)`` with C1 tangent continuity
    across ``z = split_z``.
    """
    p = np.asarray(points_mm, dtype=np.float64)
    z = p[..., 2]
    r = np.where(z < split_z, radius_neg, radius_pos)
    t = (z - split_z) / r
    a, b = np.sin(t), np.cos(t)
    foot = np.stack([p[..., 0], r * (1.0 - b), r * a + split_z], axis=-1)
    warped = foot + np.stack([np.zeros_like(a), b * p[..., 1], -a * p[..., 1]], axis=-1)
    if yaw != 0.0:
        sn, cs = sin(yaw), cos(yaw)
        rot = np.array([[cs, 0.0, -sn], [0.0, 1.0, 0.0], [sn, 0.0, cs]], dtype=np.float64)
        warped = warped @ rot
    return warped, a, b


def rotate_bank_vector(v: np.ndarray, sin_t: np.ndarray, cos_t: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """Transport a normal/tangent vector along ``warp_curved_bank``."""
    arr = np.asarray(v, dtype=np.float64)
    x, y, z = np.moveaxis(arr, -1, 0)
    out = np.stack([x, cos_t * y + sin_t * z, cos_t * z - sin_t * y], axis=-1)
    if yaw != 0.0:
        sn, cs = sin(yaw), cos(yaw)
        rot = np.array([[cs, 0.0, -sn], [0.0, 1.0, 0.0], [sn, 0.0, cs]], dtype=np.float64)
        out = out @ rot
    return out
