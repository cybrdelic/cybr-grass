"""Physical camera basis generation matching the standalone CUDA renderer."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, radians, sin
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class CameraPose:
    """Right-handed physical camera pose in metres (Y-up)."""

    time: float
    pos: tuple[float, float, float]
    aim: tuple[float, float, float]
    focal_length_mm: float = 42.0
    clay: int = 0
    bank_rad: float = 0.0
    sensor_height_mm: float = 18.0


def pose_to_basis(pose: CameraPose) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Convert a ``CameraPose`` into ``(t, pos, forward, right, up, lens, clay)``.

    Matches the exact convention used by ``cuda/sward.cu`` and ``cuda/camera.cpp``:
    ``lens = focal_length_mm / (2 * sensor_height_mm)`` (= ``focal_length_mm / 36``
    for an 18 mm tall sensor in 2:1 cinematic aspect).
    """
    pos = np.asarray(pose.pos, dtype=np.float64)
    aim = np.asarray(pose.aim, dtype=np.float64)
    delta = aim - pos
    dist = float(np.linalg.norm(delta))
    if dist < 1.0e-12:
        raise ValueError("Camera pos and aim must be distinct")
    fwd = delta / dist

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(fwd[1])) > 0.9999:
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    if pose.bank_rad != 0.0:
        cb, sb = cos(pose.bank_rad), sin(pose.bank_rad)
        r_rot = right * cb + up * sb
        u_rot = up * cb - right * sb
        right, up = r_rot, u_rot

    lens = float(pose.focal_length_mm) / (2.0 * float(pose.sensor_height_mm))
    return float(pose.time), pos, fwd, right, up, lens, int(pose.clay)


def write_basis_file(poses: Iterable[CameraPose], path: str | Path) -> Path:
    """Write ``basis.txt`` directly consumable by ``cybr_grass_sward`` / variants."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for pose in poses:
        t, pos, fwd, right, up, lens, clay = pose_to_basis(pose)
        vals = [
            f"{t:.10g}",
            *(f"{v:.10g}" for v in pos),
            *(f"{v:.10g}" for v in fwd),
            *(f"{v:.10g}" for v in right),
            *(f"{v:.10g}" for v in up),
            f"{lens:.10g}",
            str(clay),
        ]
        lines.append(" ".join(vals))
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def write_track_file(poses: Iterable[CameraPose], path: str | Path) -> Path:
    """Write ``track.txt`` consumable by ``cybr_grass_camera``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for pose in poses:
        lines.append(
            " ".join(
                str(v)
                for v in (
                    pose.time,
                    pose.pos[0],
                    pose.pos[1],
                    pose.pos[2],
                    pose.aim[0],
                    pose.aim[1],
                    pose.aim[2],
                    pose.focal_length_mm,
                    int(pose.clay),
                )
            )
        )
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def orbit_track(
    times: Sequence[float],
    target: tuple[float, float, float] = (0.0, 0.35, 0.0),
    radius: float = 26.0,
    azimuth_deg_range: tuple[float, float] = (-58.0, 0.0),
    elevation_deg: float = 28.0,
    focal_length_mm: float = 44.0,
    clay: int = 0,
) -> list[CameraPose]:
    """Generate a smooth circular orbit around ``target``."""
    t_arr = np.asarray(times, dtype=np.float64)
    t0 = float(t_arr[0]) if len(t_arr) else 0.0
    span = max(1.0e-9, float(t_arr[-1] - t0)) if len(t_arr) > 1 else 1.0
    el = radians(elevation_deg)
    poses: list[CameraPose] = []
    for t in t_arr:
        u = float(t - t0) / span
        az = radians(azimuth_deg_range[0] + (azimuth_deg_range[1] - azimuth_deg_range[0]) * u)
        px = target[0] + radius * cos(el) * sin(az)
        py = target[1] + radius * sin(el)
        pz = target[2] + radius * cos(el) * cos(az)
        poses.append(CameraPose(float(t), (px, py, pz), target, focal_length_mm=focal_length_mm, clay=clay))
    return poses


DEFAULT_FLYOVER_KNOTS = np.array(
    [
        [0.0, -7.0, -3.0, 25.0, -58.0, 20.0, 47.0],
        [4.0, -6.0, -2.0, 26.0, -50.0, 23.0, 46.0],
        [8.0, -3.0, 0.0, 28.0, -38.0, 31.0, 44.0],
        [12.0, 0.0, 1.0, 30.0, -30.0, 43.0, 42.0],
        [15.5, 1.0, 1.0, 32.0, -26.0, 49.0, 41.0],
        [18.5, 0.65, 0.6, 36.0, -15.0, 66.0, 40.0],
        [22.0, 0.0, 0.0, 40.0, -2.0, 85.0, 39.0],
        [24.5, 0.0, 0.0, 41.0, 0.0, 88.0, 39.0],
        [28.0, 0.0, 0.0, 41.6, 0.3, 88.9, 39.0],
    ],
    dtype=np.float64,
)


def spline_track(
    times: Sequence[float],
    knots: np.ndarray | None = None,
    aim_y: float = 0.35,
    clay: int = 0,
) -> list[CameraPose]:
    """Evaluate a natural cubic spline over ``[t, x, z, radius, az_deg, el_deg, lens_mm]``."""
    k = DEFAULT_FLYOVER_KNOTS if knots is None else np.asarray(knots, dtype=np.float64)
    curve = CubicSpline(k[:, 0], k[:, 1:], bc_type="natural")
    poses: list[CameraPose] = []
    for t in times:
        x, z, r, az_deg, el_deg, lens = curve(float(t))
        az = az_deg * pi / 180.0
        el = el_deg * pi / 180.0
        pos = (float(x + r * cos(el) * sin(az)), float(aim_y + r * sin(el)), float(z + r * cos(el) * cos(az)))
        poses.append(CameraPose(float(t), pos, (float(x), float(aim_y), float(z)), focal_length_mm=float(lens), clay=clay))
    return poses


def flyover_track(
    num_frames: int = 672,
    fps: float = 24.0,
    samples_per_frame: int = 1,
    clay: int = 0,
) -> list[CameraPose]:
    """Default 28-second ascending crane flyover over the aerial grass meadow."""
    if samples_per_frame == 1:
        times = [i / fps for i in range(num_frames)]
    else:
        offsets = np.linspace(-0.18, 0.18, samples_per_frame)
        times = [(i + float(o)) / fps for i in range(num_frames) for o in offsets]
    return spline_track(times, clay=clay)
