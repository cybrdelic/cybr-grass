"""Python driver for the standalone CUDA aerial grass renderer."""

from __future__ import annotations

import os
import re
import shutil
import subprocess as sp
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .camera import CameraPose, write_basis_file
from .export import export_procedural_curves_bin

VALID_MODES = ("sward", "crosswind", "shock", "fold")
_FRAME_RE = re.compile(r"^FRAME\s+\d+\s+([0-9.]+)")


def find_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_binary(name: str, binary_dir: str | Path | None = None) -> Path:
    """Locate a compiled ``cybr_grass_<name>`` binary."""
    exe = f"cybr_grass_{name}.exe" if os.name == "nt" else f"cybr_grass_{name}"
    candidates: list[Path] = []
    if binary_dir is not None:
        candidates.append(Path(binary_dir) / exe)
    env_dir = os.environ.get("CYBR_GRASS_BIN")
    if env_dir:
        candidates.append(Path(env_dir) / exe)
    candidates.append(find_repo_root() / "build" / exe)
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Binary {exe!r} not found (searched: {searched}). Run: python tools/build_cuda.py"
    )


def render_aerial(
    output_dir: str | Path,
    poses: Iterable[CameraPose],
    mode: str = "sward",
    width: int = 1280,
    samples: int = 1,
    curves_path: str | Path | None = None,
    comb_path: str | Path | None = None,
    sky_path: str | Path | None = None,
    binary_dir: str | Path | None = None,
    tag: str | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Render aerial grass frames using the standalone CUDA renderer.

    Returns ``(frames_rgb_u8, frame_ms_list)`` where ``frames_rgb_u8`` has
    shape ``(N, width // 2, width, 3)`` in RGB order.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown aerial mode {mode!r}; expected one of {VALID_MODES}")
    if width < 64 or width % 2 != 0:
        raise ValueError(f"width must be even and >= 64, got {width}")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")

    pose_list = list(poses)
    if not pose_list or len(pose_list) % samples != 0:
        raise ValueError("Number of camera poses must be non-empty and divisible by samples")

    work = Path(output_dir)
    work.mkdir(parents=True, exist_ok=True)
    run_tag = tag or mode
    exe = find_binary(mode, binary_dir=binary_dir)

    basis_file = write_basis_file(pose_list, work / f"{run_tag}.basis.txt")
    if curves_path is None:
        curves_file = work / "curves.bin"
        if not curves_file.exists():
            export_procedural_curves_bin(curves_file)
    else:
        curves_file = Path(curves_path).resolve()

    raw_file = work / f"{run_tag}.rgb"
    cmd = [
        str(exe.resolve()),
        str(width),
        str(raw_file.resolve()),
        str(samples),
        "--curves",
        str(curves_file.resolve()),
        "--basis",
        str(basis_file.resolve()),
    ]
    if comb_path is not None:
        cmd.extend(["--comb", str(Path(comb_path).resolve())])
    else:
        cmd.append("--no-imprint")
    if sky_path is not None:
        cmd.extend(["--sky", str(Path(sky_path).resolve())])

    proc = sp.run(cmd, cwd=work, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{exe.name} failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )

    timings: list[float] = []
    for line in proc.stdout.splitlines():
        m = _FRAME_RE.match(line.strip())
        if m:
            timings.append(float(m.group(1)))

    n_frames = len(pose_list) // samples
    height = width // 2
    expected_bytes = n_frames * height * width * 3
    if not raw_file.exists() or raw_file.stat().st_size != expected_bytes:
        raise RuntimeError(f"Expected {expected_bytes} bytes in {raw_file}, got {raw_file.stat().st_size if raw_file.exists() else 0}")

    frames = np.fromfile(raw_file, dtype=np.uint8).reshape(n_frames, height, width, 3)
    return frames, timings


def save_frame(frame_rgb: np.ndarray, path: str | Path, jpeg_quality: int = 94) -> Path:
    """Save an RGB uint8 frame to JPEG or PNG."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.asarray(frame_rgb, dtype=np.uint8)[:, :, ::-1]
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if dst.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(dst), bgr, params):
        raise RuntimeError(f"Failed to write image to {dst}")
    return dst


def save_contact_sheet(
    frames_rgb: np.ndarray,
    path: str | Path,
    cols: int = 3,
    tile_width: int = 480,
    jpeg_quality: int = 92,
) -> Path:
    """Tile a sequence of 2:1 RGB frames into a single contact sheet."""
    arr = np.asarray(frames_rgb, dtype=np.uint8)
    if arr.ndim != 4 or len(arr) == 0:
        raise ValueError("Expected non-empty (N, H, W, 3) array")
    tile_h = tile_width // 2
    tiles = [
        cv2.resize(f, (tile_width, tile_h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        for f in arr
    ]
    rows_out = []
    for i in range(0, len(tiles), cols):
        row = tiles[i : i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows_out.append(np.hstack(row))
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), np.vstack(rows_out), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
        raise RuntimeError(f"Failed to write contact sheet to {dst}")
    return dst


def load_hdr_sky_bin(hdr_path: str | Path, out_bin: str | Path) -> Path:
    """Convert a 2048x1024 float32 HDR panorama into ``sky.bin`` for ``fold`` mode."""
    sky = cv2.imread(str(hdr_path), cv2.IMREAD_UNCHANGED)
    if sky is None or sky.shape != (1024, 2048, 3) or sky.dtype != np.float32:
        raise ValueError(f"Expected 2048x1024 float32 HDR image, got {None if sky is None else sky.shape}")
    dst = Path(out_bin)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sky[:, :, ::-1].copy().tofile(dst)
    return dst
