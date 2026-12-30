"""Standard geometry exporters (.ply, .obj) and binary CUDA / CybrVybe formats."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .botany import LOD_RES, MeadowData, initial_blade_surface, ring_indices
from .terrain import build_soil_mesh, generate_rock_fragments, generate_root_strands, unit

_CHUNK_HEADER = struct.Struct("<3I")
_CYBRVYBE_TOTAL_SLOTS = 95985 * 6
CYBRVYBE_META_BASE = 530000


def _to_srgb_u8(linear_rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(linear_rgb, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def export_ply(
    path: str | Path,
    positions: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    indices: np.ndarray | None = None,
    scale: float = 0.001,
    colors_linear: bool = True,
) -> Path:
    """Write a compact binary little-endian ``.ply`` mesh."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pos = (np.asarray(positions, dtype=np.float32) * np.float32(scale)).reshape(-1, 3)
    n_verts = len(pos)
    faces = np.asarray(indices, dtype=np.uint32).reshape(-1, 3) if indices is not None else np.empty((0, 3), dtype=np.uint32)

    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header_props = ["property float x", "property float y", "property float z"]
    norm = None
    if normals is not None:
        norm = np.asarray(normals, dtype=np.float32).reshape(n_verts, 3)
        fields.extend([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
        header_props.extend(["property float nx", "property float ny", "property float nz"])
    col_u8 = None
    if colors is not None:
        arr = np.asarray(colors)
        col_u8 = _to_srgb_u8(arr).reshape(n_verts, 3) if colors_linear and arr.dtype != np.uint8 else arr.astype(np.uint8).reshape(n_verts, 3)
        fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])
        header_props.extend(["property uchar red", "property uchar green", "property uchar blue"])

    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n_verts}",
            *header_props,
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header\n",
        ]
    ).encode("ascii")

    verts = np.empty(n_verts, dtype=fields)
    verts["x"], verts["y"], verts["z"] = pos[:, 0], pos[:, 1], pos[:, 2]
    if norm is not None:
        verts["nx"], verts["ny"], verts["nz"] = norm[:, 0], norm[:, 1], norm[:, 2]
    if col_u8 is not None:
        verts["red"], verts["green"], verts["blue"] = col_u8[:, 0], col_u8[:, 1], col_u8[:, 2]

    with dst.open("wb") as f:
        f.write(header)
        verts.tofile(f)
        if len(faces):
            f_dtype = np.dtype([("count", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
            f_buf = np.empty(len(faces), dtype=f_dtype)
            f_buf["count"] = 3
            f_buf["v0"] = faces[:, 0]
            f_buf["v1"] = faces[:, 1]
            f_buf["v2"] = faces[:, 2]
            f_buf.tofile(f)
    return dst


def export_obj(
    path: str | Path,
    positions: np.ndarray,
    indices: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    scale: float = 0.001,
) -> Path:
    """Write a standard Wavefront ``.obj`` mesh (1-indexed faces)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pos = (np.asarray(positions, dtype=np.float32) * np.float32(scale)).reshape(-1, 3)
    faces = np.asarray(indices, dtype=np.uint32).reshape(-1, 3) + 1
    with dst.open("w", encoding="utf-8") as f:
        f.write("# Exported by cybr-grass\n")
        for x, y, z in pos:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        has_uv = uvs is not None
        has_n = normals is not None
        if has_uv:
            for u, v in np.asarray(uvs, dtype=np.float32).reshape(-1, 2):
                f.write(f"vt {u:.5f} {v:.5f}\n")
        if has_n:
            for nx, ny, nz in np.asarray(normals, dtype=np.float32).reshape(-1, 3):
                f.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
        if has_uv and has_n:
            for a, b, c in faces:
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
        elif has_n:
            for a, b, c in faces:
                f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")
        elif has_uv:
            for a, b, c in faces:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        else:
            for a, b, c in faces:
                f.write(f"f {a} {b} {c}\n")
    return dst


def export_procedural_curves_bin(
    path: str | Path,
    count: int = 16384,
    seed: int = 2213,
) -> Path:
    """Synthesize normalized 4-segment blade curve profiles for ``cuda/sward.cu``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    segs = np.empty((count, 4, 3), dtype=np.float32)
    lean = rng.uniform(0.05, 0.55, count)
    arch = rng.uniform(0.45, 2.25, count)
    wobble = rng.normal(0.0, 0.08, (count, 4))
    t = np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float32)[None, :]
    theta = lean[:, None] + arch[:, None] * (t**1.35)
    segs[:, :, 0] = np.sin(theta) * 0.25
    segs[:, :, 1] = np.maximum(0.06, np.cos(theta)) * 0.25
    segs[:, :, 2] = wobble * 0.25
    total = np.linalg.norm(segs, axis=-1).sum(axis=1, keepdims=True)
    segs /= np.maximum(1.0e-5, total[:, :, None])
    segs.astype("<f4").tofile(dst)
    return dst


def export_blade_curves_bin(
    path: str | Path,
    rest_paths: np.ndarray,
    elastic: np.ndarray | None = None,
    count: int = 16384,
    seed: int = 2213,
) -> Path:
    """Sample normalized 4-segment curve profiles from simulated meadow paths."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = np.asarray(rest_paths, dtype=np.float32)
    mask = np.ones(len(p), dtype=bool)
    if elastic is not None:
        mask &= np.asarray(elastic)[:, 0] > 0.01
    mask &= (p[:, -1, 1] - p[:, 0, 1]) > 19.0
    p = p[mask]
    if len(p) == 0:
        return export_procedural_curves_bin(dst, count=count, seed=seed)
    seg = np.diff(p[:, [0, 3, 6, 9, 11]], axis=1)
    length = np.linalg.norm(seg, axis=-1)
    lengths = length.sum(axis=1)
    good = (length.min(axis=1) > 0.01) & (lengths < 118.0)
    valid_idx = np.flatnonzero(good)
    if len(valid_idx) == 0:
        valid_idx = np.arange(len(p))
    rng = np.random.default_rng(seed)
    pick = rng.choice(valid_idx, count, replace=len(valid_idx) < count)
    (seg[pick] / np.maximum(1.0e-5, lengths[pick, None, None])).astype("<f4").tofile(dst)
    return dst


def export_comb_sdf_bin(
    path: str | Path,
    sdf_2d: np.ndarray,
    width: int = 2048,
    height: int = 1024,
) -> Path:
    """Write ``(height, width, 3)`` float32 ``[dist, dx, dz]`` SDF field for ``cuda/sward.cu``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    field = cv2.resize(
        np.asarray(sdf_2d, dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    # Convert millimetre SDF values into approximate aerial metres if large.
    if float(np.max(np.abs(field))) > 20.0:
        field = field * (15.8 / 500.0)
    dist = gaussian_filter(field, 2.0)
    dz, dx = np.gradient(gaussian_filter(dist, 9.0))
    out = np.stack([dist, dx * 64.0, dz * 64.0], axis=-1).astype("<f4")
    out.tofile(dst)
    return dst


def export_pbd_blades_bin(
    path: str | Path,
    rest_paths: np.ndarray,
    elastic: np.ndarray,
    mask: np.ndarray | None = None,
    angles: np.ndarray | None = None,
    seed: int = 1234,
) -> Path:
    """Write exact 88-byte ``Blade`` structs for ``cuda/canopy_pbd.cu``.

    Samples 6 stations ``[0, 2, 4, 6, 8, 11]`` from each 12-point path.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = np.asarray(rest_paths, dtype=np.float32)[:, [0, 2, 4, 6, 8, 11], :]
    n = len(p)
    props = np.asarray(elastic, dtype=np.float32)
    rng = np.random.default_rng(seed)

    blade_dtype = np.dtype(
        [
            ("p", "<f4", (6, 3)),
            ("radius", "<f4"),
            ("angle", "<f4"),
            ("mask", "<f4"),
            ("seed", "<f4"),
        ]
    )
    assert blade_dtype.itemsize == 88
    buf = np.empty(n, dtype=blade_dtype)
    buf["p"] = p
    buf["radius"] = np.clip(props[:, 1] * 0.5, 0.25, 2.2)
    buf["angle"] = rng.uniform(0.0, 2.0 * np.pi, n) if angles is None else np.asarray(angles, dtype=np.float32)
    buf["mask"] = 0.0 if mask is None else np.asarray(mask, dtype=np.float32)
    buf["seed"] = rng.uniform(0.0, 1.0, n).astype(np.float32)

    with dst.open("wb") as f:
        f.write(struct.pack("<i", n))
        buf.tofile(f)
    return dst


def _write_chunk(
    f,
    material: int,
    pos_mm: np.ndarray,
    normals: np.ndarray,
    tangents: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
    scale: float,
    origin: Sequence[float],
) -> None:
    n = len(pos_mm)
    v = np.ones((n, 16), dtype=np.float32)
    v[:, :3] = pos_mm * np.float32(scale) + np.asarray(origin, dtype=np.float32)
    v[:, 4:7] = unit(normals)
    v[:, 8:11] = unit(tangents)
    v[:, 12:15] = colors
    idx = np.asarray(indices, dtype=np.uint32)
    f.write(_CHUNK_HEADER.pack(int(material), n, idx.size))
    v.astype("<f4").tofile(f)
    idx.tofile(f)


def _build_horizon_skirt(
    ground_mm: np.ndarray,
    half_extent_mm: float,
    outer_mm: float = 6000.0,
    drop_mm: float = 28.0,
    rings: int = 12,
) -> dict[str, np.ndarray]:
    """Build a seamless dark-loam apron extending outward from the soil bed edges."""
    n_edge = ground_mm.shape[0]
    inner = half_extent_mm - 2.0
    # Sample perimeter heights around all 4 sides (counter-clockwise).
    side_u = np.linspace(-inner, inner, 64, dtype=np.float32)
    edge_h_top = np.interp(np.linspace(0, n_edge - 1, 64), np.arange(n_edge), ground_mm[0])
    edge_h_bot = np.interp(np.linspace(0, n_edge - 1, 64), np.arange(n_edge), ground_mm[-1])
    edge_h_left = np.interp(np.linspace(0, n_edge - 1, 64), np.arange(n_edge), ground_mm[:, 0])
    edge_h_right = np.interp(np.linspace(0, n_edge - 1, 64), np.arange(n_edge), ground_mm[:, -1])

    ring_pts = np.vstack(
        [
            np.stack([side_u, edge_h_top - 0.6, np.full_like(side_u, -inner)], axis=1),
            np.stack([np.full_like(side_u[1:], inner), edge_h_right[1:] - 0.6, side_u[1:]], axis=1),
            np.stack([side_u[-2::-1], edge_h_bot[-2::-1] - 0.6, np.full_like(side_u[1:], inner)], axis=1),
            np.stack([np.full_like(side_u[1:-1], -inner), edge_h_left[-2:0:-1] - 0.6, side_u[-2:0:-1]], axis=1),
        ]
    ).astype(np.float32)

    m = len(ring_pts)
    radii = np.geomspace(1.0, outer_mm / inner, rings, dtype=np.float32)
    pos = np.empty((rings, m, 3), dtype=np.float32)
    for r_idx, s in enumerate(radii):
        t = float(r_idx) / max(1, rings - 1)
        pos[r_idx, :, 0] = ring_pts[:, 0] * s
        pos[r_idx, :, 2] = ring_pts[:, 2] * s
        pos[r_idx, :, 1] = ring_pts[:, 1] * (1.0 - t) - drop_mm * (t**1.4)

    a = np.arange(rings - 1, dtype=np.uint32)[:, None] * m
    b = np.arange(m, dtype=np.uint32)[None, :]
    bn = (b + 1) % m
    tri = np.stack([a + b, a + bn, a + m + b, a + bn, a + m + bn, a + m + b], axis=-1).reshape(-1)
    n_verts = rings * m
    normals = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n_verts, 1))
    tangents = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_verts, 1))
    rng = np.random.default_rng(1337)
    base_col = np.array([0.072, 0.056, 0.032], dtype=np.float32)
    col = np.clip(base_col[None, :] * rng.uniform(0.84, 1.18, (n_verts, 1)).astype(np.float32), 0.0, 1.0)
    return {
        "positions_mm": pos.reshape(-1, 3),
        "normals": normals,
        "tangents": tangents,
        "colors": col,
        "indices": tri.astype(np.uint32),
    }


def _write_grass_chunks(
    f,
    material: int,
    rest_paths: np.ndarray,
    organs: np.ndarray,
    scale: float,
    origin_arr: np.ndarray,
) -> None:
    for pages, (rows, cols) in LOD_RES.items():
        sel = organs[organs[:, 3] == pages]
        if not len(sel):
            continue
        tri = ring_indices(rows, cols, verify=True)
        idx = (tri[None, :] + np.arange(len(sel), dtype=np.uint32)[:, None] * (72 * pages)).reshape(-1)
        pts = initial_blade_surface(rest_paths, sel, rows, cols).reshape(len(sel), -1, 3)
        v = np.zeros((len(sel), pages * 72, 16), dtype=np.float32)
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


def _write_clover_chunk(
    f,
    clover_records: np.ndarray,
    scale: float,
    origin_arr: np.ndarray,
    material: int = 5,
) -> None:
    """Export stolon-attached white clover manifolds matching ``shaders/trefoil.glsl``."""
    data = np.asarray(clover_records, dtype=np.float32)
    if len(data) == 0:
        return
    if len(data) % 4 != 0:
        raise ValueError(f"clover_records row count must be divisible by 4, got {len(data)}")
    info = data[::4]
    n = len(info)
    t = np.linspace(0.0, 1.0, 18, dtype=np.float32)[None, :, None]
    phi = (np.arange(16, dtype=np.float32) * (np.pi / 8.0))[None, None, :]
    az = (info[:, 4] + (info[:, 8] - 2.0) * 2.04)[:, None, None]
    stem = (info[:, 8] == 0.0)[:, None, None]
    L = info[:, 6, None, None]
    H = info[:, 7, None, None]
    R = np.where(stem, info[:, 5, None, None] * t, L * t)
    W = np.where(stem, 0.31, L * 0.42 * np.maximum(0.02, np.maximum(0.0, np.sin(np.pi * t)) ** 0.5))
    chart = np.stack(
        [
            R * np.cos(az) - W * np.sin(az) * np.cos(phi),
            np.where(stem, H * t, H) + W * 0.16 * np.sin(phi),
            R * np.sin(az) + W * np.cos(az) * np.cos(phi),
        ],
        axis=-1,
    )
    pts = (chart + info[:, None, None, :3]).reshape(n, 288, 3)
    v = np.ones((n, 288, 16), dtype=np.float32)
    v[:, :, :3] = pts * np.float32(scale) + origin_arr
    v[:, :, 4:7] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v[:, :, 8:11] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tri = ring_indices(18, 16, verify=True)
    idx = (tri[None, :] + np.arange(n, dtype=np.uint32)[:, None] * 288).reshape(-1)
    f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
    v.astype("<f4").tofile(f)
    idx.astype("<u4").tofile(f)
    data.astype("<f4").tofile(f)


def _write_flower_chunk(
    f,
    flower_records: np.ndarray,
    flower_paths: np.ndarray,
    base_path_count: int,
    scale: float,
    origin_arr: np.ndarray,
    material: int = 6,
) -> None:
    """Export wildflower stems, sepals, ray & disc florets matching ``shaders/corolla.glsl``."""
    a = np.asarray(flower_records, dtype=np.float32)
    p = np.asarray(flower_paths, dtype=np.float32)
    if len(a) == 0 or len(p) == 0:
        return
    n_rows, m = 12, 6
    ids = a[:, 0].astype(np.int32) // 12 - int(base_path_count)
    q = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)[None, :, None, None]
    foot = p[ids, -1, None, None, :]
    angle = a[:, 8]
    radial = np.stack([np.cos(angle), np.zeros_like(angle), np.sin(angle)], axis=1)[:, None, None]
    width = np.stack([-np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=1)[:, None, None]
    pos = foot + radial * q * a[:, 1, None, None, None]
    pos = np.where((a[:, 2] == 4.0)[:, None, None, None], p[ids, :, None, :], pos)
    theta = (2.0 * np.pi * np.arange(m, dtype=np.float32)) / m
    pos = pos + width * (0.45 * np.cos(theta)[None, None, :, None]) + np.array([0.0, 0.11, 0.0], dtype=np.float32) * np.sin(theta)[None, None, :, None]
    pts = pos.reshape(len(a), 72, 3)
    v = np.ones((len(a), 72, 16), dtype=np.float32)
    v[:, :, :3] = pts * np.float32(scale) + origin_arr
    v[:, :, 4:7] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v[:, :, 8:11] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tri = ring_indices(n_rows, m, verify=True)
    idx = (tri[None, :] + np.arange(len(a), dtype=np.uint32)[:, None] * 72).reshape(-1)
    f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
    v.astype("<f4").tofile(f)
    idx.astype("<u4").tofile(f)
    a.astype("<f4").tofile(f)


def export_cybrvybe_bin(
    path: str | Path,
    meadow: MeadowData,
    include_soil: bool = True,
    include_roots: bool = True,
    include_clover: bool = True,
    include_flowers: bool = True,
    include_horizon_skirt: bool = False,
    scale: float = 0.008,
    origin: Sequence[float] = (48.0, 0.0, 0.0),
) -> Path:
    """Export closed-manifold grass, culms, clover, wildflowers, roots, and soil to CybrVybe ``.bin`` format."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    origin_arr = np.asarray(origin, dtype=np.float32)
    data = meadow.organs
    p = meadow.rest_paths

    with dst.open("wb") as f:
        is_culm = (data[:, 2] == 4.0) | (data[:, 2] == 5.0)
        grass_organs = data[~is_culm]
        culm_organs = data[is_culm]
        _write_grass_chunks(f, 3, p, grass_organs, scale, origin_arr)
        _write_grass_chunks(f, 4, p, culm_organs, scale, origin_arr)

        if include_clover and len(meadow.clover_records):
            _write_clover_chunk(f, meadow.clover_records, scale, origin_arr, material=5)

        if include_flowers and len(meadow.flower_records) and len(meadow.flower_paths):
            _write_flower_chunk(f, meadow.flower_records, meadow.flower_paths, len(p), scale, origin_arr, material=6)

        if include_roots and len(meadow.roots):
            roots_mesh = generate_root_strands(meadow.roots)
            if roots_mesh is not None:
                _write_chunk(
                    f,
                    2,
                    roots_mesh["positions_mm"],
                    roots_mesh["normals"],
                    roots_mesh["tangents"],
                    roots_mesh["colors"],
                    roots_mesh["indices"],
                    scale,
                    origin,
                )

        if include_soil:
            for patch in build_soil_mesh(meadow.site, fine_center=True):
                _write_chunk(
                    f,
                    2,
                    patch["positions_mm"],
                    patch["normals"],
                    patch["tangents"],
                    patch["colors"],
                    patch["indices"],
                    scale,
                    origin,
                )
            frags, _ = generate_rock_fragments(
                meadow.site.ground, half_extent_mm=meadow.site.half_extent_mm
            )
            _write_chunk(
                f,
                2,
                frags["positions_mm"],
                frags["normals"],
                frags["tangents"],
                frags["colors"],
                frags["indices"],
                scale,
                origin,
            )
            if include_horizon_skirt:
                skirt = _build_horizon_skirt(meadow.site.ground, half_extent_mm=meadow.site.half_extent_mm)
                _write_chunk(
                    f,
                    2,
                    skirt["positions_mm"],
                    skirt["normals"],
                    skirt["tangents"],
                    skirt["colors"],
                    skirt["indices"],
                    scale,
                    origin,
                )
    return dst


def pack_cybrvybe_nodes(
    frame_xyzt: np.ndarray,
    total_slots: int = _CYBRVYBE_TOTAL_SLOTS,
    flower_xyzt: np.ndarray | None = None,
    grass_pressure: np.ndarray | None = None,
    flower_stage: np.ndarray | None = None,
) -> np.ndarray:
    """Pack grass spines, optional wildflower spines, and per-path metadata into ``.nodes`` layout."""
    out = np.zeros((total_slots, 4), dtype=np.float32)
    grass = np.asarray(frame_xyzt, dtype=np.float32)
    n_grass = len(grass) if grass.ndim == 3 else (grass.size // (12 * 4))
    flat_grass = grass.reshape(-1, 4)
    n_flower = 0
    if flower_xyzt is not None and len(flower_xyzt):
        fl = np.asarray(flower_xyzt, dtype=np.float32)
        n_flower = len(fl)
        flat_fl = fl.reshape(-1, 4)
    else:
        flat_fl = np.empty((0, 4), dtype=np.float32)

    spine_end = len(flat_grass) + len(flat_fl)
    has_meta = (grass_pressure is not None) or (flower_stage is not None)
    if has_meta and spine_end > CYBRVYBE_META_BASE:
        raise ValueError(f"Total spine vertices {spine_end} exceed metadata base {CYBRVYBE_META_BASE}")
    if spine_end > total_slots:
        raise ValueError(f"Frame has {spine_end} spine vertices, exceeding slot capacity {total_slots}")

    out[: len(flat_grass)] = flat_grass
    if len(flat_fl):
        out[len(flat_grass) : spine_end] = flat_fl

    if grass_pressure is not None:
        gp = np.asarray(grass_pressure, dtype=np.float32).reshape(-1)
        if len(gp) > n_grass:
            raise ValueError(f"grass_pressure length {len(gp)} exceeds grass path count {n_grass}")
        if CYBRVYBE_META_BASE + len(gp) > total_slots:
            raise ValueError("grass_pressure exceeds .nodes slot capacity")
        out[CYBRVYBE_META_BASE : CYBRVYBE_META_BASE + len(gp), 0] = gp

    if flower_stage is not None and n_flower > 0:
        fs = np.asarray(flower_stage, dtype=np.float32).reshape(n_flower, 4)
        base_idx = CYBRVYBE_META_BASE + n_grass
        if base_idx + n_flower > total_slots:
            raise ValueError("flower_stage exceeds .nodes slot capacity")
        out[base_idx : base_idx + n_flower] = fs
    return out
