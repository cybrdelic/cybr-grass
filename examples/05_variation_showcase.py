"""Example 05: Visual variation showcase covering previously unshown cybr-grass capabilities.

Generates 6 high-resolution multi-panel JPEGs under ``out/showcase/``:
  1. showcase_shockwave.jpg      — Colliding pressure-wave blasts (cybr_grass_shock)
  2. showcase_fold_vault.jpg     — Rolling landscape vault + sunlit portal (cybr_grass_fold)
  3. showcase_aerial_imprints.jpg— Concentric crop rings & dual tire tracks (cybr_grass_crosswind)
  4. showcase_botany_anatomy.jpg — Tiller/glumes macro, 4 LOD tiers, wind+ring patch, curved bank warp
  5. showcase_biome_ecology.jpg  — 4-way ecological biome sweep (wet, drought, diagonal path, 90d)
  6. showcase_pbd_platen.jpg     — 120 Hz CUDA PBD platen pass with plastic creasing vs elastic rebound
"""

from __future__ import annotations

import csv
import subprocess as sp
from math import cos, pi, radians, sin
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from cybr_grass import (
    LOD_RES,
    CameraPose,
    LodgingSolver,
    MeadowBuilder,
    SoilBed,
    WindSolver,
    evaluate_closed_blade_mesh,
    export_pbd_blades_bin,
    find_binary,
    generate_soil_bed,
    make_circle_sdf,
    render_aerial,
    rotate_bank_vector,
    simulate_season,
    warp_curved_bank,
)

OUT = Path("out/showcase")


def _label(img_bgr: np.ndarray, text: str, sub: str | None = None, pos: tuple[int, int] = (18, 34)) -> np.ndarray:
    out = img_bgr.copy()
    x, y = pos
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (10, 14, 12), 5, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 248, 240), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (x, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 14, 12), 4, cv2.LINE_AA)
        cv2.putText(out, sub, (x, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 228, 205), 1, cv2.LINE_AA)
    return out


def _grid2x2(tiles_bgr: list[np.ndarray], path: Path, quality: int = 92) -> Path:
    grid = np.vstack([np.hstack(tiles_bgr[0:2]), np.hstack(tiles_bgr[2:4])])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise RuntimeError(f"Failed writing {path}")
    print(f"[wrote] {path} ({path.stat().st_size // 1024} KB, {grid.shape[1]}x{grid.shape[0]})", flush=True)
    return path


def _metric_comb_bin(mask: np.ndarray, out_path: Path) -> Path:
    """Write exact 64 px/m (1024, 2048, 3) float32 [dist, dx, dz] SDF for sward/crosswind/fold."""
    assert mask.shape == (1024, 2048)
    ink = mask.astype(np.uint8)
    dist = (cv2.distanceTransform(ink, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)) / 64.0
    dist = gaussian_filter(dist.astype(np.float32), 2.0)
    dz, dx = np.gradient(gaussian_filter(dist, 9.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.stack([dist, dx * 64.0, dz * 64.0], axis=-1).astype("<f4").tofile(out_path)
    return out_path


def _metric_grid() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(2048, dtype=np.float32) - 1024.0) / 64.0
    zs = (np.arange(1024, dtype=np.float32) - 512.0) / 64.0
    return np.meshgrid(xs, zs)


def _fold_pose(t: float, pos: tuple[float, float, float], az_deg: float, pitch_deg: float, mm: float, bank_deg: float) -> CameraPose:
    a, b = radians(az_deg), radians(pitch_deg)
    aim = (pos[0] + cos(b) * sin(a), pos[1] + sin(b), pos[2] - cos(a) * cos(b))
    return CameraPose(time=t, pos=pos, aim=aim, focal_length_mm=mm, bank_rad=radians(bank_deg))


def build_shockwave() -> None:
    print("[1/6] Rendering shockwave collision sequence...", flush=True)
    pos, aim, mm = (-16.0, 12.5, 19.0), (0.0, 0.35, 0.0), 38.0
    specs = [
        (2.65, "t = 2.65s  |  Front 1 sweeping in"),
        (7.45, "t = 7.45s  |  Transverse front 2 crossing"),
        (12.55, "t = 12.55s  |  Dual opposing waves colliding"),
        (13.45, "t = 13.45s  |  Post-impact rebound & undersides"),
    ]
    poses = [CameraPose(time=t, pos=pos, aim=aim, focal_length_mm=mm) for t, _ in specs]
    frames, ms = render_aerial(OUT / "tmp_shock", poses, mode="shock", width=960, samples=1, tag="shock")
    tiles = [
        _label(f[:, :, ::-1], title, f"cybr_grass_shock | {dt:.1f} ms")
        for f, (_, title), dt in zip(frames, specs, ms)
    ]
    _grid2x2(tiles, OUT / "showcase_shockwave.jpg")


def build_fold_vault() -> None:
    print("[2/6] Rendering surreal rolling fold vault + circular portal...", flush=True)
    work = OUT / "tmp_fold"
    specs = [
        (_fold_pose(5.4, (-14.5, 2.89, 2.4), 36, 2, 23, 2), "t = 5.4s  |  Meadow lifting along the banks"),
        (_fold_pose(10.9, (-10.1, 6.65, -4.45), 76, 18, 13.7, 16), "t = 10.9s  |  Curving grass wall overhead"),
        (_fold_pose(15.0, (-5.8, 12.5, -2.5), 87, 7, 13.6, 2), "t = 15.0s  |  Inside the rolling grass vault"),
    ]
    frames, ms = render_aerial(work, [p for p, _ in specs], mode="fold", width=960, samples=1, tag="vault")

    xx, yy = _metric_grid()
    portal_mask = np.hypot(xx, yy) < 4.2
    portal_comb = _metric_comb_bin(portal_mask, work / "portal_comb.bin")
    portal_pose = [_fold_pose(25.5, (0.0, 15.686, 8.1), 0, 0, 23.6, 0)]
    p_frames, p_ms = render_aerial(work, portal_pose, mode="fold", width=960, samples=1, comb_path=portal_comb, tag="portal")

    tiles = [
        _label(f[:, :, ::-1], title, f"cybr_grass_fold (analytic sky) | {dt:.1f} ms")
        for f, (_, title), dt in zip(frames, specs, ms)
    ]
    tiles.append(
        _label(
            p_frames[0, :, :, ::-1],
            "t = 25.5s  |  Circular aperture portal (r = 4.2 m)",
            f"cybr_grass_fold --comb | {p_ms[0]:.1f} ms",
        )
    )
    _grid2x2(tiles, OUT / "showcase_fold_vault.jpg")


def build_aerial_imprints() -> None:
    print("[3/6] Rendering custom procedural aerial imprints...", flush=True)
    work = OUT / "tmp_imprints"
    xx, zz = _metric_grid()
    r = np.hypot(xx, zz)

    # Pattern A: Concentric crop circles & flanking satellites
    mask_circles = (
        (r < 2.2)
        | ((r > 4.6) & (r < 5.9))
        | (np.hypot(xx - 9.2, zz) < 1.8)
        | (np.hypot(xx + 9.2, zz) < 1.8)
        | (np.hypot(xx - 12.6, zz - 2.6) < 1.1)
        | (np.hypot(xx + 12.6, zz + 2.6) < 1.1)
    )
    comb_a = _metric_comb_bin(mask_circles, work / "comb_circles.bin")

    # Pattern B: Winding dual tire tracks
    center_z = 2.2 * np.sin(0.24 * xx)
    mask_tracks = (np.abs(xx) < 15.2) & (
        (np.abs(zz - (center_z + 1.05)) < 0.425) | (np.abs(zz - (center_z - 1.05)) < 0.425)
    )
    comb_b = _metric_comb_bin(mask_tracks, work / "comb_tracks.bin")

    cam_low = CameraPose(time=24.5, pos=(-13.0, 13.5, 21.0), aim=(0.0, 0.35, 0.0), focal_length_mm=42.0)
    cam_high = CameraPose(time=24.5, pos=(0.0, 34.0, 6.5), aim=(0.0, 0.35, 0.0), focal_length_mm=38.0)

    fa_low, msa_l = render_aerial(work, [cam_low], mode="crosswind", width=960, samples=1, comb_path=comb_a, tag="circles_low")
    fa_high, msa_h = render_aerial(work, [cam_high], mode="crosswind", width=960, samples=1, comb_path=comb_a, tag="circles_high")
    fb_low, msb_l = render_aerial(work, [cam_low], mode="crosswind", width=960, samples=1, comb_path=comb_b, tag="tracks_low")
    fb_high, msb_h = render_aerial(work, [cam_high], mode="crosswind", width=960, samples=1, comb_path=comb_b, tag="tracks_high")

    tiles = [
        _label(fa_low[0, :, :, ::-1], "Crop Circles  |  Low Oblique", f"Procedural metric SDF (t = 24.5s) | {msa_l[0]:.1f} ms"),
        _label(fa_high[0, :, :, ::-1], "Crop Circles  |  Aerial Reveal", f"Concentric ring + 4 satellites | {msa_h[0]:.1f} ms"),
        _label(fb_low[0, :, :, ::-1], "Dual Tire Tracks  |  Low Oblique", f"Sinusoidal parallel ruts (t = 24.5s) | {msb_l[0]:.1f} ms"),
        _label(fb_high[0, :, :, ::-1], "Dual Tire Tracks  |  Aerial Reveal", f"0.85 m rut width across 30.4 m | {msb_h[0]:.1f} ms"),
    ]
    _grid2x2(tiles, OUT / "showcase_aerial_imprints.jpg")


def _rasterize_mesh(
    positions: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
    cam_pos: tuple[float, float, float],
    cam_aim: tuple[float, float, float],
    width: int = 640,
    height: int = 480,
    fov_deg: float = 42.0,
    bg_top: tuple[int, int, int] = (54, 48, 40),
    bg_bot: tuple[int, int, int] = (24, 28, 26),
    wireframe: bool = False,
    sun_dir: tuple[float, float, float] = (-0.55, 0.72, -0.42),
    gamma_gain: float = 2.1,
    ground_plane_y: float | None = None,
) -> np.ndarray:
    """Clean CPU painter's-sorted triangle rasterizer using NumPy + OpenCV."""
    # Gradient background (BGR)
    t_bg = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = (np.array(bg_top, dtype=np.float32) * (1.0 - t_bg) + np.array(bg_bot, dtype=np.float32) * t_bg)
    canvas = np.broadcast_to(bg, (height, width, 3)).astype(np.uint8).copy()

    if len(positions) == 0 or len(indices) == 0:
        return canvas

    cpos = np.asarray(cam_pos, dtype=np.float32)
    caim = np.asarray(cam_aim, dtype=np.float32)
    fwd = caim - cpos
    fwd /= max(1e-6, np.linalg.norm(fwd))
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(fwd[1])) > 0.999:
        up_w = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    right = np.cross(fwd, up_w)
    right /= max(1e-6, np.linalg.norm(right))
    up = np.cross(right, fwd)

    focal = (0.5 * height) / np.tan(radians(fov_deg) * 0.5)

    def proj(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - cpos
        z = rel @ fwd
        x = rel @ right
        y = rel @ up
        inv_z = focal / np.maximum(1e-3, z)
        sx = width * 0.5 + x * inv_z
        sy = height * 0.5 - y * inv_z
        return sx, sy, z

    # Optional subtle reference ground disk/grid
    if ground_plane_y is not None:
        g_col = (52, 62, 68)
        for coord in np.linspace(-400.0, 400.0, 9):
            p0 = np.array([[-400.0, ground_plane_y, coord], [400.0, ground_plane_y, coord]], dtype=np.float32)
            p1 = np.array([[coord, ground_plane_y, -400.0], [coord, ground_plane_y, 400.0]], dtype=np.float32)
            for seg in (p0, p1):
                sx, sy, sz = proj(seg)
                if np.all(sz > 2.0):
                    cv2.line(canvas, (int(sx[0]), int(sy[0])), (int(sx[1]), int(sy[1])), g_col, 1, cv2.LINE_AA)

    tri = indices.reshape(-1, 3)
    sx, sy, sz = proj(positions)
    z_tri = (sz[tri[:, 0]] + sz[tri[:, 1]] + sz[tri[:, 2]]) / 3.0
    vis = (sz[tri[:, 0]] > 1.0) & (sz[tri[:, 1]] > 1.0) & (sz[tri[:, 2]] > 1.0)
    tri_v = tri[vis]
    z_v = z_tri[vis]
    if len(tri_v) == 0:
        return canvas

    # Clip triangles strictly outside the viewport for speed
    tx = sx[tri_v]
    ty = sy[tri_v]
    in_view = (tx.max(1) >= -4) & (tx.min(1) <= width + 4) & (ty.max(1) >= -4) & (ty.min(1) <= height + 4)
    tri_v, z_v, tx, ty = tri_v[in_view], z_v[in_view], tx[in_view], ty[in_view]
    if len(tri_v) == 0:
        return canvas

    # Back-to-front painter's order
    order = np.argsort(-z_v)
    tri_v = tri_v[order]
    tx = tx[order]
    ty = ty[order]

    sun = np.asarray(sun_dir, dtype=np.float32)
    sun /= np.linalg.norm(sun)
    p0, p1, p2 = positions[tri_v[:, 0]], positions[tri_v[:, 1]], positions[tri_v[:, 2]]
    n_face = np.cross(p1 - p0, p2 - p0)
    n_len = np.linalg.norm(n_face, axis=1, keepdims=True)
    n_face = n_face / np.maximum(1e-6, n_len)
    # Mix vertex normal & face normal slightly for crisp shading
    n_avg = (normals[tri_v[:, 0]] + normals[tri_v[:, 1]] + normals[tri_v[:, 2]]) / 3.0
    n_avg /= np.maximum(1e-6, np.linalg.norm(n_avg, axis=1, keepdims=True))
    n_use = 0.65 * n_avg + 0.35 * n_face
    ndl = np.sum(n_use * sun, axis=1)
    # Two-sided foliage shading with warm backlit translucency
    diffuse = np.maximum(0.0, ndl)
    backlit = np.maximum(0.0, -ndl) * 0.52
    sky_fill = 0.28 + 0.22 * np.abs(n_use[:, 1])

    alb = (colors[tri_v[:, 0]] + colors[tri_v[:, 1]] + colors[tri_v[:, 2]]) / 3.0
    lit = alb * (sky_fill[:, None] * np.array([0.85, 0.96, 1.15]) + (diffuse + backlit)[:, None] * np.array([2.25, 2.02, 1.62]))
    srgb = np.clip(np.power(np.clip(lit * gamma_gain, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    # RGB -> BGR for OpenCV
    srgb_bgr = srgb[:, ::-1]

    pts_int = np.stack([tx, ty], axis=-1).astype(np.int32)
    wire_col = (240, 250, 232)
    for k in range(len(tri_v)):
        poly = pts_int[k]
        cv2.fillConvexPoly(canvas, poly, tuple(int(v) for v in srgb_bgr[k]), cv2.LINE_AA)
        if wireframe:
            cv2.polylines(canvas, [poly], isClosed=True, color=wire_col, thickness=1, lineType=cv2.LINE_AA)
    return canvas


def build_botany_anatomy() -> None:
    print("[4/6] Rendering closed-manifold botany anatomy (CPU rasterizer)...", flush=True)
    # Panel 1: Single multi-leaf tiller + flowering culm with 22 paired lateral glumes
    soil = generate_soil_bed(seed=8317, grid_n=251)
    site = simulate_season(soil=soil, days=20, initial_sites=200, seed=9274, sim_res=48)
    b1 = MeadowBuilder(site, seed=108)
    # Force species 0 so shoot() generates a flowering culm + glumes reliably
    for attempt in range(40):
        b1 = MeadowBuilder(site, seed=108 + attempt)
        b1.shoot(0.0, 0.0, 0, 118.0, 3.2, 0.35, 5, 0.14, False, pages=15, include_seed_heads=True)
        if any(o[2] == 5.0 for o in b1.fields):
            break
    m1 = b1.build()
    # Evaluate every organ LOD tier present (leaves=15, flowering stem=6, glumes=2)
    parts = []
    v_off = 0
    hi_organs = m1.organs[m1.organs[:, 3] == 15]
    lo_organs = m1.organs[m1.organs[:, 3] == 2]
    for pg_f in sorted(np.unique(m1.organs[:, 3])):
        pg = int(pg_f)
        sub = m1.organs[m1.organs[:, 3] == pg_f]
        gm = evaluate_closed_blade_mesh(m1.rest_paths, sub, pages=pg)
        parts.append((gm["positions_mm"], gm["normals"], gm["colors"], gm["indices"] + v_off))
        v_off += len(gm["positions_mm"])
    p_all = np.vstack([x[0] for x in parts])
    n_all = np.vstack([x[1] for x in parts])
    c_all = np.vstack([x[2] for x in parts])
    i_all = np.concatenate([x[3] for x in parts])
    mid_y = float(np.percentile(p_all[:, 1], 50))
    top_y = float(p_all[:, 1].max())
    bot_y = float(p_all[:, 1].min())
    aim_y = 0.52 * top_y + 0.48 * bot_y
    t1 = _rasterize_mesh(
        p_all, n_all, c_all, i_all,
        cam_pos=(-190.0, aim_y + 38.0, 245.0),
        cam_aim=(6.0, aim_y, 0.0),
        fov_deg=48.0,
        gamma_gain=2.7,
        ground_plane_y=float(site.ground[125, 125]),
    )
    t1 = _label(t1, "Single Tiller & Flowering Culm", f"{len(hi_organs)} leaves/stem (LOD 15) + {len(lo_organs)} glumes")

    # Panel 2: Side-by-side 4-LOD comparison of one blade (zoomed cross-section + wireframe)
    lod_pos, lod_n, lod_c, lod_i = [], [], [], []
    v_off = 0
    one_leaf = hi_organs[0:1].copy()
    x_offsets = (-46.5, -15.5, 15.5, 46.5)
    tri_counts = []
    for (pages, x_off) in zip(sorted(LOD_RES), x_offsets):
        org = one_leaf.copy()
        org[0, 3] = float(pages)
        org[0, 1] = 5.4  # slightly wider hero blade so cross-section & tessellation read clearly
        mesh = evaluate_closed_blade_mesh(m1.rest_paths, org, pages=pages)
        pos_s = mesh["positions_mm"].copy()
        pos_s[:, 0] = (pos_s[:, 0] - pos_s[:, 0].mean()) * 1.15 + x_off
        pos_s[:, 1] = pos_s[:, 1] - pos_s[:, 1].min() + 18.0
        pos_s[:, 2] = pos_s[:, 2] - pos_s[:, 2].mean()
        lod_pos.append(pos_s)
        lod_n.append(mesh["normals"])
        lod_c.append(mesh["colors"])
        lod_i.append(mesh["indices"] + v_off)
        v_off += len(pos_s)
        tri_counts.append(len(mesh["indices"]) // 3)
    t2 = _rasterize_mesh(
        np.vstack(lod_pos), np.vstack(lod_n), np.vstack(lod_c), np.concatenate(lod_i),
        cam_pos=(0.0, 56.0, 128.0),
        cam_aim=(0.0, 48.0, 0.0),
        fov_deg=48.0,
        wireframe=True,
        gamma_gain=2.8,
        bg_top=(46, 40, 34),
        bg_bot=(18, 22, 20),
    )
    for x_px, pages, nt in zip((78, 224, 378, 528), sorted(LOD_RES), tri_counts):
        rows, cols = LOD_RES[pages]
        cv2.putText(t2, f"P{pages} {rows}x{cols}", (x_px - 36, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 248, 235), 1, cv2.LINE_AA)
        cv2.putText(t2, f"{nt} tris", (x_px - 28, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 220, 165), 1, cv2.LINE_AA)
    t2 = _label(t2, "Closed 2-Manifold LOD Tiers", "Paired opposite edges verified across all 4 tiers")

    # Panel 3: 72 Hz wind + ring lodging 3D patch
    site_p = simulate_season(soil=soil, days=24, initial_sites=320, seed=9274, sim_res=64)
    m_patch = MeadowBuilder(site_p, seed=7713).grow(include_litter=False, include_seed_heads=False, max_sites=95).build()
    ws = WindSolver(m_patch.rest_paths, m_patch.elastic, site_p.ground, wind_scale=1.35)
    w_frames, _ = ws.simulate_frames(num_frames=8, fps=24.0, substeps=3, warmup_frames=4)
    ring_sdf = make_circle_sdf(radius_mm=185.0, ring_width_mm=105.0, grid_n=251)
    ls = LodgingSolver(m_patch.rest_paths, m_patch.elastic, site_p.ground, ring_sdf)
    settled, _ = ls.settle(iterations=12)
    pressed = ls.apply_press(w_frames[-1], settled, np.full(len(m_patch.rest_paths), 1.0, dtype=np.float32))
    # Render a dense cap of 260 organs for crisp 3D depth without clutter
    patch_mesh = evaluate_closed_blade_mesh(pressed, m_patch.organs[:260], pages=2)
    t3 = _rasterize_mesh(
        patch_mesh["positions_mm"], patch_mesh["normals"], patch_mesh["colors"], patch_mesh["indices"],
        cam_pos=(-390.0, 340.0, 520.0),
        cam_aim=(0.0, 16.0, 0.0),
        fov_deg=44.0,
        gamma_gain=2.5,
        ground_plane_y=-5.0,
    )
    t3 = _label(t3, "72 Hz Wind + Ring Lodging (3D Patch)", f"Active ring: {int(ls.active.sum())} paths | 260 organs shown")

    # Panel 4: Curved bank warp (warp_curved_bank)
    m_bank = MeadowBuilder(site_p, seed=409).grow(include_litter=False, include_seed_heads=False, max_sites=55).build()
    base_mesh = evaluate_closed_blade_mesh(m_bank.rest_paths, m_bank.organs[:180], pages=2)
    wp, sa, ca = warp_curved_bank(base_mesh["positions_mm"], radius_neg=180.0, radius_pos=420.0, split_z=-80.0)
    wn = rotate_bank_vector(base_mesh["normals"], sa, ca)
    # Build curved reference ribbon underneath for clear visual reading
    gz = np.linspace(-460.0, 460.0, 36)
    gx = np.linspace(-420.0, 420.0, 16)
    gxx, gzz = np.meshgrid(gx, gz)
    g_pts = np.stack([gxx, np.full_like(gxx, -4.0), gzz], axis=-1).reshape(-1, 3)
    gw, gsa, gca = warp_curved_bank(g_pts, radius_neg=180.0, radius_pos=420.0, split_z=-80.0)
    gn = rotate_bank_vector(np.tile([0.0, 1.0, 0.0], (len(gw), 1)), gsa, gca)
    gc = np.tile([0.09, 0.06, 0.035], (len(gw), 1)).astype(np.float32)
    gi_list = []
    for r_i in range(len(gz) - 1):
        for c_i in range(len(gx) - 1):
            a = r_i * len(gx) + c_i
            gi_list.extend([a, a + len(gx), a + 1, a + 1, a + len(gx), a + len(gx) + 1])
    g_idx = np.asarray(gi_list, dtype=np.uint32) + len(wp)
    t4 = _rasterize_mesh(
        np.vstack([wp.astype(np.float32), gw.astype(np.float32)]),
        np.vstack([wn.astype(np.float32), gn.astype(np.float32)]),
        np.vstack([base_mesh["colors"], gc]),
        np.concatenate([base_mesh["indices"], g_idx]),
        cam_pos=(-680.0, 390.0, 440.0),
        cam_aim=(0.0, 150.0, -30.0),
        fov_deg=48.0,
        gamma_gain=2.5,
    )
    t4 = _label(t4, "C1 Curved Bank Warp", "warp_curved_bank (r_neg=180 mm, r_pos=420 mm)")

    _grid2x2([t1, t2, t3, t4], OUT / "showcase_botany_anatomy.jpg")


def build_biome_ecology() -> None:
    print("[5/6] Running 4-way ecological biome sweep...", flush=True)
    base_soil = generate_soil_bed(seed=8317, grid_n=501)
    n = base_soil.grid_n
    coords = np.linspace(-500.0, 500.0, n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)

    # 1. Lush wet meadow
    wet_soil = SoilBed(
        height=base_soil.height,
        compaction=np.clip(base_soil.compaction * 0.25, 0.0, 1.0),
        moisture=np.clip(base_soil.moisture + 0.35, 0.0, 1.0),
        albedo=base_soil.albedo,
        half_extent_mm=base_soil.half_extent_mm,
    )
    # 2. Arid drought
    dry_soil = SoilBed(
        height=base_soil.height,
        compaction=base_soil.compaction,
        moisture=np.clip(base_soil.moisture - 0.35, 0.02, 1.0),
        albedo=base_soil.albedo,
        half_extent_mm=base_soil.half_extent_mm,
    )
    # 3. Diagonal footpath
    diag_dist = np.abs(xx - zz) / np.sqrt(2.0)
    path_strip = np.exp(-np.maximum(0.0, diag_dist - 48.0) ** 2 / (2.0 * 28.0**2))
    path_soil = SoilBed(
        height=base_soil.height - 4.0 * path_strip.astype(np.float32),
        compaction=np.clip(np.maximum(base_soil.compaction, path_strip * 0.96), 0.0, 1.0),
        moisture=np.clip(base_soil.moisture * (1.0 - 0.45 * path_strip), 0.0, 1.0),
        albedo=base_soil.albedo,
        half_extent_mm=base_soil.half_extent_mm,
    )

    configs = [
        ("Lush Wet Meadow (56d)", wet_soil, 56, 9274),
        ("Arid Upland Drought (56d)", dry_soil, 56, 9274),
        ("Worn Diagonal Footpath (56d)", path_soil, 56, 9274),
        ("Mature Climax Sward (90d)", base_soil, 90, 9274),
    ]
    sp_colors = {0: (70, 220, 85), 1: (55, 200, 220), 2: (220, 185, 55)}  # BGR
    tiles = []
    for title, soil, days, seed in configs:
        site = simulate_season(soil=soil, days=days, initial_sites=1640, seed=seed)
        bg = np.clip(np.power(np.clip(site.albedo * 3.0, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        img = cv2.resize(bg, (480, 480), interpolation=cv2.INTER_AREA)
        for (x, z), k, e in zip(site.xy, site.species, site.energy):
            px = int((x + 500.0) / 1000.0 * 479)
            py = int((z + 500.0) / 1000.0 * 479)
            if 0 <= px < 480 and 0 <= py < 480:
                r = max(1, min(4, int(1 + e * 2.1)))
                cv2.circle(img, (px, py), r, sp_colors[int(k)], -1, cv2.LINE_AA)
        counts = [(site.species == k).sum() for k in (0, 1, 2)]
        sub = f"Living: {site.living_count}  (S0:{counts[0]}  S1:{counts[1]}  S2:{counts[2]})"
        tiles.append(_label(img, title, sub, pos=(14, 30)))
    _grid2x2(tiles, OUT / "showcase_biome_ecology.jpg")


def build_pbd_platen() -> None:
    print("[6/6] Running 120 Hz CUDA PBD travelling-platen solver...", flush=True)
    work = OUT / "tmp_pbd"
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 360-blade dense patch: x in [-320, 320], z in [-180, 180] mm
    nx, nz = 24, 15
    xs = np.linspace(-320.0, 320.0, nx)
    zs = np.linspace(-180.0, 180.0, nz)
    xx, zz = np.meshgrid(xs, zs)
    x0 = xx.ravel() + rng.uniform(-7.0, 7.0, nx * nz)
    z0 = zz.ravel() + rng.uniform(-7.0, 7.0, nx * nz)
    n = len(x0)

    t = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    paths = np.zeros((n, 12, 3), dtype=np.float32)
    lengths = rng.uniform(76.0, 108.0, n).astype(np.float32)
    lean = rng.uniform(-12.0, 12.0, n).astype(np.float32)
    paths[:, :, 0] = x0[:, None] + lean[:, None] * (t[None, :] ** 1.6)
    paths[:, :, 1] = lengths[:, None] * t[None, :]
    paths[:, :, 2] = z0[:, None] + rng.uniform(-8.0, 8.0, n)[:, None] * (t[None, :] ** 1.5)

    elastic = np.column_stack(
        [np.ones(n), rng.uniform(1.3, 2.0, n), np.zeros(n)]
    ).astype(np.float32)
    mask = (np.abs(x0) < 140.0).astype(np.float32)
    angles = rng.uniform(-0.35, 0.35, n).astype(np.float32)

    blades_bin = export_pbd_blades_bin(work / "blades.bin", paths, elastic, mask=mask, angles=angles)
    nodes_out = work / "pbd.nodes"
    diag_csv = work / "pbd.csv"
    sp.run(
        [
            str(find_binary("pbd")),
            "--input", str(blades_bin),
            "--output", str(nodes_out),
            "--frames", "36",
            "--fps", "24",
            "--substeps", "5",
            "--wide",
            "--front-start", "-0.35",
            "--front-end", "0.35",
            "--diag", str(diag_csv),
        ],
        check=True,
    )
    arr = np.fromfile(nodes_out, dtype=np.float32).reshape(36, n, 6, 4)
    # Remove the +3 m wide shift for centered plotting (in mm)
    arr[:, :, :, 0] = (arr[:, :, :, 0] - 3.0) * 1000.0
    arr[:, :, :, 1] *= 1000.0
    arr[:, :, :, 2] *= 1000.0

    diag_rows = list(csv.DictReader(diag_csv.open(encoding="utf-8")))
    last_d = diag_rows[-1]

    def draw_pbd_panel(frame_idx: int, title: str, sub: str, platen_x_mm: float | None = None) -> np.ndarray:
        w, h = 480, 440
        img = np.full((h, w, 3), (22, 26, 24), dtype=np.uint8)
        cpos = np.array([0.0, 235.0, 860.0], dtype=np.float32)
        caim = np.array([0.0, 32.0, 0.0], dtype=np.float32)
        fwd = caim - cpos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        focal = 540.0

        def proj(pt: np.ndarray) -> tuple[int, int]:
            rel = pt - cpos
            z = max(10.0, float(rel @ fwd))
            return int(w * 0.5 + (rel @ right) * focal / z), int(h * 0.52 - (rel @ up) * focal / z)

        # Ground lines
        for gx in np.linspace(-340.0, 340.0, 9):
            cv2.line(img, proj(np.array([gx, 0.0, -200.0])), proj(np.array([gx, 0.0, 200.0])), (42, 48, 44), 1, cv2.LINE_AA)
        for gz in np.linspace(-200.0, 200.0, 5):
            cv2.line(img, proj(np.array([-340.0, 0.0, gz])), proj(np.array([340.0, 0.0, gz])), (42, 48, 44), 1, cv2.LINE_AA)

        # Highlight masked zone on floor
        p_bl, p_br = proj(np.array([-140.0, 0.0, 190.0])), proj(np.array([140.0, 0.0, 190.0]))
        p_tl, p_tr = proj(np.array([-140.0, 0.0, -190.0])), proj(np.array([140.0, 0.0, -190.0]))
        overlay = img.copy()
        cv2.fillConvexPoly(overlay, np.array([p_tl, p_tr, p_br, p_bl], dtype=np.int32), (38, 62, 85))
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0.0, img)

        # Sort blades back-to-front by z0
        order = np.argsort(arr[frame_idx, :, 0, 2])
        for bi in order:
            pts = [proj(arr[frame_idx, bi, k, :3]) for k in range(6)]
            col = (60, 165, 245) if mask[bi] > 0.5 else (75, 210, 90)
            for k in range(5):
                cv2.line(img, pts[k], pts[k + 1], col, 2 if k < 3 else 1, cv2.LINE_AA)

        if platen_x_mm is not None:
            pa = proj(np.array([platen_x_mm, 8.0, 190.0]))
            pb = proj(np.array([platen_x_mm, 8.0, -190.0]))
            pc = proj(np.array([platen_x_mm, 95.0, -190.0]))
            pd = proj(np.array([platen_x_mm, 95.0, 190.0]))
            cv2.polylines(img, [np.array([pa, pb, pc, pd], dtype=np.int32)], True, (110, 230, 255), 2, cv2.LINE_AA)

        return _label(img, title, sub, pos=(14, 30))

    p0 = draw_pbd_panel(0, "Frame 0  |  Initial Stand", "360 blades (120 Hz PBD)", None)
    p1 = draw_pbd_panel(18, "Frame 18  |  Platen Passing", "Coulomb contact + flattening", platen_x_mm=0.0)
    p2 = draw_pbd_panel(35, "Frame 35  |  Plastic Crease", "Masked stay flat; flanks rebound", None)

    top = np.hstack([p0, p1, p2])
    cv2.line(top, (480, 0), (480, top.shape[0]), (88, 98, 92), 2)
    cv2.line(top, (960, 0), (960, top.shape[0]), (88, 98, 92), 2)
    bar = np.full((100, top.shape[1], 3), (16, 19, 18), dtype=np.uint8)
    # Height curve plot inside footer bar
    f_ids = [int(r["frame"]) for r in diag_rows]
    h_free = [float(r["mean_free_height"]) for r in diag_rows]
    h_mark = [float(r["mean_mark_height"]) for r in diag_rows]
    cv2.putText(bar, "Orange: Masked Imprint Zone (|x| < 140 mm)    Green: Free Elastic Flanks", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 232), 1, cv2.LINE_AA)
    cv2.putText(
        bar,
        f"End diagnostics (frame {last_d['frame']}): mean free height = {float(last_d['mean_free_height']):.1f} mm  |  "
        f"mean creased height = {float(last_d['mean_mark_height']):.1f} mm  |  "
        f"contacts = {last_d['contacts']}  |  mean seg rel err = {float(last_d['mean_relative_segment_error']):.5f}",
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 225, 190),
        1,
        cv2.LINE_AA,
    )
    # Mini sparkline on the right
    x0_s, x1_s = 1120, 1410
    if len(f_ids) > 1:
        def _pts(vals):
            return np.array(
                [
                    [int(x0_s + (fi / 35.0) * (x1_s - x0_s)), int(84 - min(1.0, v / 100.0) * 62)]
                    for fi, v in zip(f_ids, vals)
                ],
                dtype=np.int32,
            )
        cv2.rectangle(bar, (x0_s - 4, 18), (x1_s + 4, 88), (44, 52, 48), 1)
        cv2.polylines(bar, [_pts(h_free)], False, (75, 210, 90), 2, cv2.LINE_AA)
        cv2.polylines(bar, [_pts(h_mark)], False, (60, 165, 245), 2, cv2.LINE_AA)
        cv2.putText(bar, "Mean Tip Height (mm)", (x0_s, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 185), 1, cv2.LINE_AA)

    sheet = np.vstack([top, bar])
    path = OUT / "showcase_pbd_platen.jpg"
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Failed writing {path}")
    print(f"[wrote] {path} ({path.stat().st_size // 1024} KB, {sheet.shape[1]}x{sheet.shape[0]})", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    build_shockwave()
    build_fold_vault()
    build_aerial_imprints()
    build_botany_anatomy()
    build_biome_ecology()
    build_pbd_platen()
    print("[done] All 6 showcase grids generated in", OUT.resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
