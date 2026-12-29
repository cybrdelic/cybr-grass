"""Tests for physical camera basis parity, binary formats, and standalone CUDA tools."""

import subprocess as sp

import numpy as np

from cybr_grass.aerial import find_binary, render_aerial
from cybr_grass.camera import CameraPose, pose_to_basis, write_track_file
from cybr_grass.export import export_blade_curves_bin, export_pbd_blades_bin, export_procedural_curves_bin


def test_camera_basis_matches_reference_formula():
    # Matches row 1 of first-light/kino/underfoot/still-cache/upland/track.txt & basis.txt
    pose = CameraPose(
        time=-0.0075,
        pos=(-26.925690411156378, 8.898380023282648, 9.442972513339132),
        aim=(-7.000925258847872, 0.35, -3.0012708869203393),
        focal_length_mm=47.0014072279518,
    )
    _t, _pos, fwd, right, up, lens, clay = pose_to_basis(pose)
    assert clay == 0
    np.testing.assert_allclose(lens, 1.305594563, atol=1e-6)
    np.testing.assert_allclose(fwd, [0.7970350981, -0.3419542909, -0.4977974892], atol=1e-6)
    np.testing.assert_allclose(right, [0.5297315717, 0.0, 0.8481654525], atol=1e-6)
    np.testing.assert_allclose(up, [0.2900337875, 0.9397165775, -0.1811439693], atol=1e-6)


def test_camera_cpp_matches_python(tmp_path):
    exe = find_binary("camera")
    poses = [
        CameraPose(0.0, (-20.0, 9.0, 12.0), (0.0, 0.35, 0.0), 44.0, 0),
        CameraPose(1.5, (14.0, 22.0, -8.0), (1.0, 0.5, -1.0), 39.0, 1),
    ]
    track = write_track_file(poses, tmp_path / "track.txt")
    basis = tmp_path / "basis.txt"
    sp.run([str(exe), str(track), str(basis)], check=True)
    rows = np.loadtxt(basis, ndmin=2)
    assert rows.shape == (2, 15)
    for row, pose in zip(rows, poses):
        t, pos, fwd, right, up, lens, clay = pose_to_basis(pose)
        np.testing.assert_allclose(row[0], t, atol=1e-6)
        np.testing.assert_allclose(row[1:4], pos, atol=1e-5)
        np.testing.assert_allclose(row[4:7], fwd, atol=1e-6)
        np.testing.assert_allclose(row[7:10], right, atol=1e-6)
        np.testing.assert_allclose(row[10:13], up, atol=1e-6)
        np.testing.assert_allclose(row[13], lens, atol=1e-6)
        assert int(row[14]) == clay


def test_binary_export_sizes(tmp_path):
    curves = export_procedural_curves_bin(tmp_path / "curves.bin")
    assert curves.stat().st_size == 16384 * 4 * 12

    rng = np.random.default_rng(7)
    paths = np.zeros((32, 12, 3), dtype=np.float32)
    paths[:, :, 1] = np.linspace(0.0, 80.0, 12)[None, :]
    paths[:, :, 0] = rng.uniform(-100, 100, (32, 1))
    elastic = np.tile([1.0, 1.5, 0.0], (32, 1)).astype(np.float32)
    c2 = export_blade_curves_bin(tmp_path / "curves2.bin", paths, elastic)
    assert c2.stat().st_size == 16384 * 4 * 12

    blades = export_pbd_blades_bin(tmp_path / "blades.bin", paths, elastic)
    assert blades.stat().st_size == 4 + 32 * 88


def test_cuda_aerial_modes_and_pbd_end_to_end(tmp_path):
    poses = [
        CameraPose(1.0, (-18.0, 9.0, 22.0), (0.0, 0.35, 0.0), 42.0),
        CameraPose(5.5, (-18.0, 9.0, 22.0), (0.0, 0.35, 0.0), 42.0),
    ]
    for mode in ("sward", "crosswind", "shock", "fold"):
        frames, timings = render_aerial(tmp_path / mode, poses, mode=mode, width=320, samples=1)
        assert frames.shape == (2, 160, 320, 3)
        assert len(timings) == 2
        assert frames[0].std() > 5.0
        assert not np.array_equal(frames[0], frames[1]), f"{mode} produced identical frames at t=1.0 and t=5.5"

    # Standalone CUDA PBD solver smoke check
    pbd_exe = find_binary("pbd")
    paths = np.zeros((64, 12, 3), dtype=np.float32)
    xs = np.linspace(-80.0, 80.0, 8)
    zs = np.linspace(-80.0, 80.0, 8)
    xx, zz = np.meshgrid(xs, zs)
    paths[:, :, 0] = xx.ravel()[:, None]
    paths[:, :, 2] = zz.ravel()[:, None]
    paths[:, :, 1] = np.linspace(0.0, 90.0, 12)[None, :]
    elastic = np.tile([1.0, 1.6, 0.0], (64, 1)).astype(np.float32)
    mask = np.ones(64, dtype=np.float32)
    blades_bin = export_pbd_blades_bin(tmp_path / "pbd_blades.bin", paths, elastic, mask=mask)
    nodes_out = tmp_path / "pbd.nodes"
    diag_csv = tmp_path / "pbd.csv"
    sp.run(
        [
            str(pbd_exe),
            "--input",
            str(blades_bin),
            "--output",
            str(nodes_out),
            "--frames",
            "6",
            "--wide",
            "--diag",
            str(diag_csv),
        ],
        check=True,
    )
    arr = np.fromfile(nodes_out, dtype=np.float32).reshape(6, 64, 6, 4)
    assert np.isfinite(arr).all()
    assert diag_csv.exists()
    # Verify roots stay fixed across frames (shifted by +3m in --wide mode)
    np.testing.assert_allclose(arr[:, :, 0, 0], np.broadcast_to(3.0 + paths[:, 0, 0] * 0.001, (6, 64)), atol=1e-5)
    np.testing.assert_allclose(arr[:, :, 0, 2], np.broadcast_to(paths[:, 0, 2] * 0.001, (6, 64)), atol=1e-5)
