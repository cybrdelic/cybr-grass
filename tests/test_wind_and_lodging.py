"""Tests for Numba 72 Hz wind solver, generic SDF lodging, and curved bank warp."""

import numpy as np

from cybr_grass.botany import MeadowBuilder
from cybr_grass.terrain import generate_soil_bed, simulate_season
from cybr_grass.wind import (
    LodgingSolver,
    WindSolver,
    make_circle_sdf,
    make_trail_sdf,
    rotate_bank_vector,
    warp_curved_bank,
)


def _small_meadow():
    soil = generate_soil_bed(seed=8317, grid_n=251)
    site = simulate_season(soil=soil, days=18, initial_sites=200, seed=9274, sim_res=48)
    meadow = MeadowBuilder(site, seed=7713).grow(include_litter=False, include_seed_heads=False, max_sites=80).build()
    return site, meadow


def test_wind_solver_invariants():
    site, meadow = _small_meadow()
    solver = WindSolver(meadow.rest_paths, meadow.elastic, site.ground, wind_scale=1.2)
    frames, stats = solver.simulate_frames(num_frames=8, fps=24.0, substeps=3, warmup_frames=4)
    assert frames.shape == (8, meadow.path_count, 12, 4)
    assert np.isfinite(frames).all()
    np.testing.assert_array_equal(frames[:, :, 0, :3], np.broadcast_to(meadow.rest_paths[:, 0, :], (8, meadow.path_count, 3)))
    assert stats.max_p95_tip_disp_mm > 0.1
    assert stats.max_segment_rel_error < 0.05


def test_lodging_solver_ring_and_trail():
    site, meadow = _small_meadow()
    ring_sdf = make_circle_sdf(radius_mm=180.0, ring_width_mm=120.0, grid_n=251)
    lodge = LodgingSolver(meadow.rest_paths, meadow.elastic, site.ground, ring_sdf)
    if np.any(lodge.active):
        lodged, metrics = lodge.settle(iterations=12)
        assert np.isfinite(lodged).all()
        np.testing.assert_array_equal(lodged[:, 0], meadow.rest_paths[:, 0])
        assert metrics["p95_len_err_mm"] < 1.5
        combed = lodge.comb()
        assert np.isfinite(combed).all()

    trail_sdf = make_trail_sdf([(-400, -200), (0, 0), (400, 200)], width_mm=120.0, grid_n=251)
    assert trail_sdf.max() > 0.0 and trail_sdf.min() < 0.0


def test_warp_curved_bank_arc_length_and_orthogonality():
    p = np.zeros((1001, 3), dtype=np.float32)
    p[:, 2] = np.arange(-500, 501, dtype=np.float32)
    surface, a, b = warp_curved_bank(p)
    tangent = np.diff(surface, axis=0)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1.0, atol=3.0e-6)
    up = np.zeros_like(p)
    up[:, 1] = 1.0
    normal = rotate_bank_vector(up, a, b)
    warped_off, _, _ = warp_curved_bank(p + up)
    np.testing.assert_allclose(warped_off - surface, normal, atol=1.0e-5)
    np.testing.assert_allclose(np.sum(tangent * (normal[1:] + normal[:-1]), axis=1), 0.0, atol=1.0e-5)
