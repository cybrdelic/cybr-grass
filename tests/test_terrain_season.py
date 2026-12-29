"""Tests for deterministic soil beds, 56-day ecological simulation, rocks, and roots."""

import numpy as np

from cybr_grass.terrain import (
    build_soil_mesh,
    generate_rock_fragments,
    generate_root_strands,
    generate_soil_bed,
    simulate_season,
)


def test_soil_bed_deterministic_and_finite():
    a = generate_soil_bed(seed=123, grid_n=129)
    b = generate_soil_bed(seed=123, grid_n=129)
    np.testing.assert_array_equal(a.height, b.height)
    np.testing.assert_array_equal(a.moisture, b.moisture)
    assert np.isfinite(a.height).all()
    assert a.compaction.min() >= 0.0 and a.compaction.max() <= 1.0
    assert a.moisture.min() >= 0.0 and a.moisture.max() <= 1.0


def test_simulate_season_survival_and_reproducibility():
    soil = generate_soil_bed(seed=8317, grid_n=129)
    s1 = simulate_season(soil=soil, days=28, initial_sites=300, seed=9274, sim_res=64)
    s2 = simulate_season(soil=soil, days=28, initial_sites=300, seed=9274, sim_res=64)
    assert s1.living_count > 0
    assert s1.living_count == s2.living_count
    np.testing.assert_array_equal(s1.xy, s2.xy)
    assert np.isfinite(s1.ground).all()
    assert set(np.unique(s1.species)).issubset({0, 1, 2})


def test_soil_mesh_fragments_and_roots():
    soil = generate_soil_bed(seed=8317, grid_n=101)
    site = simulate_season(soil=soil, days=12, initial_sites=120, seed=9274, sim_res=48)
    patches = build_soil_mesh(site, fine_center=False)
    assert len(patches) == 1
    p = patches[0]
    assert np.isfinite(p["positions_mm"]).all()
    assert p["indices"].max() < len(p["positions_mm"])

    frags, centers = generate_rock_fragments(site.ground, count=50, seed=8317)
    assert centers.shape == (50, 3)
    assert np.isfinite(frags["positions_mm"]).all()
    assert frags["indices"].max() < len(frags["positions_mm"])

    roots = np.column_stack([site.xy[:10, 0], np.zeros(10), site.xy[:10, 1]])
    root_mesh = generate_root_strands(roots, max_x=500.0, max_z=500.0)
    assert root_mesh is not None
    assert np.isfinite(root_mesh["positions_mm"]).all()
    assert root_mesh["indices"].max() < len(root_mesh["positions_mm"])
