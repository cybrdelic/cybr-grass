"""Tests for closed 2-manifold blade topology, MeadowBuilder, and CPU blade evaluation."""

import numpy as np
import pytest

from cybr_grass.botany import (
    LOD_RES,
    MeadowBuilder,
    evaluate_closed_blade_mesh,
    initial_blade_surface,
    ring_indices,
)
from cybr_grass.export import export_obj, export_ply
from cybr_grass.terrain import generate_soil_bed, simulate_season


@pytest.mark.parametrize("pages", sorted(LOD_RES))
def test_ring_indices_closed_two_manifold(pages):
    n, m = LOD_RES[pages]
    tri = ring_indices(n, m, verify=True).reshape(-1, 3)
    assert len(tri) == 2 * n * m - 4
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_meadow_builder_and_cpu_blade_export(tmp_path):
    soil = generate_soil_bed(seed=8317, grid_n=129)
    site = simulate_season(soil=soil, days=16, initial_sites=160, seed=9274, sim_res=48)
    meadow = (
        MeadowBuilder(site, seed=7713)
        .grow(include_litter=True, include_seed_heads=True, max_sites=60)
        .add_clover_colonies(colonies=10)
        .add_wildflowers(count=6)
        .build()
    )
    assert meadow.path_count > 60
    assert meadow.organ_count >= meadow.grass_count
    assert len(meadow.flower_centers) == 6
    assert len(meadow.flower_records) > 0

    sel = meadow.organs[meadow.organs[:, 3] == 2][:40]
    if len(sel) == 0:
        sel = meadow.organs[:40]
    init_v = initial_blade_surface(meadow.rest_paths, sel, 12, 12)
    assert np.isfinite(init_v).all()

    mesh = evaluate_closed_blade_mesh(meadow.rest_paths, sel, pages=2)
    assert len(mesh["positions_mm"]) > 0
    assert np.isfinite(mesh["positions_mm"]).all()
    assert np.isfinite(mesh["normals"]).all()
    assert np.isfinite(mesh["colors"]).all()
    assert mesh["indices"].max() < len(mesh["positions_mm"])

    tri = mesh["indices"].reshape(-1, 3)
    p = mesh["positions_mm"]
    areas = 0.5 * np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1)
    assert areas.max() > 0.0

    ply_path = export_ply(tmp_path / "grass.ply", p, colors=mesh["colors"], normals=mesh["normals"], indices=mesh["indices"])
    obj_path = export_obj(tmp_path / "grass.obj", p, mesh["indices"], normals=mesh["normals"], uvs=mesh["uvs"])
    assert ply_path.stat().st_size > 100
    assert obj_path.stat().st_size > 100
