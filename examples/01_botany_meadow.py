"""Example 01: 56-day ecological season -> closed-manifold meadow -> 72 Hz wind -> PLY/OBJ export."""

from __future__ import annotations

import argparse
from pathlib import Path

from cybr_grass import (
    MeadowBuilder,
    WindSolver,
    evaluate_closed_blade_mesh,
    export_obj,
    export_ply,
    generate_soil_bed,
    simulate_season,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Smaller meadow for fast smoke test")
    parser.add_argument("--out-dir", default="out/meadow")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid_n = 251 if args.quick else 1001
    days = 20 if args.quick else 56
    max_sites = 120 if args.quick else 600
    max_organs = 400 if args.quick else 2500
    frames_n = 6 if args.quick else 24

    soil = generate_soil_bed(seed=8317, grid_n=grid_n)
    site = simulate_season(soil=soil, days=days, initial_sites=320 if args.quick else 1640, seed=9274)
    print(f"Season complete: {site.living_count} living sites, {len(site.dead)} dead")

    meadow = (
        MeadowBuilder(site, seed=7713)
        .grow(include_litter=True, include_seed_heads=True, max_sites=max_sites)
        .add_clover_colonies(colonies=12 if args.quick else 60)
        .add_wildflowers(count=8 if args.quick else 40)
        .build()
    )
    print(
        f"Meadow built: {meadow.path_count} paths, {meadow.organ_count} organs, "
        f"{len(meadow.clover_records) // 16} clover clusters, {len(meadow.flower_centers)} wildflowers"
    )

    solver = WindSolver(meadow.rest_paths, meadow.elastic, site.ground, wind_scale=1.0)
    frames, stats = solver.simulate_frames(num_frames=frames_n, fps=24.0, substeps=3, warmup_frames=4)
    print(f"Wind solved: {stats}")

    rest_mesh = evaluate_closed_blade_mesh(meadow.rest_paths, meadow.organs, pages=2, max_organs=max_organs)
    gust_mesh = evaluate_closed_blade_mesh(frames[-1], meadow.organs, pages=2, max_organs=max_organs)
    export_ply(out / "meadow_rest.ply", rest_mesh["positions_mm"], colors=rest_mesh["colors"], normals=rest_mesh["normals"], indices=rest_mesh["indices"])
    export_ply(out / "meadow_gust.ply", gust_mesh["positions_mm"], colors=gust_mesh["colors"], normals=gust_mesh["normals"], indices=gust_mesh["indices"])
    export_obj(out / "meadow_gust.obj", gust_mesh["positions_mm"], gust_mesh["indices"], normals=gust_mesh["normals"], uvs=gust_mesh["uvs"])
    print(f"Exported meshes to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
