"""Example 02: Generic procedural circle/trail SDF lodging, combing, and separation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cybr_grass import (
    LodgingSolver,
    MeadowBuilder,
    evaluate_closed_blade_mesh,
    export_ply,
    generate_soil_bed,
    make_circle_sdf,
    make_trail_sdf,
    simulate_season,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--pattern", choices=("ring", "trail"), default="ring")
    parser.add_argument("--out-dir", default="out/lodging")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid_n = 251 if args.quick else 1001
    max_sites = 180 if args.quick else 800

    soil = generate_soil_bed(seed=8317, grid_n=grid_n)
    site = simulate_season(soil=soil, days=20 if args.quick else 56, initial_sites=360 if args.quick else 1640, seed=9274)
    meadow = MeadowBuilder(site, seed=7713).grow(include_litter=False, max_sites=max_sites).build()

    if args.pattern == "ring":
        sdf = make_circle_sdf(radius_mm=190.0, ring_width_mm=90.0, grid_n=grid_n)
    else:
        pts = [(-420, -240), (-160, -60), (40, 20), (200, -90), (410, 140)]
        sdf = make_trail_sdf(pts, width_mm=110.0, grid_n=grid_n)

    lodge = LodgingSolver(meadow.rest_paths, meadow.elastic, site.ground, sdf)
    settled, metrics = lodge.settle(iterations=12 if args.quick else 16)
    print(f"Lodged ({args.pattern}): {metrics}")

    # Demonstrate progressive press transition halfway through the wave.
    frame = np.zeros((*meadow.rest_paths.shape[:2], 4), dtype=np.float32)
    frame[:, :, :3] = meadow.rest_paths
    phase = np.full(len(meadow.rest_paths), 0.75, dtype=np.float32)
    pressed = lodge.apply_press(frame, settled, phase)

    mesh = evaluate_closed_blade_mesh(pressed, meadow.organs, pages=2, max_organs=600 if args.quick else 2500)
    export_ply(out / f"lodged_{args.pattern}.ply", mesh["positions_mm"], colors=mesh["colors"], normals=mesh["normals"], indices=mesh["indices"])
    print(f"Exported {out / f'lodged_{args.pattern}.ply'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
