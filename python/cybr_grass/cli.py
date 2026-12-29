"""Command-line interface for cybr-grass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .aerial import VALID_MODES, find_binary, render_aerial, save_contact_sheet, save_frame
from .botany import MeadowBuilder, evaluate_closed_blade_mesh
from .camera import flyover_track, orbit_track
from .export import export_blade_curves_bin, export_comb_sdf_bin, export_ply
from .terrain import generate_soil_bed, simulate_season
from .wind import LodgingSolver, WindSolver, make_circle_sdf


def _cmd_info(_args: argparse.Namespace) -> int:
    binaries = {}
    for name in (*VALID_MODES, "pbd", "camera"):
        try:
            binaries[name] = str(find_binary(name))
        except FileNotFoundError:
            binaries[name] = None
    info = {
        "package": "cybr-grass",
        "version": "0.1.0",
        "cuda_binaries": binaries,
        "aerial_modes": list(VALID_MODES),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_season(args: argparse.Namespace) -> int:
    soil = generate_soil_bed(seed=args.seed, grid_n=args.grid_n)
    site = simulate_season(soil=soil, days=args.days, seed=args.seed + 957)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        ground=site.ground,
        xy=site.xy,
        species=site.species,
        age=site.age,
        energy=site.energy,
        light=site.light,
        wet=site.wet,
        humus=site.humus,
        dead=site.dead,
        albedo=site.albedo,
    )
    print(f"Saved {out}: living={site.living_count}, dead={len(site.dead)}, grid={site.grid_n}x{site.grid_n}")
    return 0


def _cmd_meadow(args: argparse.Namespace) -> int:
    soil = generate_soil_bed(seed=args.seed, grid_n=args.grid_n)
    site = simulate_season(soil=soil, days=args.days, seed=args.seed + 957)
    builder = MeadowBuilder(site, seed=args.seed).grow(max_sites=args.max_sites)
    if args.clover > 0:
        builder.add_clover_colonies(colonies=args.clover)
    if args.flowers > 0:
        builder.add_wildflowers(count=args.flowers)
    meadow = builder.build()
    mesh = evaluate_closed_blade_mesh(meadow.rest_paths, meadow.organs, pages=2, max_organs=args.max_organs)
    out = Path(args.out)
    export_ply(out, mesh["positions_mm"], colors=mesh["colors"], normals=mesh["normals"], indices=mesh["indices"])
    print(f"Exported {out}: paths={meadow.path_count}, organs={meadow.organ_count}, verts={len(mesh['positions_mm'])}")
    return 0


def _cmd_wind(args: argparse.Namespace) -> int:
    soil = generate_soil_bed(seed=args.seed, grid_n=251)
    site = simulate_season(soil=soil, days=min(args.days, 28), initial_sites=args.sites, seed=args.seed + 957)
    meadow = MeadowBuilder(site, seed=args.seed).grow(include_litter=False, max_sites=args.sites).build()
    solver = WindSolver(meadow.rest_paths, meadow.elastic, site.ground, wind_scale=args.wind_scale)
    frames, stats = solver.simulate_frames(num_frames=args.frames, fps=24.0, substeps=3, warmup_frames=4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, frames)
    print(f"Saved {out}: {stats}")
    return 0


def _cmd_lodging(args: argparse.Namespace) -> int:
    soil = generate_soil_bed(seed=args.seed, grid_n=251)
    site = simulate_season(soil=soil, days=28, initial_sites=args.sites, seed=args.seed + 957)
    meadow = MeadowBuilder(site, seed=args.seed).grow(include_litter=False, max_sites=args.sites).build()
    sdf = make_circle_sdf(radius_mm=args.radius, ring_width_mm=args.ring_width, grid_n=251)
    solver = LodgingSolver(meadow.rest_paths, meadow.elastic, site.ground, sdf)
    lodged, metrics = solver.settle(iterations=12)
    mesh = evaluate_closed_blade_mesh(lodged, meadow.organs, pages=2, max_organs=args.max_organs)
    export_ply(args.out, mesh["positions_mm"], colors=mesh["colors"], normals=mesh["normals"], indices=mesh["indices"])
    print(f"Exported {args.out}: {metrics}")
    return 0


def _cmd_aerial(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.frames == 1:
        poses = orbit_track([args.time], radius=26.0, azimuth_deg_range=(-42.0, -42.0), elevation_deg=24.0, clay=1 if args.clay else 0)
    else:
        poses = flyover_track(num_frames=args.frames, clay=1 if args.clay else 0)
    comb_path = None
    if args.circle_imprint:
        comb_path = export_comb_sdf_bin(out_dir / "comb.bin", make_circle_sdf(radius_mm=220.0, ring_width_mm=85.0, grid_n=501))
    curves_path = None
    if args.curves:
        curves_path = args.curves
    frames, timings = render_aerial(
        out_dir,
        poses,
        mode=args.mode,
        width=args.width,
        samples=args.samples,
        curves_path=curves_path,
        comb_path=comb_path,
    )
    if len(frames) == 1:
        img = save_frame(frames[0], out_dir / f"{args.mode}.jpg")
        print(f"Rendered {img} ({timings[0]:.1f} ms)")
    else:
        sheet = save_contact_sheet(frames, out_dir / f"{args.mode}_sheet.jpg")
        print(f"Rendered {len(frames)} frames -> {sheet} (mean {np.mean(timings):.1f} ms)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cybr-grass", description="Standalone photorealistic grass toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show package and native CUDA binary status")
    p_info.set_defaults(func=_cmd_info)

    p_season = sub.add_parser("season", help="Run daily soil hydrology & competition model")
    p_season.add_argument("--seed", type=int, default=8317)
    p_season.add_argument("--days", type=int, default=56)
    p_season.add_argument("--grid-n", type=int, default=1001)
    p_season.add_argument("--out", default="out/site.npz")
    p_season.set_defaults(func=_cmd_season)

    p_meadow = sub.add_parser("meadow", help="Build closed-manifold meadow and export .ply")
    p_meadow.add_argument("--seed", type=int, default=7713)
    p_meadow.add_argument("--days", type=int, default=56)
    p_meadow.add_argument("--grid-n", type=int, default=1001)
    p_meadow.add_argument("--max-sites", type=int, default=250)
    p_meadow.add_argument("--max-organs", type=int, default=1000)
    p_meadow.add_argument("--clover", type=int, default=0)
    p_meadow.add_argument("--flowers", type=int, default=0)
    p_meadow.add_argument("--out", default="out/meadow.ply")
    p_meadow.set_defaults(func=_cmd_meadow)

    p_wind = sub.add_parser("wind", help="Run 72 Hz reduced-order elastic wind solver")
    p_wind.add_argument("--seed", type=int, default=7713)
    p_wind.add_argument("--days", type=int, default=28)
    p_wind.add_argument("--sites", type=int, default=250)
    p_wind.add_argument("--frames", type=int, default=24)
    p_wind.add_argument("--wind-scale", type=float, default=1.0)
    p_wind.add_argument("--out", default="out/wind_frames.npy")
    p_wind.set_defaults(func=_cmd_wind)

    p_lodge = sub.add_parser("lodging", help="Apply procedural circular/ring SDF lodging and export .ply")
    p_lodge.add_argument("--seed", type=int, default=7713)
    p_lodge.add_argument("--sites", type=int, default=250)
    p_lodge.add_argument("--radius", type=float, default=180.0)
    p_lodge.add_argument("--ring-width", type=float, default=90.0)
    p_lodge.add_argument("--max-organs", type=int, default=1000)
    p_lodge.add_argument("--out", default="out/lodged.ply")
    p_lodge.set_defaults(func=_cmd_lodging)

    p_aerial = sub.add_parser("aerial", help="Render standalone CUDA aerial grass sward")
    p_aerial.add_argument("--mode", choices=VALID_MODES, default="sward")
    p_aerial.add_argument("--width", type=int, default=1280)
    p_aerial.add_argument("--frames", type=int, default=1)
    p_aerial.add_argument("--samples", type=int, default=1)
    p_aerial.add_argument("--time", type=float, default=3.0)
    p_aerial.add_argument("--clay", action="store_true")
    p_aerial.add_argument("--circle-imprint", action="store_true")
    p_aerial.add_argument("--curves", default=None)
    p_aerial.add_argument("--out-dir", default="out/aerial")
    p_aerial.set_defaults(func=_cmd_aerial)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
