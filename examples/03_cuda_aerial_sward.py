"""Example 03: Render standalone CUDA aerial grass stills & crosswind comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from cybr_grass import (
    CameraPose,
    render_aerial,
    save_contact_sheet,
    save_frame,
    spline_track,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="out/aerial")
    parser.add_argument("--media-dir", default=None, help="Optional directory to write hero JPEGs")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hero_pose = [CameraPose(time=8.5, pos=(-18.5, 9.2, 22.0), aim=(-0.5, 0.35, 0.0), focal_length_mm=43.0)]
    clay_pose = [CameraPose(time=8.5, pos=(-18.5, 9.2, 22.0), aim=(-0.5, 0.35, 0.0), focal_length_mm=43.0, clay=1)]

    sward_frames, sward_ms = render_aerial(out, hero_pose, mode="sward", width=args.width, samples=1, tag="sward_hero")
    cw_frames, cw_ms = render_aerial(out, hero_pose, mode="crosswind", width=args.width, samples=1, tag="crosswind_hero")
    clay_frames, clay_ms = render_aerial(out, clay_pose, mode="sward", width=args.width, samples=1, tag="sward_clay")

    print(f"sward hero: {sward_ms[0]:.1f} ms | crosswind hero: {cw_ms[0]:.1f} ms | clay: {clay_ms[0]:.1f} ms")
    save_frame(sward_frames[0], out / "aerial_sward.jpg")
    save_frame(cw_frames[0], out / "aerial_crosswind.jpg")
    save_frame(clay_frames[0], out / "aerial_clay.jpg")

    if args.media_dir:
        media = Path(args.media_dir)
        save_frame(sward_frames[0], media / "aerial_sward.jpg", jpeg_quality=90)
        save_frame(cw_frames[0], media / "aerial_crosswind.jpg", jpeg_quality=90)
        save_frame(clay_frames[0], media / "aerial_clay.jpg", jpeg_quality=90)

    fly_poses = spline_track([0.0, 5.0, 10.0, 15.0, 20.0, 24.0])
    fly_frames, fly_ms = render_aerial(out, fly_poses, mode="sward", width=960, samples=1, tag="flyover")
    save_contact_sheet(fly_frames, out / "aerial_flyover_sheet.jpg", cols=3, tile_width=480)
    print(f"Flyover sheet saved ({len(fly_frames)} frames, mean {sum(fly_ms)/len(fly_ms):.1f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
