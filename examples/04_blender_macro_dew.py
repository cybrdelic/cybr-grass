"""Example 04: Blender 4.x Cycles macro grass & dew study.

Run with:
  blender --background --python examples/04_blender_macro_dew.py -- --save
"""

from __future__ import annotations

import sys

from cybr_grass.blender_macro import MacroConfig, build_scene


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    cfg = MacroConfig(
        output_blend="out/macro_grass.blend" if "--save" in argv else None,
        output_image="out/macro_grass.png" if "--render" in argv else None,
    )
    pending = build_scene(cfg)
    print(f"Scene built. Unseated droplets remaining: {pending}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
