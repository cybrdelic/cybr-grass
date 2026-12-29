"""Optional build script linking film_grass.cpp against a CybrVybe Engine checkout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHADERS = ROOT.parents[1] / "shaders"


def main() -> int:
    eng = Path(
        os.environ.get("CYBRVYBE_ENGINE", Path.home() / "Documents/ChatGPT/cybr/cybrvybe-engine")
    )
    build_dir = eng / "build-fast"
    ninja_file = build_dir / "build.ninja"
    if not ninja_file.is_file():
        print(f"CybrVybe build-fast ninja file not found: {ninja_file}", file=sys.stderr)
        return 1

    lines = ninja_file.read_text().splitlines()
    link = next(i for i, l in enumerate(lines) if l.startswith("build cybrvybe_engine.exe:"))
    obj = [
        str(build_dir / o)
        for o in lines[link].split()
        if o.endswith(".obj") and not o.endswith(("main.cpp.obj", "app_entry.cpp.obj", "vk_accel_blas.cpp.obj"))
    ]
    libs = [str(build_dir / o) if (build_dir / o).exists() else o for o in lines[link + 4].split(" = ")[1].split()]
    comp = next(i for i, l in enumerate(lines) if "renderer_capture.cpp.obj:" in l)

    opts = ["/nologo", "/EHsc", "/std:c++20", "/MD", "/O2", "/DNDEBUG", "/bigobj", "/Fe:film-grass.exe"]
    for idx in (2, 4):
        opts += lines[comp + idx].split(" = ")[1].split()

    blas = (eng / "src/gpu/vk_accel_blas.cpp").read_text(encoding="utf-8")
    cond = "scene.worldProfile().isOpenWorld || !scene.skeletons().empty()"
    if cond not in blas:
        print("Unexpected vk_accel_blas.cpp layout; aborting patch.", file=sys.stderr)
        return 1
    blas = blas.replace(
        cond,
        cond
        + " || std::any_of(sceneMeshes.begin(),sceneMeshes.end(),[](const auto& m){return m.deform.kind==7 || m.deform.kind==8;})",
    )
    blas = blas.replace(
        "meshData.deform.kind==5 || meshData.deform.kind==6",
        "meshData.deform.kind>=5 && meshData.deform.kind<=8",
    )
    local_blas = ROOT / "vk_accel_blas.cpp"
    local_blas.write_text(blas, encoding="utf-8")

    opts += ["-I" + str(eng / "src/gpu"), "film_grass.cpp", "vk_accel_blas.cpp", "/link", "/OPT:REF", "/STACK:16777216"] + obj + libs
    (ROOT / "build.rsp").write_text(" ".join(opts), encoding="utf-8")

    dst_shaders = ROOT / "shaders"
    dst_shaders.mkdir(exist_ok=True)
    for f in SHADERS.iterdir():
        if f.suffix in (".glsl", ".comp"):
            shutil.copyfile(f, dst_shaders / f.name)

    vcvars = os.environ.get("CYBRVYBE_VCVARS", r"C:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat")
    return subprocess.call(f'call "{vcvars}" && cl @build.rsp', shell=True, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
