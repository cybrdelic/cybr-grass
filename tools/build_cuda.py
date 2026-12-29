"""Build standalone CUDA aerial grass renderer, PBD solver, and C++ camera tool."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA_DIR = ROOT / "cuda"
BUILD_DIR = ROOT / "build"

DEFAULT_VCVARS = [
    r"C:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
]

TARGETS = {
    "camera": ("cpp", "camera.cpp", []),
    "sward": ("cuda", "sward.cu", []),
    "crosswind": ("cuda", "sward.cu", ["-DCROSSWIND"]),
    "shock": ("cuda", "sward.cu", ["-DCROSSWIND", "-DSHOCK"]),
    "fold": ("cuda", "sward.cu", ["-DCROSSWIND", "-DFOLD"]),
    "pbd": ("cuda", "canopy_pbd.cu", []),
}


def find_vcvars() -> str | None:
    env = os.environ.get("CYBR_GRASS_VCVARS") or os.environ.get("CYBRVYBE_VCVARS")
    if env and Path(env).is_file():
        return env
    for cand in DEFAULT_VCVARS:
        if Path(cand).is_file():
            return cand
    return None


def run_build_cmd(cmd: str, vcvars: str | None, log_path: Path) -> int:
    full_cmd = f'call "{vcvars}" && {cmd}' if (os.name == "nt" and vcvars) else cmd
    with log_path.open("w", encoding="utf-8") as log:
        rc = sp.call(full_cmd, shell=True, cwd=BUILD_DIR, stdout=log, stderr=sp.STDOUT)
    if rc != 0:
        print(log_path.read_text(errors="ignore")[-2000:], file=sys.stderr)
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone cybr-grass CUDA and C++ tools")
    parser.add_argument("targets", nargs="*", help=f"Subset of {list(TARGETS)} (default: all)")
    parser.add_argument("--arch", default="sm_89", help="CUDA GPU architecture (default: sm_89)")
    args = parser.parse_args(argv)

    selected = args.targets or list(TARGETS)
    for name in selected:
        if name not in TARGETS:
            print(f"Unknown target: {name} (choices: {list(TARGETS)})", file=sys.stderr)
            return 1

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    vcvars = find_vcvars() if os.name == "nt" else None
    if os.name == "nt" and not vcvars:
        print("Warning: vcvars64.bat not found; relying on active shell compiler environment.")

    nvcc = shutil.which("nvcc")
    if any(TARGETS[t][0] == "cuda" for t in selected) and not nvcc:
        print("Error: nvcc not found on PATH.", file=sys.stderr)
        return 1

    for name in selected:
        kind, src_name, defines = TARGETS[name]
        src = CUDA_DIR / src_name
        ext = ".exe" if os.name == "nt" else ""
        out_bin = BUILD_DIR / f"cybr_grass_{name}{ext}"
        log_file = BUILD_DIR / f"build_{name}.log"
        if kind == "cpp":
            if os.name == "nt":
                cmd = f'cl /nologo /std:c++17 /EHsc /O2 /MD "{src}" /Fe:"{out_bin}"'
            else:
                cmd = f'c++ -std=c++17 -O3 "{src}" -o "{out_bin}"'
        else:
            def_str = " ".join(defines)
            cmd = f'nvcc -std=c++17 -arch={args.arch} -O3 --use_fast_math {def_str} -I"{CUDA_DIR}" -o "{out_bin}" "{src}"'
        print(f"[build] {name} -> {out_bin.name}", flush=True)
        rc = run_build_cmd(cmd, vcvars, log_file)
        if rc != 0:
            print(f"[fail] {name} (see {log_file})", file=sys.stderr)
            return rc
    print(f"[ok] Built {len(selected)} target(s) in {BUILD_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
