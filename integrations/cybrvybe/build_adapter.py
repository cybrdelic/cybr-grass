"""Build script linking film_grass.cpp against a CybrVybe Engine checkout with RT + DLSS RR."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHADERS = ROOT.parents[1] / "shaders"

BOTANICAL_SHADERS = (
    "wind.glsl",
    "cereal.glsl",
    "fescue.glsl",
    "lamina.glsl",
    "culm.glsl",
    "corolla.glsl",
    "trefoil.glsl",
    "grass_microdetail.glsl",
)

HOST_SHADER_EXTS = {".glsl", ".comp", ".rgen", ".rmiss", ".rchit", ".frag", ".vert"}
RUNTIME_DLLS = ("nvngx_dlss.dll", "nvngx_dlssd.dll", "nvngx_dlssg.dll", "mujoco.dll")


def _replace_required(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"Expected anchor missing in {label}: {old!r}")
    return text.replace(old, new)


def _prepare_shaders(eng: Path, dst_shaders: Path) -> None:
    dst_shaders.mkdir(parents=True, exist_ok=True)
    for child in dst_shaders.iterdir():
        if child.name == ".cache":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    # 1. Mirror all current CybrVybe shaders first so MaterialGPU (224B) & RT ABI match build-fast/*.obj.
    eng_shaders = eng / "shaders"
    for f in eng_shaders.iterdir():
        if f.is_file() and f.suffix in HOST_SHADER_EXTS:
            shutil.copyfile(f, dst_shaders / f.name)

    # 2. Layer cybr-grass botanical deformation & microdetail modules on top.
    for name in BOTANICAL_SHADERS:
        src = SHADERS / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing botanical shader: {src}")
        shutil.copyfile(src, dst_shaders / name)

    # 3. Patch local deform.comp to dispatch kind 7 (macroBlade) & kind 8 (meadowBlade).
    deform_path = dst_shaders / "deform.comp"
    deform = deform_path.read_text(encoding="utf-8")
    deform = _replace_required(
        deform,
        "void main() {",
        '#define CYBR_GRASS_EMBEDDED_DEFORM 1\n#include "wind.glsl"\n\nvoid main() {',
        "deform.comp",
    )
    deform = _replace_required(
        deform,
        "if(pc.kind==6u) deformRodCage(i);",
        "if(pc.kind==7u) macroBlade(i);\n        else if(pc.kind==8u) meadowBlade(i);\n        else if(pc.kind==6u) deformRodCage(i);",
        "deform.comp",
    )
    deform_path.write_text(deform, encoding="utf-8")

    # 4. Patch local gbuffer_body.glsl to apply per-pixel botanical & soil micro-detail.
    gbuf_path = dst_shaders / "gbuffer_body.glsl"
    gbuf = gbuf_path.read_text(encoding="utf-8")
    gbuf = _replace_required(
        gbuf,
        '#include "coastal_surface.glsl"',
        '#include "coastal_surface.glsl"\n#include "grass_microdetail.glsl"',
        "gbuffer_body.glsl",
    )
    gbuf = _replace_required(
        gbuf,
        "applyCoastalSurfaceRealism(mat, hit, V, surf);",
        "applyCoastalSurfaceRealism(mat, hit, V, surf);\n            applyBotanicalMicroDetail(hit, V, surf);",
        "gbuffer_body.glsl",
    )
    gbuf_path.write_text(gbuf, encoding="utf-8")

    # 5. Bump back-face thin-leaf transmission offset so 2.5mm closed-manifold midribs exit cleanly.
    restir_path = dst_shaders / "restir_di.comp"
    restir = restir_path.read_text(encoding="utf-8")
    if "posDepth.xyz - geomN * 0.002" in restir:
        restir = restir.replace("posDepth.xyz - geomN * 0.002", "posDepth.xyz - geomN * 0.0036")
        restir_path.write_text(restir, encoding="utf-8")

    gi_path = dst_shaders / "pathtrace_gi_body.glsl"
    gi = gi_path.read_text(encoding="utf-8")
    gi_changed = False
    for old in ("gpos.xyz - geomN * 0.0025", "hitPos - geomN * 0.0025"):
        if old in gi:
            gi = gi.replace(old, old.replace("0.0025", "0.0036"))
            gi_changed = True
    if gi_changed:
        gi_path.write_text(gi, encoding="utf-8")

    # 6. Lower minimum DoF focus distance / depth clamps so macro cinema bokeh works accurately.
    fx_path = dst_shaders / "scene_fx_prep.comp"
    fx = fx_path.read_text(encoding="utf-8")
    fx = _replace_required(fx, "max(0.35, uCam.right.w)", "max(0.10, uCam.right.w)", "scene_fx_prep.comp")
    fx = _replace_required(fx, "max(0.25, sceneDepth)", "max(0.08, sceneDepth)", "scene_fx_prep.comp")
    fx_path.write_text(fx, encoding="utf-8")

    # 7. Emit live animated cybernetic optical-fiber pulses (tag 41) in indirect reflections & GI bounces.
    rt_path = dst_shaders / "rt_shared.glsl"
    rt = rt_path.read_text(encoding="utf-8")
    rt = _replace_required(
        rt,
        "        else surf.emissive += vec3(1.00, 0.24, 0.005) * 5600.0;\n    }\n    outFlags = materials[matId].flags;",
        "        else surf.emissive += vec3(1.00, 0.24, 0.005) * 5600.0;\n    } else if (indTag == 41u) {\n        float cPulse = clamp(h.color.a, 0.0, 2.5);\n        surf.emissive += h.color.rgb * (cPulse * cPulse * 45600.0);\n    }\n    outFlags = materials[matId].flags;",
        "rt_shared.glsl (resolveSurfaceIndirectByIdEx)",
    )
    rt = _replace_required(
        rt,
        "        else surf.emissive += vec3(1.00, 0.24, 0.005) * 5600.0;\n    }\n\n    float baseLod = log2(max(1.0, (h.t * 52.0) / max(240.0, float(uSettings.height))));",
        "        else surf.emissive += vec3(1.00, 0.24, 0.005) * 5600.0;\n    } else if (indTag2 == 41u) {\n        float cPulse = clamp(h.color.a, 0.0, 2.5);\n        surf.emissive += h.color.rgb * (cPulse * cPulse * 45600.0);\n    }\n\n    float baseLod = log2(max(1.0, (h.t * 52.0) / max(240.0, float(uSettings.height))));",
        "rt_shared.glsl (resolveSurfaceIndirect)",
    )
    rt_path.write_text(rt, encoding="utf-8")


def main() -> int:
    eng = Path(
        os.environ.get("CYBRVYBE_ENGINE", Path.home() / "Documents/ChatGPT/cybr/cybrvybe-engine")
    )
    build_dir = eng / "build-fast"
    ninja_file = build_dir / "build.ninja"
    if not ninja_file.is_file():
        print(f"CybrVybe build-fast ninja file not found: {ninja_file}", file=sys.stderr)
        return 1

    lines = ninja_file.read_text(encoding="utf-8").splitlines()
    link = next(i for i, l in enumerate(lines) if l.startswith("build cybrvybe_engine.exe:"))
    renderer_hdr_mtime = (eng / "src/renderer/renderer.hpp").stat().st_mtime
    obj: list[str] = []
    extra_srcs: list[str] = []
    for o in lines[link].split():
        if not o.endswith(".obj") or o.endswith(("main.cpp.obj", "app_entry.cpp.obj", "vk_accel_blas.cpp.obj")):
            continue
        obj_path = build_dir / o
        rule_prefix = f"build {o}:"
        rule_line = next((l for l in lines if l.startswith(rule_prefix)), None)
        src_cpp: Path | None = None
        if rule_line is not None:
            rhs = rule_line.split(": ", 1)[1].split(" | ", 1)[0]
            src_tok = rhs.split(" ", 2)[1]
            src_cpp = Path(src_tok.replace("$:", ":").replace("$ ", " "))
        stale_or_bad = (not obj_path.is_file()) or (obj_path.stat().st_size == 0)
        if not stale_or_bad and src_cpp is not None and src_cpp.is_file():
            obj_mtime = obj_path.stat().st_mtime
            if src_cpp.stat().st_mtime > obj_mtime:
                stale_or_bad = True
            elif o.endswith(("renderer.cpp.obj", "renderer_frame.cpp.obj", "renderer_capture.cpp.obj")) and renderer_hdr_mtime > obj_mtime:
                stale_or_bad = True
        if not stale_or_bad:
            obj.append(str(obj_path))
        else:
            if src_cpp is None:
                raise RuntimeError(f"Missing or zero-byte host obj with no ninja rule: {obj_path}")
            print(f"Recompiling stale/corrupt host obj locally: {src_cpp}", flush=True)
            extra_srcs.append(f'"{src_cpp}"')
    libs = [str(build_dir / o) if (build_dir / o).exists() else o for o in lines[link + 4].split(" = ")[1].split()]
    comp = next(i for i, l in enumerate(lines) if "renderer_capture.cpp.obj:" in l)

    opts = ["/nologo", "/EHsc", "/std:c++20", "/MD", "/O2", "/DNDEBUG", "/bigobj", "/MP", "/Fe:film-grass.exe"]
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

    opts += ["-I" + str(eng / "src/gpu"), "film_grass.cpp", "vk_accel_blas.cpp", *extra_srcs, "/link", "/OPT:REF", "/STACK:16777216"] + obj + libs
    (ROOT / "build.rsp").write_text(" ".join(opts), encoding="utf-8")

    _prepare_shaders(eng, ROOT / "shaders")

    for dll_name in RUNTIME_DLLS:
        src_dll = build_dir / dll_name
        if src_dll.is_file():
            shutil.copyfile(src_dll, ROOT / dll_name)
        else:
            print(f"Warning: runtime DLL not found in build-fast: {src_dll}", file=sys.stderr)

    vcvars = os.environ.get("CYBRVYBE_VCVARS", r"C:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat")
    return subprocess.call(f'call "{vcvars}" && cl @build.rsp', shell=True, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
