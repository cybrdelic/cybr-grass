"""Verify GLSL shader pack integrity and Blender macro safe import."""

import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "shaders"
INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)
FORBIDDEN_TERMS = ("water_film", "phoenix", "pyro_field", "lantern", "elements_", "artwork-02")


def test_shader_includes_resolve_locally():
    files = list(SHADERS.glob("*.glsl")) + list(SHADERS.glob("*.comp"))
    assert len(files) >= 13
    for path in files:
        text = path.read_text(encoding="utf-8")
        for inc in INCLUDE_RE.findall(text):
            assert (SHADERS / inc).is_file(), f"Missing local include {inc!r} in {path.name}"
        for term in FORBIDDEN_TERMS:
            assert term not in text, f"Forbidden non-grass reference {term!r} found in {path.name}"


def test_blender_macro_imports_without_bpy():
    mod = importlib.import_module("cybr_grass.blender_macro")
    assert hasattr(mod, "MacroConfig")
    assert hasattr(mod, "build_scene")
    cfg = mod.MacroConfig(seed=42)
    assert cfg.seed == 42
