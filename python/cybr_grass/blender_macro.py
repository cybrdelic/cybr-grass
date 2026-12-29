"""Parameterized Blender 4.x Cycles macro grass & dew study.

Safe to import outside Blender; raises a clear RuntimeError only when scene
construction or rendering functions are invoked without ``bpy``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from math import cos, exp, pi, sin
from pathlib import Path


@dataclass
class MacroConfig:
    """Configuration for the macro folded-leaf and dew-droplet study."""

    seed: int = 1273
    width: int = 3840
    height: int = 2304
    samples: int = 384
    lens_mm: float = 80.0
    fstop: float = 13.0
    hdri_path: str | None = None
    output_blend: str | None = None
    output_image: str | None = None
    band_scale: float = 1.0


def _require_bpy():
    try:
        import bpy  # type: ignore
        from mathutils import Vector  # type: ignore
        from mathutils.bvhtree import BVHTree  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Blender Python API (bpy) is not available. Run inside Blender 4.x:\n"
            "  blender --background --python examples/04_blender_macro_dew.py -- --save"
        ) from exc
    return bpy, Vector, BVHTree


def seat_dew_droplets() -> int:
    """Seat any dew beads separated from their parent tessellated blades."""
    import numpy as np

    bpy, _, BVHTree = _require_bpy()

    def _parts(mesh):
        idx = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", idx)
        edge = idx.reshape(-1, 2)
        delta = np.bincount(edge.min(axis=1), minlength=len(mesh.vertices)) - np.bincount(
            edge.max(axis=1), minlength=len(mesh.vertices)
        )
        return np.flatnonzero(np.cumsum(delta) == 0)

    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    pending = 0
    mapping = {"01": "02", "03": "04"}
    for name in ("01", "03", "Fringe", "Tufts", "Pasture", "Distance", "Sward"):
        a = next((o for o in sc.objects if o.name.startswith(name) and o.type == "MESH" and o.data.materials and "Blade" in o.data.materials[0].name), None)
        b = next((o for o in sc.objects if o.name.startswith(mapping.get(name, name)) and o.type == "MESH" and o.data.materials and "Dew" in o.data.materials[0].name), None)
        if a is None or b is None:
            continue
        tree = BVHTree.FromObject(a, deps)
        me = b.data
        ends = _parts(me)
        for passno in range(3):
            hits = tree.overlap(BVHTree.FromObject(b, deps))
            seated = np.unique(np.searchsorted(ends, [me.polygons[j].vertices[0] for _, j in hits]))
            missing = np.setdiff1d(np.arange(len(ends)), seated)
            if not len(missing):
                break
            if passno == 2:
                pending += int(len(missing))
                break
            xyz = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", xyz)
            xyz.shape = (-1, 3)
            for i in missing:
                lo = int(ends[i - 1]) + 1 if i else 0
                hi = int(ends[i])
                foot = xyz[lo].copy()
                axis = xyz[hi] - foot
                q = tree.find_nearest(foot)[0]
                xyz[lo : hi + 1] += np.array(q) - foot - axis * (0.04 if not passno else 0.17)
            me.vertices.foreach_set("co", xyz.ravel())
            me.update()
            bpy.context.view_layer.update()
    return pending


def build_scene(config: MacroConfig | None = None) -> int:
    """Build the editable Blender macro grass + dew scene from ``config``."""
    import numpy as np

    bpy, V, _ = _require_bpy()
    cfg = config or MacroConfig()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        for dev in prefs.devices:
            dev.use = dev.type == "OPTIX"
        sc.cycles.device = "GPU"
    except Exception:
        sc.cycles.device = "CPU"

    sc.cycles.max_bounces = 10
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 8
    sc.cycles.transparent_max_bounces = 10
    sc.cycles.sample_clamp_indirect = 8
    sc.cycles.sample_clamp_direct = 320
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.012
    sc.cycles.adaptive_min_samples = min(80, cfg.samples)
    sc.render.resolution_x = cfg.width
    sc.render.resolution_y = cfg.height
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "16"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - High Contrast"
    sc.view_settings.exposure = 0.025

    def _shader(name: str):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m

    def _node(m, kind: str, x: float, y: float, **kw):
        a = m.node_tree.nodes.new("ShaderNode" + kind)
        a.location = (x, y)
        for k, val in kw.items():
            setattr(a, k, val)
        return a

    def _plug(m, n, k, v):
        if isinstance(v, bpy.types.NodeSocket):
            m.node_tree.links.new(v, n.inputs[k])
        else:
            n.inputs[k].default_value = v

    def _build(m, kind: str, x: float, y: float, inputs=None, **kw):
        n = _node(m, kind, x, y, **kw)
        for k, val in (inputs or {}).items():
            _plug(m, n, k, val)
        return n.outputs[0] if n.outputs else None

    def _mix(m, x: float, y: float, a, b, f, op: str = "MIX"):
        return _build(m, "MixRGB", x, y, {0: f, 1: a, 2: b}, blend_type=op)

    def _ramp(m, x: float, y: float, s, vals):
        n = _node(m, "ValToRGB", x, y)
        _plug(m, n, 0, s)
        cr = n.color_ramp
        cr.elements.remove(cr.elements[1])
        for i, (pos, col) in enumerate(vals):
            e = cr.elements.new(pos) if i else cr.elements[0]
            e.position = pos
            e.color = (*col, 1)
        return n.outputs[0]

    world = bpy.data.worlds.new("CYBR Grass Morning")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    if cfg.hdri_path and Path(cfg.hdri_path).is_file():
        tex = _node(world, "TexCoord", -1000, 0).outputs["Generated"]
        vec = _build(world, "VectorRotate", -800, 0, {"Vector": tex, "Angle": -1.903}, rotation_type="Z_AXIS")
        sky = bpy.data.images.load(str(Path(cfg.hdri_path).resolve()))
        sky.pack()
        env = _build(world, "TexEnvironment", -580, 0, {"Vector": vec}, image=sky)
        env = _build(world, "VectorMath", -270, 0, {0: env, 1: (76, 60, 40)}, operation="MINIMUM")
        env = _build(world, "VectorMath", -100, 250, {0: env, 1: (0.65, 0.96, 1.58)}, operation="MULTIPLY")
        bg = _build(world, "Background", 0, 0, {"Color": env, "Strength": 0.69})
    else:
        nishita = _build(world, "TexSky", -300, 0, {}, sky_type="NISHITA", sun_disc=False, sun_elevation=math.radians(14.0))
        bg = _build(world, "Background", 0, 0, {"Color": nishita, "Strength": 0.45})
    _build(world, "OutputWorld", 240, 0, {0: bg})

    sun = bpy.data.lights.new("Low sun", "SUN")
    sun.energy = 12.0
    sun.color = (1.0, 0.758, 0.49)
    sun.angle = 0.022
    key = bpy.data.objects.new(sun.name, sun)
    sc.collection.objects.link(key)
    key.location = (0.226, 0.962, 0.16)
    key.rotation_euler = V(key.location).to_track_quat("Z", "Y").to_euler()

    leaf = _shader("Blade | wax, parallel veins & light transmission")
    uv = _node(leaf, "TexCoord", -1540, -40).outputs["UV"]
    tint = _build(leaf, "Attribute", -920, 370, attribute_name="Pigment")

    def _grain(x, y, scales, detail):
        q = _build(leaf, "VectorMath", x, y, {0: uv, 1: scales}, operation="MULTIPLY")
        return _build(leaf, "TexNoise", x + 180, y, {"Vector": q, "Scale": 1.0, "Detail": detail, "Roughness": 0.65})

    lines = _grain(-1340, 30, (40, 2, 1), 3)
    fleck = _grain(-1340, -380, (18, 320, 1), 4)
    stain = _grain(-1340, -790, (3, 16, 1), 4)
    rib = _ramp(leaf, -920, 40, lines, [(0.22, (0.35, 0.42, 0.38)), (0.49, (0.81, 0.9, 0.76)), (0.67, (1.22, 1.14, 0.95)), (0.79, (1.62, 1.45, 1.19))])
    pores = _ramp(leaf, -920, -360, fleck, [(0.26, (0.55, 0.62, 0.45)), (0.53, (0.98, 1.0, 1.0)), (0.81, (1.35, 1.27, 1.1))])
    spots = _ramp(leaf, -920, -700, stain, [(0.19, (2.6, 1.1, 0.72)), (0.32, (1.35, 1.13, 0.8)), (0.55, (0.96, 1.0, 1.0)), (0.78, (0.62, 0.73, 0.8))])
    col = _mix(leaf, -570, 300, tint, rib, 0.78, "MULTIPLY")
    col = _mix(leaf, -350, 300, col, pores, 0.75, "MULTIPLY")
    col = _mix(leaf, -130, 300, col, spots, 0.94, "MULTIPLY")
    h_node = _mix(leaf, -540, -100, lines, fleck, 0.15)
    normal = _build(leaf, "Bump", -270, -130, {"Height": h_node, "Strength": 0.28, "Distance": 0.000052})
    diff = _build(leaf, "BsdfPrincipled", 130, 300, {"Base Color": col, "Normal": normal, "Roughness": 0.406, "IOR": 1.385, "Sheen Weight": 0.045})
    lit = _mix(leaf, 120, -430, col, (1.55, 1.48, 1.12, 1), 1, "MULTIPLY")
    trans = _build(leaf, "BsdfTranslucent", 370, -380, {"Color": lit, "Normal": normal})
    surf = _build(leaf, "MixShader", 620, 200, {0: 0.44, 1: diff, 2: trans})
    _build(leaf, "OutputMaterial", 860, 200, {0: surf})

    water = _shader("Dew | water IOR 1.333")
    glass = _build(water, "BsdfGlass", -340, 0, {"Color": (0.998, 1, 1, 1), "IOR": 1.333, "Roughness": 0.009})
    shadow = _node(water, "LightPath", -340, 420).outputs["Is Shadow Ray"]
    passlight = _build(water, "BsdfTransparent", -340, -230, {"Color": (0.84, 0.89, 0.9, 1)})
    out = _build(water, "MixShader", 0, 0, {0: shadow, 1: glass, 2: passlight})
    _build(water, "OutputMaterial", 200, 0, {0: out})

    z_axis = V((0, 0, 1))
    rng = random.Random(cfg.seed)
    u = rng.uniform

    class _Mesh:
        def __init__(self, mat):
            self.mat = mat
            self.v = []
            self.f = []
            self.uv = []
            self.colors = []

        def finish(self, name: str):
            if not self.v:
                return
            me = bpy.data.meshes.new(name)
            me.from_pydata(self.v, [], self.f)
            me.materials.append(self.mat)
            me.polygons.foreach_set("use_smooth", np.ones(len(self.f), dtype=bool))
            if self.colors:
                color = me.color_attributes.new(name="Pigment", type="FLOAT_COLOR", domain="POINT")
                color.data.foreach_set("color", np.array(self.colors, dtype="f").ravel())
                idx = np.empty(len(me.loops), dtype=np.int32)
                me.loops.foreach_get("vertex_index", idx)
                me.uv_layers.new().data.foreach_set("uv", np.array(self.uv, dtype="f")[idx].ravel())
            me.update()
            obj = bpy.data.objects.new(name, me)
            sc.collection.objects.link(obj)
            self.__init__(self.mat)

    grass = _Mesh(leaf)
    dew = _Mesh(water)

    def _bead(p, n, t, r, quality):
        n = n.normalized()
        a = n.cross(t).normalized()
        b = n.cross(a)
        down = (n * n.z - z_axis) * min(0.2, 0.068 * r)
        count, steps = [(7, 5), (12, 8), (24, 14), (44, 26)][quality]
        origin = len(dew.v)
        dew.v.append(tuple((p - n * (r * 0.067)) * 0.001))
        contact = 2.18 + 0.13 * min(1.0, r)
        start = origin
        for j in range(steps):
            th = contact * (1.0 - j / steps)
            hh = cos(th) - cos(contact)
            w = r * sin(th) * (1.0 + 0.023 * sin(3.0 * th))
            ctr = p + (n * (hh * 0.945 - 0.047) + down * hh**1.7) * r
            start = len(dew.v)
            for i in range(count):
                uu = i * (2.0 * pi / count)
                dew.v.append(tuple((ctr + w * (a * cos(uu) + b * (sin(uu) * 1.045))) * 0.001))
                k = start + i
                l = start + (i + 1) % count
                dew.f.append((origin, l, k) if not j else (k - count, l - count, l, k))
        tip = len(dew.v)
        hh = 1.0 - cos(contact)
        dew.v.append(tuple((p + (n * (hh * 0.945 - 0.047) + down * hh**1.7) * r) * 0.001))
        for i in range(count):
            dew.f.append((start + i, start + (i + 1) % count, tip))

    def _blade(p, angle, length, width, base, bend, roll, twist, color, quality, wet=0, hero=False):
        d = V((cos(angle), sin(angle), 0))
        side = z_axis.cross(d)
        phase = u(-pi, pi)
        wobble = u(0.015, 0.12)
        arch = u(0.85, 2.05) if not hero else 1.16
        wave = u(0.008, 0.053)

        def _frame(s):
            theta = base + bend * s**arch + wave * sin(phase + 9.0 * s)
            t_vec = (z_axis * cos(theta) + d * sin(theta) + side * (wobble * sin(5.0 * s + phase))).normalized()
            up_vec = t_vec.cross(side).normalized()
            rr = roll + twist * s + 0.083 * sin(7.0 * s + phase)
            if hero:
                rr += 0.43 * exp(-(((s - 0.456) / 0.117) ** 2))
            across = (up_vec * sin(rr) + side * cos(rr)).normalized()
            return t_vec, across, t_vec.cross(across)

        steps = [7, 12, 23, 50, 96][quality]
        cuts = [
            [-1, 0, 1],
            [-1, -0.16, 0, 0.16, 1],
            [-1, -0.93, -0.14, 0, 0.14, 0.93, 1],
            [-1, -0.963, -0.83, -0.26, -0.08, 0, 0.08, 0.26, 0.83, 0.963, 1],
            [-1, -0.982, -0.94, -0.8, -0.6, -0.42, -0.24, -0.12, -0.063, -0.028, 0, 0.028, 0.063, 0.12, 0.24, 0.42, 0.6, 0.8, 0.94, 0.982, 1],
        ][quality]
        m = len(cuts)
        offset = u(1, 15)
        taper = u(1.7, 4.6) if not hero else 2.8
        tip = u(0.63, 1.14)
        fold = u(0.13, 0.48)
        dry = u(0.8, 0.985) if rng.random() < 0.16 else 1.1
        if hero:
            dry = 0.974
        rows = []
        for j in range(steps + 1):
            s = j / steps
            if j:
                p = p + _frame(s - 0.5 / steps)[0] * (length / steps)
            t_vec, a_vec, n_vec = _frame(s)
            w = width * 0.5 * (0.68 + 0.32 * (1.0 - exp(-s * 14.0))) * max(0.008, (1.0 - s**taper) ** tip) * (1.0 + 0.017 * sin(s * 22.0 + phase))
            f = fold * (1.5 - s * 0.96) + 0.07 * sin(phase + 8.0 * s)
            rows.append((p, a_vec, n_vec, w, f))
            val = (0.38 + 0.62 * min(s * 2.5, 1.0)) * (1.0 + 0.11 * sin(8.0 * s + phase))
            sen = max(0.0, min(1.0, (s - dry) * 36.0))
            c = color.lerp(V((0.39, 0.212, 0.052)), sen)
            for uu in cuts:
                r = abs(uu)
                ridge = f * r**1.33 + 0.058 * exp(-600.0 * uu * uu) + 0.025 * r**16
                v = p + w * (a_vec * (uu * (1.0 + 0.007 * sin(phase + j * 2.3) * r**18)) + n_vec * ridge)
                k = len(grass.v)
                grass.v.append(tuple(v * 0.001))
                grass.uv.append((offset + 0.5 * uu, s))
                strength = val * (1.0 + 0.55 * r**24 + 0.19 * exp(-400.0 * uu * uu))
                grass.colors.append((*(x * strength for x in c), 1))
                if j and uu != -1:
                    grass.f.append((k - m - 1, k - 1, k, k - m))

        def _attach(s, uu, r, q):
            f = s * steps
            j = min(steps - 1, int(f))
            c, a_vec, n_vec, w, h = [x * (1.0 - f + j) + y * (f - j) for x, y in zip(rows[j], rows[j + 1])]
            pos = c + w * (a_vec * uu + n_vec * (h * abs(uu) ** 1.33 + 0.036))
            normal = (n_vec - a_vec * uu * h * 0.65) if abs(uu) < 0.87 else (n_vec + a_vec * uu * 1.54)
            _bead(pos, normal, _frame(s)[0], r, q)

        if hero:
            for s, r in [(0.39, 0.69), (0.478, 1.27), (0.535, 0.41), (0.563, 0.72), (0.62, 1.89), (0.663, 0.38), (0.697, 0.81), (0.776, 1.22), (0.824, 0.39), (0.88, 0.7), (0.93, 0.42)]:
                _attach(s, 0.06, r, 3 if r > 0.5 else 2)
            for sign in (1, -1):
                s = 0.32
                while s < 0.975:
                    r = 0.057 + 0.31 * rng.random() ** 3
                    _attach(s, sign * u(0.89, 1.0), r, 2 if r > 0.13 else 1)
                    s += (r * 2.0 + u(0.19, 2.6)) / length
        elif wet:
            old = []
            for _ in range(wet):
                s = u(0.53, 0.987)
                r = (0.09 + rng.random() ** 2 * 0.91) * min(1.0, width * 0.61)
                if all(abs(s - v) * length > r + rr + 0.07 for v, rr in old):
                    old.append((s, r))
                    _attach(s, rng.choice([-0.93, 0.92, u(-0.6, 0.6)]), r, min(2, quality - 1) if quality > 1 and r > 0.3 else 0)

    palette = [
        (0.049, 0.201, 0.019),
        (0.039, 0.176, 0.023),
        (0.043, 0.171, 0.024),
        (0.127, 0.254, 0.012),
        (0.026, 0.139, 0.027),
        (0.092, 0.236, 0.026),
        (0.148, 0.26, 0.023),
    ]
    _blade(V((29, 1, -1)), pi, 105, 3.86, 0.19, 0.98, -0.5, 0.31, V((0.076, 0.244, 0.022)), 4, hero=True)
    grass.finish("01 Bent leaf")
    dew.finish("02 Pearls | main leaf")

    for x, y, ang, l, w, b, t, r in [
        (-48, 6, 0.12, 89, 2.4, 0.06, 0.29, -0.54),
        (-36, -3, 3.45, 60, 2.1, 0.1, 0.83, 0.47),
        (-54, 5, 0.25, 54, 2.9, 0.18, 1.17, -0.14),
        (20, -5, 0.22, 87, 2.85, 0.05, 0.57, -0.26),
        (30, 4, 3.04, 62, 1.75, 0.04, 0.46, 0.7),
        (51, -6, 3.11, 56, 2.2, 0.1, 1.04, 0.02),
        (14, 1, 3.25, 49, 3.1, 0.25, 1.3, -0.58),
        (-23, 7, 0.23, 42, 2.65, 0.13, 0.98, -0.5),
    ]:
        _blade(V((x, y, 0)), ang, l, w, b, t, r, u(-0.8, 0.8), V(rng.choice(palette)), 3, rng.randint(5, 13))
    grass.finish("03 Neighbouring leaves")
    dew.finish("04 Pearls | near")

    for band, ya, yb, num in [
        ("Fringe", -104, -18, 105),
        ("Tufts", -18, 86, 142),
        ("Pasture", 86, 260, 365),
        ("Distance", 260, 690, 1140),
    ]:
        count = max(1, int(round(num * cfg.band_scale)))
        for _ in range(count):
            y = u(ya, yb)
            x = u(-1, 1) * (0.29 * (220 + y) + 51)
            z = 2.2 * sin(x * 0.08 + y * 0.03) + 1.6 * cos(y * 0.12) - 3
            size = u(0.68, 1.15) * (1.0 + 0.086 * sin(x * 0.11 - y * 0.04))
            basecolor = V(rng.choice(palette)) * u(0.62, 1.19)
            angle = u(0, 2 * pi)
            for _ in range(rng.randint(5, 11)):
                angle += u(2.32, 3.45)
                dry = rng.random() < 0.105
                length = u(39, 88) * size * (0.71 if dry else 1.0)
                width = u(1.1, 3.45) * size
                color = V((0.38, 0.219, 0.049)) * u(0.45, 1.12) if dry else basecolor.lerp(V(rng.choice(palette)), 0.29) * u(0.72, 1.16)
                q = 2 if abs(y) < 45 else (1 if y < 155 else 0)
                wet = rng.randint(2, 8) if y < 145 and rng.random() < 0.44 else (rng.randint(1, 3) if y >= 145 and rng.random() < 0.22 else 0)
                _blade(V((x + u(-3, 3), y + u(-3, 3), z)), angle, length, width, u(0.0, 0.52), u(0.28, 1.97) + 0.53 * dry, u(-1.38, 1.38), u(-1.64, 1.64), color, q, wet)
        grass.finish(band + " | turf")
        dew.finish(band + " | dew")

    for _ in range(max(1, int(round(330 * cfg.band_scale)))):
        x = u(-124, 124)
        y = u(51, 266)
        length = u(47, 92) * (1.0 + 0.12 * sin(x * 0.091))
        _blade(V((x, y, -2)), u(0, 2 * pi), length, u(1.24, 2.78), u(0.025, 0.38), u(0.18, 1.23), u(-1.1, 1.1), u(-1.8, 1.8), V(rng.choice(palette)) * u(0.58, 1.0), 1, rng.randint(4, 12))
    grass.finish("Sward | summer shoots")
    dew.finish("Sward | morning dew")

    soil = _shader("Loam | shaded earth")
    st = _node(soil, "TexCoord", -800, 160).outputs["Object"]
    gran = _build(soil, "TexNoise", -600, 240, {"Vector": st, "Scale": 690.0, "Detail": 5.0, "Roughness": 0.73})
    earth = _ramp(soil, -370, 240, gran, [(0.2, (0.011, 0.006, 0.003)), (0.67, (0.063, 0.031, 0.009)), (0.82, (0.21, 0.126, 0.035))])
    rough = _build(soil, "Bump", -300, -120, {"Height": gran, "Distance": 0.001, "Strength": 0.7})
    loam = _build(soil, "BsdfPrincipled", 0, 240, {"Base Color": earth, "Normal": rough, "Roughness": 0.86})
    _build(soil, "OutputMaterial", 300, 200, {0: loam})
    bed = _Mesh(soil)
    for j in range(277):
        for i in range(191):
            x = -285 + i * 3 + u(-0.73, 0.73)
            y = -120 + j * 3 + u(-0.67, 0.67)
            z = 2.2 * sin(x * 0.08 + y * 0.03) + 1.6 * cos(y * 0.12) - 0.36 + u(-0.72, 0.72)
            k = len(bed.v)
            bed.v.append((x * 0.001, y * 0.001, z * 0.001))
            if j and i:
                bed.f.append((k - 192, k - 191, k, k - 1))
    bed.finish("Rhizosphere | soil surface")

    cam = bpy.data.cameras.new("Macro 80mm")
    cam.clip_start = 0.003
    cam.clip_end = 20.0
    cam.lens = cfg.lens_mm
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = cfg.fstop
    cam.dof.aperture_blades = 9
    camera = bpy.data.objects.new("CYBR Grass Macro", cam)
    sc.collection.objects.link(camera)
    sc.camera = camera
    camera.location = V((0, -220, 68)) * 0.001
    v_dir = V((0, 2.4, 55)) * 0.001 - camera.location
    camera.rotation_euler = v_dir.to_track_quat("-Z", "Y").to_euler()
    cam.dof.focus_distance = v_dir.length

    pending = seat_dew_droplets()
    if cfg.output_blend:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(cfg.output_blend).resolve()), compress=True)
    if cfg.output_image:
        sc.cycles.samples = cfg.samples
        sc.render.filepath = str(Path(cfg.output_image).resolve())
        bpy.ops.render.render(write_still=True)
    return pending
