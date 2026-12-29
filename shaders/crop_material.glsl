// Procedural vascular-bundle, keel, rust, and roughness shading for grass leaves.
float grainHash(vec2 x) {
    vec3 p = fract(vec3(x.xyx) * vec3(.1031, .1030, .0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float cellNoise(vec2 v) {
    vec2 q = floor(v), s = fract(v);
    s = s * s * (3. - 2. * s);
    return mix(mix(grainHash(q), grainHash(q + vec2(1, 0)), s.x),
               mix(grainHash(q + vec2(0, 1)), grainHash(q + vec2(1)), s.x), s.y);
}

vec3 tissue(vec3 a, vec2 uv, float detail, float keel) {
    float o = uv.x + .006 * sin(uv.y * 7. + uv.x * 2.);
    float fiber = cellNoise(vec2(o * 39., uv.y * 3.1));
    float fine = cellNoise(vec2(o * 105., uv.y * 49.));
    float ribs = pow(.5 + .5 * cos(76. * o + 2. * fiber), 6.);
    float rust = smoothstep(.76, .97, cellNoise(vec2(o * 9., uv.y * 62.))) * smoothstep(.46, .94, uv.y);
    vec3 live = a * (.986 + detail * (.44 * (fiber - .5) + .24 * (fine - .5) + .19 * ribs + .34 * keel));
    return mix(live, vec3(.235, .108, .033), rust * .87 * detail);
}

vec3 cropPigment(HitSurface h) {
    if (h.materialId == 2u) return h.color.rgb * (.6 + .74 * cellNoise(h.pos.xz * 161.));
    float resolved = 1. - smoothstep(2., 6.1, h.t);
    bool grain = h.uv.y > 3.5, stem = h.uv.y > 1.5 && !grain;
    float keel = exp(-abs(h.uv.x - .5) * 37.);
    vec3 a = h.color.rgb;
    if (resolved > .01) {
        if (grain) {
            float u = h.uv.x + .025 * sin(h.uv.y * 18.);
            float filaments = cellNoise(vec2(u * 13., h.uv.y * 2.8));
            a *= 1. + resolved * (.32 * (filaments - .5) + .24 * keel + .17 * pow(abs(2. * u - 1.), 4.));
        } else if (!stem) {
            a = tissue(a, h.uv, resolved, keel);
        }
    }
    return max(vec3(.002), a);
}

float cropRoughness(HitSurface h) {
    if (h.materialId == 2u) return .92;
    return h.uv.y > 3.5 ? .43 : (h.uv.y > 1.5 ? .59 : .51);
}
