// Procedural botanical micro-detail layered into CybrVybe Engine's RT G-Buffer.
// Self-contained helpers avoid colliding with host shader symbols.
#ifndef CYBR_GRASS_MICRODETAIL_GLSL
#define CYBR_GRASS_MICRODETAIL_GLSL

float cgHash(vec2 x) {
    vec3 p = fract(vec3(x.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float cgNoise(vec2 v) {
    vec2 q = floor(v);
    vec2 s = fract(v);
    s = s * s * (3.0 - 2.0 * s);
    return mix(mix(cgHash(q), cgHash(q + vec2(1.0, 0.0)), s.x),
               mix(cgHash(q + vec2(0.0, 1.0)), cgHash(q + vec2(1.0, 1.0)), s.x), s.y);
}

void applyBotanicalMicroDetail(HitSurface hit, vec3 V, inout SurfaceSample surf) {
    uint matId = hit.materialId;
    if (matId < 2u || matId > 6u) return;
    if ((materials[matId].surfaceFlags & MAT_SF_VCOL_MASKS) != 0u) return;

    vec3 n = surf.normal;
    vec3 alb = surf.albedo;
    float rough = surf.roughness;
    float fade = 1.0 - smoothstep(2.8, 12.0, hit.t);

    if (matId == 2u) {
        // Sub-mm loam aggregate, mineral/quartz grit & organic humus variation.
        vec2 q = vec2(hit.pos.x - 48.0, hit.pos.z) * 125.0 + hit.pos.y * 67.0;
        float aggregate = cgNoise(q * 1.71);
        float aggregate2 = cgNoise(q * 1.71 + vec2(9.1, 4.7));
        float gravel = cgNoise(q * 0.45 + aggregate * 0.34);
        float fleck = smoothstep(0.70, 0.94, gravel * 0.65 + aggregate * 0.35);
        alb *= mix(1.0, 0.42 + aggregate * 0.72 + 0.34 * gravel, fade * 0.90 + 0.10);
        alb += fleck * vec3(0.11, 0.082, 0.046) * (0.45 + 0.55 * fade);
        vec3 bump = vec3(aggregate - 0.5, 0.0, aggregate2 - 0.5) * (0.52 * fade);
        n = safeNormalize(n + bump, n);
        rough = clamp(0.84 + 0.11 * (1.0 - fleck) - 0.10 * fleck, 0.65, 0.97);
    } else if (matId == 3u) {
        // Grass blades & dead leaf litter (uv.y in [14, 18)).
        float u = hit.uv.x;
        float s = mod(hit.uv.y, 2.0);
        float id = dot(hit.color.rgb, vec3(13.0, 3.0, 1.0));
        float fiber = cgNoise(vec2(37.0 * u + s * 0.34, 3.2 * s + id));
        float fine = cgNoise(vec2(96.0 * u, 28.0 * s + id));
        float mark = cgNoise(vec2(13.0 * u + id, 34.0 * s));
        float edge = smoothstep(0.37, 0.5, abs(u - 0.5));
        float rib = exp(-64.0 * abs(u - 0.5));
        float wilt = smoothstep(0.60, 1.0, s + 0.22 * edge) * smoothstep(0.54, 0.92, mark) * smoothstep(0.045, 0.14, alb.g);
        alb = mix(alb, vec3(0.31, 0.175, 0.052), wilt * 0.52);
        alb *= mix(1.0, 0.84 + 0.24 * fiber + 0.11 * fine + 0.16 * rib + 0.10 * edge, 0.40 + 0.60 * fade);
        float groove = (fiber - 0.5) * 0.18 + 0.036 * sin(82.0 * u);
        n = safeNormalize(n + hit.bitangent * (groove * (0.25 + 0.75 * fade)), n);
        rough = clamp(0.34 + 0.13 * fiber + 0.06 * wilt - 0.06 * rib, 0.24, 0.62);
    } else if (matId == 4u) {
        // Flowering culm shafts & golden glumes.
        float u = hit.uv.x;
        float s = fract(hit.uv.y);
        float stria = cgNoise(vec2(26.0 * u, 14.0 * s));
        alb *= mix(1.0, 0.86 + 0.28 * stria, 0.35 + 0.65 * fade);
        n = safeNormalize(n + hit.bitangent * ((stria - 0.5) * 0.14 * fade), n);
        rough = clamp(0.38 + 0.12 * stria, 0.28, 0.56);
    } else if (matId == 5u) {
        // White clover leaflets (uv.y >= 18).
        float u = hit.uv.x;
        float s = fract(hit.uv.y);
        float vein = pow(0.5 + 0.5 * cos(42.0 * s - 10.0 * abs(u - 0.5)), 6.0);
        float cell = cgNoise(vec2(22.0 * u, 28.0 * s));
        alb *= mix(1.0, 0.88 + 0.18 * cell + 0.14 * vein, 0.35 + 0.65 * fade);
        n = safeNormalize(n + hit.bitangent * ((cell - 0.5) * 0.10 * fade), n);
        rough = clamp(0.42 + 0.10 * cell, 0.32, 0.58);
    } else if (matId == 6u) {
        // Wildflower ray petals, sepals & disc florets.
        float x = cos(hit.uv.x * 6.283185 + 0.08);
        float y = fract(hit.uv.y);
        if (hit.uv.y >= 4.0 && hit.uv.y < 6.0) {
            float bundles = cgNoise(vec2(24.0 * x, 4.0 * y));
            float fleck = cgNoise(vec2(108.0 * x, 168.0 * y));
            float vein = pow(0.5 + 0.5 * cos(36.0 * x + 1.7 * y + bundles), 6.0);
            alb *= mix(1.0, 0.76 + 0.12 * vein + 0.16 * bundles + 0.10 * fleck, 0.45 + 0.55 * fade);
            n = safeNormalize(n + hit.bitangent * (0.14 * (bundles - 0.5) * fade), n);
            rough = clamp(0.44 + 0.10 * bundles, 0.36, 0.62);
        } else {
            float stipple = cgNoise(vec2(38.0 * x, 38.0 * y));
            alb *= mix(1.0, 0.82 + 0.34 * stipple, 0.40 + 0.60 * fade);
            rough = clamp(0.54 + 0.14 * stipple, 0.42, 0.74);
        }
    }

    if (dot(n, hit.geomN) < 0.18) n = safeNormalize(mix(hit.geomN, n, 0.4), hit.geomN);
    if (dot(n, V) < 0.08) n = safeNormalize(mix(n, V, 0.22), hit.geomN);
    surf.albedo = max(vec3(0.002), alb);
    surf.normal = n;
    surf.roughness = rough;
}

#endif
