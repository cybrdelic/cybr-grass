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

float cgCausticLayer(vec2 p, float tm) {
    vec2 w = vec2(cgNoise(p * 1.15 + vec2(tm * 0.28, -tm * 0.21)),
                  cgNoise(p * 1.15 + vec2(-tm * 0.24 + 5.7, tm * 0.31 + 2.3)));
    vec2 q = p + (w - 0.5) * 1.35;
    float c1 = 1.0 - abs(sin(q.x * 3.1 + sin(q.y * 2.7 + tm * 0.85)));
    float c2 = 1.0 - abs(sin(q.y * 3.3 - cos(q.x * 2.9 - tm * 0.78)));
    float c3 = 1.0 - abs(sin((q.x + q.y) * 2.4 + tm * 0.62));
    return clamp(pow(max(0.0, c1 * c2), 3.0) + 0.55 * pow(max(0.0, c2 * c3), 3.5), 0.0, 1.5);
}

vec3 cgSurfaceCaustics(vec3 worldPos, vec3 N, vec3 sunDir, float tm) {
    float sunFace = smoothstep(0.06, 0.78, dot(N, sunDir));
    float depthMask = smoothstep(-0.95, 1.15, worldPos.y);
    if (sunFace * depthMask <= 1e-4) return vec3(0.0);
    vec2 proj = worldPos.xz - worldPos.y * (sunDir.xz / max(0.35, sunDir.y));
    vec2 p1 = proj * 1.55;
    vec2 p2 = proj * 2.85 + vec2(4.2, -3.1);
    float cR = 0.68 * cgCausticLayer(p1 + vec2(0.022, 0.0), tm) + 0.42 * cgCausticLayer(p2 + vec2(0.022, 0.0), -tm * 0.85);
    float cG = 0.68 * cgCausticLayer(p1, tm)                    + 0.42 * cgCausticLayer(p2, -tm * 0.85);
    float cB = 0.68 * cgCausticLayer(p1 - vec2(0.022, 0.0), tm) + 0.42 * cgCausticLayer(p2 - vec2(0.022, 0.0), -tm * 0.85);
    vec3 rgb = vec3(cR * 0.58, cG * 0.96, cB * 1.12);
    return rgb * (sunFace * depthMask);
}

void applyBotanicalMicroDetail(HitSurface hit, vec3 V, inout SurfaceSample surf) {
    uint matId = hit.materialId;
    if (matId < 2u || matId > 6u) return;
    if ((materials[matId].surfaceFlags & MAT_SF_VCOL_MASKS) != 0u) return;

    // Abyssal Zero-G Alien Cilia & Bioluminescent Deep-Sea Anemones mode.
    if ((materials[matId].surfaceFlags & MAT_SF_MACRO_BREAKUP) != 0u) {
        float bioScale = preExposureLMax();
        float fadeA = 1.0 - smoothstep(4.0, 22.0, hit.t);
        vec2 relXZ = vec2(hit.pos.x - 48.0, hit.pos.z + 0.16);
        float rad = length(relXZ);
        float nWarp = cgNoise(relXZ * 0.9);
        float wave1 = 0.5 + 0.5 * sin(rad * 2.6 - uSettings.time * 2.8 + nWarp * 2.4);
        float wave2 = 0.5 + 0.5 * sin(relXZ.x * 1.4 - relXZ.y * 1.1 - uSettings.time * 1.9);
        float bioWave = smoothstep(0.28, 0.98, wave1 * 0.65 + wave2 * 0.35);

        vec3 sunDirA = safeNormalize(uSettings.sunDirIntensity.xyz, vec3(0.25, 0.90, 0.35));
        bool isMote = (matId == 4u && hit.uv.y >= 13.5);
        vec3 nA = surf.normal;
        vec3 albA = vec3(0.015, 0.028, 0.052);
        vec3 emA = vec3(0.0);
        float roughA = surf.roughness;

        if (matId == 2u) {
            // Craggy coral / volcanic reef rock mottled with encrusting coralline algae & calcareous flecks.
            vec2 q = vec2(hit.pos.x - 48.0, hit.pos.z) * 42.0 + hit.pos.y * 29.0;
            float grain = cgNoise(q * 2.1);
            float grain2 = cgNoise(q * 2.1 + vec2(8.7, 5.3));
            float patchA = cgNoise(q * 0.42 + grain * 0.30);
            float patchB = cgNoise(q * 0.28 + vec2(14.3, -6.1));
            float fleck = smoothstep(0.76, 0.94, cgNoise(q * 3.8 + grain2 * 0.4));
            vec3 baseRock = vec3(0.025, 0.032, 0.044) * (0.62 + 0.78 * grain);
            vec3 coralline = vec3(0.085, 0.022, 0.034);
            vec3 reefOlive = vec3(0.032, 0.052, 0.028);
            albA = mix(baseRock, coralline, smoothstep(0.54, 0.80, patchA) * 0.68);
            albA = mix(albA, reefOlive, smoothstep(0.56, 0.82, patchB) * 0.55);
            albA = mix(albA, vec3(0.11, 0.11, 0.10), fleck * 0.38);
            vec3 bumpA = vec3(grain - 0.5, grain2 - 0.5, (patchA - 0.5) * 0.6) * (0.68 * fadeA);
            nA = safeNormalize(nA + bumpA, nA);
            roughA = clamp(0.46 + 0.30 * grain, 0.36, 0.84);
            emA = vec3(0.0);
        } else if (matId == 3u) {
            // H. magnifica soft finger tentacles (species == 6, uv.y in [8, 9]).
            float t = clamp(hit.uv.y - 8.0, 0.0, 1.0);
            vec3 baseCol = max(vec3(0.04), hit.color.rgb);
            float rings = 0.92 + 0.12 * sin(t * 64.0 + hit.color.a * 18.0);
            float cell = cgNoise(vec2(hit.uv.x * 24.0, t * 28.0));
            albA = baseCol * mix(0.24, 1.05, smoothstep(0.0, 0.72, t)) * rings * (0.90 + 0.20 * cell);
            nA = safeNormalize(nA + hit.bitangent * ((cell - 0.5) * 0.10 * fadeA), nA);
            roughA = 0.18;
            float tipCap = smoothstep(0.76, 0.96, t);
            vec3 tipCol = mix(vec3(1.00, 0.90, 0.62), vec3(0.46, 1.00, 0.90), clamp(baseCol.b * 1.1 + baseCol.g * 0.45 - baseCol.r * 0.45, 0.0, 1.0));
            albA = mix(albA, tipCol * 0.72, tipCap * 0.55);
            emA = tipCol * (tipCap * (0.28 + 0.22 * bioWave) * bioScale);
        } else if (matId == 4u) {
            if (isMote) {
                // Translucent sunlit 3D marine snow micro-flake drifting through water column.
                albA = vec3(0.58, 0.82, 0.94);
                roughA = 0.32;
                float shimmer = 0.55 + 0.45 * sin(uSettings.time * 2.4 + hit.color.a * 19.0);
                emA = vec3(0.24, 0.66, 0.88) * (0.14 * shimmer * bioScale);
            } else {
                // Anemonia snakelocks tentacles (species == 8, uv.y in [12, 13]): translucent jade -> violet tips.
                float t = clamp(hit.uv.y - 12.0, 0.0, 1.0);
                float stria = cgNoise(vec2(18.0 * hit.uv.x, 16.0 * t));
                vec3 jade = mix(vec3(0.035, 0.075, 0.062), vec3(0.12, 0.22, 0.16), smoothstep(0.08, 0.75, t));
                vec3 violetTip = vec3(0.76, 0.18, 0.95);
                albA = mix(jade, violetTip * 0.78, smoothstep(0.66, 0.96, t)) * (0.88 + 0.22 * stria);
                roughA = 0.18;
                float glowMask = smoothstep(0.72, 0.99, t);
                emA = vec3(0.78, 0.16, 1.00) * (glowMask * (0.34 + 0.24 * bioWave) * bioScale);
            }
        } else if (matId == 5u) {
            // Smooth plump muscular anemone columns (uv.y in [18, 19)) & folded oral mantle (uv.y in [19, 20)).
            vec3 colTint = max(vec3(0.06), hit.color.rgb);
            if (hit.uv.y >= 19.0) {
                float radial = 0.75 + 0.25 * cos(hit.uv.x * 6.283185 * 24.0);
                albA = colTint * (0.18 * radial);
                roughA = 0.24;
                emA = colTint * (0.04 * bioScale);
            } else {
                float t = clamp(hit.uv.y - 18.0, 0.0, 1.0);
                float crease = 0.90 + 0.14 * sin(t * 72.0 + cgNoise(vec2(hit.uv.x * 16.0, t * 8.0)) * 3.0);
                float verruca = smoothstep(0.74, 0.93, cgNoise(vec2(hit.uv.x * 38.0, t * 28.0))) * smoothstep(0.55, 0.92, t);
                albA = colTint * mix(0.42, 0.95, smoothstep(0.05, 0.85, t)) * crease;
                albA = mix(albA, colTint * 0.55 + vec3(0.18, 0.14, 0.16), verruca * 0.35);
                float micro = cgNoise(vec2(hit.uv.x * 28.0, t * 22.0));
                nA = safeNormalize(nA + hit.bitangent * (((micro - 0.5) * 0.14 + verruca * 0.12) * fadeA), nA);
                roughA = 0.36;
                emA = colTint * (0.025 * bioScale);
            }
        } else if (matId == 6u) {
            // E. quadricolor true bubble-tip tentacles (species == 7, uv.y in [10, 11]) with speckled striations.
            float t = clamp(hit.uv.y - 10.0, 0.0, 1.0);
            float u = hit.uv.x;
            float radStripes = pow(0.5 + 0.5 * cos(u * 6.283185 * 30.0 + cgNoise(vec2(u * 14.0, t * 18.0)) * 2.2), 2.5);
            float cellDots = smoothstep(0.28, 0.78, cgNoise(vec2(u * 52.0, t * 62.0)));
            float striation = radStripes * (0.45 + 0.55 * cellDots) * smoothstep(0.18, 0.55, t) * (1.0 - smoothstep(0.88, 0.98, t));
            if (hit.color.g > hit.color.r && hit.color.g > hit.color.b) {
                // Emerald-Tip speckled BTA (bta_bulb.jpg): smoky plum-brown bulb + neon green speckled knob.
                vec3 bulbBody = vec3(0.065, 0.045, 0.068) + vec3(0.52, 0.56, 0.68) * (striation * 0.65);
                vec3 greenTip = vec3(0.12, 0.88, 0.24) * (0.48 + 0.52 * cellDots);
                float tipMask = smoothstep(0.66, 0.90, t);
                albA = mix(bulbBody, greenTip, tipMask);
                emA = vec3(0.10, 0.92, 0.24) * (tipMask * (0.35 + 0.65 * cellDots) * 0.42 * (0.75 + 0.25 * bioWave) * bioScale);
            } else if (hit.color.r > 0.80 && hit.color.g < 0.25 && hit.color.b < 0.25) {
                // Rose-Crimson globe BTA (bta_red.jpg): velvety ruby-scarlet balloons + subtle dimple.
                vec3 baseC = vec3(0.24, 0.02, 0.03);
                vec3 balloon = vec3(0.86, 0.08, 0.09) * (0.72 + 0.28 * cellDots);
                float inflateMask = smoothstep(0.20, 0.72, t);
                float dimple = 1.0 - 0.52 * smoothstep(0.95, 1.0, t);
                albA = mix(baseC, balloon, inflateMask) * dimple;
                emA = vec3(0.95, 0.14, 0.14) * (inflateMask * (0.65 + 0.35 * cellDots) * dimple * 0.20 * bioScale);
            } else {
                // Golden-Rose striated BTA (bta1.jpg): warm olive-amber + creamy radial stripes + rose apical dot.
                vec3 stalk = vec3(0.22, 0.14, 0.05) + vec3(0.68, 0.62, 0.48) * (striation * 0.80);
                float dotMask = smoothstep(0.89, 0.985, t);
                albA = mix(stalk, vec3(0.96, 0.28, 0.62), dotMask);
                emA = vec3(0.96, 0.28, 0.62) * (dotMask * 0.48 * (0.75 + 0.25 * bioWave) * bioScale);
            }
            nA = safeNormalize(nA + hit.bitangent * ((cellDots - 0.5) * 0.16 * fadeA), nA);
            roughA = 0.16;
        }

        // Animated dual-layer underwater optical caustics across reef rock, columns, and upper tentacle canopies.
        if (!isMote) {
            float cStr = (matId == 2u) ? 0.22 : ((matId == 5u) ? 0.15 : 0.12);
            emA += cgSurfaceCaustics(hit.pos, nA, sunDirA, uSettings.time) * (cStr * bioScale);
        }

        if (dot(nA, hit.geomN) < 0.18) nA = safeNormalize(mix(hit.geomN, nA, 0.4), hit.geomN);
        if (dot(nA, V) < 0.08) nA = safeNormalize(mix(nA, V, 0.22), hit.geomN);
        surf.albedo = max(vec3(0.002), albA);
        surf.normal = nA;
        surf.roughness = roughA;
        surf.emissive = emA;
        return;
    }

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
