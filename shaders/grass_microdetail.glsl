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
    float sunFace = smoothstep(0.22, 0.82, dot(N, sunDir));
    float depthMask = smoothstep(-0.95, 1.15, worldPos.y);
    if (sunFace * depthMask <= 1e-4) return vec3(0.0);
    vec2 proj = worldPos.xz - worldPos.y * (sunDir.xz / max(0.35, sunDir.y));
    vec2 p1 = proj * 2.35;
    vec2 p2 = proj * 3.95 + vec2(4.2, -3.1);
    float cR = 0.65 * cgCausticLayer(p1 + vec2(0.0025, 0.0), tm) + 0.40 * cgCausticLayer(p2 + vec2(0.0025, 0.0), -tm * 0.85);
    float cG = 0.65 * cgCausticLayer(p1, tm)                     + 0.40 * cgCausticLayer(p2, -tm * 0.85);
    float cB = 0.65 * cgCausticLayer(p1 - vec2(0.0025, 0.0), tm) + 0.40 * cgCausticLayer(p2 - vec2(0.0025, 0.0), -tm * 0.85);
    return vec3(cR * 0.76, cG * 0.96, cB * 1.00) * (sunFace * depthMask);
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
        vec3 nA = surf.normal;
        vec3 albA = vec3(0.14, 0.13, 0.10);
        vec3 emA = vec3(0.0);
        float roughA = surf.roughness;

        if (matId == 2u) {
            // Matte porous sunlit coral-reef limestone rock mottled with coralline algae & olive moss.
            vec2 q = vec2(hit.pos.x - 48.0, hit.pos.z) * 34.0 + hit.pos.y * 23.0;
            float grain = cgNoise(q * 2.2);
            float grain2 = cgNoise(q * 2.2 + vec2(9.1, 4.7));
            float pits = smoothstep(0.25, 0.75, cgNoise(q * 5.8 + vec2(3.3, 7.9)));
            float patchA = cgNoise(q * 0.38 + grain * 0.25);
            float patchB = cgNoise(q * 0.26 + vec2(14.3, -6.1));
            float grit = smoothstep(0.72, 0.94, cgNoise(q * 4.4 + grain2 * 0.35));
            vec3 limestone = mix(vec3(0.16, 0.145, 0.112), vec3(0.29, 0.255, 0.195), grain);
            limestone *= 0.64 + 0.42 * pits;
            vec3 coralline = vec3(0.23, 0.072, 0.095) * (0.74 + 0.38 * pits);
            vec3 reefOlive = vec3(0.105, 0.135, 0.062) * (0.72 + 0.40 * grain2);
            albA = mix(limestone, coralline, smoothstep(0.50, 0.78, patchA) * 0.62);
            albA = mix(albA, reefOlive, smoothstep(0.52, 0.80, patchB) * 0.56);
            albA = mix(albA, vec3(0.36, 0.325, 0.26), grit * 0.40);
            vec3 bumpA = vec3(grain - 0.5, (pits - 0.5) * 0.80, grain2 - 0.5) * (0.58 * fadeA);
            nA = safeNormalize(nA + bumpA, nA);
            roughA = clamp(0.82 + 0.14 * grain, 0.78, 0.97);
            emA = vec3(0.0);
        } else if (matId == 3u) {
            // H. magnifica soft translucent finger tentacles (species == 6, uv.y in [8, 9]).
            float t = clamp(hit.uv.y - 8.0, 0.0, 1.0);
            vec3 baseCol = max(vec3(0.04), hit.color.rgb);
            float rings = 0.97 + 0.04 * sin(t * 58.0 + hit.color.a * 18.0);
            float cell = cgNoise(vec2(hit.uv.x * 26.0, t * 32.0));
            albA = mix(vec3(0.09, 0.072, 0.052), baseCol, smoothstep(0.05, 0.62, t)) * rings * (0.92 + 0.16 * cell);
            nA = safeNormalize(nA + hit.bitangent * ((cell - 0.5) * 0.07 * fadeA), nA);
            roughA = 0.30;
            float tipCap = smoothstep(0.80, 0.97, t);
            vec3 tipCol = mix(vec3(0.88, 0.80, 0.56), vec3(0.74, 0.82, 0.68), clamp(baseCol.b * 1.4 + baseCol.g * 0.5 - baseCol.r * 0.8, 0.0, 1.0));
            albA = mix(albA, tipCol, tipCap * 0.52);
            emA = tipCol * (tipCap * 0.028 * bioScale);
        } else if (matId == 4u) {
            // Anemonia viridis snakelocks tentacles (species == 8, uv.y in [12, 13]): olive-grey -> lilac tips.
            float t = clamp(hit.uv.y - 12.0, 0.0, 1.0);
            float stria = cgNoise(vec2(18.0 * hit.uv.x, 16.0 * t));
            vec3 olive = mix(vec3(0.07, 0.09, 0.058), vec3(0.19, 0.24, 0.15), smoothstep(0.08, 0.72, t));
            vec3 lilac = vec3(0.46, 0.24, 0.62);
            albA = mix(olive, lilac, smoothstep(0.74, 0.96, t)) * (0.88 + 0.22 * stria);
            roughA = 0.28;
            emA = vec3(0.48, 0.22, 0.66) * (smoothstep(0.80, 0.98, t) * 0.035 * bioScale);
        } else if (matId == 5u) {
            // Crumpled velvety muscular anemone columns (uv.y in [18, 19)) & shadowed oral disc (uv.y in [19, 20)).
            vec3 colTint = max(vec3(0.06), hit.color.rgb);
            if (hit.uv.y >= 19.0) {
                float radial = 0.70 + 0.30 * cos(hit.uv.x * 6.283185 * 30.0);
                albA = colTint * (0.085 * radial);
                roughA = 0.62;
                emA = vec3(0.0);
            } else {
                float t = clamp(hit.uv.y - 18.0, 0.0, 1.0);
                float crease = 0.96 + 0.04 * sin(t * 22.0 + cgNoise(vec2(hit.uv.x * 12.0, t * 6.0)) * 3.0);
                float pleat = 0.84 + 0.22 * cos(hit.uv.x * 6.283185 * 14.0 + cgNoise(vec2(hit.uv.x * 8.0, t * 5.0)) * 1.8);
                float verruca = smoothstep(0.74, 0.94, cgNoise(vec2(hit.uv.x * 42.0, t * 30.0))) * smoothstep(0.48, 0.92, t);
                albA = colTint * mix(0.62, 1.06, smoothstep(0.05, 0.88, t)) * crease * pleat;
                albA = mix(albA, colTint * 0.62 + vec3(0.18, 0.08, 0.12), verruca * 0.26);
                float micro = cgNoise(vec2(hit.uv.x * 32.0, t * 24.0));
                nA = safeNormalize(nA + hit.bitangent * (((micro - 0.5) * 0.14 + verruca * 0.12) * fadeA), nA);
                roughA = 0.56;
                emA = vec3(0.0);
            }
        } else if (matId == 6u) {
            // E. quadricolor true bubble-tip tentacles (species == 7, uv.y in [10, 11]), photo-matched tissue.
            float t = clamp(hit.uv.y - 10.0, 0.0, 1.0);
            float u = hit.uv.x;
            float wobble = cgNoise(vec2(u * 14.0, t * 18.0)) * 2.0;
            float pores = smoothstep(0.28, 0.72, cgNoise(vec2(u * 78.0, t * 92.0)));
            float fineBead = smoothstep(0.48, 0.80, 0.5 + 0.5 * sin(t * 155.0 + wobble * 1.5))
                           * smoothstep(0.38, 0.74, cgNoise(vec2(u * 72.0, t * 120.0)));
            float dotChain = pow(0.5 + 0.5 * cos(u * 6.283185 * 44.0 + wobble), 3.0) * fineBead;
            float radStripes = pow(0.5 + 0.5 * cos(u * 6.283185 * 30.0 + wobble), 2.2);
            float striation = radStripes * (0.48 + 0.52 * pores) * smoothstep(0.16, 0.52, t) * (1.0 - smoothstep(0.86, 0.96, t));
            if (hit.color.g > hit.color.r && hit.color.g > hit.color.b) {
                // Emerald-Tip ampulla BTA (bta_bulb.jpg): smoky olive-brown bulb + fine pearly dot chains + emerald reticulated tip.
                vec3 bulbBody = vec3(0.088, 0.056, 0.054) + vec3(0.56, 0.52, 0.64) * (dotChain * smoothstep(0.12, 0.48, t) * 1.05);
                vec3 greenTip = vec3(0.075, 0.46, 0.105) * (0.38 + 0.62 * pores);
                float tipMask = smoothstep(0.68, 0.88, t);
                vec3 colOut = mix(bulbBody, greenTip, tipMask);
                float amberDot = smoothstep(0.968, 0.998, t);
                albA = mix(colOut, vec3(0.44, 0.22, 0.07), amberDot * 0.70);
                emA = vec3(0.09, 0.62, 0.14) * (tipMask * (0.38 + 0.62 * pores) * 0.052 * bioScale);
                roughA = 0.28;
            } else if (hit.color.r > 0.80 && hit.color.g < 0.25 && hit.color.b < 0.25) {
                // Rose-Crimson globe BTA (bta_red.jpg): rich velvety ruby-scarlet + fine dark ruby pores + dimple.
                vec3 baseC = vec3(0.16, 0.008, 0.010);
                vec3 balloon = vec3(0.74, 0.018, 0.022) * (0.46 + 0.54 * pores);
                float inflateMask = smoothstep(0.14, 0.64, t);
                float dimple = 1.0 - 0.62 * smoothstep(0.965, 1.0, t);
                albA = mix(baseC, balloon, inflateMask) * dimple;
                emA = vec3(0.82, 0.022, 0.024) * (inflateMask * (0.48 + 0.52 * pores) * dimple * 0.045 * bioScale);
                roughA = 0.42;
            } else {
                // Golden-Olive striated BTA (bta1.jpg): warm honey-olive + feathery cream striations + tiny rose apex dot.
                vec3 stalk = vec3(0.25, 0.155, 0.055) + vec3(0.74, 0.67, 0.50) * (striation * 0.80);
                float dotMask = smoothstep(0.945, 0.998, t);
                albA = mix(stalk, vec3(0.84, 0.34, 0.52), dotMask);
                emA = vec3(0.84, 0.34, 0.52) * (dotMask * 0.036 * bioScale);
                roughA = 0.30;
            }
            nA = safeNormalize(nA + hit.bitangent * ((pores - 0.5) * 0.12 * fadeA), nA);
        }

        // Subtle crisp sunlit aqua-white optical caustics across upward-facing sunlit surfaces.
        float cStr = (matId == 2u) ? 0.14 : ((matId == 5u) ? 0.05 : 0.04);
        emA += cgSurfaceCaustics(hit.pos, nA, sunDirA, uSettings.time) * (cStr * bioScale);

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
