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

vec2 cgHash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Fast 2D Voronoi returning vec2(f1, f2 - f1): cell center distance & crisp polygonal border distance.
vec2 cgVoronoi(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = cgHash22(n + g);
            vec2 d = g + (0.12 + 0.76 * o) - f;
            float dist2 = dot(d, d);
            if (dist2 < f1) {
                f2 = f1;
                f1 = dist2;
            } else if (dist2 < f2) {
                f2 = dist2;
            }
        }
    }
    float s1 = sqrt(f1);
    return vec2(s1, sqrt(f2) - s1);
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

float cgSmax(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(a, b, h) + k * h * (1.0 - h);
}

float cgVelvetFoot(vec2 p, vec2 c, float yaw, float isRight) {
    vec2 d = p - c;
    if (dot(d, d) > 0.065) return 0.0;
    float cy = cos(yaw);
    float sy = sin(yaw);
    float lx = d.x * cy - d.y * sy;
    float lz = -(d.x * sy + d.y * cy);
    float sgn = (isRight > 0.5) ? 1.0 : -1.0;
    float sx = lx * sgn;

    float heel = exp(-(((sx - 0.003) * (sx - 0.003)) / (0.039 * 0.039) + ((lz + 0.102) * (lz + 0.102)) / (0.052 * 0.052)) * 1.30);
    float arch = 0.96 * exp(-(((sx - 0.012) * (sx - 0.012)) / (0.036 * 0.036) + ((lz + 0.018) * (lz + 0.018)) / (0.074 * 0.074)) * 1.30);
    float ball = exp(-(((sx + 0.002) * (sx + 0.002)) / (0.057 * 0.057) + ((lz - 0.058) * (lz - 0.058)) / (0.052 * 0.052)) * 1.30);
    float sole = cgSmax(cgSmax(heel, arch, 0.24), ball, 0.24);
    float scoop = 0.26 * exp(-(((sx + 0.040) * (sx + 0.040)) / (0.028 * 0.028) + ((lz + 0.014) * (lz + 0.014)) / (0.038 * 0.038)) * 1.65);
    float m = max(0.0, sole - scoop);
    m = max(m, exp(-(((sx + 0.036) * (sx + 0.036)) / (0.020 * 0.020) + ((lz - 0.132) * (lz - 0.132)) / (0.024 * 0.024)) * 1.65));
    m = max(m, exp(-(((sx + 0.010) * (sx + 0.010)) / (0.013 * 0.013) + ((lz - 0.134) * (lz - 0.134)) / (0.018 * 0.018)) * 1.65));
    m = max(m, exp(-(((sx - 0.012) * (sx - 0.012)) / (0.012 * 0.012) + ((lz - 0.125) * (lz - 0.125)) / (0.016 * 0.016)) * 1.65));
    m = max(m, exp(-(((sx - 0.031) * (sx - 0.031)) / (0.011 * 0.011) + ((lz - 0.112) * (lz - 0.112)) / (0.014 * 0.014)) * 1.65));
    m = max(m, exp(-(((sx - 0.047) * (sx - 0.047)) / (0.010 * 0.010) + ((lz - 0.095) * (lz - 0.095)) / (0.012 * 0.012)) * 1.65));
    return clamp((m - 0.16) / 0.56, 0.0, 1.0);
}

// Returns vec3(footDepth, dragTrough, dragBerm) — mirrored bit-for-bit in cybr_velvet/cli.py.
vec3 cgVelvetFloorField(vec2 p, float tSec, out float outDragPerp) {
    float footD = 0.0;
    const vec4 steps[9] = vec4[9](
        vec4( 0.12,  0.78, -0.06, 1.0),
        vec4(-0.18,  0.34,  0.08, 0.0),
        vec4( 0.02, -0.16, -0.04, 1.0),
        vec4(-0.10, -0.68,  0.07, 0.0),
        vec4( 0.08, -1.18, -0.04, 1.0),
        vec4(-0.02, -1.66,  0.05, 0.0),
        vec4( 0.16, -2.12, -0.03, 1.0),
        vec4( 0.08, -2.56,  0.04, 0.0),
        vec4( 0.26, -2.98, -0.02, 1.0)
    );
    const float tLands[9] = float[9](0.55, 1.30, 2.05, 2.80, 3.55, 4.30, 5.05, 5.80, 6.55);
    for (int i = 0; i < 9; ++i) {
        float age = tSec - tLands[i];
        if (age >= -0.12) {
            float press = smoothstep(-0.12, 0.06, age);
            float rec = exp(-max(0.0, age) / 14.0);
            footD = max(footD, cgVelvetFoot(p, steps[i].xy, steps[i].z, steps[i].w) * press * rec);
        }
    }

    float u = clamp((1.15 - p.y) / 4.40, 0.0001, 1.0);
    float pu = pow(u, 0.88);
    float xd = 0.54 - 0.36 * sin(3.14159265 * pu) + 0.08 * u;
    float zd = 1.15 - 4.40 * u;
    float dxdu = -0.36 * 3.14159265 * 0.88 * pow(u, -0.12) * cos(3.14159265 * pu) + 0.08;
    float dzdu = -4.40;
    float invLen = inversesqrt(max(1e-6, dxdu * dxdu + dzdu * dzdu));
    float signedPerp = ((p.x - xd) * (-dzdu) + (p.y - zd) * dxdu) * invLen;
    outDragPerp = signedPerp;

    float uHead = clamp((tSec - 1.4) / 7.0, 0.0, 1.0);
    float prog = step(1.4, tSec) * smoothstep(uHead + 0.025, uHead - 0.025, u);
    float zMask = smoothstep(-3.32, -3.15, p.y) * smoothstep(1.22, 1.06, p.y);
    float dRec = exp(-max(0.0, tSec - (1.4 + 7.0 * u)) / 14.0);
    float wMask = prog * zMask * dRec;
    float dragTrough = exp(-pow(signedPerp / 0.072, 2.0) * 1.45) * wMask;
    float dragBerm = exp(-pow((abs(signedPerp) - 0.088) / 0.026, 2.0)) * wMask;
    return vec3(footD, dragTrough, dragBerm);
}

void applyBotanicalMicroDetail(HitSurface hit, vec3 V, inout SurfaceSample surf) {
    uint matId = hit.materialId;
    if (matId < 2u || matId > 11u) return;

    uint cyberTag = (materials[matId].gltfAuthored >> 8u) & 255u;
    if (cyberTag == 41u) {
        float t = clamp(hit.uv.y - 20.0, 0.0, 1.0);
        float micro = cgNoise(vec2(hit.uv.x * 26.0, t * 92.0));
        float fadeC = 1.0 - smoothstep(4.0, 18.0, hit.t);
        vec3 nC = safeNormalize(surf.normal + hit.bitangent * ((micro - 0.5) * 0.04 * fadeC), surf.normal);
        if (dot(nC, hit.geomN) < 0.18) nC = safeNormalize(mix(hit.geomN, nC, 0.4), hit.geomN);
        if (dot(nC, V) < 0.08) nC = safeNormalize(mix(nC, V, 0.22), hit.geomN);
        surf.normal = nC;
        surf.roughness = mix(0.06, 0.13, micro);
        if (matId == 4u) {
            float band = smoothstep(0.74, 0.765, t) * (1.0 - smoothstep(0.855, 0.88, t));
            surf.albedo = mix(surf.albedo, vec3(0.84, 0.66, 0.36), band);
            surf.metallic = mix(surf.metallic, 0.94, band);
            surf.roughness = mix(surf.roughness, 0.16, band);
        }
        float tipSmooth = smoothstep(0.82, 0.90, t);
        surf.roughness = mix(surf.roughness, 0.03, tipSmooth);
        float cPulse = clamp(hit.color.a, 0.0, 2.5);
        if (cPulse > 0.002) {
            surf.emissive += hit.color.rgb * (cPulse * cPulse * 5.2 * preExposureLMax());
        }
        return;
    }
    if (cyberTag == 42u) {
        if (matId == 2u) {
            vec2 tileP = abs(fract((hit.pos.xz - vec2(48.0, 0.0)) / 0.90) - 0.5);
            float seamDist = 0.5 - max(tileP.x, tileP.y);
            float seamFade = 1.0 - smoothstep(6.0, 24.0, hit.t);
            float groove = (1.0 - smoothstep(0.0035, 0.010, seamDist)) * seamFade;
            float scuff = (cgNoise((hit.pos.xz - vec2(48.0, 0.0)) * 0.85) - 0.5) * 0.11;
            surf.albedo *= mix(1.0, 0.42, groove);
            surf.roughness = clamp(surf.roughness + scuff, 0.09, 0.48);
            surf.roughness = mix(surf.roughness, 0.58, groove);
        } else if (matId == 5u) {
            float brushU = dot(hit.pos, hit.tangent) * 18.0;
            float brushV = dot(hit.pos, hit.bitangent) * 140.0;
            float grain = cgNoise(vec2(brushU, brushV));
            float fadeM = 1.0 - smoothstep(4.0, 18.0, hit.t);
            vec3 nM = safeNormalize(surf.normal + hit.bitangent * ((grain - 0.5) * 0.045 * fadeM), surf.normal);
            if (dot(nM, hit.geomN) < 0.25) nM = safeNormalize(mix(hit.geomN, nM, 0.5), hit.geomN);
            surf.normal = nM;
            surf.roughness = mix(0.15, 0.28, grain);
            // Inlaid brushed copper/brass precision conductor edge rail where color.g < 0.5
            float isCopper = 1.0 - smoothstep(0.35, 0.65, hit.color.g);
            if (isCopper > 0.001) {
                surf.albedo = mix(surf.albedo, vec3(0.78, 0.48, 0.24), isCopper);
                surf.metallic = mix(surf.metallic, 0.94, isCopper);
                surf.roughness = mix(surf.roughness, mix(0.13, 0.21, grain), isCopper);
            }
        } else if (matId == 6u) {
            // Dark brutalist board-formed concrete / fluted basalt pavilion walls & coffered beams
            float jointY = abs(fract(hit.pos.y / 0.75) - 0.5);
            float seam = 1.0 - smoothstep(0.482, 0.495, jointY);
            float flute = 0.5 + 0.5 * sin((hit.pos.x + hit.pos.z) * 28.0);
            float mineral = cgNoise(vec2((hit.pos.x + hit.pos.z) * 2.2, hit.pos.y * 3.4));
            float fadeW = 1.0 - smoothstep(8.0, 28.0, hit.t);
            surf.albedo *= (0.86 + 0.28 * mineral) * (0.93 + 0.14 * flute) * mix(0.55, 1.0, 1.0 - seam * fadeW);
            surf.roughness = clamp(mix(0.68, 0.84, mineral) + 0.08 * seam, 0.62, 0.92);
        }
        return;
    }
    if (cyberTag == 43u) {
        if (matId == 7u) {
            surf.emissive += vec3(0.42, 0.58, 0.78) * (0.24 * preExposureLMax());
        }
        return;
    }
    if (cyberTag == 44u) {
        if (matId == 3u || matId == 4u) {
            // Satin brushed stainless-silver & champagne-nickel hanging architectural rods
            float gLong = cgNoise(vec2(hit.uv.x * 20.0, (hit.uv.y - 24.0) * 140.0));
            float fadeR = 1.0 - smoothstep(14.0, 42.0, hit.t);
            vec3 nR = safeNormalize(surf.normal + hit.bitangent * ((gLong - 0.5) * 0.028 * fadeR), surf.normal);
            if (dot(nR, hit.geomN) < 0.20) nR = safeNormalize(mix(hit.geomN, nR, 0.5), hit.geomN);
            surf.normal = nR;
            surf.roughness = mix(0.15, 0.23, gLong);
            surf.metallic = (matId == 4u) ? 0.91 : 0.89;
        } else if (matId == 2u) {
            // Dark charcoal architectural slate pavers with mirror-glossy standing rain puddles
            vec2 wp = hit.pos.xz - vec2(48.0, 0.0);
            vec2 tileIdx = floor(wp / 0.90);
            vec2 tileUV = abs(fract(wp / 0.90) - 0.5);
            float seamDist = 0.5 - max(tileUV.x, tileUV.y);
            float seamFade = 1.0 - smoothstep(14.0, 42.0, hit.t);
            float groove = (1.0 - smoothstep(0.004, 0.011, seamDist)) * seamFade;
            float tileTone = 0.78 + 0.42 * cgHash(tileIdx);
            float puddle = smoothstep(0.46, 0.62, cgNoise(wp * 0.24 + vec2(4.3, 1.9)) * 0.66 + cgNoise(wp * 0.72 + vec2(-2.1, 6.4)) * 0.34);
            float slate = cgNoise(wp * 4.2 + tileIdx * 1.7);
            float ripple = cgNoise(wp * 11.5);
            vec3 nDry = safeNormalize(surf.normal + vec3((slate - 0.5) * 0.05, 0.0, (ripple - 0.5) * 0.05) * seamFade, surf.normal);
            surf.normal = safeNormalize(mix(nDry, hit.geomN, puddle * 0.92), hit.geomN);
            surf.albedo *= tileTone * mix(1.0, 0.38, groove) * mix(1.0, 0.48, puddle);
            surf.metallic = mix(0.0, 0.12, puddle);
            float dryR = mix(0.36, 0.52, slate);
            float wetR = mix(0.018, 0.036, ripple);
            surf.roughness = clamp(mix(dryR, wetR, puddle), 0.018, 0.56);
            surf.roughness = mix(surf.roughness, 0.72, groove);
        } else if (matId == 6u) {
            // Weathered cool neutral Tadao Ando board-formed concrete with 1.20m x 0.96m panel seams & 2x2 form-tie cone holes
            float uWall = (abs(hit.geomN.x) > 0.55) ? hit.pos.z : hit.pos.x;
            float pIdxU = floor(uWall / 1.20);
            float pIdxV = floor(hit.pos.y / 0.96);
            float pu = fract(uWall / 1.20);
            float pv = fract(hit.pos.y / 0.96);
            float seamFade = 1.0 - smoothstep(16.0, 48.0, hit.t);
            float seamU = 1.0 - smoothstep(0.005, 0.014, min(pu, 1.0 - pu) * 1.20);
            float seamV = 1.0 - smoothstep(0.005, 0.014, min(pv, 1.0 - pv) * 0.96);
            float seam = max(seamU, seamV) * seamFade;
            float panelTone = 0.93 + 0.14 * cgHash(vec2(pIdxU, pIdxV));
            float weather = cgNoise(vec2(uWall * 0.65, hit.pos.y * 0.85));
            float grain = cgNoise(vec2(uWall * 2.1, hit.pos.y * 2.8));
            float fine = cgNoise(vec2(uWall * 9.5, hit.pos.y * 12.0));
            float board = 0.5 + 0.5 * sin(hit.pos.y * 29.0 + grain * 0.8);
            float tieMask = 1.0;
            if (abs(hit.geomN.y) < 0.55) {
                float fadeTie = 1.0 - smoothstep(12.0, 34.0, hit.t);
                float qu = abs(pu - 0.5);
                float qv = abs(pv - 0.5);
                float dHole = length(vec2((qu - 0.25) * 1.20, (qv - 0.22) * 0.96));
                float holeCore = 1.0 - smoothstep(0.015, 0.024, dHole);
                float holeRim = (1.0 - smoothstep(0.024, 0.042, dHole)) * (1.0 - holeCore);
                tieMask = mix(1.0, 0.26, holeCore * fadeTie) * mix(1.0, 0.72, holeRim * fadeTie);
            }
            surf.albedo *= (0.88 + 0.22 * weather) * panelTone * (0.90 + 0.16 * grain + 0.05 * fine) * (0.96 + 0.05 * board) * mix(1.0, 0.52, seam) * tieMask;
            surf.roughness = clamp(mix(0.78, 0.90, grain) + 0.04 * seam, 0.74, 0.94);
        } else if (matId == 5u) {
            float grain = cgNoise(vec2((hit.pos.x + hit.pos.z) * 18.0, hit.pos.y * 65.0));
            surf.roughness = mix(0.20, 0.30, grain);
            surf.metallic = 0.86;
        } else if (matId == 7u) {
            float m = cgNoise(vec2((hit.pos.x + hit.pos.z) * 1.4, hit.pos.y * 2.2));
            surf.albedo *= (0.86 + 0.26 * m);
            surf.roughness = clamp(0.84 + 0.08 * m, 0.80, 0.94);
        }
        return;
    }
    if (cyberTag == 45u) {
        if (matId == 3u) {
            // Ultra-fine low-profile velvet micro-tufts blended seamlessly into SDF floor
            float crush = clamp(hit.color.a, 0.0, 1.0);
            float c2 = smoothstep(0.18, 0.85, crush);
            vec2 pF = hit.pos.xz - vec2(48.0, 0.0);
            float macroF = cgNoise(pF * 0.85) * 0.6 + cgNoise(pF * 2.5 + vec2(3.7, -1.9)) * 0.4;
            vec3 uCol = vec3(0.014, 0.017, 0.024) * (0.28 + 1.45 * macroF);
            vec3 cCol = vec3(0.036, 0.044, 0.060);
            surf.albedo = mix(uCol, cCol, c2);
            surf.roughness = mix(0.88, 0.56, c2);
            surf.metallic = 0.0;
        } else if (matId == 2u) {
            // Seamless wall-to-wall plush obsidian velvet floor driven by shared footprint + curved drag SDF
            // Existing film-grass.exe passes envRotDeg (sim_t) as radians in uSettings.envMapParams.y
            float tVelvet = max(0.0, uSettings.envMapParams.y * 57.2957795);
            vec2 p = hit.pos.xz - vec2(48.0, 0.0);
            float dPerp = 0.0;
            float dUnused = 0.0;
            vec3 fC = cgVelvetFloorField(p, tVelvet, dPerp);
            const float eps = 0.0035;
            vec3 fPx = cgVelvetFloorField(p + vec2(eps, 0.0), tVelvet, dUnused);
            vec3 fMx = cgVelvetFloorField(p - vec2(eps, 0.0), tVelvet, dUnused);
            vec3 fPz = cgVelvetFloorField(p + vec2(0.0, eps), tVelvet, dUnused);
            vec3 fMz = cgVelvetFloorField(p - vec2(0.0, eps), tVelvet, dUnused);
            // Plateau concave bowl height: crisp outer rim wall, smooth continuous flat sole interior
            float bpPx = 1.0 - pow(1.0 - fPx.x, 2.6);
            float bpMx = 1.0 - pow(1.0 - fMx.x, 2.6);
            float bpPz = 1.0 - pow(1.0 - fPz.x, 2.6);
            float bpMz = 1.0 - pow(1.0 - fMz.x, 2.6);
            float hPx = -0.022 * (bpPx + 0.65 * fPx.y) + 0.0095 * fPx.z;
            float hMx = -0.022 * (bpMx + 0.65 * fMx.y) + 0.0095 * fMx.z;
            float hPz = -0.022 * (bpPz + 0.65 * fPz.y) + 0.0095 * fPz.z;
            float hMz = -0.022 * (bpMz + 0.65 * fMz.y) + 0.0095 * fMz.z;
            vec2 gradH = clamp(vec2((hPx - hMx) / (2.0 * eps), (hPz - hMz) / (2.0 * eps)), vec2(-2.6), vec2(2.6));

            // Multi-scale organic velvet brushing clouding & tactile plush fleece normal relief
            vec2 warp = vec2(cgNoise(p * 0.85 + vec2(1.7, -3.2)), cgNoise(p * 0.85 + vec2(-2.9, 4.1))) - 0.5;
            float napLow = cgNoise(p * 0.80 + warp * 0.9);
            float napMid = cgNoise(p * 2.45 + warp * 1.2 + vec2(4.1, -2.7));
            float napHi  = cgNoise(p * 7.20 + vec2(-1.3, 5.2));
            float macroNap = clamp(napLow * 0.50 + napMid * 0.34 + napHi * 0.16, 0.0, 1.0);
            float napContrast = mix(0.14, 2.25, smoothstep(0.24, 0.78, macroNap));

            float fleeceFade = 1.0 - smoothstep(1.8, 5.0, hit.t);
            float fleece1 = cgNoise(p * 32.0 + warp * 0.5);
            float fleece2 = cgNoise(p * 74.0 + vec2(5.1, -3.4));
            float fleece3 = cgNoise(p * 32.0 + vec2(-4.2, 6.1));
            float fine1 = cgNoise(p * 190.0);
            float fine2 = cgNoise(p * 440.0 + vec2(7.3, 1.9));
            float sparkle = pow(cgHash(floor(p * 420.0)), 26.0) * (1.0 - smoothstep(0.9, 2.0, hit.t));
            float rimMask = clamp(length(gradH) * 1.15, 0.0, 1.0);
            float footRim = smoothstep(0.04, 0.16, fC.x) * (1.0 - smoothstep(0.18, 0.34, fC.x));
            float rimFaceSun = smoothstep(-0.25, 0.55, -gradH.x);

            // Organic brushed silk-velvet comb streaks (broken up longitudinally to avoid corduroy stripes)
            float hiFade = 1.0 - smoothstep(1.5, 4.5, hit.t);
            float brush1 = cgNoise(vec2(dPerp * 195.0, p.y * 2.4 + dPerp * 8.0));
            float brush2 = cgNoise(vec2(dPerp * 430.0 + 3.7, p.y * 5.2 - dPerp * 12.0));
            float brush3 = cgNoise(vec2(dPerp * 820.0 - 2.1, p.y * 10.5));
            float stria = clamp(brush1 * 0.52 + mix(0.28 * 0.5, brush2 * 0.28, hiFade) + mix(0.20 * 0.5, brush3 * 0.20, hiFade), 0.0, 1.0);
            float trackCore = exp(-pow(dPerp / 0.054, 2.0));
            float dragW = smoothstep(0.08, 0.45, fC.y);
            vec3 dragPerpDir = safeNormalize(vec3(1.0, 0.0, 0.16), vec3(1.0, 0.0, 0.0));
            float striaBump = ((brush1 - 0.5) * 0.26 + (brush2 - 0.5) * 0.18 * hiFade) * dragW;
            float napBumpX = (napLow - 0.5) * 0.30 + (napMid - 0.5) * 0.24 + (fleece1 - 0.5) * 0.34
                           + ((fleece2 - 0.5) * 0.24 + (fine1 - 0.5) * 0.14) * fleeceFade;
            float napBumpZ = (napMid - 0.5) * 0.22 + (fleece3 - 0.5) * 0.34
                           + (fine2 - 0.5) * 0.20 * fleeceFade;

            vec3 nVel = safeNormalize(
                hit.geomN + vec3(-gradH.x * 1.45 + napBumpX, 0.0, -gradH.y * 1.45 + napBumpZ) + dragPerpDir * striaBump,
                hit.geomN
            );
            if (dot(nVel, hit.geomN) < 0.20) nVel = safeNormalize(mix(hit.geomN, nVel, 0.55), hit.geomN);
            surf.normal = nVel;

            vec3 baseAlb = vec3(0.011, 0.014, 0.020) * napContrast * (0.68 + 0.64 * fleece1)
                         + vec3(0.055, 0.068, 0.092) * sparkle;
            float footW = smoothstep(0.04, 0.34, fC.x);
            // Dark fuzzy concave sole bowl with razor-thin silver rim catch-lights along the grazing wall
            vec3 footBowl = vec3(0.018, 0.023, 0.033) * (0.58 + 0.84 * fine1);
            vec3 footRimCol = vec3(0.115, 0.140, 0.185) * (0.25 + 1.15 * rimFaceSun);
            vec3 footAlb = mix(footBowl, footRimCol, clamp(max(rimMask * 0.35, footRim * 0.85), 0.0, 1.0));

            vec3 dragAlb = vec3(0.042, 0.052, 0.072) * (0.30 + 1.45 * stria) * (0.65 + 0.55 * trackCore);

            surf.albedo = mix(baseAlb, footAlb, footW);
            surf.albedo = mix(surf.albedo, dragAlb, dragW);
            // Darker raised velvet outer berms bracketing the drag ribbon
            surf.albedo = mix(surf.albedo, vec3(0.0075, 0.0095, 0.014), clamp(fC.z * 0.82, 0.0, 0.82));

            float rBase = mix(0.76, 0.94, smoothstep(0.18, 0.82, 1.0 - macroNap * 0.50 + (fleece1 - 0.5) * 0.45));
            float rFoot = mix(0.86, 0.36, clamp(max(rimMask * 0.7, footRim), 0.0, 1.0));
            float rDrag = mix(0.62, 0.28, stria * (0.55 + 0.45 * trackCore));
            surf.roughness = mix(mix(rBase, rFoot, footW), rDrag, dragW);
            surf.metallic = 0.0;
        } else if (matId == 6u) {
            // Cool-grey Tadao Ando board-formed concrete gallery walls w/ 1.20m x 0.96m seams & subtle tie holes
            float uWall = (abs(hit.geomN.x) > 0.55) ? hit.pos.z : hit.pos.x;
            float pIdxU = floor(uWall / 1.20);
            float pIdxV = floor(hit.pos.y / 0.96);
            float pu = fract(uWall / 1.20);
            float pv = fract(hit.pos.y / 0.96);
            float seamU = 1.0 - smoothstep(0.005, 0.015, min(pu, 1.0 - pu) * 1.20);
            float seamV = 1.0 - smoothstep(0.005, 0.015, min(pv, 1.0 - pv) * 0.96);
            float seam = max(seamU, seamV) * (1.0 - smoothstep(8.0, 22.0, hit.t));
            float pTone = 0.92 + 0.16 * cgHash(vec2(pIdxU, pIdxV));
            float m = cgNoise(vec2(uWall * 1.8, hit.pos.y * 2.6));
            float qu = abs(pu - 0.5);
            float qv = abs(pv - 0.5);
            float dHole = length(vec2((qu - 0.25) * 1.20, (qv - 0.22) * 0.96));
            float hole = (1.0 - smoothstep(0.014, 0.026, dHole)) * (1.0 - smoothstep(6.0, 16.0, hit.t));
            float baseAO = mix(0.68, 1.0, smoothstep(0.0, 0.35, hit.pos.y));
            float alcoveDark = mix(1.0, 0.03, smoothstep(-4.95, -5.55, hit.pos.z));
            surf.albedo = vec3(0.32, 0.34, 0.37) * pTone * (0.86 + 0.26 * m) * mix(1.0, 0.48, seam) * mix(1.0, 0.30, hole) * baseAO * alcoveDark;
            surf.roughness = clamp(0.76 + 0.12 * m, 0.72, 0.92);
        }
        return;
    }
    if (cyberTag == 46u) {
        if (matId == 3u) {
            // Translucent dark-sapphire dark-field micro-cilia with crisp silver-cyan grazing rim scatter
            float t = clamp(hit.uv.y - 28.0, 0.0, 1.0);
            float micro = cgNoise(vec2(hit.uv.x * 20.0, t * 72.0));
            float rim = pow(1.0 - max(0.0, dot(surf.normal, V)), 3.2);
            float crest = clamp(hit.color.a, 0.0, 1.5);
            surf.albedo = mix(vec3(0.030, 0.055, 0.125), vec3(0.095, 0.155, 0.275), t);
            surf.metallic = 0.25;
            surf.roughness = mix(0.05, 0.12, micro);
            surf.emissive += vec3(0.48, 0.72, 1.00) * (rim * (0.03 + 0.08 * crest) * preExposureLMax());
        } else if (matId == 2u) {
            // Mirror-dark etched silicon wafer with faint micro-lithography grid
            vec2 wp = hit.pos.xz - vec2(48.0, 0.0);
            vec2 cell = abs(fract(wp / 0.22) - 0.5);
            float line = 1.0 - smoothstep(0.008, 0.022, 0.5 - max(cell.x, cell.y));
            float fadeS = 1.0 - smoothstep(5.0, 18.0, hit.t);
            surf.albedo *= mix(1.0, 1.38, line * fadeS * 0.45);
            surf.roughness = clamp(0.08 + 0.04 * line * fadeS, 0.07, 0.14);
        }
        return;
    }

    if ((materials[matId].surfaceFlags & MAT_SF_VCOL_MASKS) != 0u) return;

    // Photoreal underwater coral-reef & Random-Walk SSS sea anemone shading mode.
    if ((materials[matId].surfaceFlags & MAT_SF_MACRO_BREAKUP) != 0u) {
        float bioScale = preExposureLMax();
        float fadeA = 1.0 - smoothstep(4.5, 24.0, hit.t);
        vec3 sunDirA = safeNormalize(uSettings.sunDirIntensity.xyz, vec3(0.25, 0.90, 0.35));
        vec3 nA = surf.normal;
        vec3 albA = vec3(0.14, 0.13, 0.10);
        vec3 emA = vec3(0.0);
        float roughA = surf.roughness;

        if (matId == 2u) {
            // Irregular domain-warped karst coral-reef limestone with Porolithon coralline, olive turf & calcareous grit.
            vec2 q0 = vec2(hit.pos.x - 48.0, hit.pos.z) * 16.0 + hit.pos.y * 14.0;
            vec2 warp = vec2(cgNoise(q0 * 0.55), cgNoise(q0 * 0.55 + vec2(7.4, -3.9))) - 0.5;
            vec2 q = q0 + warp * 1.45;
            float n1 = cgNoise(q * 1.8);
            float n2 = cgNoise(q * 4.3 + vec2(9.1, 4.7));
            float n3 = cgNoise(q * 9.8 + vec2(-4.2, 8.1));
            vec2 vCrag = cgVoronoi(q * 0.85 + warp * 0.7);
            float crack = smoothstep(0.02, 0.16, vCrag.y);
            float patchCor = cgNoise(q * 0.28 + vec2(2.1, -3.7));
            float patchTurf = cgNoise(q * 0.22 + vec2(14.3, -6.1));
            float patchBleach = cgNoise(q * 0.36 + vec2(-8.4, 5.2));
            float texAO = (0.72 + 0.28 * crack) * (0.76 + 0.28 * n2);
            vec3 rockBase = mix(vec3(0.11, 0.10, 0.082), vec3(0.24, 0.21, 0.165), n1 * 0.6 + n3 * 0.4);
            vec3 coralline = vec3(0.34, 0.06, 0.11) * (0.72 + 0.36 * n2);
            vec3 turf = vec3(0.072, 0.102, 0.044) * (0.68 + 0.44 * n3);
            vec3 bleached = vec3(0.40, 0.36, 0.28) * (0.76 + 0.30 * n1);
            albA = mix(rockBase, coralline, smoothstep(0.46, 0.74, patchCor) * 0.72);
            albA = mix(albA, turf, smoothstep(0.50, 0.78, patchTurf) * 0.60);
            albA = mix(albA, bleached, smoothstep(0.62, 0.86, patchBleach) * 0.44);
            albA *= texAO;
            vec3 bumpA = vec3((n2 - 0.5) * 0.75 + (vCrag.y - 0.22) * 0.5,
                              (n3 - 0.5) * 0.70,
                              (n1 - 0.5) * 0.75) * (0.72 * fadeA);
            nA = safeNormalize(nA + bumpA, nA);
            roughA = clamp(0.84 + 0.13 * (1.0 - n2), 0.82, 0.98);
        } else if (matId == 3u) {
            // H. magnifica golden-ochre morph (magnifica2.jpg): deep warm-umber base -> rich ochre -> warm ivory tip.
            float t = clamp(hit.uv.y - 8.0, 0.0, 1.0);
            float rings = 0.96 + 0.05 * sin(t * 54.0 + hit.color.a * 22.0);
            float cell = cgNoise(vec2(hit.uv.x * 28.0, t * 36.0));
            vec3 rootUmber = vec3(0.14, 0.068, 0.025);
            vec3 midOchre = vec3(0.68, 0.42, 0.12) * (0.90 + 0.20 * hit.color.r);
            vec3 tipIvory = vec3(0.96, 0.86, 0.56);
            albA = mix(rootUmber, midOchre, smoothstep(0.06, 0.56, t));
            albA = mix(albA, tipIvory, smoothstep(0.76, 0.96, t) * 0.80);
            albA *= rings * (0.92 + 0.16 * cell);
            nA = safeNormalize(nA + hit.bitangent * ((cell - 0.5) * 0.08 * fadeA), nA);
            roughA = 0.40;
        } else if (matId == 4u) {
            // H. magnifica muted sage-cream morph (magnifica.jpg): olive-brown base -> taupe-sage -> soft seafoam tip.
            float t = clamp(hit.uv.y - 8.0, 0.0, 1.0);
            float rings = 0.95 + 0.06 * sin(t * 54.0 + hit.color.a * 22.0);
            float cell = cgNoise(vec2(hit.uv.x * 28.0, t * 36.0));
            vec3 rootUmber = vec3(0.09, 0.075, 0.052);
            vec3 midSage = vec3(0.32, 0.38, 0.29) * (0.90 + 0.20 * hit.color.g);
            vec3 tipCream = vec3(0.76, 0.82, 0.70);
            albA = mix(rootUmber, midSage, smoothstep(0.06, 0.56, t));
            albA = mix(albA, tipCream, smoothstep(0.76, 0.96, t) * 0.72);
            albA *= rings * (0.90 + 0.18 * cell);
            nA = safeNormalize(nA + hit.bitangent * ((cell - 0.5) * 0.08 * fadeA), nA);
            roughA = 0.42;
        } else if (matId == 5u) {
            // Fleshy carmine/magenta velvety columns (magnifica2.jpg) & pitch-dark recessed oral disc (uv.y >= 19.0).
            vec3 colTint = max(vec3(0.08), hit.color.rgb);
            if (hit.uv.y >= 19.0) {
                float radial = 0.72 + 0.28 * cos(hit.uv.x * 6.283185 * 30.0);
                albA = colTint * (0.035 * radial);
                roughA = 0.78;
            } else {
                float t = clamp(hit.uv.y - 18.0, 0.0, 1.0);
                float vFib = 0.86 + 0.18 * cos(hit.uv.x * 6.283185 * 28.0 + cgNoise(vec2(hit.uv.x * 10.0, t * 5.0)) * 2.4);
                float fold = 0.90 + 0.14 * cos(hit.uv.x * 6.283185 * 12.0 + t * 2.5);
                vec2 vVer = cgVoronoi(vec2(hit.uv.x * 46.0, t * 18.0));
                float verruca = smoothstep(0.32, 0.12, vVer.x) * smoothstep(0.54, 0.92, t);
                albA = colTint * mix(0.76, 1.18, smoothstep(0.04, 0.82, t)) * vFib * fold;
                albA = mix(albA, colTint * 0.58 + vec3(0.18, 0.03, 0.07), verruca * 0.38);
                float micro = cgNoise(vec2(hit.uv.x * 36.0, t * 24.0));
                nA = safeNormalize(nA + hit.bitangent * (((micro - 0.5) * 0.14 + verruca * 0.22) * fadeA), nA);
                roughA = 0.54;
            }
        } else if (matId == 6u) {
            // Emerald-Tip ampulla BTA (bta_bulb.jpg): smoky purple-brown -> dense pearly Voronoi stipple -> emerald Voronoi cobblestone.
            float t = clamp(hit.uv.y - 10.0, 0.0, 1.0);
            float u = hit.uv.x;
            float tipMask = smoothstep(0.66, 0.82, t);
            float bellyMask = smoothstep(0.16, 0.30, t) * (1.0 - smoothstep(0.66, 0.78, t));
            // Dense oval silvery-lavender Voronoi stipple spots across the ampulla belly.
            vec2 vSpot = cgVoronoi(vec2(u * 38.0, t * 62.0));
            float spot = smoothstep(0.39, 0.20, vSpot.x) * bellyMask;
            float pearlyHue = cgNoise(vec2(u * 12.0, t * 14.0));
            vec3 smokyBody = vec3(0.105, 0.062, 0.072) * (0.85 + 0.28 * cgNoise(vec2(u * 22.0, t * 18.0)));
            vec3 spotCol = mix(vec3(0.62, 0.58, 0.78), vec3(0.56, 0.78, 0.76), pearlyHue);
            vec3 ampulla = mix(smokyBody, spotCol, spot * 0.86);
            // Organic emerald polygonal cobblestone reticulation across neck & knob (soft translucent borders).
            vec2 vCob = cgVoronoi(vec2(u * 30.0, t * 44.0));
            float cellFill = smoothstep(0.025, 0.18, vCob.y);
            vec3 emeraldCob = mix(vec3(0.06, 0.19, 0.05), vec3(0.16, 0.70, 0.19), cellFill);
            vec3 colOut = mix(ampulla, emeraldCob, tipMask);
            float amberPore = smoothstep(0.970, 0.996, t);
            albA = mix(colOut, vec3(0.48, 0.26, 0.09), amberPore * 0.76);
            nA = safeNormalize(nA + hit.bitangent * ((spot * 0.12 + cellFill * tipMask * 0.16 - 0.08) * fadeA), nA);
            roughA = mix(0.38, 0.44, tipMask);
        } else if (matId == 7u) {
            // Rose-Crimson globe BTA (bta_red.jpg): velvety ruby-scarlet + soft dark-ruby Voronoi lace reticulation + dimple.
            float t = clamp(hit.uv.y - 10.0, 0.0, 1.0);
            float u = hit.uv.x;
            vec2 vLace = cgVoronoi(vec2(u * 40.0, t * 54.0));
            float laceCell = smoothstep(0.03, 0.20, vLace.y);
            vec3 baseDark = vec3(0.18, 0.010, 0.014);
            vec3 rubyBorder = vec3(0.36, 0.010, 0.012);
            vec3 scarletFill = vec3(0.84, 0.020, 0.022);
            vec3 globe = mix(rubyBorder, scarletFill, laceCell);
            float inflateMask = smoothstep(0.12, 0.56, t);
            float dimple = 1.0 - 0.65 * smoothstep(0.958, 0.998, t);
            albA = mix(baseDark, globe, inflateMask) * dimple;
            nA = safeNormalize(nA + hit.bitangent * ((laceCell - 0.5) * 0.14 * fadeA), nA);
            roughA = 0.46;
        } else if (matId == 8u) {
            // Golden-Olive striated BTA (bta1.jpg): honey-amber flesh + 56 feathered cream-ivory striations + rose apex nipple.
            float t = clamp(hit.uv.y - 10.0, 0.0, 1.0);
            float u = hit.uv.x;
            float wob = cgNoise(vec2(u * 14.0, t * 18.0)) * 1.8;
            float ribs = pow(0.5 + 0.5 * cos(u * 6.283185 * 56.0 + wob), 2.4);
            float feather = smoothstep(0.22, 0.72, cgNoise(vec2(u * 64.0, t * 90.0)));
            float stripeMask = smoothstep(0.20, 0.42, t) * (1.0 - smoothstep(0.84, 0.94, t));
            vec3 honey = vec3(0.27, 0.16, 0.055);
            vec3 ivory = vec3(0.86, 0.78, 0.58);
            vec3 body = mix(honey, ivory, ribs * (0.45 + 0.55 * feather) * stripeMask * 0.88);
            float roseTip = smoothstep(0.920, 0.992, t);
            albA = mix(body, vec3(0.86, 0.36, 0.56), roseTip * 0.92);
            nA = safeNormalize(nA + hit.bitangent * ((ribs - 0.5) * 0.12 * stripeMask * fadeA), nA);
            roughA = 0.40;
        } else if (matId == 9u) {
            // Anemonia viridis snakelocks (snakelocks.jpg): smoky olive-grey tapering shafts -> soft lavender-violet tips.
            float t = clamp(hit.uv.y - 12.0, 0.0, 1.0);
            float stria = cgNoise(vec2(20.0 * hit.uv.x, 18.0 * t));
            vec3 olive = mix(vec3(0.08, 0.095, 0.06), vec3(0.24, 0.29, 0.19), smoothstep(0.08, 0.68, t));
            vec3 lilac = vec3(0.50, 0.28, 0.62);
            albA = mix(olive, lilac, smoothstep(0.74, 0.96, t)) * (0.88 + 0.20 * stria);
            roughA = 0.40;
        } else if (matId == 10u) {
            // Stony corals (Acropora, Montipora, Porites): vertex-colored tint + crisp Voronoi corallite polyp cups.
            vec3 cTint = max(vec3(0.06), hit.color.rgb);
            vec2 q = vec2(hit.pos.x - 48.0, hit.pos.z) * 48.0 + hit.pos.y * 42.0;
            vec2 vCup = cgVoronoi(q);
            float cupPit = smoothstep(0.10, 0.42, vCup.x);
            float rimHi = smoothstep(0.14, 0.03, vCup.y);
            albA = cTint * (0.58 + 0.46 * cupPit) + vec3(0.12, 0.11, 0.08) * rimHi * 0.5;
            nA = safeNormalize(nA + vec3(vCup.x - 0.35, vCup.y - 0.22, cupPit - 0.5) * (0.48 * fadeA), nA);
            roughA = 0.78;
        } else if (matId == 11u) {
            // Calcareous ivory reef sand with crushed-shell dark mineral speckles.
            vec2 q = vec2(hit.pos.x - 48.0, hit.pos.z) * 62.0;
            float g1 = cgNoise(q * 2.2);
            float g2 = cgNoise(q * 5.8 + vec2(4.7, 9.3));
            float darkSpeck = smoothstep(0.78, 0.92, g2);
            albA = mix(vec3(0.32, 0.29, 0.22), vec3(0.54, 0.49, 0.38), g1);
            albA = mix(albA, vec3(0.11, 0.10, 0.08), darkSpeck * 0.62);
            nA = safeNormalize(nA + vec3(g1 - 0.5, 0.2, g2 - 0.5) * (0.34 * fadeA), nA);
            roughA = 0.94;
        }

        // Subtle translucent grazing backlit tissue scatter on soft marine anemones (mat 3..9).
        if (matId >= 3u && matId <= 9u) {
            float rimSSS = pow(1.0 - max(0.0, dot(nA, V)), 2.4);
            float topMask = smoothstep(-0.35, 0.75, nA.y);
            emA += albA * (rimSSS * (0.45 + 0.55 * topMask) * 0.042 * bioScale);
        }

        // Physical Beer-Lambert spectral water absorption: preserves warm reds close to strobes, cools distant reef to cyan/cobalt.
        float dWater = max(0.0, hit.t - 0.65);
        vec3 waterTrans = exp(-vec3(0.32, 0.095, 0.048) * dWater);
        albA *= waterTrans;

        // Subtle crisp sunlit aqua-white optical caustics across upward-facing sunlit shallow surfaces.
        float cStr = (matId == 2u || matId == 11u) ? 0.16 : 0.04;
        emA += cgSurfaceCaustics(hit.pos, nA, sunDirA, uSettings.time) * (cStr * bioScale) * waterTrans;

        // Subtle underwater distance ocean backscatter veiling blending receding reef drop-off walls seamlessly into HDRI water.
        float backScatter = 1.0 - exp(-0.14 * max(0.0, hit.t - 1.5));
        emA += vec3(0.008, 0.068, 0.165) * (backScatter * bioScale * 0.18);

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
