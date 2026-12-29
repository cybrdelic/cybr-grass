// Daylight inspection and multi-bounce thin-leaf transport for the closed grass study.
float fieldSample(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint p = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float((p >> 22u) ^ p) * 2.3283064e-10;
}

vec3 fieldHemisphere(vec3 n, inout uint st) {
    float a = fieldSample(st) * 6.2831853;
    float t = fieldSample(st);
    vec3 r = normalize(cross(n, abs(n.y) > .93 ? vec3(1, 0, 0) : vec3(0, 1, 0)));
    return sqrt(1. - t) * n + sqrt(t) * (r * cos(a) + cross(n, r) * sin(a));
}

float clearing(vec3 p, vec3 sun) {
    vec2 x = p.xz - vec2(48., 0.) - p.y * sun.xz / sun.y;
    float leaf = .55 * cellNoise(x * .94 + 3.6) + .29 * cellNoise(x * 2.1 - 7.2) + .16 * cellNoise(x * 5.7);
    return .18 + .82 * smoothstep(.287, .562, leaf);
}

vec3 fieldLight(HitSurface h, vec3 V, vec3 sun, bool clay, bool indirect, vec2 samplePair, inout uint st) {
    vec3 Lo = vec3(0.), weight = vec3(1.);
    for (int bounce = 0; bounce < (indirect ? 3 : 1); bounce++) {
        if (!h.hit) {
            Lo += weight * vec3(.68, .79, .91);
            break;
        }
        bool leaf = h.materialId != 2u && !clay;
        vec3 n = h.normal;
        vec3 alb = clay ? vec3(.39) : bladePaint(h);
        if (h.materialId == 2u && !clay) {
            vec2 q = vec2(h.pos.x - 48., h.pos.z) * 1000. + h.pos.y * 537.;
            float aggregate = cellNoise(q * 1.71);
            float gravel = cellNoise(q * .45 + aggregate * .34);
            float fleck = smoothstep(.71, .95, gravel * .67 + aggregate * .33);
            alb *= .26 + aggregate * .81 + .46 * gravel;
            alb += fleck * vec3(.109, .078, .041);
            n = normalize(n + vec3(aggregate - .5, 0., cellNoise(q * 1.7 + 9.) - .5) * .81);
        }
        bool petal = leaf && h.uv.y >= 4. && h.uv.y <= 5. && uCam.forward.w > 21.85 && uCam.forward.w < 21.92;
        if (h.uv.y >= 14. && h.uv.y < 18. && !clay) {
            float u = h.uv.x, s = mod(h.uv.y, 2.);
            float id = dot(h.color.rgb, vec3(13., 3., 1.));
            float fiber = cellNoise(vec2(37. * u + s * .34, 3. * s + id));
            float mark = cellNoise(vec2(13. * u + id, 34. * s));
            float edge = smoothstep(.37, .5, abs(u - .5));
            float wilt = smoothstep(.58, 1., s + .24 * edge) * smoothstep(.54, .93, mark) * smoothstep(.044, .13, alb.g);
            alb = mix(alb, vec3(.29, .157, .044), wilt * .61);
            alb *= .88 + .21 * fiber + .12 * edge;
            n = normalize(n + h.bitangent * ((fiber - .5) * .18 + .028 * sin(82. * u)));
        }
        if (petal) {
            float x = cos(h.uv.x * 6.283 + .08), y = h.uv.y - 4.;
            float bundles = cellNoise(vec2(24. * x, 4. * y));
            float fleck = cellNoise(vec2(117. * x, 196. * y));
            float vein = pow(.5 + .5 * cos(36. * x + 1.7 * y + bundles), 6.);
            alb *= .67 + .10 * vein + .15 * bundles + .13 * fleck;
            n = normalize(n + .125 * (bundles - .5) * h.bitangent);
        }
        float ls = dot(n, sun);
        float back = leaf && ls < 0. ? 1. : 0.;
        vec3 start = h.pos + n * mix(.00038, -.0022, back);
        float visible = meadowOpen(start, sun, 7.);
        vec3 L = vec3(2.76, 2.49, 2.10) * visible * clearing(h.pos, sun);
        vec3 H = normalize(V + sun);
        float sheen = pow(max(0., 1. - abs(dot(V, n))), 3.);
        float wax = leaf ? exp(-94. * pow(abs(dot(H, h.tangent)), 2.) - 15. * pow(abs(dot(H, h.bitangent)), 2.)) * max(0., dot(n, H)) : 0.;
        vec3 tx = vec3(1.08, 1.14, .59) * back * (max(0., -ls) + .34 * pow(max(0., dot(-V, sun)), 6.));
        if (petal) {
            tx = vec3(1., .935, .73) * .51 * back * max(0., -ls);
            wax *= .14;
        }
        Lo += weight * L * (alb * (max(ls, 0.) + tx) + wax * (.087 + .24 * sheen));
        if (!indirect) {
            float sky = .5 + .5 * n.y;
            vec3 tangent = normalize(cross(n, abs(n.y) > .93 ? vec3(1, 0, 0) : vec3(0, 1, 0)));
            float a = samplePair.x * 6.2831853;
            vec3 ambientDir = sqrt(1. - samplePair.y) * n + sqrt(samplePair.y) * (tangent * cos(a) + cross(n, tangent) * sin(a));
            HitSurface nearLeaf = traceRayQueryIndirect(h.pos + n * .00047, ambientDir, .00044, 1.8, 255u, true);
            vec3 ambient = vec3(.68, .798, .93) * (.81 + .28 * ambientDir.y);
            if (nearLeaf.hit) {
                vec3 leafN = nearLeaf.normal;
                float angle = dot(leafN, sun);
                float light = meadowOpen(nearLeaf.pos + leafN * (angle > 0. ? .00046 : -.0022), sun, 6.);
                float escape = 1. - exp(-nearLeaf.t * 12.);
                vec3 diffuse = nearLeaf.color.rgb * (.36 + light * vec3(2.41, 2.11, 1.64) * abs(angle) * (angle < 0. ? .55 : 1.));
                ambient = vec3(.054, .062, .038) + vec3(.14, .165, .159) * escape + min(vec3(.71), diffuse) * .83;
            }
            Lo += weight * (alb * ambient * (.58 + .42 * sky) + (leaf ? .017 * sheen : 0.));
            break;
        }
        bool through = leaf && fieldSample(st) < .28;
        vec3 D = fieldHemisphere(through ? -n : n, st);
        weight *= alb * (leaf ? (through ? vec3(.94, 1.32, .61) : vec3(1.389)) : vec3(1.));
        h = traceRayQueryIndirect(h.pos + n * (through ? -.0022 : .0004), D, .00043, 7., 255u, true);
        V = -D;
    }
    return Lo;
}

void botanyResolve(ivec2 px) {
    vec2 sz = vec2(uSettings.width, uSettings.height);
    float mode = uCam.forward.w;
    bool reference = mode < 21.4;
    bool clay = abs(mode - 21.5) < .01;
    bool preview = mode > 21.7 && mode <= 21.78;
    bool movie = abs(mode - 21.4375) < .001;
    int count = reference ? 8 : preview ? 1 : clay ? 8 : movie ? 32 : 5;
    vec3 L = normalize(mode > 21.1 && mode < 21.4 ? vec3(.59, .92, .38) : vec3(-.68, .65, -.54));
    vec3 total = vec3(0.);
    uint st = (uint(px.x) + uint(px.y) * 65537u) ^ ((reference ? uSettings.frameIndex + 1u : 1u) * 1664525u);
    float phase = fieldSample(st);
    for (int j = 0; j < count; j++) {
        vec2 sub = reference ? vec2(fieldSample(st), fieldSample(st)) - .5
                             : preview ? vec2(0.)
                                       : fract(vec2(.75487767, .56984029) * (float(j) - floor(.5 * float(count))) + .5) - .5;
        vec4 eye = uCam.invProj * vec4((vec2(px) + .5 + sub) * 2. / sz - 1., 1., 1.);
        vec3 rd = normalize(mat3(uCam.invView) * eye.xyz);
        float phi = float(j) * 2.3999632 + phase * 6.2831853;
        vec2 lens = vec2(cos(phi), sin(phi)) * sqrt((float(j) + .5) / float(count));
        vec3 dv = mat3(uCam.invView) * vec3(lens * (preview || clay ? 0. : reference ? .024 : movie ? .018 : .012), 0.);
        float focus = uCam.right.w / max(.1, dot(rd, normalize(uCam.forward.xyz)));
        rd = normalize(rd * focus - dv);
        HitSurface h = traceRayQueryIndirect(uCam.position.xyz + dv, rd, .004, 24., 255u, true);
        vec3 sun = normalize(L + .005 * vec3(lens, -lens.x));
        vec2 pair = fract(vec2(phase + .618034 * float(j), float(j * 7) / float(count) + fieldSample(st)));
        total += fieldLight(h, -rd, sun, clay, reference, pair, st);
    }
    imageStore(uRawRadiance, px, vec4(total / float(count), .31));
    imageStore(uSpecRaw, px, vec4(0.));
}
