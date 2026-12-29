// Analytic daylight ray shading for the one-metre meadow study (linear space).
float meadowOpen(vec3 p, vec3 dir, float limit) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 255u, p, .00043, dir, limit);
    rayQueryProceedEXT(query);
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1. : 0.;
}

vec3 bladePaint(HitSurface h) {
    vec3 a = h.color.rgb;
    if (h.materialId == 2u) {
        vec2 p = h.pos.xz + .34 * h.pos.y;
        return a * (.76 + .43 * cellNoise(p * 151.) + .12 * cellNoise(p * 411.));
    }
    float u = h.uv.x, v = h.uv.y;
    float d = abs(u - .5);
    float s = fract(v * .5) * 2.;
    float rib = exp(-69. * d);
    if ((v > 1.5 && v < 3.5) || (v > 9.5 && v < 11.5)) {
        float lateral = abs(fract(8. * (s - .45 * d + .31 * d * d)) - .5);
        float gene = clamp((a.g - .087) * 9., 0., 1.);
        float fleck = cellNoise(h.uv * vec2(32., 47.));
        float band = 1. - smoothstep(.008, .118, abs(s - .76 + .21 * gene + .38 * d + .063 * fleck));
        if (v < 3.5) a = mix(a, vec3(.242, .312, .153), band * .39 * gene);
        a *= .82 + rib * .78 + .35 * exp(-24. * lateral) + .20 * fleck + .1 * cellNoise(h.uv * vec2(8., 6.));
    } else if (v < 1.5 || v > 11.5) {
        float fiber = cellNoise(vec2(u * 28., v * 3.5));
        float tip = smoothstep(.84, 1., s);
        float freckle = cellNoise(h.uv * vec2(13., 66.));
        a = mix(a, vec3(.274, .157, .04), .45 * smoothstep(.78, .97, freckle) * tip * smoothstep(.05, .12, a.g));
        a *= .81 + .32 * fiber + .08 * sin(114. * u + .48 * fiber) + .52 * rib + .24 * smoothstep(.46, .5, d);
    } else if (v > 3.5 && v < 5.5) {
        a *= .91 + .09 * cos(19. * u);
    }
    return a;
}

vec3 daylightRay(HitSurface h, vec3 V, vec3 L, vec3 sky) {
    bool leaf = h.materialId != 2u;
    vec3 N = h.normal;
    vec3 a = bladePaint(h);
    vec3 p = h.pos;
    float dotL = dot(N, L);
    float facing = clamp(dot(N, V), 0., 1.);
    float sun = meadowOpen(p, L, 7.6);
    vec3 irr = vec3(1.0, .85, .682) * sun;
    float back = max(0., -dotL);
    float front = max(0., dotL);
    vec3 direct = irr * (leaf ? 2.42 : 2.04) * front;
    float forward = pow(max(0., dot(-V, L)), 9.);
    if (leaf) direct += irr * vec3(3.65, 3.53, 1.96) * (.076 + .92 * back + forward * .66);
    HitSurface nearHit = traceRayQueryIndirect(p, sky, .00055, 1.77, 255u, true);
    vec3 ambient = vec3(.63, .78, .94);
    if (nearHit.hit) {
        float b = meadowOpen(nearHit.pos, L, 6.7);
        vec3 incoming = vec3(.46, .53, .61) + vec3(2.85, 2.36, 1.72) * b * abs(dot(nearHit.normal, L));
        ambient = mix(vec3(.13, .154, .14) + nearHit.color.rgb * incoming, ambient, .6 * smoothstep(.0, 1.69, nearHit.t));
    }
    vec3 lit = a * (direct + ambient * (leaf ? .54 + .58 * abs(dot(N, sky)) : .33 + .86 * max(0., dot(N, sky))));
    bool lowSun = abs(uCam.forward.w - 20.5625) < .001;
    bool spring = abs(uCam.forward.w - 20.625) < .001;
    bool dusk = abs(uCam.forward.w - 20.6875) < .001;
    if (lowSun || spring || dusk) {
        vec3 key = lowSun ? vec3(1.57, 1.09, .59) : spring ? vec3(1.14, 1.025, .91) : vec3(.34, .267, .193);
        vec3 skylight = lowSun ? vec3(.61, .62, .52) : spring ? vec3(.67, .75, .76) : vec3(.32, .29, .25);
        lit = a * (key * direct + ambient * skylight * (leaf ? .52 + .67 * abs(dot(N, sky)) : .28 + .72 * max(.0, dot(N, sky))));
        if (leaf) {
            float wax = pow(1. - facing, 2.2);
            lit += sun * key * (wax * .065 + forward * (.135 + .72 * wax)) * vec3(1., .76, .36);
        }
        irr *= key;
        ambient *= skylight;
    }
    if (leaf) {
        vec3 H = normalize(V + L);
        float grazing = pow(1. - facing, 3.);
        float line = dot(h.tangent, H), side = dot(h.bitangent, H);
        float lobe = exp(-line * line * 94. - side * side * 11.);
        float refl = max(0., dot(N, H));
        lit += irr * (.62 * lobe * refl + .031 * grazing + .012 * forward);
        lit += ambient * (.005 + .052 * grazing);
    }
    return lit;
}

void underfootResolve(ivec2 px) {
    vec2 sz = vec2(uSettings.width, uSettings.height);
    float mode = uCam.forward.w;
    bool clay = abs(mode - 20.5) < .01;
    bool quick = abs(mode - 20.75) < .01;
    int samples = quick ? 1 : clay ? 3 : 5;
    bool cinema = mode > 20.55 && mode < 20.70;
    vec3 L = mode > 20.1 && mode < 20.34 ? normalize(vec3(.74, .91, .28)) : normalize(vec3(-.57, .49, -.72));
    if (cinema) L = mode < 20.6 ? normalize(vec3(-.42, .29, -.88)) : mode < 20.65 ? normalize(vec3(.57, .57, -.81)) : normalize(vec3(-.85, .4, .34));

    if (abs(mode - 20.875) < .001) {
        vec4 pos = imageLoad(uGPosDepth, px);
        vec3 n = imageLoad(uNormalDepth, px).xyz;
        bool leaf = imageLoad(uGGeomNormal, px).w < .8;
        vec3 diff = vec3(.34, .43, .49);
        if (pos.w > 0.) {
            float nl = dot(n, L);
            float sun = meadowOpen(pos.xyz, L, 7.6);
            diff = vec3(.36, .435, .465) * (.61 + .87 * smoothstep(-.04, .78, pos.y));
            diff += vec3(2.43, 2.05, 1.68) * sun * max(.0, nl);
            if (leaf) diff += vec3(3.31, 2.86, 1.53) * sun * (.09 + .91 * max(.0, -nl));
        }
        imageStore(uRawRadiance, px, vec4(diff, .32));
        imageStore(uSpecRaw, px, vec4(0.));
        return;
    }

    vec3 total = vec3(0.);
    for (int j = 0; j < samples; j++) {
        vec2 delta = vec2[5](vec2(0.), vec2(-.21, .39), vec2(.21, -.39), vec2(.39, .21), vec2(-.39, -.21))[j];
        vec4 eye = uCam.invProj * vec4((vec2(px) + .5 + delta) * 2. / sz - 1., 1., 1.);
        vec3 rd = normalize(mat3(uCam.invView) * eye.xyz);
        HitSurface h = traceRayQueryIndirect(uCam.position.xyz, rd, .008, 22., 255u, true);
        if (!h.hit) { total += vec3(.41, .55, .64); continue; }
        float phi = float(j) * 2.39996 + .83;
        float y = (float(j) + .5) / float(samples);
        vec3 sky = vec3(cos(phi) * sqrt(1. - y * y), y, sin(phi) * sqrt(1. - y * y));
        vec3 sun = normalize(L + .026 * vec3(delta.x, delta.y, -delta.x));
        if (clay) {
            total += vec3(.053 + .13 * abs(dot(h.normal, sky)) + .24 * abs(dot(h.normal, L)) * meadowOpen(h.pos, sun, 6.));
        } else {
            vec3 surface = daylightRay(h, -rd, sun, sky);
            if (cinema) {
                float forward = pow(max(0., dot(rd, L)), 7.);
                vec3 haze = mode < 20.6 ? vec3(.55, .28, .083) : vec3(.42, .34, .206);
                float fog = 1. - exp(-max(0., h.t - uCam.right.w * .87) * .14);
                surface += haze * forward * (.22 * fog + .016);
            }
            total += surface;
        }
    }
    vec3 albedo = max(vec3(.002), imageLoad(uAlbedo, px).xyz);
    total /= float(samples);
    total = mix(vec3(dot(total, vec3(.24, .64, .12))), total, .83);
    imageStore(uRawRadiance, px, vec4(total / albedo, .32));
    imageStore(uSpecRaw, px, vec4(0.));
}
