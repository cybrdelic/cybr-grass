// Closed perimeter, continuous collar and wrapped sheath. All lengths in mm.
// Each 72-vertex dispatch page maps to part of a longitudinal chart.
float btaRadius(float u, float morph) {
    float bulbPos = mix(.84, .56, morph);
    float bulbSigma = mix(.28, .155, morph);
    float bulb = exp(-pow((u - bulbPos) / bulbSigma, 2.));
    float neck = morph * exp(-pow((u - .80) / .072, 2.));
    float knob = morph * exp(-pow((u - 1.0) / .098, 2.));
    return mix(.54, .50, u) + 1.16 * bulb - .36 * neck + .42 * knob;
}

void shootSurface(uint i, uint local, Stalk b) {
    int pageCode = int(b.root.w + .5), pages = pageCode / 100;
    int width = pages == 1 ? 8 : pages == 2 ? 12 : pages == 6 ? 18 : pages == 15 ? 30 : 54;
    int rows = pages * 72 / width;
    int v = (pageCode % 100) * 72 + int(local);
    int idx = v % width, halfN = width / 2;
    float t = float(v / width) / float(rows - 1);
    float skin = idx < halfN ? 1. : -1.;
    float x = float(idx < halfN ? idx : width - 1 - idx) / float(halfN - 1);
    float u = x * 2. - 1.;
    float a = abs(u);
    int species = int(b.root.z + .5);
    float az = b.pressure.x, twist = b.pressure.z, seed = b.pressure.w;
    float w = b.root.y, age = b.habit.w;
    float collar = .33 - .19 * age;
    bool dead = species == 3;
    bool ear = species == 5;
    bool shaft = species == 4;
    bool magnifica = species == 6;
    bool bubbletip = species == 7;
    bool snakelocks = species == 8;
    bool cyber = species == 9;
    bool windRibbon = species == 10;
    bool velvetPile = species == 11;
    bool microCilium = species == 12;
    float splitT = (magnifica ? float(rows - 7) : (cyber || velvetPile || microCilium) ? float(rows - 3) : windRibbon ? float(rows - 2) : float(rows - 6)) / float(rows - 1);
    float seam = (floor(seed * 19.) - 9.) / 21.;
    float crack = exp(-pow(abs((u - seam) * float(halfN - 1) * .54), 2.));
    float damaged = step(.54, age) * step(.5, seed);
    float split = damaged * (.12 * crack + .042 * (1. + sin(u * 9. + seed * 14.)));
    float along = t - split * pow(t, 4.);
    if (ear) along = age;
    if (shaft) along = t;
    if (magnifica || bubbletip || snakelocks || cyber || windRibbon || velvetPile || microCilium) along = min(1., t / splitT);

    uint offset = uint(b.root.x + .5);
    RodPoints rods = RodPoints(pc.frameAddr);
    bool pressed = b.pressure.y == -1002.;
    vec4 effect = pressed ? rods.p[530000u + offset / 12u] : vec4(0.);
    float pressure = effect.x;

    float q = 11. * along;
    uint k = uint(min(10., floor(q)));
    uint j = k + offset;
    vec4 p0 = rods.p[j], p1 = rods.p[j + 1u];
    vec4 d0 = k == 0u ? p1 - p0 : .5 * (p1 - rods.p[j - 1u]);
    vec4 d1 = k == 10u ? p1 - p0 : .5 * (rods.p[j + 2u] - p0);
    float r = q - float(k), s = 1. - r;
    vec4 origin = mix(p0, p1, r * r * (3. - 2. * r)) + r * s * (s * d0 - r * d1);
    vec3 axis = normalize((p1.xyz - p0.xyz) * 6. * r * s + d0.xyz * s * (1. - 3. * r) + d1.xyz * r * (3. * r - 2.));
    vec3 radial = vec3(cos(az), 0, sin(az));
    vec3 side = vec3(-sin(az), 0, cos(az));
    if (cyber || windRibbon || velvetPile || microCilium) {
        // Temporally stable, singularity-free frame anchored to static per-fiber reference (az, twist) & root tangent.
        vec3 axis0 = normalize(rods.p[offset + 1u].xyz - rods.p[offset].xyz);
        float rt = clamp(twist, -0.999, 0.999);
        float rh = sqrt(max(0., 1. - rt * rt));
        vec3 refVec = vec3(rh * cos(az), rt, rh * sin(az));
        if (abs(dot(refVec, axis0)) > 0.92) refVec = (abs(axis0.y) < 0.9) ? vec3(0., 1., 0.) : vec3(1., 0., 0.);
        vec3 side0 = normalize(cross(refVec, axis0));
        vec3 vrot0 = cross(axis0, axis);
        float c0 = dot(axis0, axis);
        side = normalize(side0 + cross(vrot0, side0) + cross(vrot0, cross(vrot0, side0)) / max(1e-4, 1. + c0));
    } else {
        // Parallel-transport the basal width around the bending axis.
        vec3 vrot = cross(vec3(0., 1., 0.), axis);
        side = normalize(side + cross(vrot, side) + cross(vrot, cross(vrot, side)) / max(.00001, 1. + axis.y));
    }
    if (pressure > .0001) {
        vec3 acrossMat = cross(axis, vec3(0, 1, 0));
        vec3 other = cross(axis, side);
        float roll = pressure * 1.14 * dot(side, acrossMat) * dot(other, acrossMat);
        side = normalize(side * cos(roll) + other * sin(roll));
    }
    vec3 face = normalize(cross(side, axis));
    vec3 p = origin.xyz, N = face;
    vec3 albedo = b.habit.rgb;
    float emitAmp = 0.0;
    float y = t;

    if (ear || shaft || magnifica || bubbletip || snakelocks || cyber || windRibbon || velvetPile || microCilium) {
        float angle = float(idx) * 6.2831853 / float(width);
        vec3 radDir = cos(angle) * side + sin(angle) * face;
        if (windRibbon) {
            // Suspended flat anodized aluminum / champagne-gold metallic ribbon with torsional twist (origin.w).
            float capU = clamp((t - splitT) / max(1e-4, 1. - splitT), 0., 1.);
            float twAng = origin.w;
            vec3 rSide = cos(twAng) * side + sin(twAng) * face;
            vec3 rFace = cos(twAng) * face - sin(twAng) * side;
            float ca = cos(angle), sa = sin(angle);
            float capScale = mix(1.0, 0.04, capU);
            float rw = w * capScale;
            float rt = w * 0.12 * capScale;
            p += rSide * (rw * ca) + rFace * (rt * sa);
            vec3 surfN = normalize(rSide * (0.12 * ca) + rFace * sa);
            N = (capU < 0.001) ? surfN : normalize(mix(surfN, axis, capU));
            albedo = mix(vec3(0.82, 0.84, 0.87), vec3(0.94, 0.80, 0.56), smoothstep(0.18, 0.82, seed));
            emitAmp = 0.0;
            x = float(idx) / float(width);
            y = 24.0 + t;
        } else if (velvetPile) {
            // Tapered obsidian velvet micro-pile fiber; origin.w encodes lodging crush mask [0..1] (zero emission).
            float capU = clamp((t - splitT) / max(1e-4, 1. - splitT), 0., 1.);
            float crush = clamp(origin.w, 0.0, 1.0);
            float wPile = w * (1.0 - 0.65 * along) * mix(1.0, 0.04, capU);
            p += radDir * wPile + axis * (wPile * 0.18 * capU);
            N = (capU < 0.001) ? radDir : normalize(mix(radDir, axis, capU));
            albedo = mix(vec3(0.014, 0.017, 0.024), vec3(0.16, 0.20, 0.27), crush * (0.55 + 0.45 * along));
            emitAmp = crush;
            x = float(idx) / float(width);
            y = 26.0 + t;
        } else if (microCilium) {
            // Slender translucent sapphire micro-cilium with hemispherical dome; origin.w stores crest weight.
            float thetaCap = clamp((t - splitT) / max(1e-4, 1. - splitT), 0., 1.) * 1.5707963;
            float wShaft = w * (1.0 - 0.42 * pow(along, 1.4));
            float wRad = wShaft * max(0.02, cos(thetaCap));
            N = normalize(radDir * cos(thetaCap) + axis * sin(thetaCap));
            p += radDir * wRad + axis * (wShaft * sin(thetaCap));
            albedo = mix(vec3(0.28, 0.44, 0.74), vec3(0.76, 0.88, 1.00), smoothstep(0.15, 0.95, along) * (0.65 + 0.35 * seed));
            emitAmp = clamp(origin.w, 0.0, 1.5);
            x = float(idx) / float(width);
            y = 28.0 + t;
        } else if (cyber) {
            // Precision cleaved smoked-quartz optical fiber with micro-beveled end-face & physical coupling variance.
            float capU = clamp((t - splitT) / max(1e-4, 1. - splitT), 0., 1.);
            float collarRing = (age > 0.5) ? (0.28 * exp(-pow((along - 0.85) / 0.035, 2.))) : 0.0;
            float wShaft = w * (1.0 - 0.08 * along + collarRing);
            // Flat cleaved facet with a crisp 45-deg optical micro-bevel catching specular glints
            float wRad = wShaft * mix(1.0, (capU < 0.55) ? mix(1.0, 0.84, capU / 0.55) : mix(0.84, 0.03, (capU - 0.55) / 0.45), step(0.001, capU));
            float axOff = wShaft * 0.16 * smoothstep(0.0, 0.55, capU);
            N = (capU < 0.001) ? radDir : ((capU < 0.55) ? normalize(mix(radDir, normalize(0.72 * radDir + 0.70 * axis), capU / 0.55)) : normalize(mix(normalize(0.72 * radDir + 0.70 * axis), axis, (capU - 0.55) / 0.45)));
            p += radDir * wRad + axis * axOff;
            float pulseS = origin.w;
            float pulseMag = abs(pulseS);
            float coupling = (seed < 0.08) ? 0.12 : ((seed > 0.94) ? 1.38 : (0.68 + 0.48 * seed));
            float tipZone = smoothstep(splitT - 0.04, splitT + 0.02, t);
            float shaftGlow = smoothstep(0.08, 0.92, along) * smoothstep(0.22, 1.0, pulseMag) * 0.14 * coupling;
            float pilotTip = (0.14 + 0.12 * seed) * tipZone * coupling;
            float tipFlash = tipZone * (1.78 * pulseMag * coupling);
            emitAmp = clamp(pilotTip + shaftGlow + tipFlash, 0.0, 2.45);
            float kShift = fract(seed * 7.31);
            vec3 warmLo = mix(vec3(1.00, 0.32, 0.04), vec3(1.00, 0.58, 0.16), kShift);
            vec3 warmHi = mix(vec3(1.00, 0.84, 0.48), vec3(1.00, 0.95, 0.82), kShift);
            vec3 coolLo = mix(vec3(0.04, 0.48, 1.00), vec3(0.12, 0.82, 1.00), kShift);
            vec3 coolHi = mix(vec3(0.68, 0.93, 1.00), vec3(0.90, 0.98, 1.00), kShift);
            vec3 warmC = mix(warmLo, warmHi, clamp(tipZone * pulseMag, 0.0, 1.0));
            vec3 coolC = mix(coolLo, coolHi, clamp(tipZone * pulseMag, 0.0, 1.0));
            vec3 pilotC = mix(vec3(1.00, 0.72, 0.38), vec3(0.32, 0.78, 1.00), smoothstep(0.35, 0.65, seed));
            float activeW = smoothstep(0.04, 0.26, pulseMag);
            albedo = mix(pilotC, (pulseS >= 0.0) ? warmC : coolC, activeW);
            x = float(idx) / float(width);
            y = 20.0 + t;
        } else if (magnifica) {
            // H. magnifica soft fleshy finger tentacle with contraction rings, tip fullness & 1:1 hemispherical dome.
            float thetaCap = clamp((t - splitT) / (1. - splitT), 0., 1.) * 1.5707963;
            float fleshRings = 1. + .026 * sin(along * 46. + seed * 31.);
            float wShaft = w * (1. + .10 * smoothstep(.55, 1., along)) * fleshRings;
            float wRad = wShaft * max(.02, cos(thetaCap));
            N = normalize(radDir * cos(thetaCap) + axis * sin(thetaCap));
            p += radDir * wRad + axis * (wShaft * sin(thetaCap));
            x = float(idx) / float(width);
            y = 8. + t;
        } else if (bubbletip) {
            // E. quadricolor ampulla/bottle (morph~1) or plump globe (morph~0.15..0.26) with organic lumpiness & 1:1 spherical dome.
            float morph = clamp(age, 0., 1.);
            float lump = 1. + .022 * sin(along * 34. + seed * 23.);
            float rBase = max(.32, btaRadius(along, morph)) * lump;
            float drdu = (btaRadius(min(1., along + .015), morph) - btaRadius(max(0., along - .015), morph)) / .03;
            float thetaCap = clamp((t - splitT) / (1. - splitT), 0., 1.) * 1.5707963;
            float wEnd = w * rBase;
            float wRad = wEnd * max(.02, cos(thetaCap));
            vec3 bodyN = normalize(radDir - clamp(drdu * .06, -.65, .65) * axis);
            vec3 capN = normalize(radDir * cos(thetaCap) + axis * sin(thetaCap));
            N = normalize(mix(bodyN, capN, smoothstep(splitT - .02, splitT + .02, t)));
            p += radDir * wRad + axis * (wEnd * sin(thetaCap));
            x = float(idx) / float(width);
            y = 10. + t;
        } else if (snakelocks) {
            // Anemonia viridis sinuous tapering tentacle with 1:1 hemispherical dome.
            float thetaCap = clamp((t - splitT) / (1. - splitT), 0., 1.) * 1.5707963;
            float wEnd = w * (1. - .52 * along);
            float wRad = wEnd * max(.02, cos(thetaCap));
            N = normalize(radDir * cos(thetaCap) + axis * sin(thetaCap));
            p += radDir * wRad + axis * (wEnd * sin(thetaCap));
            x = float(idx) / float(width);
            y = 12. + t;
        } else {
            if (ear) {
                vec3 L = normalize(axis + radial * (.29 + .42 * t + .16 * seed));
                p += twist * t * L;
                axis = L;
                side = normalize(side - dot(side, L) * L);
                face = cross(side, L);
                w *= max(.013, .51 * (1. - t) + sin(3.14159 * pow(t, .58)) * .87);
                albedo = mix(albedo, vec3(.394, .266, .073), .46 * t + .32 * seed);
            } else {
                w *= 1. - .71 * t;
            }
            N = normalize(cos(angle) * side + sin(angle) * face);
            p += w * (ear ? .88 + .12 * cos(3. * angle) : 1.) * N;
            y += ear ? 6. : 4.;
        }
    } else {
        float freeLeaf = dead ? 1. : smoothstep(collar - .06, collar + .11, t);
        float distanceUp = dead ? t : clamp((t - collar) / (1. - collar), 0., 1.);
        float tilt = origin.w + twist * distanceUp * (.39 + .61 * distanceUp);
        tilt = mix(tilt, .24 * sin(t * 7. + seed * 77.), pressure);
        tilt += freeLeaf * (.097 * sin(seed * 67. + t * 9.) + .039 * sin(26. * t + twist));
        if (dead) tilt += .64 * sin(12. * t + seed * 6.28);
        vec3 R = side * cos(tilt) + face * sin(tilt);
        vec3 B = face * cos(tilt) - side * sin(tilt);
        float fade = 1. - pow(distanceUp, 2.08 + seed * 2.24);
        float lip = exp(-abs(t - collar) * 52.);
        float drought = sin(.023 * rods.p[offset].x + .041 * rods.p[offset].z + .6 * sin(.052 * rods.p[offset].x));
        float taper = mix(.61, 1.03, smoothstep(.12, .86, seed));
        float blade = w * taper * (.9 + .1 * sin(5. * t + twist)) * (.009 + .991 * fade);
        float mottled = sin(51. * t + seed * 129. + 5. * sign(u));
        blade *= 1. - (.03 + .16 * age * age) * pow(max(.0, mottled), 5.) * freeLeaf;
        blade *= 1. + freeLeaf * (.071 * u * sin(9. * t + seed * 61.) - .068 * drought + .077 * sin(t * 8. + seed * 712.));
        float angular = species == 1 ? 1.29 : species == 2 ? .78 : .47;
        float curl = angular * (1. - .39 * age) * (.77 + .31 * sin(seed * 17. + t * 5.)) + .61 * (1. - freeLeaf);
        curl *= 1. + freeLeaf * (.215 * drought + .119 * sin(11. * t + seed * 71.) - .41 * pressure);
        float phi = species == 2 ? 1.28 : species == 1 ? .84 : .48;
        float d = 1. - .48 * a;
        float rib = exp(-a * 17.);
        float thick = (species == 1 ? .057 : .083) * d * (1. + 1.05 * rib) * (.19 + .81 * fade);
        float groove = sin(21.991 * u);
        float z = blade * (curl * (sqrt(.004 + u * u) - .061) + .071 * phi * u * u + .013 * groove);
        float slope = curl * u / sqrt(.004 + u * u) + .142 * phi * u + .096 * cos(21.991 * u);
        vec3 norm = normalize(B - slope * R);
        vec3 top = R * (u * blade) + B * z + norm * (skin * thick);
        float arc = 2.76 + .22 * sin(2.4 * seed) - .29 * t;
        float radius = (.205 + .527 * age) * (.76 + .34 * w);
        vec3 wrap = R * sin(u * arc) - B * cos(u * arc);
        vec3 sheath = (radius - skin * .052 + lip * .16) * wrap;
        sheath += axis * lip * (.13 + .83 * pow(a, 4.));
        p += mix(sheath, top, freeLeaf);
        N = normalize(mix(-wrap, norm, freeLeaf) * skin);
        if (idx == 0 || idx == halfN - 1 || idx == width - 1 || idx == halfN) N = normalize(N + .6 * sign(u) * R);
        float senescence = smoothstep(.91, 1.17, age + .22 * t + .084 * sin(seed * 584.) + .061 * u);
        if (dead) senescence = 1.;
        vec3 straw = mix(vec3(.122, .073, .026), vec3(.424, .286, .103), seed);
        vec3 base = mix(vec3(.20, .198, .074), vec3(.055, .127, .024), .15 + .84 * seed);
        base = mix(base, vec3(.32, .127, .067), .68 * smoothstep(.62, .94, age));
        albedo = mix(base, albedo, freeLeaf);
        senescence = max(senescence, smoothstep(.8, 1.23, t + .13 * drought + .24 * age + .091 * sin(seed * 355.)) * .71);
        albedo = mix(albedo, straw, senescence);
        albedo *= mix(vec3(.92, 1.025, 1.07), vec3(1.23, .968, .88), .5 + .5 * drought);
        albedo *= .81 + .19 * freeLeaf + .28 * rib + .21 * lip + .05 * skin;
        y += skin > 0. ? 14. : 16.;
    }

    if (pressed) {
        float exposure = min(1., pressure * (.28 + .54 * abs(N.y)) * (.78 + .16 * skin) * (.86 + .44 * seed));
        vec3 wax = mix(vec3(.237, .269, .079), vec3(.379, .288, .104), smoothstep(.17, .81, seed * age));
        albedo = mix(albedo, wax * (.71 + .33 * t), exposure);
    }

    VertexGPU leaf;
    leaf.position = vec3(48., 0., 0.) + .008 * p;
    leaf.normal = N;
    leaf.tangent = vec4(axis, 1.);
    leaf.u = x;
    leaf.v = y;
    leaf.color = (cyber || windRibbon || velvetPile || microCilium) ? vec4(albedo, emitAmp) : vec4(albedo, seed);
    pc.dst.v[i] = leaf;
}
