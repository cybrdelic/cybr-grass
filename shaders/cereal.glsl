// Cereal culms, keeled ears, spikelets, and awns along solved 6-point rods.
// Rod coordinates are 1/16 scale; cross-section dimensions are metres.
#ifndef CYBR_GRASS_DAYBREAK
#define CYBR_GRASS_DAYBREAK 0
#endif

void cerealBlade(uint i, uint k, Stalk b) {
    int type = int(-b.pressure.y + .5), j = int(k);
    uint base = uint(b.pressure.z + .5) * 6u;
    float seed = b.habit.w, phase = b.habit.x, zone = b.pressure.w;
    float vigor = clamp(b.root.w * 16. / .74, .42, 1.18);
    float size = .64 + .36 * vigor;
    float ripe = clamp(.37 + .26 * sin(seed * 8.7 + phase) + .22 * zone, 0., 1.);
    vec3 green = mix(vec3(.025, .078, .023), vec3(.177, .25, .047), ripe);
    float tone = .95 + .18 * cos(phase * 4.65 + seed) + .063 * zone;
    vec2 soil = vec2(b.root.x - 3., b.root.z) * 16.;
    float ripeness = ripe;
    float habit = sin(phase * 16.91 + seed * 2.1);
#if CYBR_GRASS_DAYBREAK
    float band = .22 * sin(soil.x * 1.31 + .74 * sin(soil.y * 1.71) + soil.y * .89) + .09 * sin(soil.y * 4.5 - soil.x * .86);
    ripeness = clamp(.41 + .29 * zone + band + .22 * habit + .1 * sin(seed * 61.), 0., 1.);
    green = mix(vec3(.016, .084, .033), vec3(.148, .253, .043), smoothstep(.03, .72, ripeness));
    green = mix(green, vec3(.385, .232, .057), smoothstep(.68, 1., ripeness) * .76);
    tone *= .86 + .25 * abs(habit) + .09 * cos(phase * 41.);
#endif
    bool coarse = type == 2 || type == 3;
    bool stalk = type == 1 || (type == 2 && j < 24);
    bool ear = type >= 20 || type == 3;
    int leaf = coarse ? (j - 24) / 24 : (type - 10) / 2;
    int v = coarse ? (j % 24) : j + 72 * ((type - 10) % 2);
    bool kernel = type >= 40;
    int floret = kernel ? type - 40 : (coarse ? j / 6 : (72 * (type - 20) + j) / 18);
    int node = coarse ? floret : floret / 3;
    float row = float(node) / (coarse ? 11. : 15.);
    float side = coarse ? .42 * sin(4.1 * float(node)) : float(floret % 3 - 1);
    float s = coarse ? float(v / 2) / 11. : float(v / 9) / 15.;
    float f = float(leaf), q = phase + seed * 4.3 + f * 2.63;
    float a = phase + 3.14159 * f + .29 * sin(q);
    float foot = .543 - .219 * f + .033 * sin(2.1 * q);
    float reach = .342 + .043 * sin(1.3 * q) + .075 * f;
    float arc = foot + reach * s * (1. - .31 * s * s);
    if (stalk) {
        arc = coarse ? float(j / 4) / 5. : float[12](0., .14, .23, .31, .365, .47, .559, .61, .68, .812, .91, 1.)[j / 6];
        if (seed >= 4.45) arc *= .67 + .057 * sin(seed * 13.);
        a = phase + 6.283185 * (coarse ? float(j % 4) / 4. : float(j % 6) / 6.);
    } else if (ear) {
        arc = .818 + .173 * row;
        a = phase + float(node % 2) * 3.141593 + .21 * row + .12 * sin(float(node) * 1.82 + seed) + side * .96;
    }
    vec3 p, t;
    float loc = 5. * arc;
    spline(RodPoints(pc.frameAddr), base, loc, p, t);
    float above = 16. * (p.y - RodPoints(pc.frameAddr).p[base].y);
    p *= 16.;
    float lift = smoothstep(.004, .138, above);
    vec3 outward = transport(vec3(cos(a), 0., sin(a)), vec3(0, 1, 0), t);
    vec3 lateral = cross(t, outward);
    vec3 n, col;
    vec2 uv;
    if (stalk) {
        float collar = coarse ? 0. : float(j / 6 == 4 || j / 6 == 7);
        float radius = size * (.00232 - .00128 * arc + .00042 * collar);
        if (seed >= 4.45) radius *= 1. - .98 * smoothstep(.55, .677, arc);
        p += radius * outward;
        n = outward;
        col = mix(green, vec3(.255, .274, .103), .21 + .36 * arc) * (.69 + .31 * arc - .19 * collar);
        uv = vec2(.5, 2. + arc);
    } else if (ear) {
        int z = coarse ? j % 6 : j % 18;
        int l = coarse ? z / 2 : z / 3;
        float e = coarse ? float(z % 2) * 2. - 1. : float(z % 3 - 1);
        float pick = sin(phase + float(floret) * 24.173 + seed);
        float fullness = (.68 + .32 * sin(3.14159 * row)) * (1. + .11 * pick) * size;
        float lengthScale = fullness * (1. - .145 * abs(side));
        float h = coarse ? float[3](0., .012, .033)[l] : float[6](0., .006, .013, .019, .037, .059)[l];
        float width = coarse ? float[3](.0013, .0055, .00022)[l] : float[6](.00063, .00222, .00246, .00034, .000147, .000038)[l];
        float awn = max(0., h - .019) * (.78 + .32 * pick + .17 * cos(seed * 5.));
        h = (min(.019, h) + awn) * lengthScale;
        float ridge = (1. - abs(e)) * width * .64;
        float opening = (.28 + .085 * pick + .094 * abs(side)) * (1. - .32 * row);
        float radius = .00046 + opening * (min(h, .017) + .43 * max(h - .017, 0.)) + ridge;
        p += t * h + outward * radius + lateral * (width * fullness * e + side * .09 * h);
        n = normalize(outward + lateral * e * .84 - t * (opening - .18 * smoothstep(.006, .02, h)));
        float sunbleach = clamp(.09 + .66 * ripe + .23 * row + .13 * pick, 0., 1.);
        col = mix(vec3(.074, .151, .031), vec3(.438, .324, .092), sunbleach);
        col *= mix(.57, 1.16, smoothstep(.0, .018, h)) * (1. + .17 * abs(e));
        uv = vec2(.5 + .5 * e, 4. + h / .07);
        if (kernel) {
            p -= t * h + outward * radius + lateral * (width * fullness * e + side * .09 * h);
            int ring = j / 8;
            float phi = float(j % 8) * .78539816;
            float u = sin(phi), w = cos(phi), keel = pow(max(0., w), 8.);
            float tip = float[9](0., .0036, .0072, .0108, .0149, .0187, .025, .042, .061)[ring];
            float gauge = float[9](.00045, .00198, .00257, .00268, .00182, .00058, .000244, .000176, .000054)[ring] * fullness;
            float shaft = max(0., tip - .0187) * (.84 + .24 * pick + .14 * cos(seed * 5.));
            float reachK = (min(tip, .0187) + shaft) * lengthScale;
            float lean = opening * (1.04 - .32 * smoothstep(.0, .023, reachK));
            float sep = .00045 + lean * reachK + shaft * (.027 + .083 * pick);
            p += t * reachK + outward * (sep + gauge * (.698 * w + .23 * keel)) +
                 lateral * (gauge * u + side * .119 * reachK + .065 * shaft * pick);
            float slopeK = float[9](-.58, -.26, -.13, .08, .32, .46, .04, 0., .01)[ring];
            n = normalize(outward * w + lateral * u * (.71 + .77 * keel) + t * (slopeK - lean * w - side * .119 * u));
            col = mix(vec3(.060, .139, .021), vec3(.394, .314, .084), sunbleach);
            col *= (.59 + .61 * smoothstep(.0, .021, tip)) * (.93 + .17 * keel + .14 * smoothstep(.015, .022, tip));
            uv = vec2(.5 + .5 * u, 4. + tip / .07);
        }
    } else {
        int c = coarse ? v % 2 : v % 9;
        float e = coarse ? float(c) * 2. - 1. : float[9](-.93, -1., -.67, -.095, 0., .095, .67, 1., .93)[c];
        float sheath = smoothstep(.045, .265, s);
        float twist = (.35 + .81 * sin(q * .91)) * s * s + .19 * sin(6. * s + q) * s;
        vec3 across = lateral * cos(twist) + outward * sin(twist);
        vec3 front = outward * cos(twist) - lateral * sin(twist);
        float bend = (.081 + .046 * cos(q * 1.31) + f * .021) * vigor;
        float fall = (.076 + .072 * sin(q * 1.73) + f * .036) * vigor;
        float extension = bend * s * s * (1.3 - .3 * s);
        float droop = fall * s * s * s;
        vec3 offset = outward * (.0017 + extension) + lateral * (.019 * sin(q) * s * s) - vec3(0, droop, 0);
        offset.y *= lift;
        offset.y = max(offset.y, -.93 * max(above, 0.));
        float taper = (1. - .98 * pow(s, 2.93)) * (.78 + .22 * sin(3.14159 * s));
        float width = mix(.00235, b.habit.z * 8.3 * (1. + .19 * f) * taper, sheath);
        float worn = smoothstep(.85, 1., sin(q * 154. + s * 27. + e * 1.32)) * smoothstep(.42, .9, s);
        width *= 1. - .32 * worn * abs(e);
        float pleat = .13 + .12 * cos(7. * s + q);
        float rim = (!coarse && (c == 0 || c == 8)) ? .108 : 0.;
        float crossSection = mix(-.79 * e * e, pleat * abs(e) + .058 * exp(-abs(e) * 26.) + .059 * sin(17. * s + q) * e * e, sheath) - rim;
        p += offset + width * (across * e + front * crossSection);
        vec3 tangent = t * (reach * b.root.w * 16. * (1. - .93 * s * s)) + outward * (bend * s * (2.6 - .9 * s)) +
                       lateral * (.038 * sin(q) * s) - vec3(0., lift * 3. * fall * s * s, 0.);
        float slope = mix(-1.58 * e, pleat * sign(e) + .118 * sin(17. * s + q) * e - .33 * sign(e) * exp(-abs(e) * 11.), sheath);
        n = normalize(cross(across + front * slope, tangent));
        t = normalize(tangent);
        float dry = clamp(ripe + .115 * f + .16 * cos(q * 3.2) + .11 * abs(e), 0., 1.);
        float senescence = smoothstep(1.18, 1.91, dry + s) * smoothstep(.38, .84, dry);
        col = mix(green * (.89 + .15 * cos(q) + .095 * abs(e)), vec3(.349, .204, .054), senescence);
        col *= .69 + .31 * smoothstep(.0, .38, s);
        uv = vec2(.5 + .5 * e, s);
    }
    vec2 r = vec2(b.root.x - 3., b.root.z) * 1000.;
    float terrain = .102 * sin(r.x * .006 + r.y * .004) + .053 * sin(.014 * r.y - .003 * r.x) + .018 * cos(.042 * r.x - .025 * r.y);
    VertexGPU outV;
    outV.position = p + vec3(0., terrain, 0.);
    outV.normal = n;
    outV.tangent = vec4(t, 1.);
    outV.u = uv.x;
    outV.v = uv.y;
    outV.color = vec4(col * tone, 1.);
    pc.dst.v[i] = outV;
}
