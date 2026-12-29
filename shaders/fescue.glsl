// Fescue fan crowns along solved 6-point spines (metres).
vec3 bladeRand(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xxy + q.yzz) * q.zyx);
}

void fescueFan(uint i, uint local, Stalk b) {
    int type = int(.5 - b.pressure.y), j = int(local);
    bool wild = type >= 300;
    if (wild) type -= 100;
    bool farLeaf = type >= 240;
    int index = farLeaf ? (type - 240) * 6 + j / 12 : type - 200;
    float s = farLeaf ? float((j % 12) / 2) / 5. : float(j / 6) / 11.;
    float e = farLeaf ? float(j % 2) * 2. - 1. : float[6](-1., -.83, -.07, .07, .84, 1.)[j % 6];
    uint base = uint(b.pressure.z + .5) * 6u;
    RodPoints rods = RodPoints(pc.frameAddr);
    vec3 root = rods.p[base].xyz * 16.;
    vec2 field = root.xz - vec2(48., 0.);
    float f = float(index), phase = b.habit.x;
    vec3 rnd = bladeRand(vec2(phase * 37. + f * 7.5, b.habit.w * 9. + f));
    vec3 other = bladeRand(vec2(f * 4.7 + b.habit.w, phase * 78.));
    float outer = min(1., (.47 * rnd.x + .53 * f / 11.));
    float water = wild ? b.pressure.x : 1.;
    float dry = wild ? b.habit.y : 0.;
    float habit = wild ? b.habit.z : .5;
    bool rosette = wild && b.pressure.w > 1.10 && habit > .39 && dry < .61;
    vec3 end = rods.p[base + 5u].xyz * 16.;
    float standing = smoothstep(.19, .49, end.y - root.y);
    bool torn = rods.p[base + 5u].w > 4194304.;
    float spread = sin(field.x * 2.1 + .83 * sin(field.y * 3.3)) * .5 + .5 * sin(field.y * 4.7 - field.x * 3.5);
    float fraction = (.83 - .45 * outer + .14 * (other.x - .5)) * (.90 + .08 * spread);
    fraction = mix(.91 - .47 * outer, fraction, standing);
    if (index == 0) fraction = mix(.998, .72 + .12 * rnd.y, standing);
    if (torn) fraction = min(.73, fraction);
    if (wild) {
        float extent = b.root.y * (.84 + .24 * rnd.x + .13 * habit);
        fraction *= mix(.76 + .24 * extent, extent, standing);
        if (rosette) fraction *= .43;
        fraction = clamp(fraction, .038, torn ? .73 : .997);
    }
    float along = s * fraction * 5.;
    vec3 axis, point;
    spline(rods, base, along, point, axis);
    point *= 16.;
    float az = phase + f * 2.39996323 + .57 * (rnd.z - .5);
    vec3 radial = vec3(cos(az), 0., sin(az));
    vec3 flow = transport(radial, vec3(0, 1, 0), axis);
    vec3 lateral = cross(axis, flow);
    float arc = 16. * b.root.w * fraction;
    float droop = .23 + 1.53 * outer + .54 * rnd.y;
    if (wild) droop *= .84 + .43 * habit;
    float lean = (.035 + .23 * outer) * s + droop * s * s * s / 3.;
    float fall = .108 * droop * droop * s * s * s * s * s + .035 * s * s;
    float lateralArc = (other.y - .50) * .24 * s * s;
    vec3 disp = arc * (flow * lean + lateral * lateralArc - axis * fall);
    float crown = (.002 + .019 * outer) * (.75 + .5 * other.z);
    vec3 outP = point + radial * crown + mix(vec3(disp.x * .54, disp.y * .27, disp.z * .54), disp, standing);
    float setback = (other.z - .5) * .048 * s * s;
    float wave = sin(6.5 * s + phase + f) * .027 * arc * s * s;
    outP += lateral * wave;
    outP.y += (1. - standing) * (setback + .013 * sin(5. * s + phase + f) * s);
    if (index == 0) outP = mix(point, outP, .04 + .96 * standing);
    outP.y = max(root.y + .0004, outP.y);
    if (wild) {
        outP.y -= .031 * (1. - smoothstep(.0, .44, s));
        if (rosette) {
            float lengthLeaf = (.058 + .074 * rnd.z) * (.73 + .27 * water);
            vec3 blade = root + radial * lengthLeaf * s + lateral * (.017 * s * s * (other.x - .5));
            blade.y += -.029 + .041 * s + .031 * sin(2.8 * s) + .017 * other.y * s;
            outP = mix(outP, blade, standing);
        }
    }
    vec3 tangent = normalize(axis + standing * ((.035 + .23 * outer + droop * s * s) * flow +
                                                2. * lateralArc * lateral - (.54 * droop * droop * s * s * s * s + .070 * s) * axis));
    if (rosette) {
        tangent = normalize(mix(tangent, radial + vec3(0., .40 + .74 * cos(2.8 * s), 0.), standing));
        flow = mix(flow, vec3(0., 1., 0.), standing);
    }
    vec3 wide = normalize(cross(flow, tangent) + lateral * .001);
    vec3 front = normalize(cross(tangent, wide));
    float twist = (other.z - .5) * 2.55 * s * s + .24 * sin(s * 6.3 + phase + f) * s;
    vec3 right = wide * cos(twist) + front * sin(twist);
    vec3 face = front * cos(twist) - wide * sin(twist);
    float tip = 1. - pow(s, 1.54 + 1.95 * rnd.z);
    float halfWidth = (.0024 + .0027 * other.x) * (.79 + .21 * smoothstep(.0, .18, s)) * (.84 + .16 * standing);
    halfWidth *= max(.009, tip) * (.92 + .14 * outer);
    if (wild) halfWidth *= .49 + .91 * habit;
    if (rosette) halfWidth = (.009 + .009 * other.x) * (.07 + pow(max(.0, sin(3.14159 * pow(s, 1.48))), .84));
    float fold = (.63 - .38 * s) * (.62 + .53 * rnd.y);
    float ridge = abs(e) * fold + .075 * e * e - .064 * smoothstep(.83, 1., abs(e));
    float slope = sign(e) * fold + .15 * e - sign(e) * .36 * smoothstep(.83, 1., abs(e));
    outP += halfWidth * (right * e + face * ridge);
    vec3 normal = normalize(face - right * slope);
    float maturity = clamp(.28 + .18 * spread + .46 * other.y + .12 * outer + .15 * sin(phase), 0., 1.);
    vec3 color = mix(vec3(.011, .077, .017), vec3(.117, .265, .040), maturity);
    float old = smoothstep(.90, 1.08, maturity + .16 * outer);
    color = mix(color, vec3(.35, .219, .061), old * .80);
    color *= (.23 + .77 * smoothstep(.01, .71, s)) * (.82 + .35 * rnd.y);
    color += vec3(.053, .055, .016) * s * s;
    color *= 1. + .16 * abs(e) + .20 * (1. - smoothstep(.07, .3, abs(e)));
    float dryEnd = smoothstep(.94, .997, s + max(0., other.y - .81) * .38);
    color = mix(color, vec3(.34, .24, .087), dryEnd * .57);
    if (wild) {
        float pale = smoothstep(.32, .92, dry + .36 * (rnd.x - .5) + .12 * s);
        vec3 healthy = mix(vec3(.017, .105, .029), vec3(.111, .228, .026), clamp(.28 + .45 * rnd.y + .33 * dry + .14 * spread, 0., 1.));
        vec3 blond = mix(vec3(.205, .096, .023), vec3(.52, .362, .15), other.y);
        color = mix(healthy, blond, pale);
        color = mix(color, vec3(.36, .242, .11), smoothstep(.93 - .30 * dry, .99, s) * (.17 + .76 * dry));
        if (rosette) color = mix(vec3(.019, .073, .011), vec3(.063, .214, .031), s) * (1. + .42 * (1. - smoothstep(.0, .13, abs(e))));
        color *= mix(.27, 1., smoothstep(.0, .66, s)) * (.72 + .44 * other.x);
        color *= .91 + .09 * abs(e) + .10 * (1. - smoothstep(.07, .28, abs(e)));
        float laid = (1. - smoothstep(.20, .39, end.y - root.y)) * smoothstep(.18, .37, length(end.xz - root.xz));
        color = mix(color, vec3(.51, .396, .142) * (.64 + .52 * other.z) * (.52 + .48 * s), .88 * laid);
    }
    vec2 r = field / .016;
    float ground = .102 * sin(r.x * .006 + r.y * .004) + .053 * sin(.014 * r.y - .003 * r.x) + .018 * cos(.042 * r.x - .025 * r.y);
    VertexGPU leaf;
    leaf.position = outP + vec3(0, ground, 0);
    leaf.normal = normal;
    leaf.tangent = vec4(tangent, 1.);
    leaf.u = .5 + .5 * e;
    leaf.v = s;
    leaf.color = vec4(color, 1.);
    pc.dst.v[i] = leaf;
}
