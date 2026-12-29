// Open-blade lamina, clover leaflets, and stalk-borne flower organs (mm).
void lamina(uint i, uint k, Stalk b) {
    RodPoints path = RodPoints(pc.frameAddr);
    uint offset = uint(b.root.x + .5);
    int kind = int(b.root.z + .5);
    bool fine = b.root.w > 35.;
    int col = fine ? 12 : 6;
    int id = int(k) + (int(b.root.w) % 10) * 72;
    float t = float(id / col) / (fine ? 23. : 11.);
    float u = float(id % col) / float(col - 1), e = 2. * u - 1.;
    float az = b.pressure.x, tw = b.pressure.z, seed = b.pressure.w;
    float w = b.root.y, age = b.habit.w;
    vec3 pigment = b.habit.rgb;
    bool attached = kind == 5 || kind >= 7;
    bool newBud = b.pressure.y == -902.;
    vec4 stage = b.pressure.y < -900. ? path.p[530000u + offset / 12u] : vec4(0.);
    if (newBud) {
        w *= .008 + .992 * stage.y;
        if (kind == 7) {
            tw = mix(1.18, tw, stage.z);
            w *= .34 + .66 * stage.z;
            pigment = mix(vec3(.079, .168, .014), pigment, smoothstep(.04, .72, stage.z));
        }
        if (kind == 8) w *= .16 + .84 * stage.z;
        if (kind == 9) tw = mix(1.19, tw, stage.z);
    }
    float stepN = attached ? 11. : t * 11.;
    uint j = uint(min(10., floor(stepN)));
    uint q = offset + j;
    vec4 p0 = path.p[q], p1 = path.p[q + 1u];
    vec4 v0 = j == 0u ? p1 - p0 : .5 * (p1 - path.p[q - 1u]);
    vec4 v1 = j == 10u ? p1 - p0 : .5 * (path.p[q + 2u] - p0);
    float a = stepN - float(j), d = 1. - a;
    vec4 center = mix(p0, p1, a * a * (3. - 2. * a)) + a * d * (d * v0 - a * v1);
    vec3 axis = normalize((p1.xyz - p0.xyz) * 6. * a * d + v0.xyz * d * (1. - 3. * a) + v1.xyz * a * (3. * a - 2.));
    vec3 p = center.xyz;
    vec3 dir = vec3(cos(az), 0, sin(az));
    vec3 transverse = normalize(cross(dir, vec3(0, 1, 0)));
    vec3 right = normalize(transverse - dot(transverse, axis) * axis);
    if (stage.x > .0) {
        vec3 side = cross(axis, vec3(0, 1, 0));
        if (dot(side, right) < 0.) side = -side;
        right = normalize(mix(right, side, .96 * stage.x));
    }
    vec3 face = normalize(cross(right, axis));
    vec3 N = face;
    float uvY = t;
    if (attached) {
        dir = normalize(cross(axis, right));
        if (kind == 8) {
            float beta = 6.283185 * u;
            float angle = tw * 1.06;
            vec3 outwards = cos(angle) * axis + sin(angle) * dir;
            vec3 radial = cos(beta) * right + sin(beta) * cross(outwards, right);
            p += w * (tw * dir + (.33 - .40 * tw * tw) * axis);
            p += w * (outwards * t * (.29 + .065 * seed + .035 * cos(5. * beta)) + .125 * radial * (.61 + .39 * t) * (1. - .86 * smoothstep(.88, 1., t)));
            N = normalize(radial + outwards * smoothstep(.61, 1., t) * 1.57);
            pigment *= .39 + .8 * t;
            uvY = 8. + t;
        } else {
            bool leaf = kind == 5;
            bool ray = kind == 7;
            float curl = leaf ? .36 : .57;
            float slope = tw + curl * (2. * t - 1.);
            float r = t * (1. - .18 * tw * tw);
            float section = pow(max(.001, sin(3.14159 * pow(t, leaf ? 1.27 : 1.02))), leaf ? .55 : .39);
            float halfspan = (leaf ? .44 : (ray ? .085 : .22)) * w * section;
            halfspan *= 1. + .031 * sin(t * 83. + seed * 6.);
            float notch = leaf ? .085 * exp(-e * e * 21.) : ray ? .017 * cos(10. * e) : 0.;
            float rise = t * (tw + curl * (t - 1.)) + .056 * sin(4. * t + seed * 6.28) * e * t;
            vec3 along = normalize(dir + axis * slope);
            vec3 up = normalize(axis - dir * slope);
            p += w * (dir * (r + (ray ? .19 : .0) - notch * pow(t, 5.)) + axis * rise);
            if (kind == 9) p -= axis * 1.15;
            p += halfspan * (e * right + (.20 * abs(e) + .093 * e * e) * up);
            N = normalize(up - right * (.2 * sign(e) + .186 * e + .086 * sin(16. * t + seed * 6.28)));
            if (ray) pigment = mix(pigment, vec3(.49, .098, .071), .68 * smoothstep(.66, 1., seed) * pow(t, 4.));
            axis = along;
            uvY = (leaf ? 2. : 4.) + t;
        }
    } else if (kind == 4) {
        float angle = 6.283185 * u;
        N = right * cos(angle) + face * sin(angle);
        p += N * w * (1. - .24 * t);
        uvY = 6. + t;
    } else {
        float turn = tw * (.13 + .76 * t) + .22 * sin(t * 7. + seed * 6.) + center.w;
        turn *= 1. - .86 * stage.x;
        vec3 r = cos(turn) * right + sin(turn) * face;
        vec3 n = cos(turn) * face - sin(turn) * right;
        bool herb = kind == 6;
        bool split = fine && kind < 3 && seed > .77 && age > .46;
        if (split) e = (e - sign(e) / 11.) * 1.1;
        float profile = mix(.54, 1., smoothstep(.04, .21, t)) * (1. - pow(t, 2.1 + 2.8 * seed));
        if (kind == 2) profile *= 1. - .25 * t;
        if (herb) profile = (.052 + pow(max(0., sin(3.14159 * pow(t, 1.86))), .61)) * (1. + .11 * sin(32. * t));
        if (seed > .946 && age > .62) profile = max(.45, profile);
        float edge = 1. - smoothstep(.6, .99, age) * .23 * pow(max(0., sin(41. * t + seed * 120. + sign(e) * 1.75)), 6.);
        float span = w * max(.006, profile) * edge;
        float fold = (kind == 1 ? .88 : herb ? .21 : .45) * (.67 + .66 * seed) * (1. - .67 * t);
        float cupping = (kind == 2 ? .42 : .09) + .11 * sin(7. * t + seed * 4.);
        float keel = exp(-abs(e) * 15.);
        float z = abs(e) * fold + cupping * e * e - .079 * keel;
        float slope = fold * sign(e) + 2. * cupping * e + 1.18 * keel * sign(e);
        p += span * (e * r + n * z);
        if (split) {
            float tear = max(0., (t - .69565) / .30435);
            p += (u > .5 ? 1. : -1.) * w * tear * tear * (r * (.23 + seed) + n * (.78 + sin(seed * 127.)));
        }
        if (fine && kind < 3 && abs(e) > .998) p -= n * .063;
        N = normalize(n - r * slope);
        float senescence = smoothstep(.735, 1.02, age + .22 * t + .05 * sin(seed * 76.));
        if (kind == 3) senescence = 1.;
        vec3 straw = mix(vec3(.142, .066, .019), vec3(.47, .316, .135), seed);
        pigment = mix(pigment, straw, senescence);
        pigment *= mix(.39, 1., smoothstep(.0, .28, t)) * (.92 + .18 * abs(e));
        if (herb) uvY = 10. + t;
        if (kind == 3) uvY = 12. + t;
    }
    if (stage.x > 0.) {
        vec3 underside = mix(vec3(.238, .169, .042), vec3(.54, .406, .145), seed);
        pigment = mix(pigment, underside * (.77 + .28 * t), .89 * stage.x);
    }
    VertexGPU v;
    v.position = vec3(48., 0., 0.) + .008 * p;
    v.normal = N;
    v.tangent = vec4(axis, 1.);
    v.u = u;
    v.v = uvY;
    v.color = vec4(pigment, 1.);
    pc.dst.v[i] = v;
}
