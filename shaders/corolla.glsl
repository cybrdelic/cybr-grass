// Wildflower stems, sepals, ray florets, and disc florets (closed perimeters).
void flowerSurface(uint i, uint k, Stalk b) {
    RodPoints rods = RodPoints(pc.frameAddr);
    uint offset = uint(b.root.x + .5);
    vec4 stage = rods.p[530000u + offset / 12u];
    int kind = int(b.root.z + .5);
    bool fine = b.pressure.y == -1004.;
    uint code = uint(b.root.w + .5);
    uint pages = fine ? code / 100u : 1u;
    uint m = pages == 6u ? 18u : pages == 2u ? 12u : 6u;
    uint vertex = k + (fine ? code % 100u : 0u) * 72u;
    float t = float(vertex / m) / float(72u * pages / m - 1u);
    float angle = 6.2831853 * float(vertex % m) / float(m);
    float az = b.pressure.x, seed = b.pressure.w, tilt = b.pressure.z;
    if (fine && kind == 8) {
        float ordinal = floor(54. * tilt * tilt);
        az += 4.799926 * floor(ordinal / 3.) + .081 * (seed - .5);
    }
    float delay = b.habit.w;
    float maturity = fract(sin(float(offset) * .0397) * 3501.13);
    float unfurl = smoothstep(delay, delay + .42 + .112 * seed, stage.z) * (1. - .117 * maturity * maturity);
    float width = b.root.y * (.014 + .986 * stage.y);
    uint j = offset + (kind == 4 ? min(k / 6u, 10u) : 10u);
    vec3 head = rods.p[offset + (kind == 4 ? k / 6u : 11u)].xyz;
    vec3 axis = normalize(rods.p[j + 1u].xyz - rods.p[j].xyz);
    vec3 B = normalize(cross(vec3(cos(az), 0., sin(az)), axis));
    vec3 R = normalize(cross(axis, B));
    vec3 p = head, N = axis, T = axis;
    vec3 pigment = b.habit.rgb;
    float v = t;
    if (kind == 4) {
        N = cos(angle) * R + sin(angle) * B;
        p += N * width * (1. - .39 * t + 1.81 * pow(t, 8.)) * (.85 + .106 * sin(t * 12. + seed * 6.));
        pigment *= .6 + .5 * t + .09 * cos(3. * angle);
        v += 6.;
    } else if (kind == 8) {
        float expansion = smoothstep(.35, .76, stage.z);
        width *= .31 + .69 * expansion;
        pigment = mix(vec3(.09, .132, .025), pigment, smoothstep(.34, .72, stage.z));
        vec3 normal = normalize(axis + R * tilt * .71);
        vec3 wall = normalize(cross(B, normal));
        float lobes = (fine ? .175 : .19) + .022 * cos(5. * angle + seed);
        float r = width * lobes * (.72 + .31 * t) * (1. - .71 * smoothstep(.59, .78, t) + .11 * smoothstep(.86, .96, t));
        p += width * (.88 * R * tilt + axis * (.29 - .22 * tilt * tilt) + normal * t * (.31 + .14 * seed + .055 * cos(5. * angle + seed)));
        N = cos(angle) * B + sin(angle) * wall;
        p += r * N;
        N = normalize(N + normal * 2. * smoothstep(.73, 1., t));
        T = normal;
        pigment *= vec3(.904, .72, .39) * (.22 + .81 * t);
        pigment = mix(pigment, vec3(.98, .57, .052) * (.61 + .47 * seed), smoothstep(.77, 1., t));
        v += 8.;
    } else {
        bool ray = kind == 7;
        float open = ray ? unfurl : smoothstep(.04, .49, stage.z);
        float a = mix(1.65 + .05 * seed, tilt, open) + stage.w * .25 + (.34 * seed - .13) * open;
        if (ray) a += .258 * sin(az * 2. + maturity * 7.) * open - .092 * open * maturity;
        float droop = ray ? open * (.067 + .273 * seed + .195 * maturity) : 0.;
        float arc = -2. * droop * t + (ray ? .43 : .22) * (2. * t - 1.) + .075 * sin(7. * t + seed * 27.);
        vec3 along = cos(a) * R + sin(a) * axis;
        vec3 up = cos(a) * axis - sin(a) * R;
        float x = cos(angle + .08);
        float profile = pow(max(.001, sin(3.141593 * pow(t, ray ? 1.41 : .83))), ray ? .39 : .69);
        float r = width * profile * (ray ? .147 + .03 * seed : .37);
        float scallop = (.018 * sin(10. * x + seed * 5.) - .026 * exp(-19. * x * x)) * pow(t, 6.);
        float twist = .12 * sin(seed * 37. + t * 4.) + .29 * (seed - .5) * t;
        float curl = (.53 - .37 * open) * t * (t - 1.) + profile * (.028 * x * x + .004 * cos(12. * x));
        curl += .043 * sin(t * 5. + seed * 6.28) * x * t + .034 * sin(5. * t + seed * 31.) * t;
        if (ray) curl += .031 * t * t * sin(11. * x + t * 2. + seed * 8.) + .075 * (seed - .5) * t * t * t;
        curl -= droop * t * t;
        if (ray) {
            float flute = sin(15. * x + seed * 4.) * profile;
            curl += .009 * flute + .029 * profile * x * x;
            twist += .18 * (maturity - .5) * t;
            r *= .88 + .39 * maturity;
            float tear = smoothstep(.68, .91, seed) * exp(-22. * abs(x - .41 * sin(17. * seed)));
            scallop -= pow(t, 4.) * (.19 * tear + .027 * cos(18. * x + az));
            curl += .041 * t * t * sin(6. * t + az + seed * 10.);
        }
        float offsetBud = ray ? mix(.136, .21, open) : mix(.34, .17, open);
        p += width * (R * offsetBud + along * (t + scallop) * (.76 + .24 * open) + up * curl);
        if (!ray) p -= axis * width * .24;
        p += B * x * r + up * (sin(angle + .08) * (.002 + .004 * profile) * width + twist * r * x);
        T = normalize(along + up * arc);
        N = normalize((up - arc * along - B * (.24 * x + twist + .09 * sin(x * 12.))) * sign(sin(angle + .08)) + .18 * B * x);
        if (ray) {
            vec3 edge = mix(vec3(.96, .62, .24), vec3(.66, .16, .069), seed);
            pigment = mix(pigment, edge, .53 * smoothstep(.76, 1., seed) * pow(t, 4.));
            pigment = mix(vec3(.53, .53, .24), pigment, smoothstep(.0, .38, open));
            pigment *= .54 + .52 * t + .067 * cos(x * 16. + t * .61);
            pigment *= mix(vec3(.927, .80, .642), vec3(.936, .99, 1.04), maturity);
            pigment *= mix(vec3(1.), vec3(.87, .44, .41), smoothstep(.67, 1., maturity) * smoothstep(.45, .93, t) * (.44 + .34 * seed));
            pigment = mix(pigment, vec3(.82, .33, .015), .83 * (1. - smoothstep(.03, .39, t)) * open);
        }
        v += ray ? 4. : 10.;
    }
    VertexGPU flower;
    flower.position = vec3(48, 0, 0) + .008 * p;
    flower.normal = N;
    flower.tangent = vec4(T, 1.);
    flower.u = float(vertex % m) / float(m);
    flower.v = v;
    flower.color = vec4(pigment, 0.);
    pc.dst.v[i] = flower;
}
