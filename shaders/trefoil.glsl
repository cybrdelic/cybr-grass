// One moving petiole and three independently folded white-clover leaflets.
// Nearby grass stalk samples supply local wind deflection at leaf height.
void trefoilSurface(uint dst, uint local, Stalk b) {
    uint id = uint(b.root.w + .5);
    RodPoints rods = RodPoints(pc.frameAddr);
    vec3 carry = rods.p[id + 7u].xyz - rods.p[id].xyz;
    int k = int(local) + 72 * int(b.pressure.w + .5);
    float t = float(k / 16) / 17., a = float(k % 16) * .39269908;
    float seed = b.pressure.z, organ = b.pressure.x;
    float phi = b.habit.x, reach = b.habit.y, L = b.habit.z, H = b.habit.w;
    vec3 drift = vec3(reach * cos(phi) + .13 * carry.x, H, .13 * carry.z + reach * sin(phi));
    vec3 up = vec3(0, 1, 0), root = b.root.xyz;
    vec3 axis = normalize(drift);
    vec3 side = normalize(cross(axis, vec3(cos(phi), 0, sin(phi))));
    vec3 P, N, T;
    vec3 pigment = mix(vec3(.028, .082, .018), vec3(.072, .177, .036), seed);
    if (organ < .5) {
        T = normalize(drift + up * (1. - 2. * t) * 5.);
        vec3 across = normalize(cross(T, side));
        N = normalize(sin(a) * side + cos(a) * across);
        P = root + drift * t + up * (t * (1. - t) * 5.) + (.37 - .13 * t + .15 * pow(t, 8.)) * N;
        pigment = mix(vec3(.12, .048, .021), pigment, t);
    } else {
        float ang = phi + (organ - 2.) * (1.92 + .13 * seed);
        vec3 R = vec3(cos(ang), 0, sin(ang)), B = cross(R, up);
        float slope = .21 + .33 * sin(organ * 5. + seed * 4.3) - .012 * dot(R, drift);
        float x = cos(a + .13), edge = abs(x);
        float width = pow(max(.0004, sin(3.14159 * pow(t, 1.35))), .536);
        float span = .467 * width * (1. + .043 * cos(69. * t + organ));
        float notch = .081 * exp(-8. * x * x) * pow(t, 5.);
        float cup = .16 * width * sqrt(x * x + .015);
        float y = t * slope + .21 * t * (1. - t) + cup + .029 * x * sin(5. * t + phi);
        float norm = sign(sin(a + .13));
        P = root + drift + L * (R * (t - notch) + B * (x * span) + up * (y + .005 * norm));
        T = normalize(R + up * (slope + .21 - .42 * t));
        N = normalize(norm * (up - R * (slope + .21 - .42 * t) - B * .32 * x / sqrt(.017 + x * x)) + .14 * x * B);
        float stripe = 1. - smoothstep(.024, .135, abs(t - .55 + .237 * edge));
        float veins = pow(.5 + .5 * cos(46. * t - 11. * edge), 8.);
        pigment *= .64 + .51 * t + .11 * veins + .24 * exp(-16. * edge) + .07 * norm;
        pigment = mix(pigment, vec3(.238, .299, .118), stripe * (.14 + .32 * seed));
        pigment = mix(pigment, vec3(.24, .129, .033), smoothstep(.88, 1., seed) * edge * edge * .35);
    }
    VertexGPU leaf;
    leaf.position = vec3(48., 0., 0.) + .008 * P;
    leaf.normal = N;
    leaf.tangent = vec4(T, 1.);
    leaf.u = .5 + .5 * cos(a);
    leaf.v = 18. + t;
    leaf.color = vec4(pigment, 0.);
    pc.dst.v[dst] = leaf;
}
