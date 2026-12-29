// Direct sun, canopy openness, transmission, and dielectric GGX highlight for grass stands.
float canopyOpenness(vec3 p) {
    vec2 r = (p.xz - vec2(48., 0.)) / .016;
    float ground = .102 * sin(r.x * .006 + r.y * .004) + .053 * sin(.014 * r.y - .003 * r.x) + .018 * cos(.042 * r.x - .025 * r.y);
    return smoothstep(.17, .56, p.y - ground);
}

float standVisibility(vec3 p, vec3 L) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 2u, p, .00024, L, 3.4);
    rayQueryProceedEXT(q);
    return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1. : 0.;
}

void standSun(vec3 p, vec3 N, vec3 V, float rough, bool earth, vec2 offset, out vec3 diffuse, out vec3 spec) {
    vec3 L = normalize(vec3(-.59 + .041 * offset.y, .335 + .068 * offset.x, -.76 - .067 * offset.y));
    float nd = dot(N, L);
    vec3 tint = vec3(1., .784, .53) * standVisibility(p, L);
    spec = vec3(0.);
    if (earth) {
        diffuse = tint * 1.52 * max(nd, 0.);
        return;
    }
    vec3 transmitted = mix(vec3(1.), vec3(1.73, 1.38, .65), smoothstep(-.2, .22, -nd));
    diffuse = tint * vec3(3.33, 3.39, 2.81) * (.175 + .825 * abs(nd)) * (.40 + .60 * canopyOpenness(p)) * transmitted;
    // Dielectric GGX lobe with Smith masking, clamped for subpixel blade coverage.
    vec3 H = normalize(L + V);
    float nh = max(.0, dot(N, H)), nv = max(.01, dot(N, V)), nl = max(.0, nd);
    float a = rough * rough, a2 = a * a;
    float den = nh * nh * (a2 - 1.) + 1.;
    float D = a2 / (3.141593 * den * den);
    float F = .033 + .967 * pow(1. - clamp(dot(H, V), 0., 1.), 5.);
    float G = .5 / max(.0001, nl * sqrt(nv * nv * (1. - a2) + a2) + nv * sqrt(nl * nl * (1. - a2) + a2));
    spec = tint * min(.86, 3.4 * nl * D * G * F);
}
