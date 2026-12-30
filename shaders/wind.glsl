// GPU deformation dispatch from solved 12-point or 6-point rods (metres).
layout(buffer_reference, scalar) readonly buffer RodPoints { vec4 p[]; };
layout(buffer_reference, scalar) readonly buffer Originals { VertexGPU rest[]; };
struct Stalk {
    vec4 root;
    vec4 habit;
    vec4 pressure;
};
layout(buffer_reference, scalar) readonly buffer Field { Stalk b[]; };

vec3 transport(vec3 v, vec3 from, vec3 to) {
    vec3 ax = cross(from, to);
    return v + cross(ax, v) + cross(ax, cross(ax, v)) / max(.00001, 1. + dot(from, to));
}

void spline(RodPoints rods, uint base, float t, out vec3 p, out vec3 tangent) {
    uint k = uint(min(floor(t), 4.));
    float a = t - float(k), b = 1. - a;
    vec3 l = rods.p[base + k].xyz, r = rods.p[base + k + 1u].xyz;
    vec3 dl = k == 0u ? r - l : .5 * (r - rods.p[base + k - 1u].xyz);
    vec3 dr = k == 4u ? r - l : .5 * (rods.p[base + k + 2u].xyz - l);
    p = mix(l, r, a * a * (3. - 2. * a)) + a * b * (b * dl - a * dr);
    tangent = normalize((r - l) * (6. * a * b) + dl * b * (1. - 3. * a) + dr * a * (3. * a - 2.));
}

void macroBlade(uint i) {
    VertexGPU v = Originals(pc.fixedAddr).rest[i];
    uint base = uint(round(v.tangent.x)) * 6u;
    float t = clamp(v.tangent.y, 0., 5.);
    vec3 rest, bind, p, tanV;
    spline(RodPoints(pc.fixedAddr + uint64_t(pc.count) * uint64_t(64)), base, t, rest, bind);
    spline(RodPoints(pc.frameAddr), base, t, p, tanV);
    v.position = p + transport(v.position - rest, bind, tanV);
    v.normal = normalize(transport(v.normal, bind, tanV));
    if (v.tangent.w > .5) {
        v.u = clamp(v.u - v.tangent.z, 0., 1.);
        float x = 2. * v.u - 1., s = v.v, seed = float(base) * .729;
        float notch = smoothstep(.79, .99, sin(s * 147. + seed + 3. * x));
        float edge = pow(abs(x), 10.);
        vec3 right = normalize(cross(tanV, v.normal));
        v.position += v.normal * (.000065 * sin(26. * s + seed) * x * x + .000012 * cos(x * 27.1 + s * 1.8) * abs(x));
        v.position -= right * x * edge * notch * .000055;
        v.normal = normalize(v.normal + right * (.062 * sin(28. * x + s * 3.) + .13 * edge * sin(54. * s + seed)));
    }
    v.tangent = vec4(tanV, 1.);
    pc.dst.v[i] = v;
}

#include "cereal.glsl"
#include "fescue.glsl"
#include "lamina.glsl"
#include "culm.glsl"
#include "corolla.glsl"
#include "trefoil.glsl"

void meadowBlade(uint i) {
    uint local = i / 72u, k = i % 72u, branch = k / 24u;
    Stalk b = Field(pc.fixedAddr).b[local];
    if (b.pressure.y == -1006.) { trefoilSurface(i, k, b); return; }
    if (b.pressure.y == -1003. || b.pressure.y == -1004.) { flowerSurface(i, k, b); return; }
    if (b.pressure.y == -1001. || b.pressure.y == -1002. || b.pressure.y == -1005.) { shootSurface(i, k, b); return; }
    if (b.pressure.y <= -900.) { lamina(i, k, b); return; }
    if (b.pressure.y <= -200.) { fescueFan(i, k, b); return; }
    if (b.pressure.y < -.5) { cerealBlade(i, k, b); return; }

    uint id = uint(b.pressure.z + .5);
    vec3 root = b.root.xyz;
    float seed = b.habit.w;
    bool refined = b.root.y > .5;
    bool husk = b.root.y < -.1;
    uint kernel = k / 9u, vertex = k % 9u;
    if (husk) branch = 2u;
    if (refined) branch = uint(b.root.y) - 1u;
    float f = float(branch), grain = seed + f * 37.49;
    bool spike = branch == 2u && seed < 1.39;
    float edge = branch == 2u ? float(k % 2u) * 2. - 1. : float(k % 3u) - 1.;
    float s = branch == 2u ? float((k % 24u) / 2u) / 11. : float((k % 24u) / 3u) / 7.;
    if (refined) s = branch == 2u ? float(k / 2u) / 35. : float(k / 3u) / 23.;
    if (husk) s = .47 + .059 * float(kernel);
    float len = branch == 0u ? .97 + .045 * cos(grain) : (.79 + .15 * sin(grain * 4.63));
    if (spike) len = 1.;
    vec3 p, tanV;
    float arc = spike ? (s < .45 ? s * 1.72 : .782 + .218 * (s - .45) / .55) : s * len;
    spline(RodPoints(pc.frameAddr), id * 6u, arc * 5., p, tanV);
    float height = p.y - root.y;
    float lift = smoothstep(.003, .017, height);
    float theta = b.habit.x + 2.43 * f + .24 * cos(4. * grain);
    vec3 outward = vec3(cos(theta), 0, sin(theta));
    vec3 roll = vec3(-outward.z, 0, outward.x);
    float flare = spike ? .038 : .103 + .054 * f + .057 * sin(grain * 2.31);
    float droop = spike ? 0. : .067 + .064 * f + .046 * cos(grain * 7.1);
    float lengthM = b.root.w;
    float bow = lengthM * flare * (.29 + .71 * lift);
    float hang = lengthM * droop * lift;
    float curl = spike ? 0. : sin(11. * s + grain);
    if (refined && !spike) curl *= .76;
    p += outward * bow * s * s + roll * lengthM * (.014 * curl * s + .015 * f) - vec3(0, hang * s * s * s, 0);
    tanV = normalize(tanV + (outward * 2. * bow * s - vec3(0, 3. * hang * s * s, 0) +
                             roll * (spike ? 0. : .15) * lengthM * s * cos(11. * s + grain)) /
                                max(.013, lengthM * len));
    float az = spike ? theta + .23 * s : theta + (.25 + 1.6 * sin(grain * 3.63)) * (s - .22) + .17 * curl;
    vec3 across = normalize(transport(vec3(-sin(az), 0, cos(az)), vec3(0, 1, 0), tanV));
    vec3 bed = cross(tanV, vec3(0, 1, 0));
    float settle = (1. - smoothstep(.16, .76, abs(tanV.y))) * (1. - lift);
    if (refined) {
        float orient = cos(theta - b.pressure.x);
        float weight = settle * .88 * smoothstep(.0, .43, abs(orient));
        across = normalize(mix(across, bed * sign(orient), weight));
    } else {
        across = normalize(mix(across, bed * sign(dot(bed, across)), settle * .91));
    }
    vec3 face = normalize(cross(across, tanV));
    float fold = .16 + .36 * (1. - s) + .095 * cos(9. * s + grain) + .066 * curl;
    float w = b.habit.z * .405 * (1. + .12 * cos(15. * grain));
    float nick = smoothstep(.81, .99, sin(43. * s + edge * 4. + grain * 17.));
    w *= max(.006, 1. - pow(s, 1.9 + .75 * cos(grain * 3.2))) * (.6 + .4 * smoothstep(0., .19, s));
    w *= 1. - nick * (refined ? .105 : .21) + .045 * sin(18. * s + grain);
    float grains = 0.;
    if (spike) {
        grains = smoothstep(.41, .59, s) * (1. - smoothstep(.81, 1., s));
        w = (.000135 + .000045 * grains) * (1. - .94 * smoothstep(.92, 1., s));
    }
    if (husk) {
        float spin = float(kernel) * 2.96 + grain;
        vec3 axis = across * cos(spin) + face * sin(spin);
        vec3 side = cross(tanV, axis);
        float progress = float[9](0., .37, .37, .37, .87, .94, .87, 1., 2.25 + .39 * sin(spin * 16.))[vertex];
        float span = float[9](0., -1., 0., 1., -.28, 0., .28, 0., .18)[vertex];
        float scale = .00165 * (.9 + .16 * sin(grain + spin * 2.));
        float ridge = vertex == 2u ? .00012 : 0.;
        p += scale * progress * tanV + axis * (.00006 + .00039 * progress + ridge) + side * (.000215 * span);
        face = normalize(axis + .87 * span * side - .11 * tanV);
        edge = 0.;
        grains = .85 + .15 * cos(spin);
    } else {
        p += w * (across * edge + face * (edge * edge * fold + edge * .122 * curl));
    }
    vec2 r = vec2(root.x - 3., root.z) * 1000.;
    float terrain = .102 * sin(r.x * .006 + r.y * .004) + .053 * sin(.014 * r.y - .003 * r.x) + .018 * cos(.042 * r.x - .025 * r.y);
    VertexGPU v;
    v.position = 16. * p + vec3(0, terrain, 0);
    v.normal = normalize(face - ((spike ? .88 : 1.53 * fold) * edge + .1 * curl) * across);
    v.tangent = vec4(tanV, 1.);
    v.u = edge * .5 + .5;
    v.v = s;
    float patchiness = b.pressure.w;
    float age = clamp(.43 + .23 * sin(grain * 5.22) + .21 * patchiness + .042 * f, 0., 1.);
    float tone = .95 + .16 * sin(grain * 7.12) + .063 * patchiness;
    vec3 pigment = mix(vec3(.028, .082, .031), vec3(.186, .266, .049), age);
    float loss = smoothstep(.64, .96, age) * smoothstep(.52, .99, s);
    if (sin(grain * 5.62) > .986) loss = .96;
    pigment = mix(pigment, vec3(.33, .197, .057), loss);
    if (spike) pigment = mix(vec3(.116, .184, .048), vec3(.29, .216, .071), grains * (.76 + .24 * cos(grain)));
    v.color = vec4(pigment * tone * (.62 + .38 * smoothstep(.07, .44, s)) * (1. + .06 * abs(edge)), 1.);
    pc.dst.v[i] = v;
}

#ifndef CYBR_GRASS_EMBEDDED_DEFORM
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    if (pc.kind == 7u) macroBlade(i);
    else if (pc.kind == 8u) meadowBlade(i);
}
#endif
