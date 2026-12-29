// Macro grass + dew + field ray tracing entry point.
// World coordinates are metres. Keep shadow epsilon below the smallest meniscus.
const vec3 lightDir = vec3(.2229, .1579, -.9620);
const vec3 sunlight = vec3(1., .784, .53);

vec3 meadowSky(vec3 d) {
    float u = .5 + (atan(d.x, -d.z) + .3322) / 6.283185;
    vec3 hdr = textureLod(uEnvMap, vec2(fract(u), acos(clamp(d.y, -1., 1.)) / 3.141593), 0.).rgb * uSettings.envMapParams.x;
    return min(hdr, vec3(48, 41, 34)) * vec3(.44, .66, 1.09);
}

float lit(vec3 p) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 2u, p, .000018, lightDir, 1.6);
    rayQueryProceedEXT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1. : 0.;
}

#include "crop_material.glsl"
#include "stand_light.glsl"
#include "underfoot.glsl"
#include "botany.glsl"

vec3 leafLight(vec3 p, vec3 n, vec3 d, vec3 albedo) {
    float high = smoothstep(.006, .08, p.y);
    vec3 ambient = mix(vec3(.066, .094, .08), vec3(.44, .54, .68), high) * (.81 + .2 * n.y);
    float power = lit(p) * (.35 + .65 * high);
    float nd = dot(n, lightDir);
    float forward = pow(max(.0, dot(d, lightDir)), 9.);
    vec3 trans = mix(vec3(1.), vec3(1.81, 1.45, .76) + vec3(.52, .34, .12) * forward, smoothstep(-.23, .23, -nd));
    float wrap = .175 + .825 * abs(nd);
    float shine = pow(max(.0, dot(n, normalize(lightDir - d))), 46.);
    float film = pow(1. - clamp(dot(-d, n), 0., 1.), 4.);
    return albedo * vec3(.86, .82, 1.03) * (ambient + power * sunlight * wrap * trans * 2.13) +
           sunlight * power * shine * .41 * smoothstep(.0, .21, nd) + vec3(.045, .057, .071) * film * high;
}

vec3 canopyLight(vec3 p, vec3 n, vec3 w, float reach) {
    HitSurface s = traceRayQueryIndirect(p, w, reach * .00087, reach, 2u, true);
    if (!s.hit) return vec3(1.);
    float gap = smoothstep(0., reach, s.t);
    vec3 bounce = s.materialId == 2u ? vec3(.07, .037, .019) : min(vec3(.42), s.color.rgb * vec3(1.01, 1.08, .69));
    return mix(vec3(.17, .205, .135) + bounce, vec3(1.), gap);
}

vec3 waterLight(vec3 p, vec3 n, vec3 d) {
    vec3 r = reflect(d, n);
    float fres = .0204 + .9796 * pow(1. - clamp(dot(-d, n), 0., 1.), 5.);
    vec3 reflection = meadowSky(r);
    float sun = lit(p);
    float h = max(0., dot(r, lightDir));
    reflection += sun * sunlight * (pow(h, 215.) * 42. + pow(h, 44.) * 1.26);
    vec3 through = vec3(.09, .16, .05);
    bool entering = true;
    for (int i = 0; i < 5; i++) {
        vec3 t = refract(d, n, entering ? .75019 : 1.333);
        if (dot(t, t) < .1) t = reflect(d, n);
        d = normalize(t);
        HitSurface s = traceRayQueryIndirect(p, d, .0000016, 2.1, 0xffu, true);
        if (!s.hit) { through = meadowSky(d); break; }
        p = s.pos;
        n = s.normal;
        if (s.materialId != 1u) {
            through = leafLight(p, n, d, s.materialId == 2u ? vec3(.06, .025, .008) : s.color.rgb);
            break;
        }
        entering = s.frontFace;
    }
    return mix(through, reflection, clamp(fres + .035, 0., 1.));
}

vec3 cropSample(vec3 ro, vec3 d, vec2 offset, vec3 skyRay) {
    HitSurface h = traceRayQueryIndirect(ro, d, .018, 65., 0xffu, true);
    if (!h.hit) return vec3(.01, .016, .008);
    vec3 n = h.normal;
    vec3 sun = normalize(vec3(-.59 + .041 * offset.y, .335 + .068 * offset.x, -.76 - .067 * offset.y));
    float light = standVisibility(h.pos, sun);
    float nd = dot(n, sun);
    if (uCam.forward.w > 28.) return vec3(.115 + .4 * abs(nd) * light + .105 * n.y);
    float high = canopyOpenness(h.pos);
    vec3 bounce = canopyLight(h.pos, n, skyRay, .31);
    vec3 sky = vec3(.62, .815, 1.08) * (.79 + .21 * n.y) * bounce;
    if (h.materialId == 2u) {
        float crumbs = cellNoise(h.pos.xz * 161.);
        return h.color.rgb * (.6 + .74 * crumbs) * (sky * .42 + light * max(0., nd) * sunlight * 1.52);
    }
    vec3 a = cropPigment(h);
    bool grain = h.uv.y > 3.5;
    float wrap = .175 + .825 * abs(nd);
    vec3 transmission = mix(vec3(1.), vec3(1.73, 1.38, .65), smoothstep(-.2, .22, -nd));
    float fres = pow(1. - clamp(dot(-d, n), 0., 1.), 4.);
    float spec = pow(max(.0, dot(normalize(sun - d), n)), 48.) * (grain ? .235 : .155);
    vec3 col = a * (sky * (.46 + .86 * high) + vec3(.08, .106, .025) +
                    light * wrap * vec3(3.33, 2.66, 1.49) * (.40 + .60 * high) * transmission);
    col += vec3(.006, .010, .016) * bounce * pow(max(0., n.y), 4.);
    col += light * sunlight * spec + vec3(.048, .064, .091) * fres * bounce;
    return col;
}

vec3 macroSample(vec3 ro, vec3 d, vec3 skyRay) {
    HitSurface h = traceRayQueryIndirect(ro, d, (uCam.forward.w > 17.5 && uCam.forward.w < 19.) ? .044 : .009, 2.1, 0xffu, true);
    if (!h.hit) return meadowSky(d);
    vec3 n = h.normal;
    if (uCam.forward.w > 28.) return vec3(.11 + .39 * lit(h.pos) * abs(dot(n, lightDir)) + .1 * n.y);
    if (h.materialId == 1u) return waterLight(h.pos, n, d);
    float detail = 1. - smoothstep(.16, .42, h.t);
    float keel = exp(-abs(h.uv.x - .5) * 39.);
    vec3 a = h.materialId == 2u ? vec3(.06, .026, .009) : tissue(h.color.rgb, h.uv, detail, keel);
    vec3 bounce = canopyLight(h.pos, n, skyRay, .018);
    return leafLight(h.pos, n, d, a) * mix(vec3(1.), bounce, .44);
}

#ifndef DEW_PASS
void main() {
    ivec2 px = AETHER_THREAD_ID;
    if (px.x >= int(uSettings.width) || px.y >= int(uSettings.height)) return;
    if (uCam.forward.w >= 21. && uCam.forward.w < 22.) { botanyResolve(px); return; }
    if (uCam.forward.w >= 20. && uCam.forward.w < 21.) { underfootResolve(px); return; }
    vec2 sz = 1. / vec2(uSettings.width, uSettings.height);
    vec3 col = vec3(0.);
    bool field = uCam.position.x > 1.5;
    float f = uCam.position.w * .001;
    float aperture = .5 * f / uCam.forward.w;
    float focal = uCam.right.w;
    float spin = 6.283185 * grainHash(vec2(px));
    int count = 8;
    for (int j = 0; j < count; j++) {
        vec2 sub = vec2[8](vec2(1, -3), vec2(-1, 3), vec2(5, 1), vec2(-3, -5), vec2(-5, 5), vec2(-7, -1), vec2(3, 7), vec2(7, -7))[j] * .078125;
        vec4 ray = uCam.invProj * vec4(((vec2(px) + .5 + sub) * sz) * 2. - 1., 1., 1.);
        vec3 dir = normalize(mat3(uCam.invView) * ray.xyz);
        float r = sqrt((float(j) + .5) / 8.);
        float a = 2.399963 * float(j);
        vec3 w = vec3(r * cos(a), sqrt(1. - r * r), r * sin(a));
        float angle = a + .17 * spin;
        vec3 origin = uCam.position.xyz;
        vec3 point = origin + dir * focal / max(.001, dot(dir, uCam.forward.xyz));
        if (uCam.forward.w < 28.) origin += aperture * r * (field ? .49 : .39) * (uCam.right.xyz * cos(angle) + uCam.up.xyz * sin(angle));
        dir = normalize(point - origin);
        if (field) col += cropSample(origin, dir, sub, w);
        else col += macroSample(origin, dir, w);
    }
    col /= float(count);
    if (uCam.forward.w < 28.) {
        float Y = dot(col, vec3(.213, .715, .072));
        col = mix(vec3(Y), col, field ? .89 : .91);
        vec2 screen = (vec2(px) + .5) * sz - .5;
        col *= 1. - .63 * dot(screen, screen);
    }
    col *= 1.16;
    imageStore(uRawRadiance, px, vec4(col, 1.));
    imageStore(uSpecRaw, px, vec4(0., 0., 0., 1.));
}
#endif
