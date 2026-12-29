// Curved rolling pasture deformation with optional HDR panorama or analytic sky.
#pragma once
constexpr float PI = 3.14159265359f;
constexpr float R = (S - 1) * P / (2.f * PI);
constexpr int SW = 1600, SH = 1600;
struct Sod {
    F p;
    float edge;
};
__constant__ F* environment;
D F cross3(F a, F b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
D float smooth5(float u) {
    u = __saturatef(u);
    return u * u * u * (10.f + u * (6.f * u - 15.f));
}
D F sunDir() { return unit({.98f, .142f, -.19f}); }
D F shadowUV(F p) {
    return {(p.z + .194f * p.x) * 19.f + SW * .5f, (p.y - .145f * p.x - 15.f) * 19.f + SH * .5f, p.x + 64.f};
}
D float shadeAt(F p, const unsigned* sun) {
    F s = shadowUV(p);
    int x = int(s.x), y = int(s.y);
    if (x < 2 || x >= SW - 2 || y < 2 || y >= SH - 2) return 1.f;
    float sum = 0.f;
    for (int j = -1; j <= 1; j++) {
        for (int k = -1; k <= 1; k++) {
            float z = __uint_as_float(sun[(y + j) * SW + x + k]);
            sum += 1.f - rise(.18f, 1.6f, z - s.z);
        }
    }
    return sum / 9.f;
}
D float artwork(const F* sdf, float x, float y) {
    if (!sdf) return -5.f;
    float u = x * 64.f + 1024.f, v = y * 64.f + 512.f;
    if (u < 1.f || u > 2046.f || v < 1.f || v > 1022.f) return -5.f;
    int a = int(u), b = int(v), i = a + b * 2048;
    return mix(mix(sdf[i].x, sdf[i + 1].x, u - a), mix(sdf[i + 2048].x, sdf[i + 2049].x, u - a), v - b);
}
__global__ void curl(const Field* ground, const F* sdf, Sod* out, unsigned* sun) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    float x = (i % S + .5f - S * .5f) * P, z = (i / S + .5f - S * .5f) * P;
    Field g = ground[i];
    float s = -z;
    float advance = 1.94f * tanhf((x + 2.f) * .053f) + .32f * sinf(.16f * x);
    float phase = smooth5((c.time - 3.42f + advance + (s > 0.f ? 1.74f : -.83f)) / 12.48f);
    float k = phase / R;
    float theta = s * k;
    float co = cosf(theta), si = sinf(theta);
    float roundY = k > .0001f ? 2.f * sinf(theta * .5f) * sinf(theta * .5f) / k : .5f * k * s * s;
    float roundZ = k > .0001f ? -si / k : -s;
    float seam = rise(45.f, 49.3f, fabsf(z)) * phase;
    float h = mix((.53f + .31f * phase) * g.y, .42f * sinf(.34f * x) + .32f * lattice(x * .34f, 9.f), seam);
    float fluting = .74f * sinf(.18f * x + .4f) + .39f * sinf(.41f * x - 1.2f);
    h += phase * fluting * (1.f - co) * .87f;
    float ripple = 1.43f * sinf(.219f * x - theta + .22f) + .62f * cosf(.33f * x + 2.f * theta - .6f);
    float vault = phase * (.16f + .84f * rise(5.f, 13.f, c.time)) * (1.f - .72f * rise(16.f, 22.f, c.time));
    h += vault * ripple;
    float drift = phase * rise(5.f, 28.f, x);
    roundY += drift * (1.6f * sinf(.086f * x) - .74f);
    roundZ += drift * 2.86f * cosf(.098f * x);
    F axis = {0.f, co, si};
    F p = F{x, roundY, roundZ} + axis * h;

    float edge = -6.f;
    if (sdf && s > 11.f && s < 37.f && fabsf(x) < 20.f && c.time > 16.f) {
        float cone = (R + 8.1f) / (8.1f - p.z);
        float d = artwork(sdf, x * cone, (R - p.y) * cone);
        float t0 = 20.53f + .136f * x + .19f * sinf(s * .93f + x * .53f) + .13f * lattice(x * .64f, s * .8f);
        float lift = smooth5((c.time - t0) / 2.43f);
        edge = d + .135f + .037f * lattice(x * 4.f, z * 4.f) - 2.55f * (1.f - lift);
        float lip = rise(-.98f, .04f, edge);
        p = p - axis * (lip * (.38f + .19f * lattice(x * 1.3f, z * 1.3f)));
    }
    out[i] = {p, edge};
    if (edge > 0.f) return;
    F sp = shadowUV(p + axis * (g.grass * .52f));
    int a = int(sp.x), b = int(sp.y);
    if (unsigned(a) < SW && unsigned(b) < SH) atomicMax(sun + a + SW * b, __float_as_uint(sp.z));
}

D float moor(float x, float z) {
    float range = sqrtf(x * x + z * z);
    float ridge = .37f + .39f * lattice(.006f * x, .006f * z) + .24f * lattice(.014f * x, .014f * z) +
                  .083f * lattice(.035f * x, .035f * z) + .032f * lattice(.085f * x, .085f * z);
    return (range * .113f + 1.1f) * ridge * rise(54.f, 182.f, range) - 1.8f;
}
D F morning(F ray) {
    F r = unit(ray);
    F sun = sunDir();
    float ds = fmaxf(0.f, 1.f - dot(r, sun));
    float az = atan2f(r.x, -r.z);
    F sky;
    if (environment) {
        float tx = 1227.f + (az - 1.379f) * 325.95f;
        tx -= 2048.f * floorf(tx / 2048.f);
        float ty = 512.f - asinf(.52f + .465f * rise(-.15f, 1.f, r.y)) * 325.95f;
        int ix = max(0, min(2047, int(tx)));
        int iy = max(0, min(1022, int(ty)));
        int j = (ix + 1) & 2047;
        F a = blend(environment[iy * 2048 + ix], environment[iy * 2048 + j], tx - ix);
        F b = blend(environment[(iy + 1) * 2048 + ix], environment[(iy + 1) * 2048 + j], tx - ix);
        sky = blend(a, b, ty - iy) * .76f;
    } else {
        // Analytic sunrise sky dome when no external HDR panorama is provided.
        float up = __saturatef(r.y);
        sky = blend(F{.72f, .52f, .34f}, F{.18f, .31f, .56f}, powf(up, .55f));
    }
    float horizon = expf(-6.f * fabsf(r.y - .026f));
    float q = az * 8.1f - c.time * .033f;
    float clouds = lattice(q, 21.f * r.y) + .46f * lattice(2.f * q, 46.f * r.y) + .26f * lattice(4.f * q, 81.f * r.y);
    sky = sky + F{1.f, .635f, .267f} * (.93f * horizon + .025f / (ds + .033f));
    sky = sky + F{.66f, .47f, .31f} * (rise(.12f, .91f, clouds) * .29f);
    sky = sky + F{1.f, .68f, .26f} * (.003f / (ds + .00167f) + 14.f * expf(-ds * 24000.f));
    float cloud = rise(15.f, 21.f, c.time);
    if (r.y < .16f) {
        float lo = 43.f;
        for (float hi = 46.f; hi < 1320.f; hi *= 1.058f) {
            F v = c.pos + r * hi;
            if (v.y < moor(v.x, v.z)) {
                float t = hi;
                for (int i = 0; i < 6; i++) {
                    float mid = .5f * (lo + t);
                    F u = c.pos + r * mid;
                    if (u.y < moor(u.x, u.z)) t = mid;
                    else lo = mid;
                }
                v = c.pos + r * t;
                float dh = moor(v.x, v.z);
                F normal = unit({dh - moor(v.x + 1.f, v.z), 1.f, dh - moor(v.x, v.z + 1.f)});
                float glint = __saturatef(dot(normal, sun)) * (.7f + .28f * lattice(v.x * .45f, v.z * .45f));
                F hills = F{.061f, .075f, .041f} + F{.34f, .28f, .085f} * glint;
                float fog = 1.f - expf(-.00265f * t);
                F air = sky * .65f + F{.42f, .32f, .24f} * .35f;
                sky = blend(sky, blend(hills, air, fog), 1.f - .62f * cloud);
                break;
            }
            lo = hi;
        }
    }
    return sky + F{1.57f, .81f, .248f} * (cloud * (.76f + .52f * r.y));
}
D F underneath(const Field*, const Flow*, int x, int y) {
    if (c.clay) return {.75f, .75f, .75f};
    return morning(c.f + c.r * ((x - c.w * .5f) / (c.w * c.lens)) + c.u * ((c.h * .5f - y) / (c.w * c.lens)));
}

D float wedge(float ax, float ay, float bx, float by) { return ax * by - ay * bx; }
D void earth(F a, F b, F d, float e0, float e1, float e2, unsigned colour, Z* buf) {
    if (fminf(a.z, fminf(b.z, d.z)) < .45f) return;
    float ux = b.x - a.x, uy = b.y - a.y, vx = d.x - a.x, vy = d.y - a.y;
    float det = wedge(ux, uy, vx, vy);
    if (fabsf(det) < .000001f) return;
    float inv = 1.f / det;
    int x0 = max(0, int(floorf(fminf(a.x, fminf(b.x, d.x)))));
    int y0 = max(0, int(floorf(fminf(a.y, fminf(b.y, d.y)))));
    int x1 = min(c.w - 1, int(ceilf(fmaxf(a.x, fmaxf(b.x, d.x)))));
    int y1 = min(c.h - 1, int(ceilf(fmaxf(a.y, fmaxf(b.y, d.y)))));
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float dx = x + .5f - a.x, dy = y + .5f - a.y;
            float f = wedge(dx, dy, vx, vy) * inv, g = wedge(ux, uy, dx, dy) * inv;
            if (f < -.00001f || g < -.00001f || f + g > 1.00001f) continue;
            if (e0 + f * (e1 - e0) + g * (e2 - e0) > 0.f) continue;
            float z = a.z + f * (b.z - a.z) + g * (d.z - a.z);
            atomicMax(buf + y * c.w + x, (Z(__float_as_uint(128.f - z)) << 32) | colour);
        }
    }
}
D F turn(F a, F tx, F normal, F tz) { return tx * a.x + normal * a.y + tz * a.z; }
__global__ void pasture(const Field* ground, const Sod* out, const Flow* winds, const F* shapes, Z* buf, const unsigned* sun) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    int xi = i % S, zi = i / S;
    F p = out[i].p, cam = proj(p);
    float edge = out[i].edge;
    if (cam.z < .75f || edge > .26f) return;
    float m = 1.09f * c.w * c.lens / cam.z;
    if (fabsf(cam.x - c.w * .5f) > c.w * .5f + m || fabsf(cam.y - c.h * .5f) > c.h * .5f + m) return;
    Field g = ground[i];
    Flow wind = winds[i];
    float x = (xi + .5f - S * .5f) * P, z = (zi + .5f - S * .5f) * P;
    int right = i + (xi < S - 1), down = i + S * (zi < S - 1);
    F dx = out[right].p - out[i - (xi > 0)].p;
    F dz = out[down].p - out[i - S * (zi > 0)].p;
    F n = unit(cross3(dz, dx)), tx = unit(dx), tz = unit(cross3(tx, n));
    F view = unit(c.pos - p), light = sunDir();
    float incidence = dot(n, light);
    float openness = shadeAt(p + n * (g.grass * .79f), sun);
    float up = n.y * .5f + .5f;
    float sunlit = rise(-.31f, .58f, incidence) * (.10f + .90f * openness) * (.53f + .54f * wind.light);
    float glancing = powf(fmaxf(0.f, -dot(view, light)), 6.f);
    float bounce = (.119f + .106f * up) * (.66f + .56f * wind.light);
    float vaultLight = rise(7.f, 13.f, c.time);
    float litGround = rise(-.62f, .8f, dot(n, unit({.76f, .18f, .44f})));
    bounce += vaultLight * (.14f + .49f * litGround) * (.21f + .79f * wind.light);
    sunlit += vaultLight * rise(-.18f, .73f, dot(n, unit({-.35f, .59f, .68f}))) * (.12f + .32f * wind.light);
    float back = rise(-.88f, .02f, edge);
    float gold = rise(-.77f, .04f, edge);

    float fog = 1.f - expf(-(.000048f + .000061f * glancing) * cam.z * cam.z);
    fog += .085f * rise(18.f, 48.f, cam.z);
    F airlight = F{.42f, .398f, .339f} + F{1.09f, .615f, .244f} * (glancing * .67f);

    float strength = len({wind.x, 0.f, wind.z});
    float sheen = .86f + .49f * rise(.25f, 1.4f, strength);
    F pigment = tint(g.dry, 1.f);
    F loam = blend(F{.108f, .057f, .028f}, pigment * .65f, g.cover * .8f);
    F earthlight = loam * ((bounce + sunlit * .56f) * (.58f + .48f * rnd(i + 3024)));
    earthlight = blend(earthlight, F{.137f, .066f, .027f}, back * .62f);
    earthlight = blend(earthlight, airlight, fog);
    if (c.clay) earthlight = F{.22f, .22f, .22f} * (.82f + incidence * .42f);
    if (xi < S - 1 && zi < S - 1) {
        F b = proj(out[right].p), d = proj(out[down].p), e = proj(out[down + 1].p);
        unsigned soil = pack(earthlight);
        earth(cam, b, d, edge, out[right].edge, out[down].edge, soil, buf);
        earth(e, d, b, out[down + 1].edge, out[down].edge, out[right].edge, soil, buf);
    }
    if (edge > 0.f || cam.z < .96f) return;
    float heading = rnd(i * 17) * 6.283185f;
    float ripe = rise(-.25f, .62f, lattice(x * .71f, z * .64f) + .42f * lattice(x * 2.3f, z * 2.1f));
    F halfV = unit(view + light);
    float breeze = .044f * sinf(x * 2.3f + z * 1.47f + c.time * 4.12f);
    float dist = cam.z;
    F fill = pigment * ((bounce + .99f * sunlit) * sheen) * .85f;
    fill = blend(fill, airlight, fog);
    if (c.clay) fill = {.32f, .32f, .32f};
    for (int j = 0; j < 7; j++) {
        unsigned seed = h32(i * 13 + j);
        if (rnd(seed + 17) > g.cover) continue;
        float az = heading + j * 2.39996f + .91f * rnd(seed + 5);
        float cs = cosf(az), sn = sinf(az);
        float age = rnd(seed + 6);
        bool ear = age > .999f - .012f * ripe - .004f * rise(.34f, .8f, g.dry);
        float L = g.grass * (.65f + .61f * rnd(seed + 3)) * (ear ? 1.26f : 1.f) * (1.f - .68f * back);
        float width = (.0074f + .0094f * rnd(seed + 7)) * (ear ? .73f : 1.f);
        float dry = ear ? .76f : g.dry + .38f * (age - .46f) + .055f * (rnd(seed + 11) - .5f);
        F leaf = tint(dry, .69f + .66f * rnd(seed + 8));
        float gain = .84f + .29f * rnd(seed + 9);
        float ux = wind.x * gain + .045f * cs + breeze, uz = wind.z * gain + .044f * sn - .57f * breeze;
        float bend = sqrtf(ux * ux + uz * uz + 1e-7f);
        float rotX = ux / bend, rotZ = uz / bend;
        const F* shape = shapes + 4 * (seed & 16383);
        F origin = p + tx * ((rnd(seed + 1) - .5f) * P) + tz * ((rnd(seed + 2) - .5f) * P) - n * .009f;
        F last = proj(origin);
        float h = 0.f;
        for (int k = 0; k < 4; k++) {
            float f = (k + .5f) * .25f;
            F rest = shape[k];
            float piece = len(rest) * L;
            F a = unit({cs * rest.x + sn * rest.z, rest.y, sn * rest.x - cs * rest.z});
            float angle = bend * f * (1.97f - .91f * f);
            float along = a.x * rotX + a.z * rotZ;
            float co = cosf(angle), si = sinf(angle);
            float delta = along * (co - 1.f) + si * a.y;
            F local = {a.x + delta * rotX, a.y * co - along * si, a.z + delta * rotZ};
            F tangent = turn(local, tx, n, tz);
            h += piece * local.y;
            origin = origin + tangent * piece;
            F next = proj(origin);
            if (next.z < .46f) break;
            F normal = unit(cross3(tangent, tx * cs + tz * sn));
            float fwd = fabsf(dot(normal, light));
            float spec = dot(tangent, halfV);
            float wax = expf(-30.f * spec * spec) * (.11f + .89f * fabsf(dot(normal, halfV)));
            float tip = f * (1.6f - .6f * f);
            float ao = .20f + .80f * rise(.04f, .49f, h);
            float diff = .39f + .78f * fwd;
            float lightness = (bounce * (1.05f + .72f * tip) + sunlit * diff * ao * (1.64f + 1.1f * glancing)) * (.48f + .75f * tip) * sheen;
            F colour = leaf * lightness + F{1.f, .79f, .39f} * (sunlit * tip * ao * wax * .53f + gold * (.35f + tip));
            if (ear && k == 3) colour = colour * 1.36f;
            colour = blend(colour, airlight, fog);
            if (c.clay) colour = F{.44f, .44f, .44f} * (.39f + .37f * incidence + .52f * tip) * (.27f + .73f * openness);
            float w = width * c.w * c.lens / dist * (.53f + .72f * fabsf(dot(normal, view)));
            float w0 = w * (1.06f - .14f * k), w1 = w * (.92f - .14f * k);
            if (k == 3) {
                w1 = w * .082f;
                if (ear) {
                    w0 = w * 1.25f;
                    w1 = w * .21f;
                    if (dist < 18.f) {
                        F side = tx * cs + tz * sn;
                        for (int row = 0; row < 10; row++) {
                            float rank = .085f + .079f * row;
                            float dw = (row & 1 ? 1.f : -1.f) * (.011f - .005f * rank);
                            F stem = origin - tangent * (piece * (1.f - rank));
                            F elbow = stem + side * dw + tangent * (.135f * piece);
                            F awn = elbow + side * (dw * .58f) + tangent * (piece * (.106f + .09f * rnd(seed + row)));
                            float gauge = w * (1.f - rise(14.f, 18.f, dist));
                            F fleck = colour * (.62f + .58f * rnd(seed + row));
                            stroke(proj(stem), proj(elbow), gauge * .55f, gauge * .21f, fleck, fill, buf);
                            stroke(proj(elbow), proj(awn), gauge * .11f, .018f, colour, fill, buf);
                        }
                    }
                }
            }
            stroke(last, next, w0, w1, colour, fill, buf);
            last = next;
        }
    }
}
