// Standalone GPU aerial grass renderer (~22M blades across a 1792x1792 heightfield).
// World coordinates are metres (Y-up).
#include "flow.cuh"

using Z = unsigned long long;
constexpr int S = 1792;
constexpr float P = .055f;
struct Field {
    float y, grass, dry, cover;
};
struct Flow {
    float x, z, press, light;
};
struct Camera {
    float time;
    F pos, f, r, u;
    float lens;
    int clay, w, h;
};
__constant__ Camera c;
D float rnd(unsigned seed) { return float(h32(seed) & 65535) * .00001525902f; }
D float mix(float a, float b, float k) { return a + (b - a) * k; }
D F blend(F a, F b, float k) { return a + (b - a) * k; }
D float rise(float a, float b, float x) { return cubic((x - a) / (b - a)); }
D int indexAt(float x, float z) {
    return min(S - 1, max(0, int(z / P + S * .5f))) * S + min(S - 1, max(0, int(x / P + S * .5f)));
}
D float swell(float x, float z) {
    return .87f * sinf(.195f * x - .101f * z + .62f) + .72f * cosf(.267f * z + .054f * x - 1.3f) +
           1.6f * sinf(.124f * z + .063f * x) + .44f * lattice(.132f * x, .117f * z) +
           .084f * lattice(.65f * x, .61f * z);
}
__global__ void seed(Field* map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    float x = (i % S + .5f - S * .5f) * P, z = (i / S + .5f - S * .5f) * P;
    float m = lattice(.22f * x, .24f * z), clod = lattice(4.4f * x, 5.f * z), b = lattice(.9f * x, .87f * z);
    float edge = lattice(2.f * x - 16.f, 3.f * z);
    float soil = .46f * lattice(x * .071f + 2.f, z * .09f) + .31f * m + .19f * b + .14f * edge + .13f * clod;
    float run = z + 11.f + 2.5f * sinf(.19f * x) + .35f * b;
    float path = 1.f - rise(.04f, .39f, fabsf(fabsf(run) - .73f));
    float bare = rise(.31f, .59f, soil + .21f * path) * mix(.26f, 1.f, rise(9.f, 15.f, sqrtf(x * x + z * z * 1.91f)));
    float dry = __saturatef(.31f + soil * .82f + .29f * lattice(x * .12f, z * .143f - 2.f) + .13f * edge + .11f * clod);
    float height = (.61f + .13f * m + .081f * clod + .11f * b - .18f * dry) * (1.f - .61f * bare) * (1.f - .22f * path);
    map[i] = {swell(x, z) + .017f * clod + .025f * edge - .032f * path, height, dry, 1.f - .9f * bare};
}
#ifdef CROSSWIND
#include "crosswind.cuh"
#else
D float pulse(float dt) {
    if (dt < -1.3f || dt > 5.7f) return 0.f;
    float v = expf(-dt * dt * 6.2f);
    float tail = dt - .87f;
    return v * 1.74f - 1.27f * expf(-tail * tail * 6.4f) + .96f * expf(-6.f * (dt - 1.83f) * (dt - 1.83f)) -
           .71f * expf(-5.f * (dt - 2.88f) * (dt - 2.88f)) + .41f * expf(-4.f * (dt - 4.f) * (dt - 4.f));
}
#endif
__global__ void load(const Field* map, const F* sdf, Flow* state
#ifdef CROSSWIND
                     , const AirCell* previous, const AirCell* current, float tween
#endif
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    float x = (i % S + .5f - S * .5f) * P, z = (i / S + .5f - S * .5f) * P, t = c.time;
    float a = lattice(x * .33f + 7.f, z * .29f), b = lattice(.97f * x, .96f * z);
    F wind = air({x * 103.f, 0.f, z * 106.f}, t * .64f);
    float breeze = .56f + .58f * lattice(x * .16f - t * .43f, z * .32f - t * .15f);
    float u = .077f + wind.x * .32f * breeze + .083f * a;
    float v = -.07f + wind.z * .38f + .066f * b;
#ifdef CROSSWIND
    float gx = x / spacing + M * .5f - .5f, gz = z / spacing + M * .5f - .5f;
    F s = blend(interpolateWind<true>(previous, gx, gz), interpolateWind<true>(current, gx, gz), tween);
    float compliance = .73f + .48f * map[i].grass + .087f * b;
    u += s.x * compliance;
    v += s.z * compliance;
#else
    float ax = x + 15.f, az = z + 5.f, bx = x - 12.f, bz = z - 6.f;
    float ra = sqrtf(ax * ax + az * az + 1.8f), rb = sqrtf(bx * bx + bz * bz + 2.f);
    float ta = 4.46f + ra * .379f + .16f * a + .055f * b;
    float tb = 7.05f + rb * .328f - .13f * a + .052f * b;
    float pa = pulse(t - ta) / ra, pb = pulse(t - tb) / rb;
    u += pa * ax + pb * bx;
    v += pa * az + pb * bz;
    float radius = sqrtf(.37f * x * x + z * z + .25f);
    float wash = .73f * pulse(t - 19.4f - radius * .304f - .11f * a) / radius;
    u += wash * .58f * x;
    v += wash * z;
#endif
    float bend = sqrtf(u * u + v * v + .000001f);
#ifdef SHOCK
    float scale = bend > 1.e-5f ? 2.02f * tanhf(.58f * bend) / bend : 1.17f;
#else
    float scale = fminf(1.21f, 1.64f / bend);
#endif
    u *= scale;
    v *= scale;
    float q = 0.f;
#ifdef SHOCK
    q = .88f * rise(1.25f, 1.96f, bend * scale);
#endif
#ifndef FOLD
    if (sdf && t > 15.f && fabsf(x) < 15.8f && fabsf(z) < 7.8f) {
        F d = sdf[int(z * 64.f + 512.f) * 2048 + int(x * 64.f + 1024.f)];
#ifdef CROSSWIND
#ifdef SHOCK
        float lateral = .415f * x + .91f * z;
        float at = 17.62f + (.91f * x - .415f * z + .018f * lateral * lateral) / 7.6f + .09f * a + .13f * map[i].grass;
#else
        float at = 17.42f + .171f * x - .102f * z + .23f * a + .089f * b + .42f * map[i].grass;
#endif
#else
        float at = 15.63f + .345f * sqrtf(x * x + (z + .2f) * (z + .2f)) + .19f * a + .11f * b;
#endif
        float settle = rise(0.f, 1.19f, t - at);
        float rim = rise(-.12f, .11f, d.x + .027f * b);
#ifdef SHOCK
        float imprint = settle * rim;
        float transient = q;
        q = imprint;
#else
        q = settle * rim;
#endif
        float axis = atan2f(d.y, -d.z) + .43f * a + .18f * b;
        if (sinf(axis) > .1f) axis += 3.14159265f;
        float comb = .5f * axis - .66f;
        float lock = 1.84f + .046f * a;
        u = mix(u, lock * cosf(comb), q);
        v = mix(v, lock * sinf(comb), q);
        float skirt = expf(-fabsf(d.x) * 2.3f) * settle * (1.f - rim);
        u += d.y * .39f * skirt;
        v += d.z * .39f * skirt;
#ifdef SHOCK
        q = fmaxf(transient, imprint);
#endif
    }
#endif
    float sunshade = rise(-.51f, .27f, .26f + lattice(.089f * x - t * .057f, .077f * z + .19f) + .19f * a);
    state[i] = {u, v, q, .17f + .83f * sunshade};
}
D float top(Field g, Flow v) {
    return g.y + g.grass * mix(.87f - .18f * (v.x * v.x + v.z * v.z), .13f, v.press) * (.6f + .4f * g.cover);
}
D F tint(float dry, float variation) {
    F leaf = blend({.033f, .098f, .014f}, {.126f, .211f, .035f}, rise(.02f, .6f, dry));
    leaf = blend(leaf, {.39f, .275f, .088f}, rise(.48f, 1.06f, dry));
    return leaf * variation;
}
D float haze(float dist) { return .42f * rise(22.f, 73.f, dist) * (1.f - rise(.32f, .92f, -c.f.y)); }
D F mist(F col, float dist) { return blend(col, {.68f, .572f, .377f}, haze(dist)); }
D unsigned pack(F col) {
    return (unsigned(__saturatef(col.x * .5f) * 1023.f) << 20) |
           (unsigned(__saturatef(col.y * .5f) * 1023.f) << 10) |
           unsigned(__saturatef(col.z * .5f) * 1023.f);
}
D F unpack(unsigned v) {
    return F{float(v >> 20), float((v >> 10) & 1023), float(v & 1023)} * (2.f / 1023.f);
}
D F proj(F p) {
    F a = p - c.pos;
    float dist = dot(a, c.f), k = c.w * c.lens / dist;
    return {c.w * .5f + k * dot(a, c.r), c.h * .5f - k * dot(a, c.u), dist};
}
D void stroke(F a, F b, float w0, float w1, F light, F fill, Z* buf) {
    float dx = b.x - a.x, dy = b.y - a.y;
    bool across = fabsf(dx) > fabsf(dy);
    float along = across ? dx : dy, other = across ? dy : dx;
    float p = across ? a.x : a.y, q = across ? a.y : a.x;
    int lo = int(floorf(fminf(p, p + along))), hi = int(floorf(fmaxf(p, p + along)));
    float inv = fabsf(along) > .001f ? 1.f / along : 0.f;
    float slant = sqrtf(1.f + other * inv * other * inv);
    for (int j = lo; j <= hi; j++) {
        float f = __saturatef((j + .5f - p) * inv);
        float y = q + f * other, r = .5f * mix(w0, w1, f) * slant;
        int b0 = int(floorf(y - r)), b1 = int(floorf(y + r));
        float dist = mix(a.z, b.z, f);
        for (int k = b0; k <= b1; k++) {
            int xx = across ? j : k, yy = across ? k : j;
            if ((unsigned)xx >= c.w || (unsigned)yy >= c.h) continue;
            float area = fminf(1.f, fminf(k + 1.f, y + r) - fmaxf((float)k, y - r));
            if (area < .035f) continue;
            Z key = Z(__float_as_uint(128.f - dist - .072f * (1.f - area))) << 32;
            atomicMax(buf + yy * c.w + xx, key | pack(blend(fill, light, area)));
        }
    }
}

#ifdef FOLD
#include "fold.cuh"
#else
constexpr int SW = 4608, SH = 1792;
D F lightspace(F p) {
    float depth = .679f * p.x - .734f * p.z;
    return {(.734f * p.x + .679f * p.z) * 53.f + SW * .5f, (p.y - .275f * depth) * 53.f + SH * .5f, depth};
}
D float transmissive(F pt, unsigned* sunmap) {
    F s = lightspace(pt);
    int x = int(s.x), y = int(s.y);
    if (x < 1 || y < 1 || x >= SW - 1 || y >= SH - 1) return .75f;
    float vis = 0.f;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            float z = __uint_as_float(sunmap[(y + b) * SW + x + a]) - 96.f;
            vis += .25f * (1.f - rise(.028f, .33f, z - s.z));
        }
    }
    return vis;
}
template <bool SHADOW>
__global__ void canopy(const Field* map, const Flow* winds, const F* shapes, Z* buf, unsigned* sunmap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    float x = (i % S + .5f - S * .5f) * P, z = (i / S + .5f - S * .5f) * P;
    Field g = map[i];
    F p = {x, g.y, z};
    F centre = proj(p);
    float margin = c.w * c.lens * (SHADOW ? 6.f : 1.05f) / fmaxf(1.f, centre.z);
    if (centre.z < 2.f || fabsf(centre.x - c.w * .5f) > c.w * .5f + margin ||
        fabsf(centre.y - c.h * .5f) > c.h * .5f + margin)
        return;
    Flow v = winds[i];
    F sun = unit({.679f, .275f, -.734f}), view = unit(c.pos - p), halfway = unit(view + sun);
    float shade = -1.f;
    for (int k = 1; k <= 9; k++) {
        float d = k * (.048f + .014f * k);
        int other = indexAt(x + d * sun.x, z + d * sun.z);
        shade = fmaxf(shade, top(map[other], winds[other]) - g.y - d * sun.y);
    }
    float slope = (map[indexAt(x + .27f * sun.x, z + .27f * sun.z)].y - g.y) / .27f;
    float radiant = v.light * fmaxf(.13f, 1.f - 2.38f * slope);
    float strong = sqrtf(v.x * v.x + v.z * v.z);
    float flutter = sinf(3.6f * c.time + x * 1.68f + z * 2.1f) * .048f;
    float carrier = .75f + .68f * rise(.29f, 1.54f, strong);
    float baseY = g.grass * (.79f - .21f * strong);
    float ambient = .15f + .15f * rnd(i + 771);
    float lowlight = rise(-.11f, .21f, baseY - shade);
    F straw = {.37f, .319f, .136f};
    F basal = blend(tint(g.dry, 1.f), straw, v.press * .8f);
    F fill = mist(basal * ((ambient + 1.11f * radiant * lowlight) * carrier), centre.z);
    if (c.clay) fill = F{.28f, .28f, .28f};
    float heading = rnd(i * 17) * 6.283185f;
    float ripe = rise(-.25f, .62f, lattice(x * .71f, z * .64f) + .42f * lattice(x * 2.3f, z * 2.1f));
    for (int j = 0; j < 7; j++) {
        unsigned seed = h32(i * 13 + j);
        if (rnd(seed + 17) > g.cover) continue;
        F loc = {x + (rnd(seed + 1) - .5f) * P * 1.19f, g.y - .012f, z + (rnd(seed + 2) - .5f) * P * 1.19f};
        float az = heading + j * 2.39f + .91f * rnd(seed + 5);
        float cs = cosf(az), sn = sinf(az);
        float age = rnd(seed + 6);
        bool ear = age > .998f - .019f * ripe - .006f * rise(.34f, .8f, g.dry);
        float L = g.grass * (.66f + .57f * rnd(seed + 3)) * (ear ? 1.21f : 1.f);
        float width = (.0071f + .0091f * rnd(seed + 7)) * (ear ? .74f : 1.f);
        float dry = ear ? .84f : g.dry + .39f * (age - .46f) + .055f * (rnd(seed + 11) - .5f);
        float leafGain = .68f + .65f * rnd(seed + 8);
        F leaf = blend(tint(dry, leafGain), straw * leafGain, v.press * .78f);
        float gain = mix(.84f + .29f * rnd(seed + 9), 1.f, v.press);
        float ux = v.x * gain + (.04f * cs + flutter) * (1.f - v.press);
        float uz = v.z * gain + (.051f * sn - .57f * flutter) * (1.f - v.press);
        float bend = sqrtf(ux * ux + uz * uz + 1e-7f);
        float rotX = ux / bend, rotZ = uz / bend;
        const F* shape = shapes + 4 * (seed & 16383);
        F last = proj(loc);
        for (int k = 0; k < 4; k++) {
            float s = (k + .5f) * .25f;
            F rest = shape[k];
            float piece = len(rest) * L;
            F a = unit({cs * rest.x + sn * rest.z, rest.y, sn * rest.x - cs * rest.z});
            float angle = bend * mix(s * (1.97f - .91f * s), .94f - .18f * s, v.press);
            float flatten = v.press * .94f;
            a = unit(blend(a, {0.f, 1.f, 0.f}, flatten));
            float along = a.x * rotX + a.z * rotZ;
            float co = cosf(angle), si = sinf(angle);
            float delta = along * (co - 1.f) + si * a.y;
            F tangent = {a.x + delta * rotX, a.y * co - along * si, a.z + delta * rotZ};
            F origin = loc;
            loc = loc + tangent * piece;
            loc.y = fmaxf(loc.y, map[indexAt(loc.x, loc.z)].y + .004f + .011f * age);
            if (SHADOW) {
                F start = lightspace(origin), end = lightspace(loc);
                int samples = min(12, 1 + (int)fmaxf(fabsf(end.x - start.x), fabsf(end.y - start.y)));
                for (int n = 0; n < samples; n++) {
                    F b = blend(start, end, (n + .5f) / samples);
                    if ((unsigned)int(b.x) < SW && (unsigned)int(b.y) < SH)
                        atomicMax(sunmap + int(b.y) * SW + int(b.x), __float_as_uint(96.f + b.z));
                }
                continue;
            }
            F next = proj(loc);
            F across = unit(F{cs, 0.f, sn} - tangent * (cs * tangent.x + sn * tangent.z));
            F n = {tangent.y * across.z - tangent.z * across.y,
                   tangent.z * across.x - tangent.x * across.z,
                   tangent.x * across.y - tangent.y * across.x};
            float height = loc.y - g.y;
            float visibility = rise(-.14f, .16f, height - shade);
            float open = transmissive(blend(origin, loc, .6f), sunmap);
            float lit = radiant * (.032f + .968f * open) * (.34f + .66f * visibility);
            float diff = .39f + .8f * fabsf(dot(n, sun));
            float spec = dot(tangent, halfway);
            float wax = expf(-44.f * spec * spec) * (.13f + .87f * fabsf(dot(n, halfway)));
            float tip = s * (1.6f - .6f * s);
            float sh = (.12f + .204f * tip + 2.75f * lit * diff) * (.47f + .75f * tip) * carrier;
            F colour = leaf * sh + F{1.f, .84f, .56f} * (lit * tip * wax * .38f);
            if (ear && k == 3) colour = colour * 1.25f;
            colour = mist(colour, centre.z);
            if (c.clay) colour = F{.42f, .42f, .42f} * (.33f + (.34f + diff) * visibility);
            float w = width * c.w * c.lens / centre.z * (.52f + .64f * fabsf(dot(n, view)));
            float w0 = w * (1.06f - .14f * k), w1 = w * (.92f - .14f * k);
            if (k == 3) {
                w1 = w * .13f;
                if (ear) {
                    w0 = w * 2.27f;
                    w1 = w * .54f;
                }
            }
            stroke(last, next, w0, w1, colour, fill, buf);
            last = next;
        }
    }
}
D F underneath(const Field* map, const Flow* winds, int x, int y) {
    F ray = c.f + c.r * ((x - c.w * .5f) / (c.w * c.lens)) + c.u * ((c.h * .5f - y) / (c.w * c.lens));
    float distance = -c.pos.y / ray.y;
    int idx = 0;
    for (int k = 0; k < 6; k++) {
        F p = c.pos + ray * distance;
        idx = indexAt(p.x, p.z);
        distance = mix(distance, (map[idx].y - c.pos.y) / ray.y, .77f);
    }
    Field g = map[idx];
    Flow v = winds[idx];
    float edge = rise(22.f, 51.f, distance);
    float shade = (.24f + .5f * v.light) * (.78f + .36f * rnd(idx));
    F col = blend({.081f, .046f, .025f}, tint(g.dry, .46f + edge * .55f), g.cover) * shade;
    if (c.clay) return {.15f, .15f, .15f};
    return mist(col, distance);
}
#endif
D unsigned char printColour(float val) {
    float x = val * 1.17f;
    float dye = (x * (2.09f * x + .215f) / (x * (2.09f * x + 1.16f) + .29f));
    return (unsigned char)(255.f * __saturatef(.009f + .978f * powf(dye, .456f)) + .5f);
}
__global__ void resolve(const Field* map, const Flow* winds, Z* buf, F* sum, uchar3* image, int sample, int samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (c.w * c.h) / 4) return;
    int x = (i % (c.w / 2)) * 2, y = (i / (c.w / 2)) * 2;
    F colour = {0.f, 0.f, 0.f};
    float missing = 0.f;
    for (int j = -1; j < 3; j++) {
        for (int k = -1; k < 3; k++) {
            int ix = max(0, min(c.w - 1, x + j)), iy = max(0, min(c.h - 1, y + k));
            Z val = buf[ix + iy * c.w];
            float weight = (j < 0 || j == 2 ? .095f : .405f) * (k < 0 || k == 2 ? .095f : .405f);
            if (val) colour = colour + unpack((unsigned)val) * weight;
            else missing += weight;
        }
    }
    if (missing > 0.f) colour = colour + underneath(map, winds, x, y) * missing;
    float vignette = 1.f - .39f * ((x / (float)c.w - .5f) * (x / (float)c.w - .5f) +
                                   (y / (float)c.h - .5f) * (y / (float)c.h - .5f));
    colour = colour * vignette;
    if (!c.clay) {
        float l = dot(colour, {.213f, .715f, .072f});
        colour = blend(colour, {l, l, l}, .16f);
        colour = {colour.x * 1.08f, colour.y, colour.z * .86f};
    }
    if (sample) colour = colour + sum[i];
    if (sample + 1 < samples) {
        sum[i] = colour;
        return;
    }
    colour = colour * (1.f / samples);
    image[i] = {printColour(colour.x), printColour(colour.y), printColour(colour.z)};
}

template <class T>
T* allocate(size_t n) {
    T* ptr = nullptr;
    CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}
F* upload(const std::string& name, size_t n) {
    std::vector<F> data(n);
    std::ifstream f(name, std::ios::binary);
    if (!f || !f.read(reinterpret_cast<char*>(data.data()), n * sizeof(F))) {
        fprintf(stderr, "Failed to read %s (%zu float3 entries)\n", name.c_str(), n);
        exit(3);
    }
    auto dst = allocate<F>(n);
    CHECK(cudaMemcpy(dst, data.data(), n * sizeof(F), cudaMemcpyHostToDevice));
    return dst;
}
bool fileExists(const std::string& name) {
    std::ifstream f(name, std::ios::binary);
    return f.good();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s <width> <out.rgb> <samples> [--curves path] [--basis path] [--comb path] [--sky path] [--no-imprint]\n",
                argv[0]);
        return 1;
    }
    int w = atoi(argv[1]);
    int samples = atoi(argv[3]);
    if (w < 64 || (w & 1) || samples < 1) return 1;
    int h = w / 2;

    std::string outPath = argv[2];
    std::string curvesPath = "curves.bin";
    std::string basisPath = "basis.txt";
    std::string combPath = "comb.bin";
    std::string skyPath = "sky.bin";
    bool noImprint = false;
    bool explicitComb = false;
    bool explicitSky = false;

    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--no-imprint") {
            noImprint = true;
        } else if (arg == "--curves" && i + 1 < argc) {
            curvesPath = argv[++i];
        } else if (arg == "--basis" && i + 1 < argc) {
            basisPath = argv[++i];
        } else if (arg == "--comb" && i + 1 < argc) {
            combPath = argv[++i];
            explicitComb = true;
        } else if (arg == "--sky" && i + 1 < argc) {
            skyPath = argv[++i];
            explicitSky = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    Camera view{};
    view.w = w * 2;
    view.h = h * 2;
    auto map = allocate<Field>(S * S);
    auto wind = allocate<Flow>(S * S);
    auto buf = allocate<Z>(size_t(w) * h * 4);
    auto sunmap = allocate<unsigned>(size_t(SW) * SH);
    auto sum = allocate<F>(size_t(w) * h);
    auto image = allocate<uchar3>(size_t(w) * h);
    auto shapes = upload(curvesPath, 16384 * 4);

    F* sdf = nullptr;
    if (!noImprint && (explicitComb || fileExists(combPath))) {
        sdf = upload(combPath, 2048 * 1024);
    }
#ifdef FOLD
    auto surface = allocate<Sod>(S * S);
    F* sky = nullptr;
    if (explicitSky || fileExists(skyPath)) {
        sky = upload(skyPath, 2048 * 1024);
    }
    CHECK(cudaMemcpyToSymbol(environment, &sky, sizeof(sky)));
#endif

    std::vector<uchar3> picture(size_t(w) * h);
    std::ifstream path(basisPath);
    if (!path) {
        fprintf(stderr, "Failed to open basis file %s\n", basisPath.c_str());
        return 2;
    }
    FILE* out = fopen(outPath.c_str(), "wb");
    if (!out) return 2;

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    constexpr int fieldBlocks = (S * S + 127) / 128;
    const int pixelBlocks = (w * h + 127) / 128;
    seed<<<fieldBlocks, 128>>>(map);
#ifdef CROSSWIND
    Crosswind windfield;
    windfield.init(map);
#endif
    int frame = 0;
    int sample = 0;
    while (path >> view.time) {
        for (F* p : {&view.pos, &view.f, &view.r, &view.u}) path >> p->x >> p->y >> p->z;
        if (!(path >> view.lens >> view.clay)) return 4;
        if (sample == 0) CHECK(cudaEventRecord(a));
        CHECK(cudaMemcpyToSymbol(c, &view, sizeof(Camera)));
        CHECK(cudaMemset(buf, 0, size_t(w) * h * 4 * sizeof(Z)));
#ifdef CROSSWIND
        float tween = windfield.step(view.time);
        load<<<fieldBlocks, 128>>>(map, sdf, wind, windfield.next, windfield.now, tween);
#else
        load<<<fieldBlocks, 128>>>(map, sdf, wind);
#endif
        CHECK(cudaMemset(sunmap, 0, size_t(SW) * SH * sizeof(unsigned)));
#ifdef FOLD
        curl<<<fieldBlocks, 128>>>(map, sdf, surface, sunmap);
        pasture<<<fieldBlocks, 128>>>(map, surface, wind, shapes, buf, sunmap);
#else
        canopy<true><<<fieldBlocks, 128>>>(map, wind, shapes, buf, sunmap);
        canopy<false><<<fieldBlocks, 128>>>(map, wind, shapes, buf, sunmap);
#endif
        resolve<<<pixelBlocks, 128>>>(map, wind, buf, sum, image, sample, samples);
        if (++sample < samples) continue;
        sample = 0;
        CHECK(cudaEventRecord(b));
        CHECK(cudaMemcpy(picture.data(), image, size_t(w) * h * 3, cudaMemcpyDeviceToHost));
        float ms = 0.f;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        if (fwrite(picture.data(), 3, size_t(w) * h, out) != size_t(w) * h) return 5;
        printf("FRAME %d %.3f\n", frame++, ms);
        fflush(stdout);
    }
    return fclose(out);
}
