// Transport two horizontal wind components across the terrain. Coordinates in metres.
// One 22 cm cell covers 4x4 growth sites. The local lean is an angular spring.
// 2D forced advection with drag (not a pressure-projected atmosphere).
#pragma once
constexpr int M = S / 4;
constexpr float spacing = P * 4.f;
constexpr int rate = 48;
struct AirCell {
    float vx, vz, leanX, leanZ, dx, dz;
};
struct Bank {
    float slopeX, slopeZ, drag, stiff;
};
D float fetchY(const Field* ground, float x, float z) {
    return ground[indexAt(x, z)].y;
}
__global__ void shelter(const Field* ground, Bank* bank, AirCell* wind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * M) return;
    float x = (i % M + .5f - M * .5f) * spacing;
    float z = (i / M + .5f - M * .5f) * spacing;
    float dx = (fetchY(ground, x + .81f, z) - fetchY(ground, x - .81f, z)) / 1.62f;
    float dz = (fetchY(ground, x, z + .81f) - fetchY(ground, x, z - .81f)) / 1.62f;
    Field g = ground[indexAt(x, z)];
    bank[i] = {dx, dz, .12f + .38f * g.cover * g.grass, 10.f + 6.f * g.dry + 1.5f * lattice(x * 2.f, z * 2.f)};
    wind[i] = {2.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}
template <bool ANGLE>
D F interpolateWind(const AirCell* p, float x, float z) {
    x = fminf(M - 1.001f, fmaxf(.001f, x));
    z = fminf(M - 1.001f, fmaxf(.001f, z));
    int a = int(x), b = int(z);
    F value = {0.f, 0.f, 0.f};
    for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 2; k++) {
            const AirCell& v = p[a + j + (b + k) * M];
            F loc = ANGLE ? F{v.leanX, 0.f, v.leanZ} : F{v.vx, 0.f, v.vz};
            value = value + loc * ((j ? x - a : 1.f - x + a) * (k ? z - b : 1.f - z + b));
        }
    }
    return value;
}
D float sq(float x) { return x * x; }
D float billow(float u, float v) {
    return lattice(.19f * u, .29f * v) + .53f * lattice(.34f * u + 21.f, .63f * v) +
           .24f * lattice(.72f * u + 14.f, 1.42f * v);
}
#ifdef SHOCK
// Travelling, bowed compression fronts with a short positive phase and suction tail.
D F strike(float x, float z, float t, float at, float nx, float nz,
           float speed, float curvature, float force, float scatter) {
    float cross = -nz * x + nx * z;
    float lag = curvature * cross * cross + .34f * lattice(.27f * cross, at) + scatter;
    float age = t - at - (nx * x + nz * z + lag) / speed;
    if (age < 0.f || age > 1.05f) return {0.f, 0.f, 0.f};
    float w = .198f + .036f * lattice(.26f * cross, .16f * at);
    float impulse = rise(0.f, .034f, age) * expf(-age / w) * (1.f - age / (1.55f * w));
    return unit(F{nx - 2.f * curvature * cross * nz, 0.f, nz + 2.f * curvature * cross * nx}) * (force * impulse);
}
D F pressure(float x, float z, float t, Bank h) {
    float delay = .14f * lattice(.39f * x, .29f * z) + .37f * h.slopeX - .24f * h.slopeZ;
    F blast = strike(x + 6.f, z + 2.f, t, 1.67f, .91f, .415f, 9.3f, .028f, 660.f, delay);
    blast = blast + strike(x + 4.f, z, t, 6.37f, -.41f, .912f, 8.8f, -.021f, 735.f, delay);
    blast = blast + strike(x, z - 1.f, t, 11.61f, .97f, .243f, 8.9f, .012f, 750.f, delay);
    blast = blast + strike(x, z - 1.f, t, 12.17f, -.52f, -.854f, 10.8f, .032f, 560.f, -delay);
    blast = blast + strike(x, z, t, 17.47f, .91f, -.415f, 7.6f, .018f, 795.f, delay);
    return blast;
}
#endif
__global__ void transport(const AirCell* prev, AirCell* dst, const Bank* hills, float t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * M) return;
    constexpr float dt = 1.f / rate;
    float x = (i % M + .5f - M * .5f) * spacing;
    float z = (i / M + .5f - M * .5f) * spacing;
    Bank h = hills[i];
    AirCell s = prev[i];
    F v = interpolateWind<false>(prev, i % M - s.vx * dt / spacing, i / M - s.vz * dt / spacing);
    float a = 1.2f * lattice(.12f * x - .14f * t, .21f * z + 4.f);
    float u = x - 3.1f * t + .31f * z + a;
    float w = z - .56f * t - .15f * x + 1.35f * lattice(.14f * u, 2.f + .22f * z);
    float r = billow(u, w);
    float q = billow(z + 2.86f * t + .4f * x, x * .77f - 1.15f * t + a);
    float drive = .47f + 1.74f * expf(-sq((t - 6.7f) / 2.54f)) + 1.26f * expf(-sq((t - 13.4f) / 2.1f)) +
                  .72f * expf(-sq((t - 23.5f) / 2.5f));
    float cross = .23f + 2.14f * expf(-sq((t - 10.9f) / 2.39f)) + 1.18f * expf(-sq((t - 18.7f) / 3.04f));
    float stream = drive * (.35f + 3.21f * rise(-.33f, .87f, r));
    float turn = cross * (.15f + 3.02f * rise(-.13f, .76f, q));
    float du = (billow(u + .28f, w) - billow(u - .28f, w)) / .56f;
    float dw = (billow(u, w + .28f) - billow(u, w - .28f)) / .56f;
    float shelter_k = fmaxf(.41f, 1.f - .97f * h.slopeX + .55f * h.slopeZ);
    float tx = (.95f + stream - .44f * turn + 1.15f * dw) * shelter_k;
    float tz = (.16f * stream - turn - 1.45f * du + .67f * a) * shelter_k;
    float slope = v.x * h.slopeX + v.z * h.slopeZ;
    v.x += dt * (2.37f * (tx - v.x) - 3.5f * slope * h.slopeX - h.drag * v.x);
    v.z += dt * (2.37f * (tz - v.z) - 3.5f * slope * h.slopeZ - h.drag * v.z);
    float speed = len(v);
    float drag = 1.62f * tanhf(.041f * speed * speed) / fmaxf(.01f, speed);
    float k = h.stiff;
#ifdef SHOCK
    F load = pressure(x, z, t, h);
    float leverage = 1.64f + .48f * h.drag + .12f * a;
    s.dx += dt * load.x * leverage;
    s.dz += dt * load.z * leverage;
    drag *= .49f;
#endif
    s.dx += dt * (sq(k) * (drag * v.x - s.leanX) - 1.18f * k * s.dx);
    s.dz += dt * (sq(k) * (drag * v.z - s.leanZ) - 1.18f * k * s.dz);
    dst[i] = {v.x, v.z, s.leanX + dt * s.dx, s.leanZ + dt * s.dz, s.dx, s.dz};
}
struct Crosswind {
    AirCell* now = nullptr;
    AirCell* next = nullptr;
    Bank* bank = nullptr;
    int tick = -rate * 2;
    static constexpr int blocks = (M * M + 127) / 128;
    void init(Field* field) {
        CHECK(cudaMalloc(&now, sizeof(AirCell) * M * M));
        CHECK(cudaMalloc(&next, sizeof(AirCell) * M * M));
        CHECK(cudaMalloc(&bank, sizeof(Bank) * M * M));
        shelter<<<blocks, 128>>>(field, bank, now);
    }
    float step(float time) {
        const float key = time * rate;
        if (key < tick - 1) {
            fprintf(stderr, "Wind clock must be monotonic\n");
            exit(11);
        }
        while (tick <= key) {
            transport<<<blocks, 128>>>(now, next, bank, float(tick) / rate);
            std::swap(now, next);
            tick++;
        }
        return key - (tick - 1);
    }
};
