// Curl-noise horizontal wind & gust advection primitives for cybr-grass CUDA tools.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using F = float3;
#define D __device__ __forceinline__
#define CHECK(call)                                                               \
    do {                                                                          \
        cudaError_t e = call;                                                     \
        if (e != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

D F operator+(F a, F b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D F operator-(F a, F b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D F operator*(F a, float k) { return {a.x * k, a.y * k, a.z * k}; }
D float dot(F a, F b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D float len(F a) { return sqrtf(fmaxf(1e-10f, dot(a, a))); }
D F unit(F a) { return a * rsqrtf(fmaxf(1e-12f, dot(a, a))); }
D F limit(F a, float m) { return a * fminf(1.f, m * rsqrtf(fmaxf(1e-12f, dot(a, a)))); }
D float cubic(float x) {
    x = __saturatef(x);
    return x * x * (3.f - 2.f * x);
}
D unsigned h32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
D float noise(int i, int j) {
    return float(h32(743u * i + 8819u * j) & 65535) * .00003051804f - 1.f;
}
D float lattice(float x, float z) {
    int i = int(floorf(x)), j = int(floorf(z));
    float a = cubic(x - i), b = cubic(z - j);
    return (noise(i, j) * (1.f - a) + noise(i + 1, j) * a) * (1.f - b) +
           (noise(i, j + 1) * (1.f - a) + noise(i + 1, j + 1) * a) * b;
}
D F air(F r, float t) {
    // Advect the gust envelope at a different speed from smaller eddies.
    float x = r.x - 293.f * t, z = r.z - 70.f * t;
    float warp = lattice(.0031f * x, .0057f * z + 1.8f);
    float band = lattice(.008f * x + .79f * warp, .0033f * z + .21f * t);
    float crosswind = lattice(.0035f * x + 8.f, .008f * z - 3.f);
    float u = x * .012f + warp + .68f * t, v = z * .012f + .55f * crosswind;
    // Curl of a stream function in the horizontal plane.
    float dx = (lattice(u + .08f, v) - lattice(u - .08f, v)) / .16f;
    float dz = (lattice(u, v + .08f) - lattice(u, v - .08f)) / .16f;
    float ripple = lattice(.033f * x + 3.2f * t, .026f * z + 1.2f * t);
    float speed = .51f + .79f * band + .27f * warp + .1f * ripple;
    return {speed + .23f * dz, 0.f, .11f + .32f * crosswind - .23f * dx + .07f * ripple};
}
