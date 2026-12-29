// Standalone 120 Hz Position-Based Dynamics (PBD) grass stem & Coulomb contact solver.
// Local coordinates are millimetres; output nodes are float4 in metres.
#include "flow.cuh"

struct Blade {
    F p[6];
    float radius, angle, mask, seed;
};
static_assert(sizeof(Blade) == 88);
struct State {
    F p, prev, neutral;
};
constexpr int H = 1 << 20;
D int cell(int x, int y, int z) {
    return int((73856093u * x ^ 19349663u * y ^ 83492791u * z) & (H - 1));
}
D int coord(float p) { return (int)floorf(p * .30f); }
__global__ void start(int n, const Blade* b, State* st) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 6) return;
    F a = b[i / 6].p[i % 6];
    st[i] = {a, a, a};
}
__global__ void scatter(int count, State* st, int* head, int* next) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || i % 6 == 0) return;
    F p = st[i].p;
    next[i] = atomicExch(head + cell(coord(p.x), coord(p.y), coord(p.z)), i);
}
__global__ void interact(int count, const State* st, const Blade* b, const int* head, const int* next,
                         F* correction, int* stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || i % 6 == 0) return;
    F p = st[i].p, v = p - st[i].prev;
    float radius = b[i / 6].radius * (1.f - .078f * (i % 6));
    int x = coord(p.x), y = coord(p.y), z = coord(p.z);
    F sum = {0.f, 0.f, 0.f};
    int contacts = 0;
    for (int a = x - 1; a <= x + 1; a++) {
        for (int m = y - 1; m <= y + 1; m++) {
            for (int c = z - 1; c <= z + 1; c++) {
                for (int j = head[cell(a, m, c)]; j >= 0; j = next[j]) {
                    if (j / 6 == i / 6) continue;
                    F sep = p - st[j].p;
                    float ll = dot(sep, sep);
                    if (ll > 10.7f || ll < 1e-10f) continue;
                    float gap = radius + b[j / 6].radius * (1.f - .078f * (j % 6)) - sqrtf(ll);
                    if (gap <= 0.f) continue;
                    F norm = unit(sep);
                    F dv = v - (st[j].p - st[j].prev);
                    float dvn = dot(dv, norm);
                    F slip = dv - norm * dvn;
                    float impulse = gap * .23f - fminf(0.f, dvn) * .27f;
                    sum = sum + norm * impulse - limit(slip * .34f, .49f * impulse);
                    contacts++;
                }
            }
        }
    }
    correction[i] = limit(sum, .64f);
    if (contacts && stats) atomicAdd(stats, contacts);
}
__global__ void solve(int n, bool wide, float time, float front, const Blade* b, State* st, const F* correction) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Blade& blade = b[i];
    int base = i * 6;
    F p[6];
    float L[6];
    p[0] = blade.p[0];
    F vel = air(p[0], time);
    float stiffness = (.043f + .026f * blade.radius) * (1.f + .15f * sinf(13.f * blade.seed));
    float travel = front - p[0].x - 13.f * lattice(p[0].x * .017f, p[0].z * .021f);
    float load = wide ? blade.mask * cubic((travel + 48.f) / 73.f) * (1.f - cubic((travel - 42.f) / 55.f)) : 0.f;
    F flow = {cosf(blade.angle), 0.f, sinf(blade.angle)};
    float ceiling = 73.f * (1.f - load) + load * (3.2f + .82f * blade.radius);
    for (int k = 1; k <= 5; k++) {
        State s = st[base + k];
        L[k] = len(blade.p[k] - blade.p[k - 1]);
        float f = .2f * k;
        float exposed = cubic((s.p.y - 1.f) * .022f);
        F inertia = (s.p - s.prev) * (.816f - .071f * (1.f - exposed));
        F bend = (s.neutral - s.p) * (stiffness * (1.36f - .54f * f));
        if (k < 5) {
            F lap = st[base + k + 1].p + st[base + k - 1].p - s.p * 2.f;
            F ref = st[base + k + 1].neutral + st[base + k - 1].neutral - s.neutral * 2.f;
            bend = bend + (lap - ref) * .125f;
        }
        F wind = vel * (exposed * f * f * (wide ? 1.31f : .51f) * (1.37f - .36f * blade.radius));
        F stamp = flow * (load * f * (wide ? 2.45f : 0.f));
        F delta = limit(inertia + bend + wind + stamp + correction[base + k], wide ? 2.7f : 1.25f);
        p[k] = s.p + delta;
        if (wide) {
            p[k].y = fminf(ceiling, p[k].y);
            if (p[k].y < 1.65f) p[k] = s.p + limit(p[k] - s.p, .37f);
        }
    }
    for (int it = 0; it < 6; it++) {
        for (int j = 1; j <= 5; j++) {
            int k = it % 2 == 0 ? 6 - j : j;
            F segment = p[k] - p[k - 1];
            F co = segment - unit(segment) * L[k];
            if (k != 1) p[k - 1] = p[k - 1] + co * .5f;
            p[k] = p[k] - co * (k == 1 ? 1.f : .5f);
            if (wide) p[k].y = fminf(ceiling, fmaxf(.65f, p[k].y));
        }
    }
    F neutral = p[0], org = p[0];
    for (int k = 1; k <= 5; k++) {
        State& s = st[base + k];
        F d = p[k] - p[k - 1];
        if (wide && load > .62f) {
            F old = unit(s.neutral - org), axis = unit(d);
            float yield = cubic((.991f - dot(old, axis)) * 14.f) * .29f * load;
            org = s.neutral;
            neutral = neutral + unit(old * (1.f - yield) + axis * yield) * L[k];
            s.neutral = neutral;
        }
        s.prev = s.p;
        s.p = p[k];
    }
}
__global__ void output(int n, State* st, float4* frame, bool wide) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 6) return;
    F p = st[i].p;
    frame[i] = make_float4((wide ? 3.f : 0.f) + p.x * .001f, p.y * .001f, p.z * .001f, 0.f);
}
template <class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

int main(int argc, char** argv) {
    std::string inputPath;
    std::string outputPath;
    std::string diagPath;
    int frames = 24;
    float fps = 24.f;
    int substeps = 5;
    bool wide = false;
    float frontStart = -0.5f;
    float frontEnd = 0.5f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) inputPath = argv[++i];
        else if (arg == "--output" && i + 1 < argc) outputPath = argv[++i];
        else if (arg == "--diag" && i + 1 < argc) diagPath = argv[++i];
        else if (arg == "--frames" && i + 1 < argc) frames = atoi(argv[++i]);
        else if (arg == "--fps" && i + 1 < argc) fps = float(atof(argv[++i]));
        else if (arg == "--substeps" && i + 1 < argc) substeps = atoi(argv[++i]);
        else if (arg == "--wide") wide = true;
        else if (arg == "--front-start" && i + 1 < argc) frontStart = float(atof(argv[++i]));
        else if (arg == "--front-end" && i + 1 < argc) frontEnd = float(atof(argv[++i]));
        else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }
    if (inputPath.empty() || outputPath.empty() || frames < 1 || fps <= 0.f || substeps < 1) {
        fprintf(stderr,
                "Usage: %s --input <blades.bin> --output <out.nodes> [--frames N] [--fps F] [--substeps K] [--wide] [--front-start M] [--front-end M] [--diag csv]\n",
                argv[0]);
        return 1;
    }

    FILE* f = fopen(inputPath.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "Failed to open input %s\n", inputPath.c_str());
        return 2;
    }
    int n = 0;
    if (fread(&n, 4, 1, f) != 1 || n <= 0) {
        fclose(f);
        fprintf(stderr, "Invalid blade count in %s\n", inputPath.c_str());
        return 2;
    }
    std::vector<Blade> b(n);
    if (fread(b.data(), sizeof(Blade), n, f) != size_t(n)) {
        fclose(f);
        fprintf(stderr, "Truncated blade records in %s\n", inputPath.c_str());
        return 2;
    }
    fclose(f);

    auto blades = alloc<Blade>(n);
    CHECK(cudaMemcpy(blades, b.data(), sizeof(Blade) * n, cudaMemcpyHostToDevice));
    auto states = alloc<State>(size_t(n) * 6);
    auto impulses = alloc<F>(size_t(n) * 6);
    auto head = alloc<int>(H);
    auto next = alloc<int>(size_t(n) * 6);
    auto stats = alloc<int>(1);
    auto buf = alloc<float4>(size_t(n) * 6);
    std::vector<float4> result(size_t(n) * 6);

    int nb = (n + 127) / 128;
    int nv = (6 * n + 127) / 128;
    start<<<nv, 128>>>(n, blades, states);

    FILE* stream = fopen(outputPath.c_str(), "wb");
    if (!stream) return 3;
    FILE* diag = diagPath.empty() ? nullptr : fopen(diagPath.c_str(), "w");
    if (diag) fprintf(diag, "frame,contacts,mean_free_height,mean_mark_height,mean_relative_segment_error\n");

    const float subDt = 1.f / (fps * float(substeps));
    for (int index = 0; index < frames; ++index) {
        float t0 = float(index) / fps;
        float u0 = frames > 1 ? float(index) / float(frames - 1) : 0.f;
        float prevFront = frontStart + (frontEnd - frontStart) * (index > 0 ? float(index - 1) / float(frames - 1) : 0.f);
        float curFront = frontStart + (frontEnd - frontStart) * u0;
        int startSub = index == 0 ? -12 : 1;
        for (int sub = startSub; sub <= substeps; ++sub) {
            float time = t0 + float(sub - substeps) * subDt;
            float alpha = float(sub) / float(substeps);
            float front = (prevFront + (curFront - prevFront) * alpha) * 1000.f;
            CHECK(cudaMemset(head, -1, H * 4));
            CHECK(cudaMemset(stats, 0, 4));
            scatter<<<nv, 128>>>(n * 6, states, head, next);
            interact<<<nv, 128>>>(n * 6, states, blades, head, next, impulses, sub == substeps ? stats : nullptr);
            solve<<<nb, 128>>>(n, wide, time, front, blades, states, impulses);
        }
        output<<<nv, 128>>>(n, states, buf, wide);
        CHECK(cudaMemcpy(result.data(), buf, size_t(n) * 6 * sizeof(float4), cudaMemcpyDeviceToHost));
        if (fwrite(result.data(), sizeof(float4), size_t(n) * 6, stream) != size_t(n) * 6) return 4;

        if (diag && (index % 6 == 0 || index == frames - 1)) {
            int hits = 0;
            CHECK(cudaMemcpy(&hits, stats, 4, cudaMemcpyDeviceToHost));
            int mark = 0, freeCount = 0;
            double ym = 0.0, yf = 0.0, err = 0.0;
            for (int i = 0; i < n; ++i) {
                float y = result[size_t(i) * 6 + 5].y * 1000.f;
                if (b[i].mask > .85f) {
                    mark++;
                    ym += y;
                } else {
                    freeCount++;
                    yf += y;
                }
                for (int k = 1; k <= 5; ++k) {
                    auto dist = [](auto a, auto c) {
                        float dx = a.x - c.x, dy = a.y - c.y, dz = a.z - c.z;
                        return sqrtf(dx * dx + dy * dy + dz * dz);
                    };
                    float l0 = dist(b[i].p[k], b[i].p[k - 1]);
                    if (l0 > 1e-5f) err += fabs(dist(result[size_t(i) * 6 + k], result[size_t(i) * 6 + k - 1]) * 1000.f / l0 - 1.f);
                }
            }
            fprintf(diag, "%d,%d,%.3f,%.3f,%.6f\n",
                    index, hits / 2,
                    freeCount ? yf / freeCount : 0.0,
                    mark ? ym / mark : 0.0,
                    err / std::max(1, n * 5));
        }
    }
    fclose(stream);
    if (diag) fclose(diag);
    printf("Wrote %d frames, %d blades\n", frames, n);
    return 0;
}
