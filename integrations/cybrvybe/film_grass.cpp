// Optional headless CybrVybe Engine adapter for cybr-grass .bin and .nodes assets.
#include "renderer/renderer.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace aether;

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "Usage: " << argv[0]
                  << " <track.txt> <width> <height> <spp> <out.rgba> <meadow.bin> <debugView> <wind.nodes> [hdri_path]\n";
        return 1;
    }
    Scene scene;
    scene.addMaterial(materials::makeMatte("Pigment", {1, 1, 1}));
    scene.addMaterial(materials::makeMatte("Dew", {1, 1, 1}));
    scene.addMaterial(materials::makeMatte("Earth", {.08f, .035f, .009f}));
    scene.addMaterial(materials::makeMatte("Bent meadow", {.15f, .32f, .04f}));

    std::ifstream in(argv[6], std::ios::binary);
    std::ifstream field(argv[8], std::ios::binary);
    if (!in || !field) return 2;

    const int cropN = 95985;
    std::vector<glm::vec4> cropFrame(cropN * 6);
    auto readFrame = [](std::ifstream& f, int frame, std::vector<glm::vec4>& out) {
        size_t bytes = 16 * out.size();
        if (f.tellg() != std::streampos(int64_t(frame) * bytes)) f.seekg(int64_t(frame) * bytes);
        if (!f.read(reinterpret_cast<char*>(out.data()), bytes)) {
            std::cerr << "Missing solver frame " << frame << std::endl;
            exit(14);
        }
    };
    readFrame(field, 0, cropFrame);

    u32 h[3];
    int group = 0;
    while (in.read(reinterpret_cast<char*>(h), sizeof(h))) {
        MeshData m;
        m.name = "CYBR Grass " + std::to_string(group++);
        m.vertices.resize(h[1]);
        m.indices.resize(h[2]);
        in.read(reinterpret_cast<char*>(m.vertices.data()), 64 * h[1]);
        in.read(reinterpret_cast<char*>(m.indices.data()), 4 * h[2]);
        if (!in) return 3;
        computeBounds(m);
        if (h[0] == 3) {
            m.dynamic = true;
            m.deform.kind = 8;
            m.deform.revision = 1;
            m.deform.frame.resize(cropFrame.size() * 16);
            m.deform.pending = true;
            m.deform.fixed.resize((h[1] / 72) * 48);
            in.read(reinterpret_cast<char*>(m.deform.fixed.data()), m.deform.fixed.size());
            if (!in) return 9;
        }
        auto mesh = scene.addMesh(std::move(m));
        auto& reg = scene.registry();
        auto e = reg.create();
        Transform tf{};
        reg.emplace<Transform>(e, tf);
        reg.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        reg.emplace<MeshRenderer>(e, MeshRenderer{mesh, h[0], true, h[0] != 1});
    }
    if (group < 1) return 11;

    if (argc > 9) {
        scene.environment().envMapPath = std::filesystem::absolute(argv[9]).string();
        scene.environment().envMapPreserveRadiance = true;
    }
    scene.rebuildEmissiveLights();

    int w = atoi(argv[2]), hgt = atoi(argv[3]), spp = atoi(argv[4]);
    if (spp != 1) return 10;
    RendererSettings settings;
    settings.applyRealtimePreset();
    settings.offlineReference = false;
    settings.progressiveAccum = false;
    settings.radianceCacheEnabled = false;
    settings.restirGIEnabled = false;
    settings.hdrOutputEnabled = false;
    settings.atrousPasses = 0;
    settings.fireParticlesEnabled = false;
    settings.dlssFrameGenEnabled = false;
    settings.dofEnabled = true;
    settings.bloomEnabled = false;
    settings.volumetricEnabled = false;
    settings.upscalerMode = UpscalerMode::NativeTSR;
    settings.restirDIEnabled = true;
    settings.denoiserEnabled = true;
    settings.debugView = static_cast<DebugViewMode>(std::stoi(argv[7]));

    Renderer r;
    if (!r.init(nullptr, w, hgt, true, false)) return 4;
    std::ifstream path(argv[1]);
    std::string file, lastShot;
    PhysicalCamera c;
    c.sensorHeightMm = 36.f * hgt / w;
    c.autoExposure = false;
    int done = 0;
    auto sync = [&](u32 idx, Scene&, PhysicalCamera&, Renderer&, bool& quit) -> bool {
        if (!(path >> file)) { quit = true; return false; }
        bool cut = idx > 0 && file != lastShot;
        if (cut) r.resetAccumulation();
        lastShot = file;
        glm::vec3 a, b;
        float time = 0, pressure = 0, ev = 0;
        path >> a.x >> a.y >> a.z >> b.x >> b.y >> b.z >> c.focalLengthMm >> c.fStop >> c.focusDistance >> time >> pressure >> ev;
        if (!path) { quit = true; return false; }
        int key = int(std::lround(time * 60.f));
        readFrame(field, key, cropFrame);
        for (auto& m : scene.meshes()) {
            if (m.dynamic) {
                if (!m.deform.ready) exit(8);
                std::memcpy(m.deform.frame.data(), cropFrame.data(), 16 * cropFrame.size());
                m.resetPrevVb = cut;
                m.deform.pending = true;
                m.gpuDirty = true;
            }
        }
        a *= 16.f;
        b *= 16.f;
        c.focusDistance *= 16.f;
        c.position = a * .001f;
        auto f = glm::normalize(b - a);
        c.yawDeg = glm::degrees(atan2f(f.z, f.x));
        c.pitchDeg = glm::degrees(asinf(f.y));
        c.focusDistance *= .001f;
        c.shutterSpeedInv = 100;
        c.iso = 100;
        c.exposureCompensation = c.computeManualEV100() + ev;
        return true;
    };
    auto finish = [&](u32 idx) {
        std::cout << "FRAME " << idx << " " << r.lastFrameGpuMs() << std::endl;
        done++;
    };
    bool ok = r.runHeadlessSession(scene, c, settings, sync, finish, argv[5], "", 0, 1.f / 60, 6);
    r.shutdown();
    return (done && ok) ? 0 : 7;
}
