// Headless CybrVybe Engine Hardware RT + NVIDIA DLSS 4.5 Ray Reconstruction adapter for cybr-grass.
#include "renderer/renderer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace aether;

namespace {

constexpr u32 kMatSfvColMasks = 1u << 4;

struct CliOptions {
    std::string trackPath;
    int width = 1920;
    int height = 1080;
    int spp = 1;
    std::string outRgbaPath;
    std::string meadowBinPath;
    int debugView = 0;
    std::string nodesPath;
    std::string hdriPath;
    UpscalerMode upscaler = UpscalerMode::DLSS_RR;
    f32 renderScale = 1.0f;
    bool clay = false;
    bool directFrame = false;
    bool tiling = true;
};

bool parseArgs(int argc, char** argv, CliOptions& opt) {
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--upscaler" && i + 1 < argc) {
            std::string u = argv[++i];
            if (u == "rr") opt.upscaler = UpscalerMode::DLSS_RR;
            else if (u == "sr") opt.upscaler = UpscalerMode::DLSS_SR;
            else if (u == "tsr") opt.upscaler = UpscalerMode::NativeTSR;
            else { std::cerr << "Unknown --upscaler value: " << u << std::endl; return false; }
        } else if (a == "--scale" && i + 1 < argc) {
            opt.renderScale = std::clamp(std::stof(argv[++i]), 0.50f, 1.00f);
        } else if (a == "--clay") {
            opt.clay = true;
        } else if (a == "--direct-frame") {
            opt.directFrame = true;
        } else if (a == "--no-tiling") {
            opt.tiling = false;
        } else {
            pos.push_back(std::move(a));
        }
    }
    if (pos.size() < 8) return false;
    opt.trackPath = pos[0];
    opt.width = std::stoi(pos[1]);
    opt.height = std::stoi(pos[2]);
    opt.spp = std::stoi(pos[3]);
    opt.outRgbaPath = pos[4];
    opt.meadowBinPath = pos[5];
    opt.debugView = std::stoi(pos[6]);
    opt.nodesPath = pos[7];
    if (pos.size() > 8) opt.hdriPath = pos[8];
    return true;
}

const char* upscalerName(UpscalerMode m) {
    switch (m) {
        case UpscalerMode::DLSS_RR: return "DLSS_RR";
        case UpscalerMode::DLSS_SR: return "DLSS_SR";
        default: return "NativeTSR";
    }
}

void configureMaterials(Scene& scene, bool clay) {
    auto addBotanical = [&](const char* name, f32 rough, f32 ior, f32 coat, f32 coatR, f32 sheen, f32 thinFlag) {
        MaterialEntry m = materials::makeMatte(name, clay ? glm::vec3(0.48f) : glm::vec3(1.0f), clay ? 0.72f : rough);
        m.gpu.ior = clay ? 1.45f : ior;
        m.gpu.clearcoat = clay ? 0.0f : coat;
        m.gpu.clearcoatRoughness = clay ? 0.5f : coatR;
        m.gpu.sheen = clay ? 0.0f : sheen;
        m.gpu.flags = clay ? 0.0f : thinFlag;
        if (clay) m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    };

    // 0: Generic pigment fallback
    addBotanical("Pigment", 0.58f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
    // 1: Dew glass
    if (clay) {
        addBotanical("Dew", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
    } else {
        scene.addMaterial(materials::makeGlass("Dew", {0.98f, 0.99f, 1.0f}, 0.012f, 1.333f));
    }
    // 2: Soil bed, embedded mineral rocks, roots & horizon apron
    addBotanical("Earth", 0.90f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
    // 3: Living grass blades & leaf litter (chlorophyll backlit transmission)
    addBotanical("GrassBlades", 0.40f, 1.46f, 0.14f, 0.24f, 0.0f, 0.38f);
    // 4: Flowering culm shafts & golden glumes (warm wheat backlit transmission)
    addBotanical("FloweringCulms", 0.44f, 1.46f, 0.10f, 0.28f, 0.0f, 0.28f);
    // 5: White clover (Trifolium repens)
    addBotanical("Clover", 0.46f, 1.45f, 0.08f, 0.30f, 0.0f, 0.36f);
    // 6: Wildflowers (ray petals, disc florets & sepals)
    addBotanical("Wildflower", 0.48f, 1.45f, 0.0f, 0.50f, 0.22f, 0.34f);
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt;
    if (!parseArgs(argc, argv, opt)) {
        std::cerr << "Usage: " << argv[0]
                  << " <track.txt> <width> <height> <spp> <out.rgba> <meadow.bin> <debugView> <wind.nodes> [hdri_path]"
                  << " [--upscaler rr|sr|tsr] [--scale 1.0] [--clay] [--direct-frame] [--no-tiling]\n";
        return 1;
    }
    if (opt.spp != 1) {
        std::cerr << "Only spp=1 is supported for realtime RT+RR streaming.\n";
        return 10;
    }

    Scene scene;
    configureMaterials(scene, opt.clay);

    std::ifstream in(opt.meadowBinPath, std::ios::binary);
    std::ifstream field(opt.nodesPath, std::ios::binary);
    if (!in || !field) {
        std::cerr << "Failed to open meadow.bin or wind.nodes.\n";
        return 2;
    }

    const int cropN = 95985;
    std::vector<glm::vec4> cropFrame(cropN * 6);
    auto readFrame = [](std::ifstream& f, int frame, std::vector<glm::vec4>& out) {
        const size_t bytes = 16 * out.size();
        const std::streampos want(static_cast<int64_t>(frame) * static_cast<int64_t>(bytes));
        if (f.tellg() != want) f.seekg(want);
        if (!f.read(reinterpret_cast<char*>(out.data()), bytes)) {
            std::cerr << "Missing solver frame " << frame << std::endl;
            std::exit(14);
        }
    };
    readFrame(field, 0, cropFrame);

    u32 h[3]{};
    int group = 0;
    size_t totalVerts = 0;
    size_t totalTris = 0;
    while (in.read(reinterpret_cast<char*>(h), sizeof(h))) {
        MeshData m;
        m.name = "CYBR_Grass_" + std::to_string(group++);
        m.vertices.resize(h[1]);
        m.indices.resize(h[2]);
        in.read(reinterpret_cast<char*>(m.vertices.data()), 64ull * h[1]);
        in.read(reinterpret_cast<char*>(m.indices.data()), 4ull * h[2]);
        if (!in) {
            std::cerr << "Truncated mesh chunk " << (group - 1) << std::endl;
            return 3;
        }
        computeBounds(m);
        const f32 spanX = m.aabbMax.x - m.aabbMin.x;
        // Skip the wide bare horizon skirt so the meadow meets the sunlit sky seamlessly via 5x5 tiling.
        if (spanX >= 12.0f) {
            continue;
        }
        const bool isDynamic = (h[0] >= 3u);
        if (isDynamic) {
            m.dynamic = true;
            m.deform.kind = 8;
            m.deform.revision = 1;
            m.deform.frame.resize(cropFrame.size() * 16);
            m.deform.pending = true;
            m.deform.fixed.resize((h[1] / 72u) * 48ull);
            in.read(reinterpret_cast<char*>(m.deform.fixed.data()), static_cast<std::streamsize>(m.deform.fixed.size()));
            if (!in) {
                std::cerr << "Truncated deform metadata for chunk " << (group - 1) << std::endl;
                return 9;
            }
        }
        totalVerts += m.vertices.size();
        totalTris += m.indices.size() / 3u;
        const bool allowTile = opt.tiling && (spanX < 12.0f) && (h[0] >= 2u);
        auto mesh = scene.addMesh(std::move(m));
        auto place = [&](f32 dx, f32 dy, f32 dz) {
            auto& reg = scene.registry();
            auto e = reg.create();
            Transform tf{};
            tf.position = {dx, dy, dz};
            reg.emplace<Transform>(e, tf);
            reg.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            reg.emplace<MeshRenderer>(e, MeshRenderer{mesh, h[0], true, h[0] != 1u});
        };
        place(0.0f, 0.0f, 0.0f);
        if (allowTile) {
            constexpr f32 kStep = 7.72f;
            const f32 yDrop = isDynamic ? -0.004f : -0.010f;
            for (int iz = -2; iz <= 2; ++iz) {
                for (int ix = -2; ix <= 2; ++ix) {
                    if (ix == 0 && iz == 0) continue;
                    place(ix * kStep, yDrop, iz * kStep);
                }
            }
        }
    }
    if (group < 1) return 11;
    std::cout << "LOADED chunks=" << group << " verts=" << totalVerts << " tris=" << totalTris
              << " tiling=" << (opt.tiling ? "5x5" : "1x1") << " clay=" << (opt.clay ? 1 : 0) << std::endl;

    auto& env = scene.environment();
    env.sunDir = glm::normalize(glm::vec3(-0.55f, 0.34f, -0.76f));
    env.sunIntensity = 80000.0f;
    env.sunColor = glm::vec3(1.0f, 0.86f, 0.66f);
    env.skyExposure = 0.0f;
    env.envMapIntensity = 2800.0f;
    env.envMapRotationDeg = 0.0f;
    env.envMapPreserveRadiance = false;
    env.envMapAutoPeakDir = false;
    env.fogDensity = 0.0f;
    if (!opt.hdriPath.empty()) {
        env.envMapPath = std::filesystem::absolute(opt.hdriPath).string();
    }
    scene.rebuildEmissiveLights();

    RendererSettings settings;
    settings.applyRealtimePreset();
    settings.offlineReference = false;
    settings.progressiveAccum = false;
    settings.hdrOutputEnabled = false;
    settings.dlssFrameGenEnabled = false;
    settings.fireParticlesEnabled = false;
    settings.volumetricEnabled = false;
    settings.bloomEnabled = false;
    settings.restirDIEnabled = true;
    settings.radianceCacheEnabled = true;
    settings.restirGIEnabled = false;
    settings.denoiserEnabled = true;
    settings.dofEnabled = true;
    settings.vignetteEnabled = !opt.clay;
    settings.vignetteStrength = 0.16f;
    settings.motionBlurEnabled = !opt.clay;
    settings.motionBlurStrength = 0.14f;
    settings.colorGradingEnabled = !opt.clay;
    settings.colorTemperature = 0.05f;
    settings.colorTint = 0.0f;
    settings.colorContrast = 1.06f;
    settings.colorSaturation = 1.10f;
    settings.sharpenStrength = 0.22f;
    settings.maxBounces = 3;
    settings.atrousPasses = (opt.upscaler == UpscalerMode::DLSS_RR) ? 0u : 4u;
    settings.toneMapper = ToneMapperMode::AgX;
    settings.upscalerMode = opt.upscaler;
    settings.renderScale = opt.renderScale;
    settings.debugView = static_cast<DebugViewMode>(opt.debugView);

    Renderer r;
    const bool enableDlss = (opt.upscaler != UpscalerMode::NativeTSR);
    if (!r.init(nullptr, opt.width, opt.height, true, enableDlss, nullptr, opt.renderScale)) {
        std::cerr << "Renderer::init failed.\n";
        return 4;
    }
    std::cout << "DLSS_CAPS SR=" << (r.isDlssSRAvailable() ? 1 : 0)
              << " RR=" << (r.isDlssRRAvailable() ? 1 : 0)
              << " req=" << upscalerName(opt.upscaler)
              << " scale=" << opt.renderScale << std::endl;
    if (opt.upscaler == UpscalerMode::DLSS_RR && !r.isDlssRRAvailable()) {
        std::cerr << "ERROR: Requested DLSS_RR is unavailable; refusing silent fallback.\n";
        r.shutdown();
        return 20;
    }

    std::ifstream path(opt.trackPath);
    if (!path) {
        std::cerr << "Failed to open track file: " << opt.trackPath << std::endl;
        r.shutdown();
        return 5;
    }

    std::string line, lastShot;
    PhysicalCamera c;
    c.sensorHeightMm = 36.0f * static_cast<f32>(opt.height) / static_cast<f32>(opt.width);
    c.autoExposure = false;
    int done = 0;

    auto sync = [&](u32 idx, Scene& sc, PhysicalCamera&, Renderer&, bool& quit) -> bool {
        while (std::getline(path, line)) {
            if (!line.empty() && line.find_first_not_of(" \t\r\n") != std::string::npos) break;
        }
        if (!path && line.empty()) { quit = true; return false; }
        std::istringstream iss(line);
        std::string shot;
        glm::vec3 a{}, b{};
        f32 time = 0.0f, unused = 0.0f, ev = 0.0f;
        if (!(iss >> shot >> a.x >> a.y >> a.z >> b.x >> b.y >> b.z
                  >> c.focalLengthMm >> c.fStop >> c.focusDistance >> time >> unused >> ev)) {
            quit = true;
            return false;
        }
        f32 sunX, sunY, sunZ, sunInt, sunR, sunG, sunB, envInt, envRotDeg;
        if (iss >> sunX >> sunY >> sunZ >> sunInt >> sunR >> sunG >> sunB >> envInt >> envRotDeg) {
            auto& e = sc.environment();
            e.sunDir = glm::normalize(glm::vec3(sunX, sunY, sunZ));
            e.sunIntensity = sunInt;
            e.sunColor = glm::vec3(sunR, sunG, sunB);
            e.envMapIntensity = opt.clay ? envInt * 0.85f : envInt;
            e.envMapRotationDeg = envRotDeg;
        }

        const bool isPreroll = shot.rfind("PREROLL_", 0) == 0;
        const std::string baseShot = isPreroll ? shot.substr(8) : shot;
        const bool cut = idx > 0 && baseShot != lastShot;
        if (cut) r.resetAccumulation();
        lastShot = baseShot;

        const int key = opt.directFrame ? static_cast<int>(std::lround(time)) : static_cast<int>(std::lround(time * 60.0f));
        readFrame(field, key, cropFrame);
        for (auto& m : sc.meshes()) {
            if (m.dynamic) {
                if (!m.deform.ready) {
                    std::cerr << "GPU deformation not ready!\n";
                    std::exit(8);
                }
                std::memcpy(m.deform.frame.data(), cropFrame.data(), 16 * cropFrame.size());
                m.resetPrevVb = cut;
                m.deform.pending = true;
                m.gpuDirty = true;
            }
        }

        c.position = a;
        const auto fwd = glm::normalize(b - a);
        c.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
        c.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.999f, 0.999f)));
        c.iso = 100.0f;
        // Hold EV100 constant near Sunny-16 (~13.29, Lmax ~12,000 nits) across shallow f-stops.
        c.shutterSpeedInv = 10000.0f / std::max(1.0f, c.fStop * c.fStop);
        c.exposureCompensation = ev;
        line.clear();
        return true;
    };

    auto finish = [&](u32 idx) {
        const auto active = r.activeUpscaler();
        if (opt.upscaler == UpscalerMode::DLSS_RR && active != UpscalerMode::DLSS_RR) {
            std::cerr << "ERROR: Frame " << idx << " fell back from DLSS_RR to " << upscalerName(active) << std::endl;
            std::exit(21);
        }
        std::cout << "FRAME " << idx << " ms=" << r.lastFrameGpuMs()
                  << " upscaler=" << upscalerName(active) << std::endl;
        ++done;
    };

    const bool ok = r.runHeadlessSession(scene, c, settings, sync, finish, opt.outRgbaPath, "", 0, 1.0f / 24.0f, 6);
    r.shutdown();
    return (done > 0 && ok) ? 0 : 7;
}
