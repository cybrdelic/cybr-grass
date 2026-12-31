// Headless CybrVybe Engine Hardware RT + NVIDIA DLSS 4.5 Ray Reconstruction adapter for cybr-grass.
#include "renderer/renderer.hpp"
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <stb_image.h>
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

constexpr u32 kMatSfTriplanar = 1u << 0;
constexpr u32 kMatSfvColMasks = 1u << 4;
constexpr u32 kMatSfMacroBreakup = 1u << 5;
constexpr u32 kMatSfUseOrmAo = 1u << 6;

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
    std::string texDir;
    UpscalerMode upscaler = UpscalerMode::DLSS_RR;
    f32 renderScale = 1.0f;
    std::string style = "organic";
    int maxBounces = -1;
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
        } else if (a == "--style" && i + 1 < argc) {
            opt.style = argv[++i];
            if (opt.style != "organic" && opt.style != "prism" && opt.style != "abyssal" &&
                opt.style != "cyber" && opt.style != "mobius" &&
                opt.style != "windwall" && opt.style != "velvet" && opt.style != "cilia") {
                std::cerr << "Unknown --style value: " << opt.style << std::endl;
                return false;
            }
        } else if (a == "--bounces" && i + 1 < argc) {
            opt.maxBounces = std::clamp(std::stoi(argv[++i]), 1, 8);
        } else if (a == "--tex-dir" && i + 1 < argc) {
            opt.texDir = argv[++i];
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
    // 7..11: Neutral clay slots so abyssal per-species SSS & coral/sand chunks render cleanly under --clay.
    if (clay) {
        addBotanical("Clay7", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
        addBotanical("Clay8", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
        addBotanical("Clay9", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
        addBotanical("Clay10", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
        addBotanical("Clay11", 0.72f, 1.45f, 0.0f, 0.5f, 0.0f, 0.0f);
    }
}

void configurePrismMaterials(Scene& scene) {
    auto add = [&](MaterialEntry m) {
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    };

    // 0: Dark anodized metal fallback
    add(materials::makeMetal("DarkChrome", {0.09f, 0.11f, 0.15f}, 0.12f));
    // 1: Diamond-flint faceted optical prisms (high IOR & strong RGB dispersion)
    add(materials::makeGlass("FlintPrism", {0.99f, 0.995f, 1.00f}, 0.006f, 2.12f, {0.05f, 0.025f, 0.015f}, 0.42f));
    // 2: Deep wet-obsidian volcanic basalt floor, pebbles & roots
    {
        MaterialEntry m = materials::makeClearcoat("ObsidianFloor", {0.012f, 0.014f, 0.022f}, 0.14f, 1.00f, 0.025f);
        m.gpu.ior = 1.62f;
        m.gpu.metallic = 0.12f;
        add(std::move(m));
    }
    // 3: Vivid cyan-sapphire borosilicate crystal grass blades
    add(materials::makeGlass("CrystalGrass", {0.82f, 0.96f, 1.00f}, 0.012f, 1.76f, {1.15f, 0.18f, 0.10f}, 0.32f));
    // 4: Rich amber-gold dichroic crystal culms & seed heads
    add(materials::makeGlass("GoldCrystalCulm", {1.00f, 0.88f, 0.56f}, 0.014f, 1.92f, {0.10f, 0.58f, 2.40f}, 0.36f));
    // 5: Satin frosted emerald-teal optical clover
    add(materials::makeGlass("SatinCrystalClover", {0.64f, 0.98f, 0.90f}, 0.045f, 1.66f, {1.65f, 0.12f, 0.42f}, 0.24f));
    // 6: Deep ruby-magenta crystal wildflowers
    add(materials::makeGlass("RubyCrystalBloom", {1.00f, 0.64f, 0.86f}, 0.012f, 2.02f, {0.12f, 1.85f, 0.45f}, 0.38f));
}

void addFacetedPrism(Scene& scene, const char* name, int sides, f32 radius, f32 shaftH, f32 tipH,
                     glm::vec3 pos, glm::vec3 rotDeg, u32 matId) {
    MeshData m;
    m.name = name;
    auto pushTri = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec2 ua, glm::vec2 ub, glm::vec2 uc) {
        glm::vec3 n = glm::cross(b - a, c - a);
        const f32 len = glm::length(n);
        if (len < 1e-6f) return;
        n /= len;
        glm::vec3 t = glm::normalize(b - a);
        const u32 base = static_cast<u32>(m.vertices.size());
        auto makeV = [&](glm::vec3 p, glm::vec2 uv) {
            VertexGPU v{};
            v.position = p;
            v.u = uv.x;
            v.normal = n;
            v.v = uv.y;
            v.tangent = glm::vec4(t, 1.0f);
            v.color = glm::vec4(1.0f);
            return v;
        };
        m.vertices.push_back(makeV(a, ua));
        m.vertices.push_back(makeV(b, ub));
        m.vertices.push_back(makeV(c, uc));
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
    };

    const glm::vec3 baseCenter(0.0f, 0.0f, 0.0f);
    const glm::vec3 apex(0.0f, shaftH + tipH, 0.0f);
    const f32 step = glm::two_pi<f32>() / static_cast<f32>(sides);
    for (int i = 0; i < sides; ++i) {
        const f32 a0 = static_cast<f32>(i) * step;
        const f32 a1 = static_cast<f32>(i + 1) * step;
        const glm::vec3 b0(radius * std::cos(a0), 0.0f, radius * std::sin(a0));
        const glm::vec3 b1(radius * std::cos(a1), 0.0f, radius * std::sin(a1));
        const glm::vec3 t0(radius * std::cos(a0), shaftH, radius * std::sin(a0));
        const glm::vec3 t1(radius * std::cos(a1), shaftH, radius * std::sin(a1));
        // Outward bottom cap (-Y)
        pushTri(baseCenter, b0, b1, {0.5f, 0.5f}, {0.0f, 0.0f}, {1.0f, 0.0f});
        // Outward vertical prism face (flat faceted normal for sharp dispersion splits)
        pushTri(b0, t0, t1, {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f});
        pushTri(b0, t1, b1, {0.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 0.0f});
        // Outward pyramidal crown facet
        pushTri(t0, apex, t1, {0.0f, 0.0f}, {0.5f, 1.0f}, {1.0f, 0.0f});
    }
    computeBounds(m);
    const u32 meshId = scene.addMesh(std::move(m));
    auto& reg = scene.registry();
    auto e = reg.create();
    Transform tf{};
    tf.position = pos;
    tf.rotation = glm::quat(glm::radians(rotDeg));
    reg.emplace<Transform>(e, tf);
    reg.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
    reg.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
}

void spawnPrismSculpture(Scene& scene) {
    // Centerpiece tall triangular optical prism in the spiral eye
    addFacetedPrism(scene, "Prism_Center", 3, 0.22f, 1.05f, 0.38f, {48.00f, -0.02f, -0.16f}, {11.0f, 22.0f, -7.0f}, 1u);
    // Shot 1 hero tilted triangular prism bar resting in the obsidian pocket + companion hexagonal spire
    addFacetedPrism(scene, "Prism_MacroBar", 3, 0.14f, 0.72f, 0.18f, {47.34f, 0.06f, 0.34f}, {68.0f, -34.0f, 16.0f}, 1u);
    addFacetedPrism(scene, "Prism_MacroSpire", 6, 0.11f, 0.62f, 0.24f, {47.52f, -0.02f, 0.16f}, {-9.0f, 18.0f, 8.0f}, 1u);
    // Shot 2 background framing triangular prism behind hero crystal wildflowers
    addFacetedPrism(scene, "Prism_BloomFrame", 3, 0.19f, 0.95f, 0.32f, {49.08f, -0.02f, -0.44f}, {-12.0f, 48.0f, 10.0f}, 1u);
    // Two outer sanctuary hexagonal/triangular prisms framing Shots 3-5
    addFacetedPrism(scene, "Prism_OuterWest", 6, 0.16f, 0.88f, 0.28f, {47.25f, -0.02f, -0.92f}, {8.0f, -25.0f, -11.0f}, 1u);
    addFacetedPrism(scene, "Prism_OuterEast", 3, 0.15f, 0.74f, 0.26f, {48.62f, -0.02f, 0.72f}, {-10.0f, 65.0f, 7.0f}, 1u);
}

void addPrismJewelLights(Scene& scene) {
    auto addPoint = [&](glm::vec3 pos, f32 radius, glm::vec3 color, f32 intensity) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(0.0f, 26.0f, 0.0f, 0.0f);
        scene.dynamicLights().push_back(dl);
    };
    addPoint({46.0f, 1.48f, -1.7f}, 0.08f, {0.10f, 0.84f, 1.00f}, 68000.0f); // Electric cyan rim
    addPoint({50.6f, 1.85f, 1.65f}, 0.09f, {1.00f, 0.16f, 0.80f}, 64000.0f); // Magenta/violet accent
    addPoint({49.4f, 2.15f, -2.2f}, 0.10f, {1.00f, 0.66f, 0.14f}, 72000.0f); // Warm amber-gold key
    addPoint({47.92f, 0.92f, 0.28f}, 0.06f, {0.22f, 0.44f, 1.00f}, 38000.0f); // Sapphire prism core fill
}

void configureAbyssalMaterials(Scene& scene) {
    auto addBio = [&](const char* name, f32 rough, f32 ior, f32 coat, f32 coatR, f32 sheen, glm::vec3 sssCol, f32 sssW) {
        MaterialEntry m = materials::makeMatte(name, glm::vec3(1.0f), rough);
        m.gpu.ior = ior;
        m.gpu.clearcoat = coat;
        m.gpu.clearcoatRoughness = coatR;
        m.gpu.sheen = sheen;
        m.gpu.flags = 0.0f; // Disable chlorophyll leaf tint; use real Random-Walk volumetric SSS instead.
        m.gpu.subsurfaceColor = glm::vec4(sssCol, sssW);
        m.gpu.surfaceFlags |= kMatSfMacroBreakup;
        scene.addMaterial(std::move(m));
    };

    // 0: Dark basalt fallback
    scene.addMaterial(materials::makeMatte("AbyssBasalt", {0.03f, 0.05f, 0.08f}, 0.65f));
    // 1: Dew / bubble glass
    scene.addMaterial(materials::makeGlass("AbyssBubble", {0.85f, 0.96f, 1.0f}, 0.02f, 1.333f));
    // 2: Matte porous sunlit coral-reef limestone rock (hydrated relative IOR, zero clearcoat)
    {
        MaterialEntry m = materials::makeMatte("ReefLimestone", {1.0f, 1.0f, 1.0f}, 0.90f);
        m.gpu.ior = 1.18f;
        m.gpu.surfaceFlags |= kMatSfMacroBreakup;
        scene.addMaterial(std::move(m));
    }
    // 3: Heteractis magnifica golden-ochre morph (magnifica2.jpg) — sssW<=0.24 preserves full Voronoi texture while keeping SSS wrap!
    addBio("MagnificaOchre", 0.40f, 1.13f, 0.04f, 0.34f, 0.22f, {0.92f, 0.58f, 0.16f}, 0.24f);
    // 4: Heteractis magnifica muted sage-cream morph (magnifica.jpg)
    addBio("MagnificaSage", 0.40f, 1.13f, 0.04f, 0.34f, 0.22f, {0.58f, 0.72f, 0.56f}, 0.24f);
    // 5: Fleshy carmine/magenta anemone columns & shadowed oral disc
    addBio("AnemoneColumns", 0.54f, 1.12f, 0.0f, 0.50f, 0.36f, {0.96f, 0.10f, 0.26f}, 0.24f);
    // 6: Entacmaea quadricolor emerald-tip ampulla (bta_bulb.jpg)
    addBio("BtaEmerald", 0.34f, 1.15f, 0.08f, 0.28f, 0.24f, {0.38f, 0.62f, 0.34f}, 0.24f);
    // 7: Entacmaea quadricolor velvety ruby-crimson globe (bta_red.jpg)
    addBio("BtaCrimson", 0.44f, 1.12f, 0.04f, 0.36f, 0.28f, {0.98f, 0.04f, 0.04f}, 0.24f);
    // 8: Entacmaea quadricolor honey-gold striated cushion (bta1.jpg)
    addBio("BtaGolden", 0.36f, 1.14f, 0.06f, 0.30f, 0.24f, {0.94f, 0.62f, 0.20f}, 0.24f);
    // 9: Anemonia viridis snakelocks (snakelocks.jpg)
    addBio("Snakelocks", 0.38f, 1.13f, 0.04f, 0.34f, 0.22f, {0.54f, 0.62f, 0.42f}, 0.22f);
    // 10: Stony reef corals (Acropora, Montipora, Porites)
    {
        MaterialEntry m = materials::makeMatte("ReefCorals", {1.0f, 1.0f, 1.0f}, 0.78f);
        m.gpu.ior = 1.16f;
        m.gpu.sheen = 0.12f;
        m.gpu.subsurfaceColor = glm::vec4(0.72f, 0.54f, 0.36f, 0.18f);
        m.gpu.surfaceFlags |= kMatSfMacroBreakup;
        scene.addMaterial(std::move(m));
    }
    // 11: Calcareous ivory reef sand pockets
    {
        MaterialEntry m = materials::makeMatte("CoralSand", {1.0f, 1.0f, 1.0f}, 0.94f);
        m.gpu.ior = 1.15f;
        m.gpu.surfaceFlags |= kMatSfMacroBreakup;
        scene.addMaterial(std::move(m));
    }
}

void addAbyssalReefLights(Scene& scene) {
    auto addPoint = [&](glm::vec3 pos, f32 radius, glm::vec3 color, f32 intensity) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(0.0f, 26.0f, 0.0f, 0.0f);
        scene.dynamicLights().push_back(dl);
    };
    addPoint({48.0f, 5.20f, -0.40f}, 2.40f, {0.36f, 0.82f, 1.00f}, 95000.0f); // Broad overhead Snell's window skylight
    addPoint({46.0f, 2.20f,  2.60f}, 0.85f, {1.00f, 0.93f, 0.84f}, 58000.0f); // Primary warm underwater dive strobe (front-left high)
    addPoint({50.2f, 2.00f,  2.30f}, 0.95f, {0.96f, 0.92f, 0.86f}, 42000.0f); // Secondary soft fill strobe (front-right)
    addPoint({48.8f, 2.80f, -2.20f}, 1.30f, {0.68f, 0.92f, 1.00f}, 52000.0f); // Rear-overhead backlight driving Random-Walk SSS
}

i32 loadTex2D(Scene& scene, const std::filesystem::path& path, bool srgb) {
    if (!std::filesystem::is_regular_file(path)) return -1;
    int w = 0, h = 0, n = 0;
    stbi_uc* data = stbi_load(path.string().c_str(), &w, &h, &n, 4);
    if (!data || w <= 0 || h <= 0) {
        if (data) stbi_image_free(data);
        std::cerr << "Warning: failed to decode texture: " << path << std::endl;
        return -1;
    }
    TextureData td{};
    td.name = path.filename().string();
    td.width = static_cast<u32>(w);
    td.height = static_cast<u32>(h);
    td.mipLevels = 1;
    td.srgb = srgb;
    td.format = TextureFormat::RGBA8;
    td.pixels.assign(data, data + static_cast<size_t>(w) * static_cast<size_t>(h) * 4ull);
    stbi_image_free(data);
    return scene.addTexture(std::move(td));
}

void configureCyberMaterials(Scene& scene, const std::string& texDirStr) {
    const std::filesystem::path texDir = texDirStr;
    const bool useTex = !texDirStr.empty() && std::filesystem::is_directory(texDir);
    int loadedTex = 0;
    auto load = [&](const std::string& fname, bool srgb) -> i32 {
        if (!useTex) return -1;
        i32 id = loadTex2D(scene, texDir / fname, srgb);
        if (id >= 0) ++loadedTex;
        return id;
    };

    const i32 flAlb = load("cyber_floor_albedo.png", true);
    const i32 flNrm = load("cyber_floor_normal.png", false);
    const i32 flOrm = load("cyber_floor_orm.png", false);

    // 0: Dark slate fallback
    scene.addMaterial(materials::makeMatte("CyberSlate", {0.03f, 0.035f, 0.045f}, 0.65f));
    // 1: Optical quartz glass
    scene.addMaterial(materials::makeGlass("CyberQuartz", {0.92f, 0.96f, 1.0f}, 0.015f, 1.54f));
    // 2: Dark honed-basalt / brushed-titanium architectural gallery floor (tag 42)
    {
        MaterialEntry m = materials::makeClearcoat(
            "CyberFloor",
            (flAlb >= 0) ? glm::vec3(0.95f, 0.96f, 1.0f) : glm::vec3(0.055f, 0.062f, 0.076f),
            (flOrm >= 0) ? 1.0f : 0.22f,
            0.42f,
            0.065f
        );
        m.gpu.metallic = 0.42f;
        m.gpu.ior = 1.52f;
        m.gpu.gltfAuthored = 42u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        if (flAlb >= 0) {
            m.gpu.albedoTex = flAlb;
            m.gpu.normalTex = flNrm;
            m.gpu.mrTex = flOrm;
            m.gpu.occlusionTex = flOrm;
            m.gpu.aoStrength = 0.85f;
            m.gpu.normalStrength = 0.95f;
            m.gpu.triplanarScale = 0.85f;
            m.gpu.triplanarSharpness = 6.0f;
            m.gpu.surfaceFlags |= kMatSfTriplanar | kMatSfUseOrmAo;
        }
        scene.addMaterial(std::move(m));
    }
    // 3: Glossy smoked-quartz optical glass filament (tag 41)
    {
        MaterialEntry m = materials::makeClearcoat("CyberFiber", {0.016f, 0.020f, 0.028f}, 0.09f, 0.95f, 0.035f);
        m.gpu.metallic = 0.12f;
        m.gpu.ior = 1.52f;
        m.gpu.gltfAuthored = 41u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 4: Taller hero relay conductor w/ brushed champagne-gold ferrule band (tag 41)
    {
        MaterialEntry m = materials::makeClearcoat("CyberHeroRelay", {0.024f, 0.028f, 0.038f}, 0.10f, 0.90f, 0.04f);
        m.gpu.metallic = 0.22f;
        m.gpu.ior = 1.54f;
        m.gpu.gltfAuthored = 41u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 5: CNC anodized-titanium dual-rail Mobius core & stator plinth (tag 42)
    {
        MaterialEntry m = materials::makeMetal("CyberPlinthTrim", {0.11f, 0.12f, 0.138f}, 0.20f, ProceduralMaterialType::None, 1.0f, 0.45f);
        m.gpu.metallic = 0.88f;
        m.gpu.gltfAuthored = 42u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 6: Dark brutalist board-formed concrete / fluted basalt gallery pavilion (tag 42)
    {
        MaterialEntry m = materials::makeMatte("GalleryConcrete", {0.045f, 0.050f, 0.060f}, 0.78f);
        m.gpu.metallic = 0.04f;
        m.gpu.gltfAuthored = 42u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 7: Recessed architectural ceiling softbox diffuser troughs (tag 43)
    {
        MaterialEntry m = materials::makeMatte("GallerySoftbox", {0.72f, 0.82f, 0.95f}, 0.35f);
        m.gpu.gltfAuthored = 43u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    std::cout << "CYBER_TEXTURES loaded=" << loadedTex << " dir=" << (useTex ? texDirStr : "<none>") << std::endl;
}

void updateCyberLights(Scene& scene, f32 tSec) {
    auto& lights = scene.dynamicLights();
    lights.clear();

    auto addSpot = [&](glm::vec3 pos, f32 radius, glm::vec3 aimTarget, f32 innerDeg, f32 outerDeg,
                       glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(aimTarget - pos), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), maxRange, 1.0f, 0.0f);
        lights.push_back(dl);
    };
    auto addPoint = [&](glm::vec3 pos, f32 radius, glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(0.0f, maxRange, 0.0f, 0.0f);
        lights.push_back(dl);
    };

    constexpr f32 kOriginX = 48.0f;
    constexpr f32 kScale = 0.008f;
    constexpr f32 kWx = 0.82112f; // 0.82 / hypot(0.82, 0.57)
    constexpr f32 kWz = 0.57075f; // 0.57 / hypot(0.82, 0.57)

    // 1-2. Sculpted architectural studio rim spotlights etching dark carbon silhouettes
    addSpot({kOriginX - 4.4f, 5.1f, -3.6f}, 0.85f, {kOriginX, 0.9f, 0.0f}, 24.0f, 48.0f,
            {0.48f, 0.72f, 1.00f}, 86000.0f, 22.0f);
    addSpot({kOriginX + 4.8f, 4.6f, 3.2f}, 0.90f, {kOriginX, 0.85f, 0.0f}, 26.0f, 52.0f,
            {1.00f, 0.82f, 0.62f}, 62000.0f, 22.0f);

    // 3-4. Warm amber-gold synaptic wavefront crests (synchronized to Python solver phase!)
    auto wrapWave = [](f32 x) {
        f32 m = std::fmod(x, 840.0f);
        if (m < 0.0f) m += 840.0f;
        return m - 420.0f;
    };
    const f32 c1Mm = wrapWave(tSec * 155.0f + 420.0f);
    const f32 c2Mm = wrapWave(tSec * 155.0f);
    addPoint({kOriginX + kScale * kWx * c1Mm, 1.38f, kScale * kWz * c1Mm}, 0.34f,
             {1.00f, 0.52f, 0.12f}, 36000.0f, 9.5f);
    addPoint({kOriginX + kScale * kWx * c2Mm, 1.38f, kScale * kWz * c2Mm}, 0.34f,
             {1.00f, 0.50f, 0.10f}, 30000.0f, 9.5f);

    // 5-6. Cool cryo-cyan electromagnetic dipole eye & trailing ripple light
    const f32 dxMm = 190.0f * std::sin(tSec * 0.62f);
    const f32 dzMm = 145.0f * std::sin(tSec * 1.24f + 0.45f);
    addPoint({kOriginX + kScale * dxMm, 1.22f, kScale * dzMm}, 0.30f,
             {0.10f, 0.78f, 1.00f}, 38000.0f, 9.0f);
    addPoint({kOriginX - kScale * 0.65f * dxMm, 1.12f, -kScale * 0.65f * dzMm}, 0.32f,
             {0.08f, 0.66f, 1.00f}, 20000.0f, 8.5f);
}

void updateMobiusLights(Scene& scene, f32 tSec) {
    auto& lights = scene.dynamicLights();
    lights.clear();

    auto addSpot = [&](glm::vec3 pos, f32 radius, glm::vec3 aimTarget, f32 innerDeg, f32 outerDeg,
                       glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(aimTarget - pos), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), maxRange, 1.0f, 0.0f);
        lights.push_back(dl);
    };
    auto addPoint = [&](glm::vec3 pos, f32 radius, glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(0.0f, maxRange, 0.0f, 0.0f);
        lights.push_back(dl);
    };

    // Shared closed-form constants mirrored bit-for-bit in examples/10_cybernetic_fiber_optic_mobius.py.
    constexpr f32 kOriginX = 48.0f;
    constexpr f32 kScale = 0.008f;
    constexpr f32 kCenterY = 315.0f * kScale; // 2.52f
    constexpr f32 kRadius = 235.0f * kScale;  // 1.88f
    constexpr f32 kTiltX = 24.0f * (3.14159265358979323846f / 180.0f);
    constexpr f32 kTwoPi = 6.28318530717958647692f;
    constexpr f32 kFourPi = 12.56637061435917295385f;
    constexpr f32 kOmegaAmber = kFourPi / 7.5f;
    constexpr f32 kOmegaCyan = kFourPi / 6.0f;
    const f32 ct = std::cos(kTiltX);
    const f32 st = std::sin(kTiltX);

    auto mobiusPoint = [&](f32 u, f32 normalOff) -> glm::vec3 {
        const f32 cu = std::cos(u);
        const f32 su = std::sin(u);
        const f32 ch = std::cos(0.5f * u);
        const f32 sh = std::sin(0.5f * u);
        const f32 lx = kRadius * cu + normalOff * (-sh * cu);
        const f32 ly = normalOff * ch;
        const f32 lz = kRadius * su + normalOff * (-sh * su);
        return {kOriginX + lx, kCenterY + ly * ct - lz * st, ly * st + lz * ct};
    };
    auto wrap4Pi = [&](f32 x) -> f32 {
        f32 m = std::fmod(x, kFourPi);
        if (m < 0.0f) m += kFourPi;
        return m;
    };

    // 1-2. Sculpted architectural studio rim spotlights framing the hovering titanium Mobius silhouette
    addSpot({kOriginX - 5.2f, 6.2f, -4.4f}, 0.95f, {kOriginX, kCenterY, 0.0f}, 24.0f, 50.0f,
            {0.46f, 0.74f, 1.00f}, 95000.0f, 26.0f);
    addSpot({kOriginX + 5.4f, 5.4f, 4.2f}, 0.95f, {kOriginX, kCenterY, 0.0f}, 26.0f, 52.0f,
            {1.00f, 0.84f, 0.64f}, 68000.0f, 26.0f);

    // 3-4. Twin molten amber-gold synaptic wave lights traversing the full 4*pi Mobius circuit
    const f32 uA1 = wrap4Pi(tSec * kOmegaAmber);
    const f32 uA2 = wrap4Pi(uA1 + kTwoPi);
    addPoint(mobiusPoint(uA1, 0.48f), 0.32f, {1.00f, 0.52f, 0.12f}, 42000.0f, 10.5f);
    addPoint(mobiusPoint(uA2, 0.48f), 0.32f, {1.00f, 0.52f, 0.12f}, 42000.0f, 10.5f);

    // 5-6. Twin counter-propagating cryo-cyan wave lights
    const f32 uC1 = wrap4Pi(-tSec * kOmegaCyan + 1.05f * 3.14159265358979323846f);
    const f32 uC2 = wrap4Pi(uC1 + kTwoPi);
    addPoint(mobiusPoint(uC1, 0.48f), 0.30f, {0.08f, 0.78f, 1.00f}, 40000.0f, 10.0f);
    addPoint(mobiusPoint(uC2, 0.48f), 0.30f, {0.08f, 0.78f, 1.00f}, 40000.0f, 10.0f);
}

void configureWindWallMaterials(Scene& scene) {
    // 0: Slate fallback
    scene.addMaterial(materials::makeMatte("WindSlateFallback", {0.08f, 0.085f, 0.095f}, 0.72f));
    // 1: Optical glass fallback
    scene.addMaterial(materials::makeGlass("WindGlassFallback", {0.95f, 0.97f, 1.0f}, 0.02f, 1.52f));
    // 2: Damp dark slate courtyard pavers (tag 44)
    {
        MaterialEntry m = materials::makeClearcoat("CourtyardSlate", {0.065f, 0.070f, 0.078f}, 0.24f, 0.55f, 0.055f);
        m.gpu.metallic = 0.08f;
        m.gpu.ior = 1.52f;
        m.gpu.gltfAuthored = 44u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 3: Brushed anodized aluminum & champagne-gold ribbons (tag 44)
    {
        MaterialEntry m = materials::makeMetal("WindRibbonMetal", {0.88f, 0.84f, 0.76f}, 0.16f);
        m.gpu.metallic = 0.92f;
        m.gpu.gltfAuthored = 44u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 4: Secondary warm champagne-gold ribbon accent (tag 44)
    {
        MaterialEntry m = materials::makeMetal("WindRibbonGold", {0.94f, 0.80f, 0.56f}, 0.15f);
        m.gpu.metallic = 0.94f;
        m.gpu.gltfAuthored = 44u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 5: Brushed architectural steel mounting rails (tag 44)
    {
        MaterialEntry m = materials::makeMetal("WindSteelTrim", {0.18f, 0.19f, 0.21f}, 0.24f);
        m.gpu.metallic = 0.88f;
        m.gpu.gltfAuthored = 44u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 6: Warm mid-dark board-formed brutalist concrete (tag 44)
    {
        MaterialEntry m = materials::makeMatte("WindConcrete", {0.26f, 0.245f, 0.225f}, 0.82f);
        m.gpu.metallic = 0.02f;
        m.gpu.gltfAuthored = 44u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
}

void updateWindWallLights(Scene& scene, f32 tSec) {
    auto& lights = scene.dynamicLights();
    lights.clear();
    auto addSpot = [&](glm::vec3 pos, f32 radius, glm::vec3 aimTarget, f32 innerDeg, f32 outerDeg,
                       glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(aimTarget - pos), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), maxRange, 1.0f, 0.0f);
        lights.push_back(dl);
    };
    constexpr f32 kOriginX = 48.0f;
    // Low warm golden grazing rim accentuating rippled metallic ribbon waves + cool courtyard sky fill
    const f32 drift = 0.6f * std::sin(tSec * 0.45f);
    addSpot({kOriginX + 11.8f, 3.6f, 2.2f + drift}, 1.4f, {kOriginX - 0.5f, 2.8f, -1.8f}, 24.0f, 52.0f,
            {1.00f, 0.78f, 0.48f}, 165000.0f, 38.0f);
    addSpot({kOriginX - 5.2f, 9.2f, 6.4f}, 2.4f, {kOriginX, 2.6f, -1.5f}, 30.0f, 60.0f,
            {0.68f, 0.80f, 0.98f}, 72000.0f, 36.0f);
}

void configureVelvetMaterials(Scene& scene) {
    // 0: Dark fallback
    scene.addMaterial(materials::makeMatte("VelvetFallback", {0.02f, 0.022f, 0.028f}, 0.88f));
    // 1: Glass fallback
    scene.addMaterial(materials::makeGlass("VelvetGlassFallback", {0.92f, 0.95f, 1.0f}, 0.02f, 1.50f));
    // 2: Matte obsidian felt backing beneath pile (tag 45)
    {
        MaterialEntry m = materials::makeMatte("VelvetBacking", {0.012f, 0.014f, 0.019f}, 0.90f);
        m.gpu.gltfAuthored = 45u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 3: Obsidian velvet micro-pile fibers (tag 45, sheen/roughness modulated per fiber crush)
    {
        MaterialEntry m = materials::makeMatte("VelvetPile", {1.0f, 1.0f, 1.0f}, 0.65f);
        m.gpu.sheen = 0.65f;
        m.gpu.ior = 1.48f;
        m.gpu.gltfAuthored = 45u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 4: Optional velvet accent chunk (tag 45)
    {
        MaterialEntry m = materials::makeMatte("VelvetPileAccent", {1.0f, 1.0f, 1.0f}, 0.60f);
        m.gpu.sheen = 0.72f;
        m.gpu.ior = 1.48f;
        m.gpu.gltfAuthored = 45u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 5: Dark gallery baseboard trim (tag 45)
    {
        MaterialEntry m = materials::makeMetal("VelvetTrim", {0.045f, 0.050f, 0.060f}, 0.34f);
        m.gpu.gltfAuthored = 45u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 6: Dark minimalist concrete gallery walls (tag 45)
    {
        MaterialEntry m = materials::makeMatte("VelvetConcrete", {0.085f, 0.092f, 0.105f}, 0.80f);
        m.gpu.gltfAuthored = 45u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
}

void updateVelvetLights(Scene& scene, f32 /*tSec*/) {
    auto& lights = scene.dynamicLights();
    lights.clear();
    auto addSpot = [&](glm::vec3 pos, f32 radius, glm::vec3 aimTarget, f32 innerDeg, f32 outerDeg,
                       glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(aimTarget - pos), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), maxRange, 1.0f, 0.0f);
        lights.push_back(dl);
    };
    constexpr f32 kOriginX = 48.0f;
    // Crisp cold silver-blue clerestory raking moonlight across crushed velvet footprints & drag arc
    addSpot({kOriginX + 3.4f, 1.85f, -0.35f}, 0.38f, {kOriginX - 0.15f, 0.0f, 0.10f}, 18.0f, 38.0f,
            {0.68f, 0.82f, 1.00f}, 54000.0f, 16.0f);
    addSpot({kOriginX + 2.6f, 2.55f, 1.85f}, 0.65f, {kOriginX - 0.10f, 0.0f, -0.60f}, 24.0f, 48.0f,
            {0.48f, 0.64f, 0.90f}, 22000.0f, 15.0f);
}

void configureCiliaMaterials(Scene& scene) {
    // 0: Obsidian fallback
    scene.addMaterial(materials::makeMatte("CiliaFallback", {0.02f, 0.025f, 0.038f}, 0.65f));
    // 1: Refractive luminous amber microfluidic glass droplets
    scene.addMaterial(materials::makeGlass("AmberDroplet", {1.00f, 0.78f, 0.22f}, 0.010f, 1.46f, {0.06f, 0.36f, 1.80f}, 0.18f));
    // 2: Dark mirror-etched silicon wafer (tag 46)
    {
        MaterialEntry m = materials::makeMetal("SiliconWafer", {0.045f, 0.052f, 0.068f}, 0.09f);
        m.gpu.metallic = 0.55f;
        m.gpu.ior = 1.54f;
        m.gpu.gltfAuthored = 46u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 3: Translucent sapphire dark-field micro-cilia (tag 46)
    {
        MaterialEntry m = materials::makeClearcoat("SapphireCilium", {0.42f, 0.62f, 0.96f}, 0.08f, 0.95f, 0.035f);
        m.gpu.metallic = 0.08f;
        m.gpu.ior = 1.52f;
        m.gpu.gltfAuthored = 46u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
    // 4: Optional hero micro-cilia accent (tag 46)
    {
        MaterialEntry m = materials::makeClearcoat("SapphireHeroCilium", {0.52f, 0.72f, 1.00f}, 0.07f, 0.96f, 0.03f);
        m.gpu.metallic = 0.10f;
        m.gpu.ior = 1.54f;
        m.gpu.gltfAuthored = 46u << 8u;
        m.gpu.surfaceFlags |= kMatSfvColMasks;
        scene.addMaterial(std::move(m));
    }
}

struct CiliaDropletSpec {
    f32 baseX;
    f32 z;
    f32 radius;
};

constexpr CiliaDropletSpec kCiliaDroplets[3] = {
    {-0.18f,  0.08f, 0.165f},
    { 0.20f, -0.13f, 0.145f},
    { 0.44f,  0.19f, 0.125f},
};

glm::vec3 evalCiliaDropletPos(int idx, f32 tSec) {
    // Bit-for-bit mirrored in cybr-cilia/src/cybr_cilia/cli.py.
    constexpr f32 kOriginX = 48.0f;
    constexpr f32 kWaveK = 2.65f;
    constexpr f32 kWaveOmega = 2.40f;
    const auto& d = kCiliaDroplets[idx];
    const f32 xLocal = d.baseX + (tSec - 6.0f) * 0.11f;
    const f32 yCenter = 0.22f + 0.045f * std::sin(kWaveK * xLocal - kWaveOmega * tSec) + d.radius * 0.72f;
    return {kOriginX + xLocal, yCenter, d.z};
}

u32 createUnitSphereMesh(Scene& scene, const char* name, int segU = 48, int segV = 24) {
    MeshData m;
    m.name = name;
    for (int iv = 0; iv <= segV; ++iv) {
        const f32 phi = glm::pi<f32>() * static_cast<f32>(iv) / static_cast<f32>(segV);
        const f32 sy = std::cos(phi);
        const f32 sr = std::sin(phi);
        for (int iu = 0; iu <= segU; ++iu) {
            const f32 th = glm::two_pi<f32>() * static_cast<f32>(iu) / static_cast<f32>(segU);
            const f32 ct = std::cos(th), st = std::sin(th);
            glm::vec3 n(sr * ct, sy, sr * st);
            glm::vec3 t(-st, 0.0f, ct);
            VertexGPU v{};
            v.position = n;
            v.u = static_cast<f32>(iu) / static_cast<f32>(segU);
            v.normal = n;
            v.v = static_cast<f32>(iv) / static_cast<f32>(segV);
            v.tangent = glm::vec4(t, 1.0f);
            v.color = glm::vec4(1.0f);
            m.vertices.push_back(v);
        }
    }
    const int row = segU + 1;
    for (int iv = 0; iv < segV; ++iv) {
        for (int iu = 0; iu < segU; ++iu) {
            const u32 a = static_cast<u32>(iv * row + iu);
            const u32 b = a + 1u;
            const u32 c = a + static_cast<u32>(row);
            const u32 d = c + 1u;
            m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(b);
            m.indices.push_back(b); m.indices.push_back(c); m.indices.push_back(d);
        }
    }
    computeBounds(m);
    return scene.addMesh(std::move(m));
}

template <typename EntityVec>
void spawnCiliaDroplets(Scene& scene, EntityVec& outEntities) {
    const u32 meshId = createUnitSphereMesh(scene, "AmberMicroDroplet", 48, 24);
    auto& reg = scene.registry();
    for (int i = 0; i < 3; ++i) {
        auto e = reg.create();
        Transform tf{};
        tf.position = evalCiliaDropletPos(i, 0.0f);
        const f32 r = kCiliaDroplets[i].radius;
        tf.scale = {r, r * 0.86f, r};
        reg.emplace<Transform>(e, tf);
        reg.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        reg.emplace<MeshRenderer>(e, MeshRenderer{meshId, 1u, true, true});
        outEntities.push_back(e);
    }
}

template <typename EntityVec>
void updateCiliaDropletsAndLights(Scene& scene, const EntityVec& dropletEntities, f32 tSec, bool resetPrev) {
    auto& reg = scene.registry();
    auto& lights = scene.dynamicLights();
    lights.clear();

    auto addSpot = [&](glm::vec3 pos, f32 radius, glm::vec3 aimTarget, f32 innerDeg, f32 outerDeg,
                       glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(aimTarget - pos), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), maxRange, 1.0f, 0.0f);
        lights.push_back(dl);
    };
    auto addPoint = [&](glm::vec3 pos, f32 radius, glm::vec3 color, f32 intensity, f32 maxRange) {
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(0.0f, maxRange, 0.0f, 0.0f);
        lights.push_back(dl);
    };

    constexpr f32 kOriginX = 48.0f;
    // Opposing low-angle dark-field grazing sapphire/silver rim lights
    addSpot({kOriginX - 3.6f, 0.95f, -2.1f}, 0.55f, {kOriginX + 0.1f, 0.18f, 0.0f}, 24.0f, 52.0f,
            {0.58f, 0.78f, 1.00f}, 68000.0f, 16.0f);
    addSpot({kOriginX + 3.4f, 1.05f, 2.2f}, 0.55f, {kOriginX + 0.1f, 0.18f, 0.0f}, 24.0f, 52.0f,
            {0.68f, 0.86f, 1.00f}, 54000.0f, 16.0f);

    for (size_t i = 0; i < dropletEntities.size() && i < 3; ++i) {
        auto e = dropletEntities[i];
        auto& tf = reg.get<Transform>(e);
        auto& prev = reg.get<PrevTransform>(e);
        const glm::vec3 pNew = evalCiliaDropletPos(static_cast<int>(i), tSec);
        if (!resetPrev) {
            prev = PrevTransform{tf.matrix()};
        }
        tf.position = pNew;
        if (resetPrev) {
            prev = PrevTransform{tf.matrix()};
        }
        // Synchronized warm golden caustic glow right beneath each refractive amber droplet
        addPoint({pNew.x, 0.09f, pNew.z}, 0.09f, {1.00f, 0.68f, 0.14f}, 18000.0f, 3.8f);
        // Subtle overhead glint accentuating crisp amber refraction
        addPoint({pNew.x - 0.12f, pNew.y + 0.42f, pNew.z + 0.12f}, 0.08f, {1.00f, 0.86f, 0.52f}, 9500.0f, 4.2f);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt;
    if (!parseArgs(argc, argv, opt)) {
        std::cerr << "Usage: " << argv[0]
                  << " <track.txt> <width> <height> <spp> <out.rgba> <meadow.bin> <debugView> <wind.nodes> [hdri_path]"
                  << " [--upscaler rr|sr|tsr] [--scale 1.0] [--style organic|prism|abyssal|cyber|mobius|windwall|velvet|cilia] [--bounces N] [--tex-dir <dir>] [--clay] [--direct-frame] [--no-tiling]\n";
        return 1;
    }
    if (opt.spp != 1) {
        std::cerr << "Only spp=1 is supported for realtime RT+RR streaming.\n";
        return 10;
    }

    const bool isPrism = (opt.style == "prism");
    const bool isAbyssal = (opt.style == "abyssal");
    const bool isMobius = (opt.style == "mobius");
    const bool isCyber = (opt.style == "cyber") || isMobius;
    const bool isWindWall = (opt.style == "windwall");
    const bool isVelvet = (opt.style == "velvet");
    const bool isCilia = (opt.style == "cilia");
    const bool isShowcase = isWindWall || isVelvet || isCilia;
    const u32 maxBounces = (opt.maxBounces > 0) ? static_cast<u32>(opt.maxBounces) : (isCilia ? 4u : 3u);

    Scene scene;
    scene.clear();
    if (isPrism && !opt.clay) {
        configurePrismMaterials(scene);
    } else if (isAbyssal && !opt.clay) {
        configureAbyssalMaterials(scene);
    } else if (isCyber && !opt.clay) {
        configureCyberMaterials(scene, opt.texDir);
    } else if (isWindWall && !opt.clay) {
        configureWindWallMaterials(scene);
    } else if (isVelvet && !opt.clay) {
        configureVelvetMaterials(scene);
    } else if (isCilia && !opt.clay) {
        configureCiliaMaterials(scene);
    } else {
        configureMaterials(scene, opt.clay);
    }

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
        // Skip the wide bare horizon skirt in tiled meadow modes; allow continuous outer walls in abyssal, cyber & showcase modes.
        if (!isAbyssal && !isCyber && !isShowcase && spanX >= 12.0f) {
            continue;
        }
        const bool isAnemoneColumn = isAbyssal && (h[0] == 5u);
        const bool isStaticAbyssal = isAbyssal && (h[0] <= 2u || h[0] == 5u || h[0] >= 10u);
        const bool isDynamic = (isCyber || isShowcase) ? (h[0] == 3u || h[0] == 4u) : (isAbyssal ? !isStaticAbyssal : (h[0] >= 3u));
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
            const f32 yDrop = (isDynamic || isAnemoneColumn) ? -0.004f : -0.010f;
            for (int iz = -2; iz <= 2; ++iz) {
                for (int ix = -2; ix <= 2; ++ix) {
                    if (ix == 0 && iz == 0) continue;
                    place(ix * kStep, yDrop, iz * kStep);
                }
            }
        }
    }
    if (group < 1) return 11;
    if (isPrism) {
        spawnPrismSculpture(scene);
    }
    std::vector<decltype(scene.registry().create())> ciliaDroplets;
    if (isCilia && !opt.clay) {
        spawnCiliaDroplets(scene, ciliaDroplets);
    }
    std::cout << "LOADED chunks=" << group << " verts=" << totalVerts << " tris=" << totalTris
              << " tiling=" << (opt.tiling ? "5x5" : "1x1") << " style=" << opt.style
              << " bounces=" << maxBounces << " clay=" << (opt.clay ? 1 : 0) << std::endl;

    auto& env = scene.environment();
    env.sunDir = glm::normalize(glm::vec3(-0.55f, 0.34f, -0.76f));
    env.sunIntensity = 80000.0f;
    env.sunColor = glm::vec3(1.0f, 0.86f, 0.66f);
    env.skyExposure = 0.0f;
    env.envMapIntensity = 2800.0f;
    env.envMapRotationDeg = 0.0f;
    env.envMapPreserveRadiance = false;
    env.envMapAutoPeakDir = false;
    env.fogDensity = (isWindWall && !opt.clay) ? 0.014f
                   : (isVelvet && !opt.clay) ? 0.022f
                   : (isCyber && !opt.clay) ? 0.016f
                   : ((isAbyssal && !opt.clay) ? 0.014f : 0.0f);
    env.fogHeightFalloff = isVelvet ? 0.24f : (isWindWall ? 0.09f : (isCyber ? 0.14f : (isAbyssal ? 0.032f : 0.055f)));
    env.godRayStrength = isVelvet ? 1.15f : (isWindWall ? 0.88f : (isAbyssal ? 0.55f : 0.65f));
    env.hgG = isCyber ? 0.70f : (isAbyssal ? 0.76f : 0.72f);
    if (!opt.hdriPath.empty()) {
        env.envMapPath = std::filesystem::absolute(opt.hdriPath).string();
    }
    scene.rebuildEmissiveLights();
    if (isPrism && !opt.clay) {
        addPrismJewelLights(scene);
    } else if (isAbyssal && !opt.clay) {
        addAbyssalReefLights(scene);
    } else if (isMobius && !opt.clay) {
        updateMobiusLights(scene, 0.0f);
    } else if (isCyber && !opt.clay) {
        updateCyberLights(scene, 0.0f);
    } else if (isWindWall && !opt.clay) {
        updateWindWallLights(scene, 0.0f);
    } else if (isVelvet && !opt.clay) {
        updateVelvetLights(scene, 0.0f);
    } else if (isCilia && !opt.clay) {
        updateCiliaDropletsAndLights(scene, ciliaDroplets, 0.0f, true);
    }

    RendererSettings settings;
    settings.applyRealtimePreset();
    settings.offlineReference = false;
    settings.progressiveAccum = false;
    settings.hdrOutputEnabled = false;
    settings.dlssFrameGenEnabled = false;
    settings.fireParticlesEnabled = false;
    settings.volumetricEnabled = (isAbyssal || isCyber || isWindWall || isVelvet) && !opt.clay;
    settings.bloomEnabled = (isAbyssal || isCyber || isShowcase) && !opt.clay;
    settings.bloomStrength = isCilia ? 0.018f : (isWindWall ? 0.016f : (isVelvet ? 0.010f : (isCyber ? 0.022f : (isAbyssal ? 0.012f : 0.014f))));
    settings.dispersionEnabled = true;
    settings.restirDIEnabled = true;
    settings.radianceCacheEnabled = true;
    settings.restirGIEnabled = false;
    settings.denoiserEnabled = true;
    settings.dofEnabled = true;
    settings.filmGrainEnabled = (isCyber || isShowcase) && !opt.clay;
    settings.filmGrainStrength = isVelvet ? 0.0060f : ((isCyber || isShowcase) ? 0.0040f : 0.0f);
    settings.chromaticAberrationEnabled = (isCyber || isCilia) && !opt.clay;
    settings.chromaticAberration = isCilia ? 0.0005f : (isCyber ? 0.0007f : 0.0f);
    settings.vignetteEnabled = !opt.clay;
    settings.vignetteStrength = isVelvet ? 0.28f : (isCilia ? 0.26f : (isWindWall ? 0.18f : (isCyber ? 0.24f : (isAbyssal ? 0.24f : (isPrism ? 0.18f : 0.16f)))));
    settings.motionBlurEnabled = !opt.clay;
    settings.motionBlurStrength = 0.14f;
    settings.colorGradingEnabled = !opt.clay;
    settings.colorTemperature = isVelvet ? -0.05f : (isWindWall ? 0.04f : (isCilia ? -0.03f : (isCyber ? 0.00f : (isAbyssal ? 0.02f : (isPrism ? -0.04f : 0.05f)))));
    settings.colorTint = 0.0f;
    settings.colorContrast = isVelvet ? 1.12f : (isCilia ? 1.10f : (isWindWall ? 1.07f : (isCyber ? 1.08f : (isAbyssal ? 1.12f : (isPrism ? 1.18f : 1.06f)))));
    settings.colorSaturation = isVelvet ? 0.92f : (isCilia ? 1.16f : (isWindWall ? 1.08f : (isCyber ? 1.12f : (isAbyssal ? 1.14f : (isPrism ? 1.28f : 1.10f)))));
    settings.sharpenStrength = isShowcase ? 0.22f : (isCyber ? 0.24f : (isPrism ? 0.26f : 0.22f));
    settings.maxBounces = maxBounces;
    settings.atrousPasses = (opt.upscaler == UpscalerMode::DLSS_RR) ? 0u : 4u;
    settings.toneMapper = (isCyber && !opt.clay) ? ToneMapperMode::ACES : ToneMapperMode::AgX;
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
        if (isMobius && !opt.clay) {
            const f32 simTime = (unused > 0.0f) ? unused : (time / 24.0f);
            updateMobiusLights(sc, simTime);
        } else if (isCyber && !opt.clay) {
            updateCyberLights(sc, time / 24.0f);
        } else if (isWindWall && !opt.clay) {
            const f32 simTime = (unused > 0.0f) ? unused : (time / 24.0f);
            updateWindWallLights(sc, simTime);
        } else if (isVelvet && !opt.clay) {
            const f32 simTime = (unused > 0.0f) ? unused : (time / 24.0f);
            updateVelvetLights(sc, simTime);
        } else if (isCilia && !opt.clay) {
            const f32 simTime = (unused > 0.0f) ? unused : (time / 24.0f);
            updateCiliaDropletsAndLights(sc, ciliaDroplets, simTime, idx == 0u || cut);
        }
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
