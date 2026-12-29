// Zero-dependency C++17 physical camera basis generator matching cybr_grass_sward.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

struct Vec3 {
    double x, y, z;
};

static Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 norm(Vec3 a) {
    double l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return l > 1e-12 ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0.0, 0.0, 1.0};
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <track.txt> <basis.txt>\n";
        return 1;
    }
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    if (!in || !out) return 2;
    out << std::setprecision(10);

    constexpr double sensorHeightMm = 18.0;
    double t = 0.0, focalMm = 42.0;
    Vec3 pos{}, aim{};
    int clay = 0;
    while (in >> t >> pos.x >> pos.y >> pos.z >> aim.x >> aim.y >> aim.z >> focalMm >> clay) {
        Vec3 fwd = norm(sub(aim, pos));
        Vec3 worldUp = std::fabs(fwd.y) > 0.9999 ? Vec3{0.0, 0.0, -1.0} : Vec3{0.0, 1.0, 0.0};
        Vec3 right = norm(cross(fwd, worldUp));
        Vec3 up = cross(right, fwd);
        double lens = focalMm / (2.0 * sensorHeightMm);
        out << t << " "
            << pos.x << " " << pos.y << " " << pos.z << " "
            << fwd.x << " " << fwd.y << " " << fwd.z << " "
            << right.x << " " << right.y << " " << right.z << " "
            << up.x << " " << up.y << " " << up.z << " "
            << lens << " " << clay << "\n";
    }
    return out ? 0 : 3;
}
