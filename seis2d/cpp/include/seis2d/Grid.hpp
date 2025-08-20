#pragma once
#include <vector>

namespace seis2d {
struct Grid {
    int nx, ny;
    double dx, dy;
    std::vector<int> solid; // 1=rock, 0=air
    std::vector<int> faceX, faceY; // 1=solid-air face
    Grid(int nx_, int ny_, double dx_, double dy_);
    void apply_holes(const std::vector<std::vector<double>>& holes);
    void compute_faces();
};
} // namespace seis2d
