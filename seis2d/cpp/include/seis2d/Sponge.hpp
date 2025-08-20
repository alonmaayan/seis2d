#pragma once
#include <vector>

namespace seis2d {
struct Sponge {
    int nx, ny;
    std::vector<double> damp;
    Sponge(int nx_, int ny_);
    void apply(std::vector<double>& arr, double dt);
};
} // namespace seis2d
