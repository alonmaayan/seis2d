#include "seis2d/Grid.hpp"
namespace seis2d {
Grid::Grid(int nx_, int ny_, double dx_, double dy_)
    : nx(nx_), ny(ny_), dx(dx_), dy(dy_), solid(nx_*ny_, 1), faceX(nx_*ny_, 0), faceY(nx_*ny_, 0) {}
void Grid::apply_holes(const std::vector<std::vector<double>>& holes) {
    // Mark air cells (simple mask, fill in as needed)
}
void Grid::compute_faces() {
    // Compute solid-air faces for free-surface enforcement
}
}
