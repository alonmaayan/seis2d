#include "seis2d/Fields.hpp"
namespace seis2d {
Fields::Fields(int nx_, int ny_)
    : nx(nx_), ny(ny_), vx(nx_*ny_, 0.0), vy(nx_*ny_, 0.0), sxx(nx_*ny_, 0.0), syy(nx_*ny_, 0.0), sxy(nx_*ny_, 0.0) {}
}
