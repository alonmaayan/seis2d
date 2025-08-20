#pragma once
#include "Grid.hpp"
#include "Fields.hpp"
#include "Material.hpp"
#include "Sponge.hpp"
#include "Source.hpp"

namespace seis2d {
struct Stepper {
    void step(Fields& F, const Grid& G, const Material& M, Sponge* sponge, Source* src, double t, double dt);
};
} // namespace seis2d
