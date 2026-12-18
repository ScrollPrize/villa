#pragma once

#include <array>

namespace vc_tomography::calibration::lens {

// A unit lens correction expressed in the detector map's polynomial basis.
// With x in column units and y scaled by rho = vs/cs, the radial term is
// (x, y) * (x² + y²). Decentering in direction d adds
// d * (x² + y²) + 2 * (x, y) * dot(d, (x, y)).
struct Term {
    int i, j;
    bool vertical;
    double coefficient;
};

constexpr std::array<Term, 4> radial(double rho) {
    return {{{3, 0, false, 1.}, {1, 2, false, rho * rho},
             {2, 1, true, rho}, {0, 3, true, rho * rho * rho}}};
}

constexpr std::array<Term, 3> decenter_x(double rho) {
    return {{{2, 0, false, 3.}, {0, 2, false, rho * rho}, {1, 1, true, 2. * rho}}};
}

constexpr std::array<Term, 3> decenter_y(double rho) {
    return {{{2, 0, true, 1.}, {0, 2, true, 3. * rho * rho}, {1, 1, false, 2. * rho}}};
}

}  // namespace vc_tomography::calibration::lens
