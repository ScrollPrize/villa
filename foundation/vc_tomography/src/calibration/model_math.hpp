#pragma once
#include <cmath>
namespace vc_tomography::calibration::fitting {
// Lateral displacement gives the phase of each lobe. The row and column
// spreads determine how much it contributes at the specified frequency.
template <class T>
void add_column_lobe(double u, double v, const T& weight, const T& dx, const T& sx, const T& sy,
                     T& real, T& imag) {
    using std::cos;
    using std::exp;
    using std::sin;
    const T x = sx * T(u), y = sy * T(v);
    const T amplitude = weight * exp(T(-2 * M_PI * M_PI) * (x * x + y * y));
    const T phase = T(-2 * M_PI * u) * dx;
    real += amplitude * cos(phase);
    imag += amplitude * sin(phase);
}

template <class S> S sinc_pi(const S& a) {
    using std::sin;
    const S z = S(M_PI)*a;
    // Stable value and derivative at zero, including automatic differentiation.
    return z*z < S(1e-12) ? S(1)-z*z/S(6)+z*z*z*z/S(120) : sin(z)/z;
}

}
