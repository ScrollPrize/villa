#pragma once
#include "common/motion.hpp"

namespace vc_tomography::motion {

// The projection of a point along the ray is multiplied by the angular
// perturbation. Fit angles in fractions of one view to keep the system scaled.
enum Term {
    Cubic, Quadratic, Axis, Scale, Relative, Spin, Dx, Dy, Rx2, Ry2, Shutter, Roll,
    Common,                  // common translation, harmonics 2..4
    Rotation = Common + 6,   // common angle, harmonics 1,3,4 (2 is in the first fit)
    Twist = Rotation + 6,    // differential angle, harmonics 1..4
    Shift = Twist + 8,       // differential translation, harmonics 2..4
    Count = Shift + 6
};
static_assert(Count == Fit{}.v.size());
using Terms = std::array<double, Count>;
struct Harmonics {
    double c[5], s[5];
    explicit Harmonics(double a) : c{1, std::cos(a)}, s{0, std::sin(a)} {
        for (int i = 2; i <= 4; ++i) {
            c[i] = c[1] * c[i - 1] - s[1] * s[i - 1];
            s[i] = c[1] * s[i - 1] + s[1] * c[i - 1];
        }
    }
    double component(const Terms& v, int i, int order) const { return c[order] * v[i] + s[order] * v[i + 1]; }
    static int rotation(int i) { return i == 2 ? Rx2 : (i == 1 ? Rotation : Rotation + 2 * (i - 2)); }
    static int shift(int i) { return i == 1 ? Dx : Shift + 2 * (i - 2); }
    View view(const Terms& v, double row, double step) const {
        double a = row * v[Shutter], b = v[Spin], x = row * v[Roll], y = 0;
        for (int i = 1; i <= 4; ++i) {
            a += component(v, rotation(i), i);
            b += component(v, Twist + 2 * (i - 1), i);
            if (i > 1) x += component(v, Common + 2 * (i - 2), i);
            y += component(v, shift(i), i);
        }
        return {float(step * a), float(step * b), float(x), float(y)};
    }
};
}  // namespace vc_tomography::motion
