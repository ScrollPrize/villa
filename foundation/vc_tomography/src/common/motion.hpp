#pragma once
// Residual geometry for a pair of helical scans. All positions are expressed
// in the same detector pixels and slice coordinates as BackprojectParams.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "vc_tomography/kernels.hpp"

namespace vc_tomography::motion {

constexpr int side = 64;       // size of one calibration patch
constexpr int spacing = 16;    // spatial grid of the relative displacement
constexpr int radius = 3;      // Lanczos interpolation of the TA signal in z

struct Column {
    float shift, share;        // mean detector correction, fraction from TA
};
struct View {
    float angle, ta_angle;     // common, differential [radians]
    float shift, ta_shift;     // common, differential [columns]
};
struct Displacement {
    float x, y, z;
};
struct Weights { float w[4]; };
const Weights* interpolation_weights();
struct Rays {
    const Column* columns;     // n_fan
    const View* views;         // n_angles
    const Displacement* field; // pitch x pitch, null for the global fit
    int pitch;
    const Weights* weights;
};
struct Geometry {
    std::vector<Column> columns;
    std::vector<View> views;
    std::vector<Displacement> field;
    int pitch = 0;
    Rays rays() const { return {columns.data(), views.data(), field.empty() ? nullptr : field.data(), pitch, interpolation_weights()}; }
};

// Acquisition, then per-plane data. The exposure advance is the nominal
// TA - HA angle (including the fan) in units of the measured angular step.
struct Pair {
    int rows, cols, seam, grid, turn;
    double shift, advance, fan_per_column;
    double step() const { return 2 * M_PI / turn; }
    int sample_step() const { return std::max(1, turn / 1024); }
};
struct Plane {
    const Pair& pair;
    const BackprojectParams& bp;
    int count;
    const float* angles;       // actual backprojection angles
    const float* rows;         // mean row of a view, normalised to [-1, 1]
    const float* weights;      // balanced weights of the sampled views, bp.n_fan columns
    int first_sample = 0;      // first unwrapped bin divisible by pair.sample_step()
};

struct Site {
    int x, y;                  // first pixel of a side x side block
    bool test;
};
struct Fit {
    // The first twelve terms fit detector shape, axis, scale, relative pose
    // and readout. The second pass also fits harmonics through order four.
    std::array<double, 38> v{};
    bool valid = false;
};
std::vector<Site> select(const float* preview, int stride, int grid);
Fit fit(const Plane& p, const std::vector<Site>& sites, const float* patches, const Fit& previous);
Geometry geometry(const Plane& p, const Fit& fit);
double asymmetry(const float* patch);
bool improves(const std::vector<double>& before, const std::vector<double>& after);

// Two disjoint frequency bands of the windowed 3D cross-spectrum. Each
// velocity bin corresponds to a different depth along the same ray.
constexpr int width = 128, height = 64, length = 128, stride = 32;
constexpr int velocities = 80, bands = 2;
constexpr double dv = 0.05;
struct Observation {
    float u, z, weight;
};
struct Overlap {
    std::vector<double> angles;
    std::vector<Observation> samples;  // angles x bands x velocities
};
bool relative(const Plane& p, const Fit& fit, const std::vector<Site>& sites, const Overlap& overlap, Geometry& geo);

// Window centres are in the unwrapped view grid. Both unmerged channels
// must have coverage over the entire window.
struct Strips {
    float *main, *other;        // views x rows x width, on the backend
    int rows;
};
Overlap measure(Device device, const Strips& strips, int y, int count, const float* angles, double advance);
struct Frequency {
    int index;
    float x, y, angle;
};
struct Spectrum {
    std::vector<int> start;
    std::vector<Frequency> bins;
};
const Spectrum& spectrum();

// Interpolation of the relative vertical displacement. For a nonzero
// displacement, delta contains the backprojector inputs for the neighbouring
// rows minus the central one, multiplied by the TA share before upsampling.
struct Neighbours {
    const float* delta[2 * radius]{};
};

}  // namespace vc_tomography::motion

namespace vc_tomography {
// Only the forward FBP uses the fitted geometry. The external, iterative
// and band backprojectors keep their ordinary ray and adjoint contracts.
#define VC_TOMOGRAPHY_MOTION_BACKEND(ns) \
    namespace ns { \
    void motion_backproject(const float* sino, const float* angles, float* slice, int na, int nd, int ny, int nx, \
                            const BackprojectParams& bp, motion::Rays rays, motion::Neighbours neighbours); \
    void motion_capture(motion::Strips strips, int scan, int first, int count, const float* sums, const float* weights, \
                        int rows, int cols, int y0, int x0); \
    void motion_support(motion::Strips strips, int y, int count, int* supported); \
    void motion_observe(motion::Strips strips, int y, const std::vector<int>& starts, double advance, motion::Observation* out); \
    void motion_difference(float* dst, const float* next, const float* centre, const motion::Column* columns, int nr, int nx); \
    void motion_patches(const float* image, int n, const motion::Site* sites, int count, float* out); \
    }
VC_TOMOGRAPHY_MOTION_BACKEND(cpu)
#ifdef VC_TOMOGRAPHY_WITH_CUDA
VC_TOMOGRAPHY_MOTION_BACKEND(cuda)
#endif
#undef VC_TOMOGRAPHY_MOTION_BACKEND
}  // namespace vc_tomography
