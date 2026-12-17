#include "core/motion_model.hpp"
#include "common/interp_core.hpp"
#include "common/staged.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace vc_tomography;
using namespace vc_tomography::motion;

namespace {
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void check_overlap(Device device) {
    // Two independent spatial frequencies at each of two depths. The
    // phase advance between exposures is known, unlike the two shifts.
    constexpr int count = length + 5 * stride;
    constexpr double advance = .24;
    std::vector<float> a(count * (height + 1) * width), b(a.size()), angles(count);
    constexpr double dx[] = {-.24, .35}, dz[] = {.31, -.19}, slope[] = {-.75, .75};
    for (int t = 0; t < count; ++t) {
        angles[t] = float(-2 * M_PI * t / (4 * stride));
        for (int y = 0; y <= height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto value = [&](double shift) {
                    double v = -.4;
                    for (int j = 0; j < 2; ++j) {
                        const double u = (x - shift * dx[j] + slope[j] * (t + shift * advance)) / width;
                        const double z = (y - shift * dz[j]) / height;
                        v += .05 * (std::cos(2 * M_PI * (20 * u + 6 * z)) + std::sin(2 * M_PI * (24 * u - 7 * z)));
                    }
                    return float(std::exp(v));
                };
                const int i = (t * (height + 1) + y) * width + x;
                a[i] = value(0);
                b[i] = value(1);
            }
        }
    }
    auto run = [&](bool full) {
        staged(device, [&](const float* x, const float* y) {
            const auto o = measure(device, {const_cast<float*>(x), const_cast<float*>(y), height + 1}, 0, count, angles.data(), advance);
            if (!full) {
                require(o.samples.empty(), "no fit across missing views");
                return;
            }
            require(o.angles.size() == 6, "expected six windows");
            for (int j = 0; j < 2; ++j) {
                const int bin = int((slope[j] + 2) / dv);
                const auto m = o.samples[bin];
                std::cout << device_name(device) << " velocity " << slope[j] << " x " << m.u << " z " << m.z << " coherence " << m.weight << '\n';
                require(m.weight > .95 && std::abs(m.u - dx[j]) < .01 && std::abs(m.z - dz[j]) < .01, "signed depth-dependent motion");
            }
        }, to_device(a.data(), a.size()), to_device(b.data(), b.size()));
    };
    run(true);
    a[a.size() / 2] = 0;
    run(false);
}

void check_crossings() {
    // At the seam, each crossing sees the component of the same 3D
    // motion along its column direction and the entire axial shift.
    const Pair pair{256, 340, 200, 257, 1024, 60, 0, 1.e-7};
    BackprojectParams bp;
    bp.center = 128;
    bp.rot_center = 249.5f;
    const Plane p{pair, bp, 0, nullptr, nullptr, nullptr};
    const std::vector<Site> sites{{16, 64, false}, {160, 160, false}};
    constexpr float dx = -.4f, dy = .21f, dz = .3f;
    Fit fit{};
    fit.v[Relative] = .18;
    Overlap o;
    for (int i = 0; i <= 128; ++i) {
        const double t = 2 * M_PI * i / 128;
        o.angles.push_back(t);
        const double u = fit.v[Relative] + dx * std::cos(t) - dy * std::sin(t);
        o.samples.insert(o.samples.end(), velocities * bands, Observation{float(u), dz, 1.f});
    }
    Geometry g;
    require(relative(p, fit, sites, o, g), "two supported crossings");
    for (int x : {32, 208}) {
        const auto d = g.field[6 * g.pitch + x / spacing];
        require(std::abs(d.x - dx) < .001 && std::abs(d.y - dy) < .001 && std::abs(d.z - dz) < .001,
                "triangulation of displacement after subtracting the global geometry");
    }
    const auto centre = g.field[8 * g.pitch + 8];
    require(centre.x == 0 && centre.y == 0 && centre.z == 0, "no displacement inside the crossing circle");
    std::fill(o.samples.begin(), o.samples.end(), Observation{0.f, 0.f, 1.f});
    g = {};
    require(!relative(p, {}, sites, o, g) && g.field.empty(), "no local motion without a measured shift");
}

void check_projection(Device device) {
    // Each contribution has a known linear slope through the stack. A
    // constant z field commutes with projection, so a shifted detector,
    // transformed origin, and changed beam fan suffice as a reference.
    constexpr int na = 57, cols = 105, os = 2, nd = cols * os, grid = 113, pixels = grid * grid;
    constexpr int pitch = (grid + spacing - 1) / spacing + 1;
    constexpr float dx = -.39f, dy = .23f, dz = -.43f, share = .65f, slope = .11f;
    std::vector<float> fan(cols), angles(na), data(na * nd), expected(pixels), actual(pixels);
    Geometry g;
    g.pitch = pitch;
    g.field.assign(pitch * pitch, {dx, dy, dz});
    for (int j = 0; j < cols; ++j) {
        fan[j] = float(j - 52) * .00002f;
        g.columns.push_back({.36f, share});
    }
    for (int i = 0; i < na; ++i) {
        const float phi = angles[i] = float(-2 * M_PI * (i + .28) / na);
        g.views.push_back({-.0004f, .0001f, -.25f, .20f});
        for (int j = 0; j < nd; ++j)
            data[i * nd + j] = std::cos(j * .066f + phi) + .3f * std::sin(j * .154f - 2 * phi);
    }
    BackprojectParams bp;
    bp.rot_center = 50.8f;
    bp.center = (grid - 1) / 2.f;
    bp.scale = 1.f / na;
    bp.u_scale = os;
    bp.fan = fan.data();
    bp.n_fan = cols;
    bp.clip_outer_circle = true;
    const std::size_t n = data.size();
    std::vector<float> delta(2 * radius * n);
    double mass = 0, moment = 0;
    for (int i = -radius; i <= radius; ++i) {
        const double z = i - double(dz);
        const auto sinc = [](double x) { return x == 0 ? 1. : std::sin(M_PI * x) / (M_PI * x); };
        const double w = std::abs(z) < radius ? sinc(z) * sinc(z / radius) : 0.;
        mass += w;
        moment += w * i;
        if (!i) continue;
        for (std::size_t j = 0; j < n; ++j)
            delta[(i + radius - int(i > 0)) * n + j] = data[j] * (slope * i * share);
    }
    auto project = [&](std::vector<float>& out, int ny, int nx, bool vertical = true) {
        staged(device, [&](const float* source, const float* all, float* slice) {
            Neighbours neighbours;
            if (vertical)
                for (int i = 0; i < 2 * radius; ++i) neighbours.delta[i] = all + n * i;
            VC_TOMOGRAPHY_ON(device, motion_backproject, source, angles.data(), slice, na, nd, ny, nx, bp, g.rays(), neighbours);
        }, to_device(data.data(), n), to_device(delta.data(), delta.size()), from_device(out.data(), out.size()));
    };
    // Compute an independent scalar result, with no tiled staging.
    for (int kernel : {interp_core::Linear, interp_core::Cubic, interp_core::Lanczos3,
                       interp_core::BSpline3, interp_core::BSpline5}) {
        bp.interp = kernel;
        interp_core::dispatch_interp(kernel, "test", [&](auto k) {
            constexpr int K = decltype(k)::value;
            for (int j = 0; j < pixels; ++j) {
                const double x = j % grid - bp.center, y = j / grid - bp.center;
                double value = 0;
                for (int i = 0; i < na && std::hypot(x, y) <= bp.center; ++i) {
                    const double c = std::cos(double(angles[i])), s = std::sin(double(angles[i]));
                    const double t = x * c + y * s + bp.rot_center;
                    const int col = std::clamp(int(std::floor(t + .5)), 0, cols - 1);
                    const double a = fan[col] + .0004 - share * .0001;
                    const double u = t + a * (x * s - y * c) + .36 - .25 + share * (.20 + dx * c + dy * s);
                    value += interp_core::sample_row<K>(data.data() + i * nd, nd, float(u * os));
                }
                expected[j] = float(value * bp.scale * (1 + slope * share * moment / mass));
            }
        });
        project(actual, grid, grid);
        double worst = 0;
        for (int j = 0; j < pixels; ++j) {
            require(std::isfinite(actual[j]), "nonfinite motion projection");
            worst = std::max(worst, std::abs(double(expected[j]) - actual[j]));
        }
        std::cout << device_name(device) << " kernel " << kernel << " max error " << worst << '\n';
        require(worst < 2.e-6, "3D motion projection agrees with scalar reference");
    }
    // Split the grid into a region with no vertical motion, one with
    // constant vertical motion, and a transition within a single tile.
    std::vector<float> flat(pixels), mixed(pixels);
    for (int i = 0; i < pitch * pitch; ++i)
        if (i % pitch < 4) g.field[i].z = 0;
    project(flat, grid, grid, false);
    project(mixed, grid, grid);
    for (int i = 0; i < pixels; ++i) {
        if (i % grid <= 3 * spacing) require(mixed[i] == flat[i], "ray without axial motion");
        if (i % grid >= 4 * spacing) require(mixed[i] == actual[i], "ray with axial motion");
    }
    // A sparse, off-grid crop must use full slice coordinates and leave
    // unselected pixels at zero.
    bp.x0 = 13;
    bp.y0 = 28;
    const int32_t id = 4;
    bp.tiles = &id;
    bp.n_tiles = 1;
    constexpr int nx = 67, ny = 59;
    std::vector<float> crop(nx * ny);
    project(crop, ny, nx);
    for (int i = 0; i < nx * ny; ++i) {
        const int x = i % nx + bp.x0, y = i / nx + bp.y0;
        require(crop[i] == (x / 32 == 1 && y / 32 == 1 ? mixed[y * grid + x] : 0.f), "sparse ROI coordinates");
    }
}

void check_asymmetry_fit() {
    // Analytical Fourier slice theorem. An offset of the detector by
    // a cos(3 theta) + b sin(3 theta) gives a point this phase ramp in
    // each radial line of the image spectrum. A uniform translation of
    // the point must cancel from the estimated third harmonic.
    constexpr int n = 768, views = 512;
    const Pair pair{384, 512, 384, n, views, 256, 0, 1.e-9};
    BackprojectParams bp;
    bp.center = bp.rot_center = .5f * (n - 1);
    std::vector<float> angles(views), rows(views), weights(views * n, 1), fan(n);
    for (int i = 0; i < views; ++i) {
        angles[i] = float(-i * pair.step());
        rows[i] = 2.f * i / views - 1;
    }
    for (int i = 0; i < n; ++i) {
        const double main = std::clamp((i - 256.) / 256., 0., 1.);
        fan[i] = float(pair.fan_per_column * (i - 255.5 - main * pair.shift));
    }
    bp.fan = fan.data();
    bp.n_fan = n;
    const Plane plane{pair, bp, views, angles.data(), rows.data(), weights.data()};
    std::vector<Site> sites;
    for (int y = 0; y < n; y += side)
        for (int x = 0; x < n; x += side)
            if (std::hypot(x + 32 - bp.center, y + 32 - bp.center) < 320) sites.push_back({x, y, false});
    constexpr double dx = .09, dy = -.12;
    std::vector<float> data(sites.size() * side * side);
    std::vector<double> patch(side * side);
    for (int ky = -20; ky <= 20; ++ky) {
        for (int kx = 0; kx <= 20; ++kx) {
            if (!kx && ky <= 0) continue;
            const double r = std::hypot(kx, ky) / side, a = std::atan2(ky, kx);
            const double shift = dx * std::cos(3 * a) + dy * std::sin(3 * a) + .8 * std::cos(a) - .3 * std::sin(a);
            for (int i = 0; i < side * side; ++i) {
                const int x = i % side - side / 2, y = i / side - side / 2;
                patch[i] -= std::exp(-24 * r * r) * std::cos(2 * M_PI * ((kx * x + ky * y) / double(side) - r * shift));
            }
        }
    }
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = float(patch[i % patch.size()]);
    Fit initial{};
    initial.valid = true;
    const auto result = fit(plane, sites, data.data(), initial);
    require(result.valid, "identifiable harmonic fit");
    // Opposing rays in this symmetric detector have complementary TA
    // shares. The odd phase constrains the common shift plus half the
    // differential shift, not their individual values.
    const double x = result.v[Common + 2] + .5 * result.v[Harmonics::shift(3)];
    const double y = result.v[Common + 3] + .5 * result.v[Harmonics::shift(3) + 1];
    std::cout << "third harmonic " << x << " " << y << '\n';
    require(std::abs(x - dx) < .01 && std::abs(y - dy) < .01, "third harmonic of detector offset");
    std::fill(data.begin(), data.end(), 1.f);
    require(!fit(plane, sites, data.data(), {}).valid, "constant material gives no fit");
}

void check(Device device) {
    check_projection(device);
    check_overlap(device);
}
}  // namespace

int main() {
    try {
        check_asymmetry_fit();
        check_crossings();
        check(Device::CPU);
        if (cuda_available()) check(Device::CUDA);
        require(!improves({1, 1, 1, 1}, {0, 1, 1, 1}), "a single outlier is insufficient");
        require(improves({1, 1, 1, 1}, {.6, .6, .7, .5}), "repeatable gain");
        std::vector<float> flat(256 * 256, 1);
        require(select(flat.data(), 8, 2048).empty(), "uniform preview");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
