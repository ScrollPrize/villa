#pragma once
// Kernels of the structure-tensor orientation field and the directional Huber total variation
// (vc_tomography/directional_tv.hpp), written once for the CPU and CUDA: each is a functor of the element index.
// Volumes are (z, y, x) float arrays in index order. Single precision throughout the penalty: the two backends
// agree to rounding (nvcc fuses a * b + c, the CPU build does not), not bit for bit.
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hd_math.hpp"

namespace vc_tomography::directional_tv {

constexpr int max_radius = 16;  // of a Gaussian pass: three standard deviations, sigma up to 5.3 voxels

// One voxel of the orientation field: of the 2 x 2 x 2 cell that starts at the voxel. The normal is the
// direction of the largest eigenvalue of the structure tensor (x, y, z; 127 is one), i.e. across a sheet. The confidence is (mu1 - mu2) / (mu1 + mu2 + floor) with
// 255 as one: zero where no single direction dominates.
struct Orientation {
    std::int8_t normal[3];
    std::uint8_t confidence;
};

HR_HD int clamp_index(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

// One pass of a separable Gaussian with replicated ends, over a block of ny rows. The source holds the same
// planes with source_ny rows each; the block starts at its row `row`. Rows are replicated at the block's ends,
// which are the volume's ends or lie inside a halo that the caller discards.
struct SmoothAxis {
    const float* src;
    float* dst;
    int nz, ny, nx, axis, radius, source_ny, row;  // axis: 0 x, 1 y, 2 z
    float taps[2 * max_radius + 1];
    HR_HD void operator()(std::size_t i) const {
        const int x = int(i % std::size_t(nx));
        const std::size_t r = i / std::size_t(nx);
        const int y = int(r % std::size_t(ny)), z = int(r / std::size_t(ny));
        float sum = 0.f;
        for (int k = -radius; k <= radius; ++k) {
            const int xx = axis == 0 ? clamp_index(x + k, nx) : x;
            const int yy = axis == 1 ? clamp_index(y + k, ny) : y;
            const int zz = axis == 2 ? clamp_index(z + k, nz) : z;
            sum = hd::fma(taps[k + radius], src[(std::size_t(zz) * source_ny + yy + row) * nx + xx], sum);
        }
        dst[i] = sum;
    }
};

// The six products of the gradient of s at the centre of the 2 x 2 x 2 cell that starts at each voxel (the mean
// of the cell's four differences along each axis, ends replicated), in the order xx, yy, zz, xy, xz, yz, one
// after the other in J. The same gradient as the penalty's along-sheet term, so that for parallel layers the
// normal found here is exactly the direction of that gradient, at any spatial frequency.
struct Products {
    const float* s;
    float* J;
    int nz, ny, nx;
    float sx, sy, sz;  // multipliers of the x, y and z differences
    HR_HD void operator()(std::size_t i) const {
        const int x = int(i % std::size_t(nx));
        const std::size_t r = i / std::size_t(nx);
        const int y = int(r % std::size_t(ny)), z = int(r / std::size_t(ny));
        const std::size_t plane = std::size_t(ny) * nx, n = plane * nz;
        const std::size_t step[3] = {x + 1 < nx ? std::size_t(1) : 0, y + 1 < ny ? std::size_t(nx) : 0, z + 1 < nz ? plane : 0};
        float gx = 0.f, gy = 0.f, gz = 0.f;
        for (int c = 0; c < 2; ++c)
            for (int b = 0; b < 2; ++b)
                for (int a = 0; a < 2; ++a) {
                    const float v = s[i + a * step[0] + b * step[1] + c * step[2]];
                    gx += a ? v : -v, gy += b ? v : -v, gz += c ? v : -v;
                }
        gx *= .25f * sx, gy *= .25f * sy, gz *= .25f * sz;
        J[i] = hd::mul(gx, gx);
        J[n + i] = hd::mul(gy, gy);
        J[2 * n + i] = hd::mul(gz, gz);
        J[3 * n + i] = hd::mul(gx, gy);
        J[4 * n + i] = hd::mul(gx, gz);
        J[5 * n + i] = hd::mul(gy, gz);
    }
};

// Largest eigenvector and the two largest eigenvalues of each smoothed tensor, packed into the field. The
// tensor block has ny rows; rows [skip, skip + rows) of it are rows [out_row, out_row + rows) of the field.
struct Orient {
    const float* J;
    Orientation* out;
    int nz, ny, nx, skip, rows, out_ny, out_row;
    double floor;  // added to mu1 + mu2: squared gradient below which no direction is trusted
    HR_HD void operator()(std::size_t i) const {
        const int x = int(i % std::size_t(nx));
        const std::size_t r = i / std::size_t(nx);
        const int y = int(r % std::size_t(rows)), z = int(r / std::size_t(rows));
        const std::size_t n = std::size_t(nz) * ny * nx, j = (std::size_t(z) * ny + y + skip) * nx + x;
        const double xx = J[j], yy = J[n + j], zz = J[2 * n + j], xy = J[3 * n + j], xz = J[4 * n + j], yz = J[5 * n + j];
        Orientation o{{0, 0, 0}, 0};
        // Closed form for a symmetric 3 x 3 matrix: the eigenvalues are q + 2 p cos(phi + 2 pi k / 3).
        const double q = (xx + yy + zz) / 3.;
        const double off = xy * xy + xz * xz + yz * yz;
        const double p2 = (xx - q) * (xx - q) + (yy - q) * (yy - q) + (zz - q) * (zz - q) + 2. * off;
        const double p = ::sqrt(p2 / 6.);
        if (p > 0. && q > 0. && p > 1e-12 * q) {
            const double a = (xx - q) / p, b = (yy - q) / p, c = (zz - q) / p, d = xy / p, e = xz / p, f = yz / p;
            double h = .5 * (a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e));
            h = h < -1. ? -1. : (h > 1. ? 1. : h);
            const double phi = ::acos(h) / 3.;
            const double mu1 = q + 2. * p * ::cos(phi);
            const double mu3 = q + 2. * p * ::cos(phi + 2.0943951023931954923);
            double mu2 = 3. * q - mu1 - mu3;
            if (mu2 < 0.) mu2 = 0.;
            // Rows of A - mu1 I are orthogonal to the eigenvector: take the best conditioned cross product.
            const double r0[3] = {xx - mu1, xy, xz}, r1[3] = {xy, yy - mu1, yz}, r2[3] = {xz, yz, zz - mu1};
            const double c0[3] = {r0[1] * r1[2] - r0[2] * r1[1], r0[2] * r1[0] - r0[0] * r1[2], r0[0] * r1[1] - r0[1] * r1[0]};
            const double c1[3] = {r0[1] * r2[2] - r0[2] * r2[1], r0[2] * r2[0] - r0[0] * r2[2], r0[0] * r2[1] - r0[1] * r2[0]};
            const double c2[3] = {r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]};
            const double n0 = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2];
            const double n1 = c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2];
            const double n2 = c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2];
            const double* v = n0 >= n1 ? (n0 >= n2 ? c0 : c2) : (n1 >= n2 ? c1 : c2);
            const double norm = n0 >= n1 ? (n0 >= n2 ? n0 : n2) : (n1 >= n2 ? n1 : n2);
            double confidence = (mu1 - mu2) / (mu1 + mu2 + floor);
            if (confidence > 1.) confidence = 1.;
            // A confidence that rounds to zero stores no normal either.
            if (norm > 0. && confidence >= .5 / 255.) {
                const double scale = 127. / ::sqrt(norm);
                // A direction and its opposite are the same normal: make the largest component positive.
                const double ax = ::fabs(v[0]), ay = ::fabs(v[1]), az = ::fabs(v[2]);
                const double lead = ax >= ay ? (ax >= az ? v[0] : v[2]) : (ay >= az ? v[1] : v[2]);
                const double sign = lead < 0. ? -scale : scale;
                for (int k = 0; k < 3; ++k) o.normal[k] = std::int8_t(::floor(sign * v[k] + .5));
                o.confidence = std::uint8_t(::floor(255. * confidence + .5));
            }
        }
        out[(std::size_t(z) * out_ny + y + out_row) * nx + x] = o;
    }
};

// R(u) = sum over voxels of w H(|g|) + sum over cells of c extra H(|t|).
//
// First term: g are the forward differences of u at the voxel (zero past the last index) and
// w = (1 - c) isotropic + c normal, with c the voxel's confidence. This is the rotation-invariant Huber total
// variation with a weight that drops to `normal` where a sheet is found.
// Second term: a cell is the 2 x 2 x 2 block of voxels starting at a voxel, G the mean of its four differences
// along each axis (the gradient at the cell's centre, all three components at the same point), n and c the
// normal and confidence of the cell's first voxel, t = G - (G . n) n the part of G along the sheet, and
// extra = max(tangent - normal, 0). Forward differences would not do here: their components sit half a voxel
// apart, so on an oblique sheet part of the variation across it would be read as variation along it.
// H(t) = t^2 / (2 delta) for t <= delta and t - delta / 2 beyond. Without a field c = 0 everywhere.
// An axis of length one has no differences and the cells are flat along it.
struct Penalty {
    const Orientation* field;
    int nz, ny, nx;
    float sx, sy, sz;
    float tangent, normal, isotropic, delta;

    HR_HD float huber(float t) const { return t <= delta ? .5f * t * t / delta : t - .5f * delta; }
    HR_HD float extra() const { return tangent > normal ? tangent - normal : 0.f; }
    HR_HD float confidence(std::size_t i, float* n) const {
        if (!field) return 0.f;
        const Orientation o = field[i];
        if (!o.confidence) return 0.f;
        n[0] = float(o.normal[0]), n[1] = float(o.normal[1]), n[2] = float(o.normal[2]);
        const float length = ::sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(length > 0.f)) return 0.f;
        n[0] /= length, n[1] /= length, n[2] /= length;
        return float(o.confidence) * (1.f / 255.f);
    }
    // The first term at a voxel with forward differences g and confidence c: dR/dg into p, returns the value.
    HR_HD float forward(float c, const float* g, float* p) const {
        const float w = (1.f - c) * isotropic + c * normal;
        const float size = ::sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        const float a = w / (size > delta ? size : delta);
        p[0] = a * g[0], p[1] = a * g[1], p[2] = a * g[2];
        return w * huber(size);
    }
    // The second term at a cell with centred gradient G: dR/dG into q, returns the value.
    HR_HD float along(float c, const float* n, const float* G, float* q) const {
        const float Gn = G[0] * n[0] + G[1] * n[1] + G[2] * n[2];
        const float t0 = G[0] - Gn * n[0], t1 = G[1] - Gn * n[1], t2 = G[2] - Gn * n[2];
        const float size = ::sqrtf(t0 * t0 + t1 * t1 + t2 * t2);
        const float w = c * extra();
        const float a = w / (size > delta ? size : delta);
        q[0] = a * t0, q[1] = a * t1, q[2] = a * t2;
        return w * huber(size);
    }
    // The 3 x 3 x 3 neighbourhood of a voxel; entries outside the volume are never read by the callers.
    struct Patch {
        float u[3][3][3];  // [z][y][x], the voxel at [1][1][1]
    };
    HR_HD void load(const float* u, int z, int y, int x, Patch& patch) const {
        const std::size_t plane = std::size_t(ny) * nx;
        for (int c = -1; c <= 1; ++c)
            for (int b = -1; b <= 1; ++b)
                for (int a = -1; a <= 1; ++a) {
                    const int zz = z + c, yy = y + b, xx = x + a;
                    const bool inside = zz >= 0 && zz < nz && yy >= 0 && yy < ny && xx >= 0 && xx < nx;
                    patch.u[c + 1][b + 1][a + 1] = inside ? u[std::size_t(zz) * plane + std::size_t(yy) * nx + xx] : 0.f;
                }
    }
    // Forward differences at the voxel at patch position (pz, py, px), whose volume index is (z, y, x).
    HR_HD void differences(const Patch& patch, int pz, int py, int px, int z, int y, int x, float* g) const {
        const float centre = patch.u[pz][py][px];
        g[0] = x + 1 < nx ? sx * (patch.u[pz][py][px + 1] - centre) : 0.f;
        g[1] = y + 1 < ny ? sy * (patch.u[pz][py + 1][px] - centre) : 0.f;
        g[2] = z + 1 < nz ? sz * (patch.u[pz + 1][py][px] - centre) : 0.f;
    }
    // Centred gradient of the cell whose first voxel is at patch position (pz, py, px).
    HR_HD void centred(const Patch& patch, int pz, int py, int px, float* G) const {
        const int ex = nx > 1, ey = ny > 1, ez = nz > 1;
        float gx = 0.f, gy = 0.f, gz = 0.f;
        for (int c = 0; c <= ez; ++c)
            for (int b = 0; b <= ey; ++b)
                for (int a = 0; a <= ex; ++a) {
                    const float v = patch.u[pz + c][py + b][px + a];
                    gx += a ? v : -v, gy += b ? v : -v, gz += c ? v : -v;
                }
        G[0] = ex ? sx * gx / float((ey + 1) * (ez + 1)) : 0.f;
        G[1] = ey ? sy * gy / float((ex + 1) * (ez + 1)) : 0.f;
        G[2] = ez ? sz * gz / float((ex + 1) * (ey + 1)) : 0.f;
    }
    // The penalty of one voxel: its first term and the cell that starts at it.
    HR_HD float value(const float* u, std::size_t i) const {
        const int x = int(i % std::size_t(nx));
        const std::size_t r = i / std::size_t(nx);
        const int y = int(r % std::size_t(ny)), z = int(r / std::size_t(ny));
        const std::size_t plane = std::size_t(ny) * nx;
        const int ex = nx > 1, ey = ny > 1, ez = nz > 1;
        Patch patch;
        // Only the upper corner of the neighbourhood is needed.
        for (int c = 0; c <= 1; ++c)
            for (int b = 0; b <= 1; ++b)
                for (int a = 0; a <= 1; ++a) {
                    const bool inside = z + c < nz && y + b < ny && x + a < nx;
                    patch.u[c + 1][b + 1][a + 1] = inside ? u[i + std::size_t(c) * plane + std::size_t(b) * nx + a] : 0.f;
                }
        float n[3] = {0.f, 0.f, 0.f}, g[3], p[3];
        const float c = confidence(i, n);
        differences(patch, 1, 1, 1, z, y, x, g);
        float sum = forward(c, g, p);
        if (c > 0.f && extra() > 0.f && x + ex < nx && y + ey < ny && z + ez < nz) {
            centred(patch, 1, 1, 1, g);
            sum += along(c, n, g, p);
        }
        return sum;
    }
    // dR/du at voxel i.
    HR_HD float gradient(const float* u, std::size_t i) const {
        const int x = int(i % std::size_t(nx));
        const std::size_t r = i / std::size_t(nx);
        const int y = int(r % std::size_t(ny)), z = int(r / std::size_t(ny));
        const std::size_t plane = std::size_t(ny) * nx;
        const int ex = nx > 1, ey = ny > 1, ez = nz > 1;
        const float scale[3] = {sx, sy, sz};
        Patch patch;
        load(u, z, y, x, patch);
        float slope = 0.f;
        // Normals and confidences of the eight voxels at offsets -1 or 0 along each axis.
        float n[2][2][2][3], c[2][2][2];
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < 2; ++j)
                for (int h = 0; h < 2; ++h) {
                    c[k][j][h] = 0.f;
                    if (field && z - k >= 0 && y - j >= 0 && x - h >= 0)
                        c[k][j][h] = confidence(i - std::size_t(k) * plane - std::size_t(j) * nx - h, n[k][j][h]);
                }
        // First term: the voxel's own differences, and those of the three voxels before it.
        float g[3], p[3];
        differences(patch, 1, 1, 1, z, y, x, g);
        forward(c[0][0][0], g, p);
        slope -= sx * p[0] + sy * p[1] + sz * p[2];
        if (x) differences(patch, 1, 1, 0, z, y, x - 1, g), forward(c[0][0][1], g, p), slope += sx * p[0];
        if (y) differences(patch, 1, 0, 1, z, y - 1, x, g), forward(c[0][1][0], g, p), slope += sy * p[1];
        if (z) differences(patch, 0, 1, 1, z - 1, y, x, g), forward(c[1][0][0], g, p), slope += sz * p[2];
        // Second term: every cell that holds the voxel. A cell at offset -1 has the voxel on its far side.
        if (field && extra() > 0.f) {
            const float count[3] = {float((ey + 1) * (ez + 1)), float((ex + 1) * (ez + 1)), float((ex + 1) * (ey + 1))};
            for (int k = 0; k <= ez; ++k)
                for (int j = 0; j <= ey; ++j)
                    for (int h = 0; h <= ex; ++h) {
                        if (!(c[k][j][h] > 0.f)) continue;
                        const int cz = z - k, cy = y - j, cx = x - h;
                        if (cx + ex >= nx || cy + ey >= ny || cz + ez >= nz) continue;
                        float q[3];
                        centred(patch, 1 - k, 1 - j, 1 - h, g);
                        along(c[k][j][h], n[k][j][h], g, q);
                        const int far[3] = {h, j, k};
                        const int has[3] = {ex, ey, ez};
                        for (int a = 0; a < 3; ++a)
                            if (has[a]) slope += (far[a] ? scale[a] : -scale[a]) * q[a] / count[a];
                    }
        }
        return slope;
    }
};

struct Gradient {
    Penalty penalty;
    const float* u;
    float* out;
    HR_HD void operator()(std::size_t i) const { out[i] = penalty.gradient(u, i); }
};

// The penalty summed over lanes of consecutive voxels, in double precision.
struct Value {
    Penalty penalty;
    const float* u;
    double* partial;
    std::size_t voxels, lanes;
    HR_HD void operator()(std::size_t lane) const {
        const std::size_t width = (voxels + lanes - 1) / lanes, first = lane * width;
        const std::size_t last = first + width < voxels ? first + width : voxels;
        double sum = 0.;
        for (std::size_t i = first; i < last; ++i) sum += double(penalty.value(u, i));
        partial[lane] = sum;
    }
};

// One projected gradient step on  .5 |u - z|^2 + tau R(u)  from y.
struct ProximalStep {
    Penalty penalty;
    const float *y, *z;
    float* out;
    float step, tau;
    bool positive;
    HR_HD void operator()(std::size_t i) const {
        const float slope = (y[i] - z[i]) + tau * penalty.gradient(y, i);
        const float v = y[i] - step * slope;
        out[i] = positive && !(v > 0.f) ? 0.f : v;
    }
};

struct Extrapolate {  // y = next + beta (next - previous)
    const float *next, *previous;
    float* y;
    float beta;
    HR_HD void operator()(std::size_t i) const { y[i] = next[i] + beta * (next[i] - previous[i]); }
};

struct ClampCopy {  // out = in, or max(in, 0)
    const float* in;
    float* out;
    bool positive;
    HR_HD void operator()(std::size_t i) const { out[i] = positive && !(in[i] > 0.f) ? 0.f : in[i]; }
};

#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
void run(SmoothAxis, std::size_t);
void run(Products, std::size_t);
void run(Orient, std::size_t);
void run(Gradient, std::size_t);
void run(Value, std::size_t);
void run(ProximalStep, std::size_t);
void run(Extrapolate, std::size_t);
void run(ClampCopy, std::size_t);
}  // namespace cuda
#endif

}  // namespace vc_tomography::directional_tv
