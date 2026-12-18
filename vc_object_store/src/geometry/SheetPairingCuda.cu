// The sheet pairing's solve on a CUDA device (SheetPairing.hpp).
#include "geometry/SheetPairingCuda.hpp"
#include "geometry/CudaBackend.cuh"

#include <chrono>
#include <cmath>

namespace vc::geometry::sheet_pairing {

using winding_field::Buffer;
using winding_field::check;

namespace {

constexpr int maxLevels = 12;
constexpr int threads = 256;
unsigned blocksFor(int64_t n) { return unsigned((n + threads - 1) / threads); }

struct Level { float* u; float* m; float* v; float* g; int64_t rows, cols; int f; };
struct Levels { Level at[maxLevels]; int count; };

// The surface (full grid) and the unknowns (every s-th vertex of it in rows and columns).
struct Grid {
    int64_t rows, cols;  // surface grid
    const float* xyz;
    const float* nrm;
    const uint8_t* valid;
    int64_t urows, ucols;  // unknown grid
    int s;
    const uint8_t* uvalid;
    const uint8_t* noData;  // per unknown, bit k: no data terms on side k; null: none
};

struct Weights { float side, normal, smooth, fold, floor, inverse; };

__device__ inline float3 f3(const float* p) { return make_float3(p[0], p[1], p[2]); }
__device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Position and unit normal at a real surface-grid position (bilinear), false unless its cell's four vertices are valid.
__device__ bool sample(const Grid& g, float c, float r, float3& q, float3& nq)
{
    if (!(c >= 0 && r >= 0 && c <= float(g.cols - 1) && r <= float(g.rows - 1))) return false;
    const int64_t c0 = min(int64_t(floorf(c)), g.cols - 2), r0 = min(int64_t(floorf(r)), g.rows - 2);
    const float fc = c - float(c0), fr = r - float(r0);
    const int64_t i00 = r0 * g.cols + c0, i01 = i00 + 1, i10 = i00 + g.cols, i11 = i10 + 1;
    if (!g.valid[i00] || !g.valid[i01] || !g.valid[i10] || !g.valid[i11]) return false;
    const float w00 = (1 - fc) * (1 - fr), w01 = fc * (1 - fr), w10 = (1 - fc) * fr, w11 = fc * fr;
    q = f3(g.xyz + 3 * i00) * w00 + f3(g.xyz + 3 * i01) * w01 + f3(g.xyz + 3 * i10) * w10 + f3(g.xyz + 3 * i11) * w11;
    const float3 n = f3(g.nrm + 3 * i00) * w00 + f3(g.nrm + 3 * i01) * w01 + f3(g.nrm + 3 * i10) * w10 + f3(g.nrm + 3 * i11) * w11;
    const float l = sqrtf(dot3(n, n));
    if (!(l > 0)) return false;
    nq = n * (1 / l);
    return true;
}

// The pair's data energy for surface vertex (c, r) at P, n_P on side `sign` with offset (dc, dr); false without a partner.
__device__ bool dataEnergy(const Grid& g, const Weights& w, float3 p, float3 np, float sign, float c, float r, float dc, float dr, float& sideE, float& normalE)
{
    float3 q, nq;
    if (!sample(g, c + dc, r + dr, q, nq)) return false;
    const float3 d = q - p;
    if (dot3(d, np) * sign <= 0) return false;
    const float cosine = dot3(np, nq);
    float3 m = np + nq * (cosine < 0 ? -1.f : 1.f);
    const float lm = sqrtf(dot3(m, m));
    if (!(lm > 0)) return false;
    m = m * (1 / lm);
    const float3 perp = d - m * dot3(d, m);
    sideE = w.side * dot3(perp, perp);
    normalE = w.normal * (1 - fabsf(cosine));
    return true;
}

// d (4 floats per unknown: +n column, row, -n column, row; surface-grid cells) = sum over the levels of their bilinear fields.
__global__ void compose(Levels L, int64_t rows, int64_t cols, float* d)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    float out[4] = {0, 0, 0, 0};
    for (int l = 0; l < L.count; ++l) {
        const Level& lv = L.at[l];
        const float x = float(c) / float(lv.f), y = float(r) / float(lv.f);
        const int64_t x0 = min(int64_t(x), lv.cols - 2 < 0 ? 0 : lv.cols - 2), y0 = min(int64_t(y), lv.rows - 2 < 0 ? 0 : lv.rows - 2);
        const float fx = lv.cols > 1 ? x - float(x0) : 0, fy = lv.rows > 1 ? y - float(y0) : 0;
        const int64_t x1 = min(x0 + 1, lv.cols - 1), y1 = min(y0 + 1, lv.rows - 1);
        for (int k = 0; k < 4; ++k)
            out[k] += (1 - fx) * (1 - fy) * lv.u[4 * (y0 * lv.cols + x0) + k] + fx * (1 - fy) * lv.u[4 * (y0 * lv.cols + x1) + k] +
                      (1 - fx) * fy * lv.u[4 * (y1 * lv.cols + x0) + k] + fx * fy * lv.u[4 * (y1 * lv.cols + x1) + k];
    }
    for (int k = 0; k < 4; ++k) d[4 * n + k] = out[k];
}

__device__ inline bool uok(const Grid& g, int64_t r, int64_t c) { return r >= 0 && c >= 0 && r < g.urows && c < g.ucols && g.uvalid[r * g.ucols + c]; }

// Determinant of I + grad d over the unknown cell at (r, c) of side k (forward differences, per surface cell).
__device__ bool cellDet(const Grid& g, const float* d, int k, int64_t r, int64_t c, float& det, float& a, float& b, float& cc, float& e)
{
    if (!uok(g, r, c) || !uok(g, r, c + 1) || !uok(g, r + 1, c)) return false;
    const float inv = 1.f / float(g.s);
    const float* d0 = d + 4 * (r * g.ucols + c) + 2 * k;
    const float* dx = d + 4 * (r * g.ucols + c + 1) + 2 * k;
    const float* dy = d + 4 * ((r + 1) * g.ucols + c) + 2 * k;
    a = 1 + (dx[0] - d0[0]) * inv; b = (dy[0] - d0[0]) * inv; cc = (dx[1] - d0[1]) * inv; e = 1 + (dy[1] - d0[1]) * inv;
    det = a * e - b * cc;
    return true;
}

// Per unknown: the gradient of every term by d (4 floats), its energies (side, normal, smooth, fold, inverse) and
// whether it has a partner on either side.
__global__ void gradient(Grid g, Weights w, const float* d, float* grad, float* energy, uint8_t* paired)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= g.urows * g.ucols) return;
    const int64_t r = n / g.ucols, c = n % g.ucols;
    const int64_t fr = r * g.s, fc = c * g.s, fi = fr * g.cols + fc;
    float gr[4] = {0, 0, 0, 0}, en[5] = {0, 0, 0, 0, 0};
    uint8_t pairedHere = 0;
    if (g.uvalid[n]) {
        const float3 p = f3(g.xyz + 3 * fi), np = f3(g.nrm + 3 * fi);
        const float inv = 1.f / float(g.s);
        for (int k = 0; k < 2; ++k) {
            const float sign = k ? -1.f : 1.f;
            const float dc = d[4 * n + 2 * k], dr = d[4 * n + 2 * k + 1];
            float se, ne;
            const bool partner = !(g.noData && (g.noData[n] >> k) & 1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr, se, ne);
            if (partner) {
                pairedHere |= uint8_t(1 << k);
                en[0] += se; en[1] += ne;
                const float h = 0.25f;
                float s1, n1, s2, n2;
                if (dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc + h, dr, s1, n1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc - h, dr, s2, n2))
                    gr[2 * k] += (s1 + n1 - s2 - n2) / (2 * h);
                if (dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr + h, s1, n1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr - h, s2, n2))
                    gr[2 * k + 1] += (s1 + n1 - s2 - n2) / (2 * h);
                // Inverse consistency against the other side's map (on the unknown grid), held fixed.
                const float x = (float(fc) + dc) * inv, y = (float(fr) + dr) * inv;
                if (x >= 0 && y >= 0 && x <= float(g.ucols - 1) && y <= float(g.urows - 1)) {
                    const int64_t x0 = min(int64_t(x), g.ucols - 2), y0 = min(int64_t(y), g.urows - 2);
                    if (uok(g, y0, x0) && uok(g, y0, x0 + 1) && uok(g, y0 + 1, x0) && uok(g, y0 + 1, x0 + 1)) {
                        const float fx = x - float(x0), fy = y - float(y0);
                        const int o = 2 * (1 - k);
                        float back[2];
                        for (int q = 0; q < 2; ++q)
                            back[q] = (1 - fx) * (1 - fy) * d[4 * (y0 * g.ucols + x0) + o + q] + fx * (1 - fy) * d[4 * (y0 * g.ucols + x0 + 1) + o + q] +
                                      (1 - fx) * fy * d[4 * ((y0 + 1) * g.ucols + x0) + o + q] + fx * fy * d[4 * ((y0 + 1) * g.ucols + x0 + 1) + o + q];
                        const float rc = dc + back[0], rr = dr + back[1];
                        en[4] += w.inverse * (rc * rc + rr * rr);
                        gr[2 * k] += 2 * w.inverse * rc; gr[2 * k + 1] += 2 * w.inverse * rr;
                    }
                }
            }
            // Membrane smoothness over the edges to the valid neighbouring unknowns (each edge's energy counted once).
            const int64_t nb[4][2] = {{r, c + 1}, {r + 1, c}, {r, c - 1}, {r - 1, c}};
            for (int q = 0; q < 4; ++q) {
                if (!uok(g, nb[q][0], nb[q][1])) continue;
                const int64_t m = nb[q][0] * g.ucols + nb[q][1];
                const float ec = dc - d[4 * m + 2 * k], er = dr - d[4 * m + 2 * k + 1];
                gr[2 * k] += 2 * w.smooth * ec; gr[2 * k + 1] += 2 * w.smooth * er;
                if (q < 2) en[2] += w.smooth * (ec * ec + er * er);
            }
            // Fold barrier: the cells at (r, c), (r, c - 1), (r - 1, c) use this unknown.
            float det, a, b, cc, e;
            if (cellDet(g, d, k, r, c, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                en[3] += w.fold * (w.floor - det) * (w.floor - det);
                gr[2 * k] += q * (-e + cc); gr[2 * k + 1] += q * (-a + b);
            }
            if (cellDet(g, d, k, r, c - 1, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                gr[2 * k] += q * e; gr[2 * k + 1] += q * (-b);
            }
            if (cellDet(g, d, k, r - 1, c, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                gr[2 * k] += q * (-cc); gr[2 * k + 1] += q * a;
            }
        }
    }
    for (int k = 0; k < 4; ++k) grad[4 * n + k] = gr[k];
    for (int k = 0; k < 5; ++k) energy[5 * n + k] = en[k];
    paired[n] = pairedHere;
}

// A level's gradient: the unknowns' gradient gathered with the bilinear (tent) weights of its upsampling.
__global__ void gather(Level lv, const float* grad, int64_t rows, int64_t cols)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= lv.rows * lv.cols) return;
    const int64_t i = n / lv.cols, j = n % lv.cols;
    float out[4] = {0, 0, 0, 0};
    const int64_t f = lv.f;
    for (int64_t r = max(int64_t(0), (i - 1) * f + 1); r <= min(rows - 1, (i + 1) * f - 1 + (lv.rows == 1 ? rows : 0)); ++r) {
        const float y = float(r) / float(f);
        const int64_t y0 = min(int64_t(y), lv.rows - 2 < 0 ? 0 : lv.rows - 2);
        const float fy = lv.rows > 1 ? y - float(y0) : 0;
        const float wy = i == y0 ? 1 - fy : i == min(y0 + 1, lv.rows - 1) ? fy : 0;
        if (wy == 0) continue;
        for (int64_t c = max(int64_t(0), (j - 1) * f + 1); c <= min(cols - 1, (j + 1) * f - 1 + (lv.cols == 1 ? cols : 0)); ++c) {
            const float x = float(c) / float(f);
            const int64_t x0 = min(int64_t(x), lv.cols - 2 < 0 ? 0 : lv.cols - 2);
            const float fx = lv.cols > 1 ? x - float(x0) : 0;
            const float wx = j == x0 ? 1 - fx : j == min(x0 + 1, lv.cols - 1) ? fx : 0;
            if (wx == 0) continue;
            for (int k = 0; k < 4; ++k) out[k] += wx * wy * grad[4 * (r * cols + c) + k];
        }
    }
    for (int k = 0; k < 4; ++k) lv.g[4 * n + k] = out[k];
}

__global__ void adam(Level lv, float rate, float b1, float b2, float c1, float c2)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= 4 * lv.rows * lv.cols) return;
    const float g = lv.g[n];
    lv.m[n] = b1 * lv.m[n] + (1 - b1) * g;
    lv.v[n] = b2 * lv.v[n] + (1 - b2) * g * g;
    const float mh = lv.m[n] / c1, vh = lv.v[n] / c2;
    lv.u[n] -= rate * mh / (sqrtf(vh) + 1e-12f);
}

struct EnergyAt {
    const float* e; int k;
    __host__ __device__ double operator()(int64_t n) const { return double(e[5 * n + k]); }
};
struct PairedAt {
    const uint8_t* p; int bit;
    __host__ __device__ double operator()(int64_t n) const { return (p[n] >> bit) & 1 ? 1. : 0.; }
};

}  // namespace

void solveCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
               const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& o,
               SheetPairingReport* report, const std::vector<std::uint8_t>& noData)
{
    const auto started = std::chrono::steady_clock::now();
    check(cudaSetDevice(o.device), "cudaSetDevice");
    if (o.levels > maxLevels) throw std::invalid_argument("sheet pairing: at most 12 levels");
    if (o.stride < 1) throw std::invalid_argument("sheet pairing: stride must be at least 1");
    if (o.checkEvery < 1) throw std::invalid_argument("sheet pairing: check_every must be at least 1");
    const int s = o.stride;
    const int64_t urows = (rows - 1) / s + 1, ucols = (cols - 1) / s + 1, un = urows * ucols;
    // The unknowns: every s-th surface vertex; their validity, no-data bits and start offsets.
    std::vector<uint8_t> uvalid(static_cast<size_t>(un)), unoData(noData.empty() ? size_t{0} : static_cast<size_t>(un));
    std::vector<float> start(size_t(4 * un));
    for (int64_t r = 0; r < urows; ++r)
        for (int64_t c = 0; c < ucols; ++c) {
            const auto u = size_t(r * ucols + c), f = size_t(r * s * cols + c * s);
            uvalid[u] = valid[f];
            if (!noData.empty()) unoData[u] = noData[f];
            for (int k = 0; k < 2; ++k) for (int q = 0; q < 2; ++q) start[4 * u + size_t(2 * k + q)] = offsets[size_t(k)][2 * f + size_t(q)];
        }
    winding_field::CudaBackend backend;
    auto dXyz = backend.upload(xyz);
    auto dNrm = backend.upload(normals);
    auto dValid = backend.upload(valid);
    auto dUvalid = backend.upload(uvalid);
    auto dNoData = backend.upload(unoData);
    Buffer<float> d(size_t(4 * un)), grad(size_t(4 * un)), energy(size_t(5 * un));
    Buffer<uint8_t> paired{size_t(un)};
    // The levels over the unknown grid; the finest starts as the start values, the others at 0.
    std::vector<Buffer<float>> store;
    Levels L{};
    L.count = o.levels;
    for (int l = 0; l < o.levels; ++l) {
        const int f = 1 << l;
        const int64_t lr = (urows - 1 + f - 1) / f + 1, lc = (ucols - 1 + f - 1) / f + 1;
        for (int k = 0; k < 4; ++k) store.emplace_back(size_t(4 * lr * lc));
        L.at[l] = {store[4 * l].data(), store[4 * l + 1].data(), store[4 * l + 2].data(), store[4 * l + 3].data(), lr, lc, f};
    }
    check(cudaMemcpy(L.at[0].u, start.data(), start.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    const Grid g{rows, cols, dXyz.data(), dNrm.data(), dValid.data(), urows, ucols, s, dUvalid.data(), unoData.empty() ? nullptr : dNoData.data()};
    const Weights w{float(o.side), float(o.normal), float(o.smooth), float(o.fold), float(o.foldFloor), float(o.inverse)};
    double validCount = 0;
    for (const auto v : uvalid) validCount += v ? 1 : 0;
    const float b1 = 0.9f, b2 = 0.999f;
    double previous = -1;
    int step = 0;
    for (;; ++step) {
        compose<<<blocksFor(un), threads, 0, winding_field::stream>>>(L, urows, ucols, d.data());
        gradient<<<blocksFor(un), threads, 0, winding_field::stream>>>(g, w, d.data(), grad.data(), energy.data(), paired.data());
        // Every check_every steps: the means, and a stop once their sum changed by less than `tolerance` of it.
        if (step % o.checkEvery == 0 || step == o.steps) {
            SheetPairingStep at;
            at.step = step;
            double* terms[5] = {&at.side, &at.normal, &at.smooth, &at.fold, &at.inverse};
            for (int k = 0; k < 5; ++k) *terms[k] = backend.sum(un, EnergyAt{energy.data(), k});
            for (int k = 0; k < 2; ++k) at.paired[size_t(k)] = backend.sum(un, PairedAt{paired.data(), k}) / std::max(1., validCount);
            // Means: side, normal and inverse per pair; smooth and fold per valid unknown.
            const double pairs = std::max(1., (at.paired[0] + at.paired[1]) * validCount), vertices = std::max(1., validCount);
            at.side /= pairs; at.normal /= pairs; at.inverse /= pairs; at.smooth /= vertices; at.fold /= vertices;
            if (report) report->steps.push_back(at);
            if (o.tell)
                o.tell("pairing step " + std::to_string(step) + ", weighted means: side " + std::to_string(at.side) + ", normal " + std::to_string(at.normal) + ", inverse " + std::to_string(at.inverse) +
                       " per pair; smooth " + std::to_string(at.smooth) + ", fold " + std::to_string(at.fold) + " per vertex; paired +n " + std::to_string(100 * at.paired[0]) + " %, -n " + std::to_string(100 * at.paired[1]) + " %");
            const double total = at.side + at.normal + at.inverse + at.smooth + at.fold;
            const bool settled = previous >= 0 && std::abs(previous - total) <= o.tolerance * std::max(std::abs(previous), 1e-30);
            previous = total;
            if (settled || step >= o.steps) break;
        }
        const float c1 = 1 - std::pow(b1, float(step + 1)), c2 = 1 - std::pow(b2, float(step + 1));
        for (int l = 0; l < o.levels; ++l) {
            gather<<<blocksFor(L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], grad.data(), urows, ucols);
            adam<<<blocksFor(4 * L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], float(o.rate), b1, b2, c1, c2);
        }
    }
    check(cudaGetLastError(), "sheet pairing kernels");
    std::vector<float> out(size_t(4 * un));
    check(cudaMemcpy(out.data(), d.data(), out.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
    // Back on the surface grid: bilinear over the valid unknowns of each vertex's cell; a vertex with none keeps its start value.
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            const float y = float(r) / float(s), x = float(c) / float(s);
            const int64_t y0 = std::min<int64_t>(int64_t(y), std::max<int64_t>(urows - 2, 0)), x0 = std::min<int64_t>(int64_t(x), std::max<int64_t>(ucols - 2, 0));
            const int64_t y1 = std::min(y0 + 1, urows - 1), x1 = std::min(x0 + 1, ucols - 1);
            const float fy = std::min(1.f, y - float(y0)), fx = std::min(1.f, x - float(x0));
            const int64_t corner[4] = {y0 * ucols + x0, y0 * ucols + x1, y1 * ucols + x0, y1 * ucols + x1};
            const float weight[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
            float sum[4] = {0, 0, 0, 0}, total = 0;
            for (int q = 0; q < 4; ++q) {
                if (!uvalid[size_t(corner[q])] || weight[q] <= 0) continue;
                total += weight[q];
                for (int k = 0; k < 4; ++k) sum[k] += weight[q] * out[size_t(4 * corner[q] + k)];
            }
            if (!(total > 0)) continue;
            const auto f = size_t(r * cols + c);
            for (int k = 0; k < 2; ++k) for (int q = 0; q < 2; ++q) offsets[size_t(k)][2 * f + size_t(q)] = sum[2 * k + q] / total;
        }
    if (report) { report->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); report->stoppedAt = step; }
}

}
