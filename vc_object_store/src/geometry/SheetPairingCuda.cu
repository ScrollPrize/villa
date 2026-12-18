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

struct Grid {
    int64_t rows, cols;
    const float* xyz;
    const float* nrm;
    const uint8_t* valid;
    const uint8_t* noData;  // bit s: no data terms on side s; null: none
};

struct Weights { float side, normal, smooth, fold, floor, inverse; };

__device__ inline float3 f3(const float* p) { return make_float3(p[0], p[1], p[2]); }
__device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Position and unit normal at a real grid position (bilinear), false unless its cell's four vertices are valid.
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

// The pair's data energy for vertex (c, r) at P, n_P on side `sign` with offset (dc, dr); false without a partner.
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

// d (4 floats per vertex: +n column, row, -n column, row) = sum over the levels of their bilinear fields.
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

__device__ inline bool ok(const Grid& g, int64_t r, int64_t c) { return r >= 0 && c >= 0 && r < g.rows && c < g.cols && g.valid[r * g.cols + c]; }

// Fold barrier of the cell at (r, c) of side s: its determinant and the barrier's derivative by it (0 when unbroken).
__device__ bool cellDet(const Grid& g, const float* d, int s, int64_t r, int64_t c, float floor_, float& det, float& a, float& b, float& cc, float& e)
{
    if (!ok(g, r, c) || !ok(g, r, c + 1) || !ok(g, r + 1, c)) return false;
    const float* d0 = d + 4 * (r * g.cols + c) + 2 * s;
    const float* dx = d + 4 * (r * g.cols + c + 1) + 2 * s;
    const float* dy = d + 4 * ((r + 1) * g.cols + c) + 2 * s;
    a = 1 + dx[0] - d0[0]; b = dy[0] - d0[0]; cc = dx[1] - d0[1]; e = 1 + dy[1] - d0[1];
    det = a * e - b * cc;
    (void)floor_;
    return true;
}

// Per vertex: the gradient of every term by d (4 floats), its energies (side, normal, smooth, fold, inverse) and
// whether it has a partner on either side.
__global__ void gradient(Grid g, Weights w, const float* d, float* grad, float* energy, uint8_t* paired)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= g.rows * g.cols) return;
    const int64_t r = n / g.cols, c = n % g.cols;
    float gr[4] = {0, 0, 0, 0}, en[5] = {0, 0, 0, 0, 0};
    uint8_t pairedHere = 0;
    if (g.valid[n]) {
        const float3 p = f3(g.xyz + 3 * n), np = f3(g.nrm + 3 * n);
        for (int s = 0; s < 2; ++s) {
            const float sign = s ? -1.f : 1.f;
            const float dc = d[4 * n + 2 * s], dr = d[4 * n + 2 * s + 1];
            float se, ne;
            const bool partner = !(g.noData && (g.noData[n] >> s) & 1) && dataEnergy(g, w, p, np, sign, float(c), float(r), dc, dr, se, ne);
            if (partner) {
                pairedHere |= uint8_t(1 << s);
                en[0] += se; en[1] += ne;
                const float h = 0.25f;
                float s1, n1, s2, n2;
                if (dataEnergy(g, w, p, np, sign, float(c), float(r), dc + h, dr, s1, n1) && dataEnergy(g, w, p, np, sign, float(c), float(r), dc - h, dr, s2, n2))
                    gr[2 * s] += (s1 + n1 - s2 - n2) / (2 * h);
                if (dataEnergy(g, w, p, np, sign, float(c), float(r), dc, dr + h, s1, n1) && dataEnergy(g, w, p, np, sign, float(c), float(r), dc, dr - h, s2, n2))
                    gr[2 * s + 1] += (s1 + n1 - s2 - n2) / (2 * h);
            }
            // Inverse consistency against the other side's map, held fixed; only with a partner.
            if (partner) {
                const float x = float(c) + dc, y = float(r) + dr;
                if (x >= 0 && y >= 0 && x <= float(g.cols - 1) && y <= float(g.rows - 1)) {
                    const int64_t x0 = min(int64_t(x), g.cols - 2), y0 = min(int64_t(y), g.rows - 2);
                    if (ok(g, y0, x0) && ok(g, y0, x0 + 1) && ok(g, y0 + 1, x0) && ok(g, y0 + 1, x0 + 1)) {
                        const float fx = x - float(x0), fy = y - float(y0);
                        const int o = 2 * (1 - s);
                        float back[2];
                        for (int k = 0; k < 2; ++k)
                            back[k] = (1 - fx) * (1 - fy) * d[4 * (y0 * g.cols + x0) + o + k] + fx * (1 - fy) * d[4 * (y0 * g.cols + x0 + 1) + o + k] +
                                      (1 - fx) * fy * d[4 * ((y0 + 1) * g.cols + x0) + o + k] + fx * fy * d[4 * ((y0 + 1) * g.cols + x0 + 1) + o + k];
                        const float rc = dc + back[0], rr = dr + back[1];
                        en[4] += w.inverse * (rc * rc + rr * rr);
                        gr[2 * s] += 2 * w.inverse * rc; gr[2 * s + 1] += 2 * w.inverse * rr;
                    }
                }
            }
            // Membrane smoothness over the edges to the valid neighbours (each edge's energy counted at its lower vertex).
            const int64_t nb[4][2] = {{r, c + 1}, {r + 1, c}, {r, c - 1}, {r - 1, c}};
            for (int k = 0; k < 4; ++k) {
                if (!ok(g, nb[k][0], nb[k][1])) continue;
                const int64_t m = nb[k][0] * g.cols + nb[k][1];
                const float ec = dc - d[4 * m + 2 * s], er = dr - d[4 * m + 2 * s + 1];
                gr[2 * s] += 2 * w.smooth * ec; gr[2 * s + 1] += 2 * w.smooth * er;
                if (k < 2) en[2] += w.smooth * (ec * ec + er * er);
            }
            // Fold barrier: the cells at (r, c), (r, c - 1), (r - 1, c) use this vertex.
            float det, a, b, cc, e;
            if (cellDet(g, d, s, r, c, w.floor, det, a, b, cc, e) && det < w.floor) {
                const float k = -2 * w.fold * (w.floor - det);
                en[3] += w.fold * (w.floor - det) * (w.floor - det);
                gr[2 * s] += k * (-e + cc); gr[2 * s + 1] += k * (-a + b);
            }
            if (cellDet(g, d, s, r, c - 1, w.floor, det, a, b, cc, e) && det < w.floor) {
                const float k = -2 * w.fold * (w.floor - det);
                gr[2 * s] += k * e; gr[2 * s + 1] += k * (-b);
            }
            if (cellDet(g, d, s, r - 1, c, w.floor, det, a, b, cc, e) && det < w.floor) {
                const float k = -2 * w.fold * (w.floor - det);
                gr[2 * s] += k * (-cc); gr[2 * s + 1] += k * a;
            }
        }
    }
    for (int k = 0; k < 4; ++k) grad[4 * n + k] = gr[k];
    for (int k = 0; k < 5; ++k) energy[5 * n + k] = en[k];
    paired[n] = pairedHere;
}

// A level's gradient: the fine gradient gathered with the bilinear (tent) weights of its upsampling.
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
    const int64_t n = rows * cols;
    winding_field::CudaBackend backend;
    auto dXyz = backend.upload(xyz);
    auto dNrm = backend.upload(normals);
    auto dValid = backend.upload(valid);
    auto dNoData = backend.upload(noData);
    Buffer<float> d(size_t(4 * n)), grad(size_t(4 * n)), energy(size_t(5 * n));
    Buffer<uint8_t> paired{size_t(n)};
    // The levels; the finest starts as the start values, the others at 0.
    std::vector<Buffer<float>> store;
    Levels L{};
    L.count = o.levels;
    for (int l = 0; l < o.levels; ++l) {
        const int f = 1 << l;
        const int64_t lr = (rows - 1 + f - 1) / f + 1, lc = (cols - 1 + f - 1) / f + 1;
        for (int k = 0; k < 4; ++k) store.emplace_back(size_t(4 * lr * lc));
        L.at[l] = {store[4 * l].data(), store[4 * l + 1].data(), store[4 * l + 2].data(), store[4 * l + 3].data(), lr, lc, f};
    }
    {
        std::vector<float> start(size_t(4 * n));
        for (int64_t i = 0; i < n; ++i)
            for (int s = 0; s < 2; ++s) for (int k = 0; k < 2; ++k) start[size_t(4 * i + 2 * s + k)] = offsets[size_t(s)][size_t(2 * i + k)];
        check(cudaMemcpy(L.at[0].u, start.data(), start.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    }
    const Grid g{rows, cols, dXyz.data(), dNrm.data(), dValid.data(), noData.empty() ? nullptr : dNoData.data()};
    const Weights w{float(o.side), float(o.normal), float(o.smooth), float(o.fold), float(o.foldFloor), float(o.inverse)};
    double validCount = 0;
    for (const auto v : valid) validCount += v ? 1 : 0;
    const float b1 = 0.9f, b2 = 0.999f;
    for (int step = 0; step <= o.steps; ++step) {
        compose<<<blocksFor(n), threads, 0, winding_field::stream>>>(L, rows, cols, d.data());
        gradient<<<blocksFor(n), threads, 0, winding_field::stream>>>(g, w, d.data(), grad.data(), energy.data(), paired.data());
        if (step % std::max(1, o.reportEvery) == 0 || step == o.steps) {
            SheetPairingStep at;
            at.step = step;
            double* terms[5] = {&at.side, &at.normal, &at.smooth, &at.fold, &at.inverse};
            for (int k = 0; k < 5; ++k) *terms[k] = backend.sum(n, EnergyAt{energy.data(), k});
            for (int s = 0; s < 2; ++s) at.paired[size_t(s)] = backend.sum(n, PairedAt{paired.data(), s}) / std::max(1., validCount);
            // Means: side, normal and inverse per pair; smooth and fold per valid vertex.
            const double pairs = std::max(1., (at.paired[0] + at.paired[1]) * validCount), vertices = std::max(1., validCount);
            at.side /= pairs; at.normal /= pairs; at.inverse /= pairs; at.smooth /= vertices; at.fold /= vertices;
            if (report) report->steps.push_back(at);
            if (o.tell)
                o.tell("pairing step " + std::to_string(step) + ", weighted means: side " + std::to_string(at.side) + ", normal " + std::to_string(at.normal) + ", inverse " + std::to_string(at.inverse) +
                       " per pair; smooth " + std::to_string(at.smooth) + ", fold " + std::to_string(at.fold) + " per vertex; paired +n " + std::to_string(100 * at.paired[0]) + " %, -n " + std::to_string(100 * at.paired[1]) + " %");
        }
        if (step == o.steps) break;
        const float c1 = 1 - std::pow(b1, float(step + 1)), c2 = 1 - std::pow(b2, float(step + 1));
        for (int l = 0; l < o.levels; ++l) {
            gather<<<blocksFor(L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], grad.data(), rows, cols);
            adam<<<blocksFor(4 * L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], float(o.rate), b1, b2, c1, c2);
        }
    }
    check(cudaGetLastError(), "sheet pairing kernels");
    std::vector<float> out(size_t(4 * n));
    check(cudaMemcpy(out.data(), d.data(), out.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
    for (int64_t i = 0; i < n; ++i)
        for (int s = 0; s < 2; ++s) for (int k = 0; k < 2; ++k) offsets[size_t(s)][size_t(2 * i + k)] = out[size_t(4 * i + 2 * s + k)];
    if (report) report->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

}
