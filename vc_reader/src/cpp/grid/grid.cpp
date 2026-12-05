// Surfaces stored as grids of vertices, and sampling volumes along them and along planes.
#include "vc_reader/grid.hpp"

#include "../array.hpp"
#include "points.hpp"
#include "derivatives.hpp"
#include "../sample_point.hpp"
#include "level_map.hpp"
#include "../composite/reducer.hpp"
#include "../thread_pool.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VCR_GRID_ROWS 1  // sampleEightPixels: AVX2, when the CPU has it
#elif defined(__aarch64__) && defined(__ARM_NEON) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define VCR_GRID_ROWS 1  // sampleEightPixels: NEON
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <functional>
#include <optional>
#include <thread>

namespace vcr::grid {

Level levelFromMap(Array& array, ElementType type, const std::array<double, 12>& map)
{
    Level L{&array, type};
    bool aligned = true;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 4; ++b) {
            if (!std::isfinite(map[std::size_t(4 * a + b)]))
                throw std::invalid_argument("nonfinite level map");
            aligned &= b == 3 || b == 2 - a || map[std::size_t(4 * a + b)] == 0;
        }
    for (int a = 0; a < 3; ++a)
        L.offset[std::size_t(a)] = map[std::size_t(4 * a + 3)];
    if (aligned) {
        for (int a = 0; a < 3; ++a)
            L.scale[std::size_t(a)] = map[std::size_t(4 * a + 2 - a)];
    } else {
        std::array<double, 9> linear;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                linear[std::size_t(3 * a + b)] = map[std::size_t(4 * a + b)];
        L.linear = linear;
    }
    return L;
}

Interpolation interpolationNamed(const std::string& name)
{
    if (name == "linear")
        return Interpolation::Linear;
    if (name == "bicubic")
        return Interpolation::Bicubic;
    throw std::invalid_argument("interpolation must be 'linear' or 'bicubic'");
}

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

ThreadPool& resamplePool()
{
    static StaticPool pool(std::max(1u, std::thread::hardware_concurrency()));
    return *pool.pool;
}

}  // namespace

// A surface's vertices with what grid::point needs: which vertices are valid, the
// piece of each column, and (bicubic mode) the Hermite derivatives of every vertex.
struct Surface::Impl {
    // Never reused: names this surface's device copy of its vertex data.
    const std::uint64_t serial = [] {
        static std::atomic<std::uint64_t> next{0};
        return next.fetch_add(1, std::memory_order_relaxed);
    }();
    Vertices v;
    SurfaceOptions options;
    std::vector<std::uint8_t> valid;    // per vertex (bool-sized)
    std::vector<int> piece;             // per column; empty: one piece
    std::vector<float> du, dv, duv;     // per vertex, bicubic mode
    std::vector<VertexDerivatives> coreDerivatives;
    std::vector<float> packed, packedNormals;  // without row padding, when stride != cols * 3

    const float* xyz() const { return packed.empty() ? v.xyz : packed.data(); }
    const float* normals() const { return packedNormals.empty() ? v.normals : packedNormals.data(); }
    std::size_t index(int r, int c) const { return std::size_t(r) * std::size_t(v.cols) + std::size_t(c); }
    geometry::V at(int r, int c) const { return geometry::vector(xyz() + 3 * index(r, c)); }

    GridView view() const
    {
        GridView g;
        g.xyz = xyz();
        g.valid = reinterpret_cast<const bool*>(valid.data());
        g.piece = piece.empty() ? nullptr : piece.data();
        g.normals = normals();
        if (options.interpolation == Interpolation::Bicubic) {
            g.du = du.data();
            g.dv = dv.data();
            g.duv = duv.data();
            if (!coreDerivatives.empty()) {
                g.coreDerivatives = coreDerivatives.data();
                for (int k = 0; k < 4; ++k)
                    g.core[k] = options.core[std::size_t(k)];
            }
        }
        return g;
    }
    // Vertex coordinates to physical space (spacing) and back.
    PointMap map() const
    {
        PointMap g;
        g.height = v.rows;
        g.width = v.cols;
        for (int a = 0; a < 3; ++a) {
            g.physical[a * 5] = options.spacing[std::size_t(a)];
            g.destination[a * 5] = 1.0f / options.spacing[std::size_t(a)];
        }
        g.orientation = options.flipNormals ? -1.0f : 1.0f;
        g.patchNormalFallback = options.patchNormalFallback;
        return g;
    }

    // Per-vertex Hermite derivatives: centred differences inside, one-sided at borders
    // and holes, never across a piece's columns.
    void buildDerivatives()
    {
        const std::size_t n = std::size_t(v.rows) * v.cols;
        du.resize(n*3); dv.resize(n*3); duv.resize(n*3);
        Derivatives d{view(), v.rows, v.cols};
        for(std::size_t i=0;i<n;++i)d.firstAt(int(i),du.data(),dv.data());
        for(std::size_t i=0;i<n;++i)d.mixedAt(int(i),duv.data());
        buildCoreDerivatives();
    }

    // Unit normals at valid vertices from the same differences as the bicubic derivatives, taken in
    // physical space and oriented like the patch normal (spacing, flipNormals); NaN where invalid or
    // where the cross product has no direction.
    void buildVertexNormals()
    {
        const std::size_t n = std::size_t(v.rows) * v.cols;
        packedNormals.assign(n * 3, std::numeric_limits<float>::quiet_NaN());
        const Derivatives d{view(), v.rows, v.cols};
        const PointMap g = map();
        for (std::size_t i = 0; i < n; ++i) {
            const int r = int(i / v.cols), c = int(i % v.cols);
            if (!d.ok(r, c)) continue;
            const auto m = geometry::cross(geometry::linear(g.physical, d.first(r, c, true)),
                                           geometry::linear(g.physical, d.first(r, c, false))) * g.orientation;
            const float len = std::sqrt(geometry::dot(m, m));
            if (len > 0) geometry::store(packedNormals.data() + 3 * i, m * (1.0f / len));
        }
    }

    // Only perimeter vertices change when the grid is restricted to the core.
    void buildCoreDerivatives()
    {
        const auto& c = options.core;
        if (c == std::array<int, 4>{})
            return;
        if (c[0] < 0 || c[2] < 0 || c[1] <= c[0] || c[3] <= c[2] || c[1] > v.rows || c[3] > v.cols)
            throw std::invalid_argument("surface core outside the vertices");
        const int height = c[1] - c[0], width = c[3] - c[2];
        if (height < 2 || width < 2 || (height == v.rows && width == v.cols) || normals())
            return;

        coreDerivatives.resize(2 * (std::size_t(height) + width - 2));
        const Derivatives d{view(), v.rows, v.cols, c[0], c[1], c[2], c[3]};
        const auto store = [&](int row, int col) {
            if (d.ok(row, col))
                coreDerivatives[perimeterIndex(c.data(), row, col)] =
                    {d.first(row, col, true), d.first(row, col, false), d.mixed<false>(row, col)};
        };
        for (int col = c[2]; col < c[3]; ++col) {
            store(c[0], col);
            store(c[1] - 1, col);
        }
        for (int row = c[0] + 1; row < c[1] - 1; ++row) {
            store(row, c[2]);
            store(row, c[3] - 1);
        }
    }

    // Positions and normals of the raster pixels i0 <= i < i0 + w, j0 <= j < j0 + h, into
    // w x h outputs. Pixel (i, j) sits at grid position (x0 + i sx + j kx, y0 + i ky + j sy),
    // computed in double as the CUDA sampler does.
    void resampleRect(const Raster& raster, int i0, int j0, int w, int h, float* xyz, float* nrm) const
    {
        if (raster.ky != 0)
            resampleRows<true>(raster, i0, j0, w, h, xyz, nrm);
        else  // the rows of an unsheared raster each lie on one grid row
            resampleRows<false>(raster, i0, j0, w, h, xyz, nrm);
    }
    template <bool Sheared>
    void resampleRows(const Raster& raster, int i0, int j0, int w, int h, float* xyz, float* nrm) const
    {
        const PointMap g = map();
        const GridView grid = view();
        for (int j = 0; j < h; ++j) {
            const double x = raster.x0 + double(j0 + j) * raster.kx, y = raster.y0 + double(j0 + j) * raster.sy;
            const float row = float(y);
            for (int i = 0; i < w; ++i) {
                const std::size_t o = (std::size_t(j) * std::size_t(w) + std::size_t(i)) * 3;
                float step[3];
                if (!point(g, grid, float(x + double(i0 + i) * raster.sx), Sheared ? float(y + double(i0 + i) * raster.ky) : row,
                           xyz + o, nrm ? step : nullptr)) {
                    xyz[o] = xyz[o + 1] = xyz[o + 2] = kNaN;
                    step[0] = step[1] = step[2] = kNaN;
                }
                if (nrm)
                    std::copy_n(step, 3, nrm + o);
            }
        }
    }
};

// The samplers' access to a surface's derived data.
struct SurfaceAccess {
    static const Surface::Impl& of(const Surface& surface) { return *surface.impl_; }
};

Surface::Surface(Vertices vertices, SurfaceOptions options) : impl_(std::make_unique<Impl>())
{
    if (vertices.rows < 0 || vertices.cols < 0 || (vertices.rows && vertices.cols && !vertices.xyz) ||
        vertices.stride < std::size_t(vertices.cols) * 3)
        throw std::invalid_argument("invalid surface vertices");
    auto& s = *impl_;
    s.v = vertices;
    s.options = std::move(options);
    const std::size_t rows = std::size_t(vertices.rows), cols = std::size_t(vertices.cols);
    if (vertices.stride != cols * 3) {
        s.packed.resize(rows * cols * 3);
        for (std::size_t r = 0; r < rows; ++r)
            std::copy_n(vertices.xyz + r * vertices.stride, cols * 3, s.packed.data() + r * cols * 3);
        if (vertices.normals) {
            s.packedNormals.resize(rows * cols * 3);
            for (std::size_t r = 0; r < rows; ++r)
                std::copy_n(vertices.normals + r * vertices.stride, cols * 3, s.packedNormals.data() + r * cols * 3);
        }
    }
    s.valid.resize(rows * cols);
    if (vertices.valid) {
        for (std::size_t k = 0; k < rows * cols; ++k)
            s.valid[k] = vertices.valid[k] != 0;
    } else {
        for (std::size_t k = 0; k < rows * cols; ++k) {
            const float* p = s.xyz() + 3 * k;
            s.valid[k] = std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        }
    }
    if (!s.options.components.empty()) {  // unlisted columns belong to no piece
        s.piece.assign(cols, -1);
        int id = 0;
        for (const auto& [first, last] : s.options.components) {
            for (int c = std::max(first, 0); c < std::min(last, vertices.cols); ++c)
                s.piece[std::size_t(c)] = id;
            ++id;
        }
        for (std::size_t c = 0; c < cols; ++c)
            if (s.piece[c] < 0)
                s.piece[c] = -1 - int(c);  // a piece of its own: no patch spans it
    }
    if (s.options.interpolation == Interpolation::Bicubic)
        s.buildDerivatives();
    else if (s.options.vertexNormals && !vertices.normals)
        s.buildVertexNormals();
}

std::shared_ptr<const Surface> Surface::snapshot(Vertices vertices, SurfaceOptions options)
{
    auto result = std::make_shared<Surface>(vertices, std::move(options));
    auto& s = *result->impl_;
    const auto n = std::size_t(vertices.rows) * std::size_t(vertices.cols) * 3;
    if (n && s.packed.empty()) s.packed.assign(vertices.xyz, vertices.xyz + n);
    if (n && vertices.normals && s.packedNormals.empty())
        s.packedNormals.assign(vertices.normals, vertices.normals + n);
    s.v.xyz = s.packed.data();
    s.v.normals = s.packedNormals.empty() ? nullptr : s.packedNormals.data();
    s.v.valid = s.valid.data();
    s.v.stride = std::size_t(vertices.cols) * 3;
    return result;
}

Surface::~Surface() = default;
const Vertices& Surface::vertices() const { return impl_->v; }
const SurfaceOptions& Surface::options() const { return impl_->options; }

void Surface::resample(const Raster& raster, float* xyz, float* normals) const
{
    if (raster.width < 0 || raster.height < 0)
        throw std::invalid_argument("invalid raster");
    std::vector<float> scratch;
    if (!xyz) {
        scratch.resize(std::size_t(raster.width) * std::size_t(raster.height) * 3);
        xyz = scratch.data();
    }
    const std::size_t rows = std::size_t(raster.height);
    const std::size_t parts = std::clamp<std::size_t>(rows * std::size_t(raster.width) / 65536, 1, 64);
    resamplePool().parallel_for(parts, [&](std::size_t k) {
        const int j0 = int(rows * k / parts), j1 = int(rows * (k + 1) / parts);
        const std::size_t o = std::size_t(j0) * std::size_t(raster.width) * 3;
        impl_->resampleRect(raster, 0, j0, raster.width, j1 - j0, xyz + o, normals ? normals + o : nullptr);
    });
}

void Surface::pointsAt(const float* xy, std::size_t n, float* xyz, float* normals, float* columnTangents, float* rowTangents) const
{
    std::vector<float> scratch;
    if (!xyz) {
        scratch.resize(n * 3);
        xyz = scratch.data();
    }
    const std::size_t parts = std::clamp<std::size_t>(n / 65536, 1, 64);
    const PointMap g = impl_->map();
    const GridView grid = impl_->view();
    resamplePool().parallel_for(parts, [&](std::size_t k) {
        for (std::size_t i = n * k / parts; i < n * (k + 1) / parts; ++i) {
            float step[3];
            auto* du = columnTangents ? columnTangents + i * 3 : nullptr;
            auto* dv = rowTangents ? rowTangents + i * 3 : nullptr;
            if (!point(g, grid, xy[i * 2], xy[i * 2 + 1], xyz + i * 3, normals ? step : nullptr, du, dv)) {
                if (du) std::fill_n(du, 3, kNaN);
                if (dv) std::fill_n(dv, 3, kNaN);
                xyz[i * 3] = xyz[i * 3 + 1] = xyz[i * 3 + 2] = kNaN;
                step[0] = step[1] = step[2] = kNaN;
            }
            if (normals) std::copy_n(step, 3, normals + i * 3);
        }
    });
}

namespace {

// A level's voxels through a few recently used chunks, for sampling::point: a tile's
// samples mostly share a chunk with the previous one. Cache-only lookups use
// Array::cached_chunk (memory and disk caches); others Array::chunk.
template <class Load>
struct ChunkLookup {
    Array* array;
    Load loader;
    bool cachedOnly;
    const std::atomic<bool>* cancel;
    float fill;
    std::int64_t shape[3], block[3], stride[3], grid[3];
    int shift[3];
    std::optional<std::int64_t> channelChunk;
    std::int64_t channelOffset = 0, keyOffset = 0;

    struct Slot {
        std::int64_t key = -1;
        bool available = false;
        ChunkPtr chunk;  // null: not stored (fill)
    };
    std::array<Slot, 8> slots{};
    std::size_t last = 0, next = 0;
    std::vector<std::int64_t> misses;  // cached-only: keys of chunks no cache held

    ChunkLookup(const Level& L, Load l, bool cached, const std::atomic<bool>* stop)
        : array(L.array), loader(l), cachedOnly(cached), cancel(stop)
    {
        const auto& spec = array->spec();
        fill = float(L.type.load(spec.fill.data()));
        const std::size_t first = L.channel ? 1 : 0;
        for (std::size_t a = 0; a < 3; ++a) {
            shape[a] = spec.shape[first + a];
            block[a] = spec.chunks[first + a];
            grid[a] = (shape[a] + block[a] - 1) / block[a];
            shift[a] = std::has_single_bit(std::uint64_t(block[a])) ? std::countr_zero(std::uint64_t(block[a])) : -1;
        }
        stride[2] = std::int64_t(spec.itemsize);
        stride[1] = block[2] * stride[2];
        stride[0] = block[1] * stride[1];
        if (L.channel) {
            channelChunk = *L.channel / spec.chunks[0];
            channelOffset = (*L.channel % spec.chunks[0]) * block[0] * stride[0];
            keyOffset = *channelChunk * grid[0] * grid[1] * grid[2];
        }
    }
    std::int64_t chunkOf(std::int64_t v, int a) const { return shift[a] >= 0 ? v >> shift[a] : v / block[a]; }
    float load(const unsigned char* p) const { return float(loader(p)); }

    // A sample's chunk is almost always the last one used: that check stays inline, the
    // rest (other slots, reading a chunk) is out of line.
    [[gnu::always_inline]] const unsigned char* voxel(const std::int64_t* v, bool& available)
    {
        const std::int64_t c[3]{chunkOf(v[0], 0), chunkOf(v[1], 1), chunkOf(v[2], 2)};
        const std::int64_t key = keyOffset + (c[0] * grid[1] + c[1]) * grid[2] + c[2];
        const Slot& slot = slots[last].key == key ? slots[last] : find(key, c);
        available = slot.available;
        if (!available || !slot.chunk)
            return nullptr;
        return slot.chunk->data() + channelOffset + (v[0] - c[0] * block[0]) * stride[0] + (v[1] - c[1] * block[1]) * stride[1] +
               (v[2] - c[2] * block[2]) * stride[2];
    }

    [[gnu::noinline]] const Slot& find(std::int64_t key, const std::int64_t* c)
    {
        for (std::size_t k = 0; k < slots.size(); ++k)
            if (slots[k].key == key)
                return slots[last = k];
        Slot& slot = slots[last = next];
        next = (next + 1) % slots.size();
        slot.key = key;
        Index idx{c[0], c[1], c[2]};
        if (channelChunk)
            idx.insert(idx.begin(), *channelChunk);
        if (cachedOnly) {
            auto [found, data] = array->cached_chunk(idx);
            slot.available = found;
            slot.chunk = std::move(data);
            if (!found)
                misses.push_back(key);
        } else {
            if (cancel && cancel->load(std::memory_order_acquire))
                throw Cancelled("read cancelled");
            slot.available = true;
            slot.chunk = array->chunk(idx);
        }
        return slot;
    }
};

// The points (and normals) of a tile's pixels: rows [j0, j0 + h), columns [i0, i0 + w).
using TilePoints = std::function<void(int i0, int j0, int w, int h, float* xyz, float* nrm)>;

constexpr int kTile = 64;

#ifdef VCR_GRID_ROWS
// A group of eight with fewer requested pixels than this goes one by one: for a pixel or
// two, sampleEightPixels costs more than the scalar samples it saves.
constexpr int kMinBatchLanes = 2;
static_assert(kTile <= 64, "a tile row's requested pixels are one 64-bit word");
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// sampling::point (order 1) for eight points at once, for the common case
// only: 8-bit voxels, a lane being a full trilinear cell (off the grid on all three axes)
// inside one stored chunk. Lanes may be in different chunks: each chunk's lanes are
// gathered together. Each lane does the scalar code's float operations in the scalar
// code's order, so its value is the same bits. Returns the lanes it sampled, one bit
// each, out of the lanes in `want`; `out` holds their values and nothing meaningful for
// the others, which the caller samples with the scalar path. Lanes not in `want` read no
// chunk. Compiled for AVX2 whatever the build's baseline; callers
// check the CPU first.
template <class Load>
__attribute__((target("avx2"))) inline unsigned sampleEightAt(ChunkLookup<Load>& L, const LevelMap& m, const __m256* at, unsigned want,
                                                        float* out)
{
    const __m256 zero = _mm256_setzero_ps();
    const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (int b = 0; b < 3; ++b)
        ok = _mm256_and_ps(ok, _mm256_cmp_ps(_mm256_and_ps(at[b], magnitude), inf, _CMP_LT_OQ));
    __m256 frac[3];
    __m256i within[3], chunk[3], good = _mm256_set1_epi32(-1);
    for (int a = 0; a < 3; ++a) {
        const __m256 c = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(m.scale[a]), _mm256_sub_ps(at[2 - a], _mm256_set1_ps(m.ref[2 - a]))),
                                       _mm256_set1_ps(m.local[a]));
        ok = _mm256_and_ps(ok, _mm256_cmp_ps(c, _mm256_set1_ps(float(-1 - m.base[a])), _CMP_GT_OQ));
        ok = _mm256_and_ps(ok, _mm256_cmp_ps(c, _mm256_set1_ps(float(L.shape[a] - m.base[a])), _CMP_LT_OQ));
        const __m256 low = _mm256_floor_ps(c);
        frac[a] = _mm256_sub_ps(c, low);
        ok = _mm256_and_ps(ok, _mm256_cmp_ps(frac[a], zero, _CMP_NEQ_OQ));
        const __m256i lo = _mm256_add_epi32(_mm256_set1_epi32(int(m.base[a])), _mm256_cvttps_epi32(low));
        good = _mm256_and_si256(good, _mm256_cmpgt_epi32(lo, _mm256_set1_epi32(-1)));
        good = _mm256_and_si256(good, _mm256_cmpgt_epi32(_mm256_set1_epi32(int(L.shape[a]) - 1), lo));
        within[a] = _mm256_and_si256(lo, _mm256_set1_epi32(int(L.block[a]) - 1));
        good = _mm256_and_si256(good, _mm256_cmpgt_epi32(_mm256_set1_epi32(int(L.block[a]) - 1), within[a]));
        chunk[a] = _mm256_srai_epi32(lo, L.shift[a]);
    }
    unsigned left = want & unsigned(_mm256_movemask_ps(ok)) & unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(good)));
    if (!left)
        return 0;
    const int s0 = int(L.stride[0]), s1 = int(L.stride[1]);
    const __m256i offset = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(within[0], _mm256_set1_epi32(s0)),
                                                             _mm256_mullo_epi32(within[1], _mm256_set1_epi32(s1))), within[2]);
    alignas(32) int chunks[3][8];
    for (int a = 0; a < 3; ++a)
        _mm256_store_si256(reinterpret_cast<__m256i*>(chunks[a]), chunk[a]);
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256i r00 = _mm256_setzero_si256(), r10 = r00, r01 = r00, r11 = r00;
    unsigned done = 0;
    while (left) {  // one round per chunk the remaining lanes are in
        const int l = std::countr_zero(left);
        const std::int64_t c[3]{chunks[0][l], chunks[1][l], chunks[2][l]};
        __m256i same = _mm256_cmpeq_epi32(chunk[0], _mm256_set1_epi32(chunks[0][l]));
        same = _mm256_and_si256(same, _mm256_cmpeq_epi32(chunk[1], _mm256_set1_epi32(chunks[1][l])));
        same = _mm256_and_si256(same, _mm256_cmpeq_epi32(chunk[2], _mm256_set1_epi32(chunks[2][l])));
        unsigned lanes = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(same))) & left;
        left &= ~lanes;
        const std::int64_t key = L.keyOffset + (c[0] * L.grid[1] + c[1]) * L.grid[2] + c[2];
        const auto& slot = L.slots[L.last].key == key ? L.slots[L.last] : L.find(key, c);
        if (!slot.available || !slot.chunk)
            continue;
        // Each gather reads four bytes: the voxel, its +x neighbour and two bytes more.
        const std::int64_t room = std::int64_t(slot.chunk->size()) - L.channelOffset - s0 - s1 - 3;
        if (room <= 0)
            continue;
        lanes &= unsigned(_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(int(std::min<std::int64_t>(room, INT32_MAX))), offset))));
        const __m256i take = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int(lanes)), bit), bit);
        const int* data = reinterpret_cast<const int*>(slot.chunk->data() + L.channelOffset);
        r00 = _mm256_mask_i32gather_epi32(r00, data, offset, take, 1);
        r10 = _mm256_mask_i32gather_epi32(r10, data, _mm256_add_epi32(offset, _mm256_set1_epi32(s0)), take, 1);
        r01 = _mm256_mask_i32gather_epi32(r01, data, _mm256_add_epi32(offset, _mm256_set1_epi32(s1)), take, 1);
        r11 = _mm256_mask_i32gather_epi32(r11, data, _mm256_add_epi32(offset, _mm256_set1_epi32(s0 + s1)), take, 1);
        done |= lanes;
    }
    if (!done)
        return 0;
    const __m256i byte = _mm256_set1_epi32(0xff);
    // z y x: the low byte is the voxel, the next its +x neighbour.
    const __m256 v000 = _mm256_cvtepi32_ps(_mm256_and_si256(r00, byte)), v001 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r00, 8), byte));
    const __m256 v100 = _mm256_cvtepi32_ps(_mm256_and_si256(r10, byte)), v101 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r10, 8), byte));
    const __m256 v010 = _mm256_cvtepi32_ps(_mm256_and_si256(r01, byte)), v011 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r01, 8), byte));
    const __m256 v110 = _mm256_cvtepi32_ps(_mm256_and_si256(r11, byte)), v111 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r11, 8), byte));
    // sampling::trilinear, term by term.
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 g0 = _mm256_sub_ps(one, frac[0]), g1 = _mm256_sub_ps(one, frac[1]), g2 = _mm256_sub_ps(one, frac[2]);
    const __m256 w00 = _mm256_mul_ps(g0, g1), w10 = _mm256_mul_ps(frac[0], g1), w01 = _mm256_mul_ps(g0, frac[1]),
                 w11 = _mm256_mul_ps(frac[0], frac[1]);
    __m256 v = zero;
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w00, g2), v000));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w10, g2), v100));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w01, g2), v010));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w11, g2), v110));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w00, frac[2]), v001));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w10, frac[2]), v101));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w01, frac[2]), v011));
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_mul_ps(w11, frac[2]), v111));
    _mm256_storeu_ps(out, v);
    return done;
}

// One layer of eight pixels next to each other in a row: p and n (null when off is 0)
// are the pixels' points and normals, three floats each; `want` has a bit per pixel to
// sample.
template <class Load>
__attribute__((target("avx2"))) unsigned sampleEightPixels(ChunkLookup<Load>& L, const LevelMap& m, const float* p, const float* n, float off,
                                                     unsigned want, float* out)
{
    const __m256i each = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    __m256 at[3];
    for (int b = 0; b < 3; ++b) {
        const __m256 move = off != 0 ? _mm256_mul_ps(_mm256_i32gather_ps(n + b, each, 4), _mm256_set1_ps(off)) : _mm256_setzero_ps();
        at[b] = _mm256_add_ps(_mm256_i32gather_ps(p + b, each, 4), move);
    }
    return sampleEightAt(L, m, at, want, out);
}
#elif defined(__aarch64__) && defined(__ARM_NEON) && (defined(__GNUC__) || defined(__clang__))
// The AVX2 sampleEightAt above for arm64: the same eight lanes, in two NEON halves of four
// (at[h] are lanes 4h to 4h + 3), with each lane's float operations in the same order.
// NEON has no gather: each lane's eight voxels are read as four pairs of bytes, the
// voxel and its +x neighbour.
template <class Load>
inline unsigned sampleEightAt(ChunkLookup<Load>& L, const LevelMap& m, const float32x4_t (&at)[2][3], unsigned want, float* out)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t inf = vdupq_n_f32(std::numeric_limits<float>::infinity());
    const uint32x4_t bit = {1, 2, 4, 8};
    float32x4_t frac[2][3];
    alignas(16) std::int32_t chunks[3][8], offset[8];
    const int s0 = int(L.stride[0]), s1 = int(L.stride[1]);
    unsigned left = 0;
    for (int h = 0; h < 2; ++h) {
        uint32x4_t ok = vdupq_n_u32(~0u), good = ok;
        for (int b = 0; b < 3; ++b)
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(at[h][b]), inf));
        int32x4_t within[3];
        for (int a = 0; a < 3; ++a) {
            const float32x4_t c = vaddq_f32(vmulq_f32(vdupq_n_f32(m.scale[a]), vsubq_f32(at[h][2 - a], vdupq_n_f32(m.ref[2 - a]))),
                                            vdupq_n_f32(m.local[a]));
            ok = vandq_u32(ok, vcgtq_f32(c, vdupq_n_f32(float(-1 - m.base[a]))));
            ok = vandq_u32(ok, vcltq_f32(c, vdupq_n_f32(float(L.shape[a] - m.base[a]))));
            const float32x4_t low = vrndmq_f32(c);
            frac[h][a] = vsubq_f32(c, low);
            ok = vandq_u32(ok, vorrq_u32(vcltq_f32(frac[h][a], zero), vcgtq_f32(frac[h][a], zero)));  // != 0, ordered
            const int32x4_t lo = vaddq_s32(vdupq_n_s32(int(m.base[a])), vcvtq_s32_f32(low));
            good = vandq_u32(good, vcgtq_s32(lo, vdupq_n_s32(-1)));
            good = vandq_u32(good, vcgtq_s32(vdupq_n_s32(int(L.shape[a]) - 1), lo));
            within[a] = vandq_s32(lo, vdupq_n_s32(int(L.block[a]) - 1));
            good = vandq_u32(good, vcgtq_s32(vdupq_n_s32(int(L.block[a]) - 1), within[a]));
            vst1q_s32(chunks[a] + 4 * h, vshlq_s32(lo, vdupq_n_s32(-L.shift[a])));
        }
        vst1q_s32(offset + 4 * h, vaddq_s32(vaddq_s32(vmulq_s32(within[0], vdupq_n_s32(s0)), vmulq_s32(within[1], vdupq_n_s32(s1))),
                                            within[2]));
        left |= vaddvq_u32(vandq_u32(vandq_u32(ok, good), bit)) << (4 * h);
    }
    left &= want;
    if (!left)
        return 0;
    // Corner pairs at +0, +s0, +s1 and +s0 + s1: lane l's voxel in byte 2l, its +x neighbour in 2l + 1.
    alignas(16) std::uint8_t pairs[4][16]{};
    const int step[4]{0, s0, s1, s0 + s1};
    unsigned done = 0;
    while (left) {  // one round per chunk the remaining lanes are in
        const int l = std::countr_zero(left);
        const std::int64_t c[3]{chunks[0][l], chunks[1][l], chunks[2][l]};
        unsigned lanes = 0;
        for (unsigned rest = left; rest; rest &= rest - 1) {
            const int k = std::countr_zero(rest);
            if (chunks[0][k] == chunks[0][l] && chunks[1][k] == chunks[1][l] && chunks[2][k] == chunks[2][l])
                lanes |= 1u << k;
        }
        left &= ~lanes;
        const std::int64_t key = L.keyOffset + (c[0] * L.grid[1] + c[1]) * L.grid[2] + c[2];
        const auto& slot = L.slots[L.last].key == key ? L.slots[L.last] : L.find(key, c);
        if (!slot.available || !slot.chunk)
            continue;
        // A lane reads up to offset + s0 + s1 + 1.
        const std::int64_t room = std::int64_t(slot.chunk->size()) - L.channelOffset - s0 - s1 - 1;
        const unsigned char* data = slot.chunk->data() + L.channelOffset;
        for (int k = 0; k < 8; ++k)
            if (offset[k] >= room)
                lanes &= ~(1u << k);
        for (int k = 0; k < 8; ++k)
            if (lanes >> k & 1)
                for (int q = 0; q < 4; ++q)
                    std::memcpy(&pairs[q][2 * k], data + offset[k] + step[q], 2);
        done |= lanes;
    }
    if (!done)
        return 0;
    // z y x: v[q][x][h] is corner pair q's voxel (x 0) or +x neighbour (x 1), lanes of half h.
    float32x4_t v[4][2][2];
    for (int q = 0; q < 4; ++q) {
        const uint8x8x2_t bytes = vld2_u8(pairs[q]);
        for (int x = 0; x < 2; ++x) {
            const uint16x8_t wide = vmovl_u8(bytes.val[x]);
            v[q][x][0] = vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide)));
            v[q][x][1] = vcvtq_f32_u32(vmovl_high_u16(wide));
        }
    }
    // sampling::trilinear, term by term.
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int h = 0; h < 2; ++h) {
        const float32x4_t* f = frac[h];
        const float32x4_t g0 = vsubq_f32(one, f[0]), g1 = vsubq_f32(one, f[1]), g2 = vsubq_f32(one, f[2]);
        const float32x4_t w00 = vmulq_f32(g0, g1), w10 = vmulq_f32(f[0], g1), w01 = vmulq_f32(g0, f[1]), w11 = vmulq_f32(f[0], f[1]);
        float32x4_t s = zero;
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w00, g2), v[0][0][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w10, g2), v[1][0][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w01, g2), v[2][0][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w11, g2), v[3][0][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w00, f[2]), v[0][1][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w10, f[2]), v[1][1][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w01, f[2]), v[2][1][h]));
        s = vaddq_f32(s, vmulq_f32(vmulq_f32(w11, f[2]), v[3][1][h]));
        vst1q_f32(out + 4 * h, s);
    }
    return done;
}

// As the AVX2 sampleEightPixels above.
template <class Load>
unsigned sampleEightPixels(ChunkLookup<Load>& L, const LevelMap& m, const float* p, const float* n, float off, unsigned want,
                           float* out)
{
    float32x4_t at[2][3];
    for (int h = 0; h < 2; ++h) {
        const float32x4x3_t point = vld3q_f32(p + 12 * h);  // four XYZ points, split by axis
        float32x4x3_t normal{};
        if (off != 0)
            normal = vld3q_f32(n + 12 * h);
        for (int b = 0; b < 3; ++b)
            at[h][b] = vaddq_f32(point.val[b], off != 0 ? vmulq_f32(normal.val[b], vdupq_n_f32(off)) : vdupq_n_f32(0.0f));
    }
    return sampleEightAt(L, m, at, want, out);
}
#endif

// Samples a raster tile by tile, each tile on one thread of the first level's pool:
// the tile's points, then per pixel its layers, each from the first level holding
// it, reduced and written once. Level indices are taken about `centre`; General: some
// level has a general (non-axis-aligned) map. `plane`: the points are that plane's.
template <bool General, class Load>
Result sampleTiles(int width, int height, const Request& request, const TilePoints& points, const float* centre, Load load,
                   const Plane* plane)
{
    const std::size_t pixels = std::size_t(width) * std::size_t(height);
    const std::size_t layers = request.offsets.size();
    const bool needNormals = std::any_of(request.offsets.begin(), request.offsets.end(), [](float w) { return w != 0; });
    std::vector<LevelMap> maps;
    for (const auto& L : request.levels)
        maps.push_back(levelMap(L.scale, L.offset, L.linear ? &*L.linear : nullptr, centre));
#ifdef VCR_GRID_ROWS
    // The layers of a plane that lie on a whole level-0 index along an axis the plane does not
    // move along (an axis-aligned slice at a whole voxel): no pixel there has a full trilinear
    // cell, so sampleEightPixels would hand every one back, and those layers go one by one.
    std::vector<char> flat(layers, 0);
    if (plane && !General)
        for (std::size_t k = 0; k < layers; ++k) {
            const float off = request.offsets[k];
            float at[3], c[3];
            for (int b = 0; b < 3; ++b)
                at[b] = plane->origin[b] + (off != 0 ? plane->normal[b] * off : 0.0f);
            levelIndex<false>(maps[0], at[0], at[1], at[2], c);
            for (int a = 0; a < 3; ++a)
                if (plane->dx[2 - a] == 0 && plane->dy[2 - a] == 0 && c[a] == std::floor(c[a]))
                    flat[k] = 1;
        }
#else
    (void)plane;
#endif
    Result result;
    result.width = width;
    result.height = height;
    result.layers = int(layers);
    result.values.assign(request.composite ? pixels : pixels * layers, kNaN);
    result.level.assign(pixels, Result::kNone);
    if (request.reportInside)
        result.inside.assign(pixels, 0);
    if (request.cachedOnly)
        result.missingChunks.resize(request.levels.size());
    std::mutex missesMutex;
    const int tilesX = (width + kTile - 1) / kTile, tilesY = (height + kTile - 1) / kTile;
    request.levels.front().array->parallel_for(std::size_t(tilesX) * std::size_t(tilesY), [&](std::size_t t) {
        const int i0 = int(t % std::size_t(tilesX)) * kTile, j0 = int(t / std::size_t(tilesX)) * kTile;
        const int w = std::min(kTile, width - i0), h = std::min(kTile, height - j0);
        if (request.pixels) {  // skip tiles without a requested pixel
            bool any = false;
            for (int j = j0; j < j0 + h && !any; ++j)
                any = std::any_of(request.pixels + std::size_t(j) * width + i0, request.pixels + std::size_t(j) * width + i0 + w,
                                  [](std::uint8_t m) { return m != 0; });
            if (!any)
                return;
        }
        std::vector<ChunkLookup<Load>> lookups;
        lookups.reserve(request.levels.size());
        for (const auto& L : request.levels)
            lookups.emplace_back(L, load, request.cachedOnly, request.cancel);
        std::vector<float> xyz(std::size_t(w) * h * 3), nrm(needNormals ? xyz.size() : 0);
#ifdef VCR_GRID_ROWS
        // Whether sampleEightPixels applies: trilinear, layer by layer, 8-bit voxels in
        // power-of-two chunks, indices that fit its 32-bit lanes, a row of eight pixels.
        // reportInside stays eligible: lanes the vectorized path takes are inside by construction,
        // and pixels it hands back to the scalar path test their footprint there.
#if defined(__x86_64__)
        static const bool simd = __builtin_cpu_supports("avx2");
#else
        constexpr bool simd = true;  // NEON
#endif
        constexpr bool bytes = !General && std::is_same_v<std::invoke_result_t<Load, const std::uint8_t*>, std::uint8_t>;
        bool rows = bytes && simd && w >= 8 && request.order != 0 && !request.composite &&
                    lookups[0].stride[2] == 1 &&
                    lookups[0].block[0] * lookups[0].stride[0] < INT32_MAX;
        for (int a = 0; a < 3 && rows; ++a)
            rows = lookups[0].shift[a] >= 0 && lookups[0].shape[a] < (1 << 30) && maps[0].base[a] > -(1 << 30) && maps[0].base[a] < (1 << 30);
#else
        const bool rows = false;
#endif
        points(i0, j0, w, h, xyz.data(), needNormals ? nrm.data() : nullptr);
        // Layer k of the pixel at p (normal n) from the first level holding it: that level,
        // lookups.size() when no level holds it, -1 when the layer has no point.
        // With `inside`, it is cleared when the sample's interpolation footprint leaves the level's array.
        const auto layer = [&](const float* p, const float* n, std::size_t k, float& value, bool* inside = nullptr) {
            const float off = request.offsets[k];
            const float at[3]{p[0] + (off != 0 ? n[0] * off : 0.0f), p[1] + (off != 0 ? n[1] * off : 0.0f),
                              p[2] + (off != 0 ? n[2] * off : 0.0f)};
            if (!(std::isfinite(at[0]) && std::isfinite(at[1]) && std::isfinite(at[2])))
                return -1;
            std::size_t li = 0;
            for (; li < lookups.size(); ++li) {
                float c[3];
                levelIndex<General>(maps[li], at[0], at[1], at[2], c);
                if (sampling::point(lookups[li], maps[li].base, c, request.order, value)) {
                    if (inside)
                        *inside = *inside && sampling::pointInside(lookups[li].shape, maps[li].base, c, request.order);
                    break;
                }
            }
            return int(li);
        };
#ifdef VCR_GRID_ROWS
        if constexpr (bytes) {
            if (rows) {
                // Layer by layer, eight pixels of a row at a time from the finest level; a row's
                // last group overlaps the one before it. Pixels a group cannot take go one by one.
                std::array<std::int8_t, kTile * kTile> levels;
                std::array<bool, kTile * kTile> missed{};
                std::array<bool, kTile * kTile> insideAll{};
                std::array<std::uint64_t, kTile> requested{};  // per row, bit i: pixel i is requested
                insideAll.fill(true);
                levels.fill(Result::kNone);
                const auto one = [&](int j, int i, std::size_t k) {
                    const std::size_t t = std::size_t(j) * w + i;
                    float value = kNaN;
                    bool in = true;
                    const int li = layer(&xyz[t * 3], needNormals ? &nrm[t * 3] : nullptr, k, value,
                                         request.reportInside ? &in : nullptr);
                    if (li < 0)
                        return;  // no point in this layer
                    if (li == int(lookups.size())) {
                        missed[t] = true;
                        return;
                    }
                    if (request.reportInside)
                        insideAll[t] = insideAll[t] && in;
                    levels[t] = std::max(levels[t], std::int8_t(li));
                    result.values[k * pixels + std::size_t(j0 + j) * std::size_t(width) + std::size_t(i0 + i)] = value;
                };
                for (std::size_t k = 0; k < layers; ++k) {
                    const float off = request.offsets[k];
                    // A group whose requested pixels all lie on a whole level-0 index along one axis
                    // has no full trilinear cell, so sampleEightPixels would hand it back. The first
                    // group to batch in each of two rows is checked for that, requested pixels only
                    // and without reading a chunk; when both are flat along the same axis, as on
                    // an axis-aligned slice at a whole voxel, the rest of the layer goes one by one.
                    bool batch = !flat[k];
                    unsigned flatAxes = 7;
                    int probes = 0, probeRow = -1;
                    for (int j = 0; j < h; ++j) {
                        const std::size_t q0 = std::size_t(j0 + j) * std::size_t(width) + std::size_t(i0);
                        for (int i = 0; i < w;) {
                            const int first = std::min(i, w - 8);
                            unsigned want = (0xffu << (i - first)) & 0xff;  // not the lanes the group before took
                            if (request.pixels) {  // the group's eight mask bytes at once: bit l when byte l is not 0
                                static_assert(std::endian::native == std::endian::little);
                                std::uint64_t m;
                                std::memcpy(&m, request.pixels + q0 + first, 8);
                                m |= m >> 4;
                                m |= m >> 2;
                                m |= m >> 1;
                                want &= unsigned(((m & 0x0101010101010101u) * 0x0102040810204080u) >> 56);
                            }
                            i = first + 8;
                            requested[std::size_t(j)] |= std::uint64_t(want) << first;
                            if (!want)
                                continue;
                            const float* p = &xyz[(std::size_t(j) * w + first) * 3];
                            const float* n = needNormals ? &nrm[(std::size_t(j) * w + first) * 3] : nullptr;
                            bool eight = batch && std::popcount(want) >= kMinBatchLanes;
                            if (eight && probes < 2 && j == probeRow) {
                                eight = false;  // the rest of a flat first row waits for the second
                            } else if (eight && probes < 2) {
                                unsigned axes = 7;
                                for (unsigned r = want; r; r &= r - 1) {
                                    const int l = std::countr_zero(r);
                                    float c[3];
                                    levelIndex<false>(maps[0], p[3 * l] + (off != 0 ? n[3 * l] * off : 0.0f),
                                                      p[3 * l + 1] + (off != 0 ? n[3 * l + 1] * off : 0.0f),
                                                      p[3 * l + 2] + (off != 0 ? n[3 * l + 2] * off : 0.0f), c);
                                    for (int a = 0; a < 3; ++a)
                                        if (!(c[a] == std::floor(c[a])))
                                            axes &= ~(1u << a);
                                }
                                flatAxes &= axes;
                                probeRow = j;
                                probes = axes ? probes + 1 : 2;
                                eight = !axes;
                                batch = !(probes == 2 && flatAxes);
                            }
                            if (!eight) {
                                for (unsigned r = want; r; r &= r - 1)
                                    one(j, first + std::countr_zero(r), k);
                                continue;
                            }
                            float values[8];
                            const unsigned done = sampleEightPixels(lookups[0], maps[0], p, n, off, want, values);
                            for (int l = 0; l < 8; ++l) {
                                if (done >> l & 1) {
                                    const int ii = first + l;
                                    const std::size_t q = q0 + ii, t = std::size_t(j) * w + ii;
                                    result.values[k * pixels + q] = values[l];
                                    std::int8_t& level = levels[t];
                                    level = std::max(level, std::int8_t(0));
                                    // reportInside: a lane sampleEightPixels takes is a full trilinear
                                    // cell with its low corner in [0, shape - 2] on every axis of level 0,
                                    // so sampling::pointInside holds for it and insideAll[t] stays as is;
                                    // only lanes handed to the scalar path (one) test their footprint.
                                } else if (want >> l & 1) {
                                    one(j, first + l, k);
                                }
                            }
                        }
                    }
                }
                for (int j = 0; j < h; ++j)
                    for (std::uint64_t r = requested[std::size_t(j)]; r; r &= r - 1) {
                        const int i = std::countr_zero(r);
                        const std::size_t q = std::size_t(j0 + j) * std::size_t(width) + std::size_t(i0 + i);
                        const std::size_t t = std::size_t(j) * w + i;
                        const std::int8_t level = missed[t] ? Result::kMissing : levels[t];
                        result.level[q] = level;
                        if (request.reportInside)
                            result.inside[q] = !missed[t] && levels[t] != Result::kNone && insideAll[t] ? 1 : 0;
                    }
            }
        }
#endif
        for (int j = 0; j < (rows ? 0 : h); ++j)
            for (int i = 0; i < w; ++i) {
                const std::size_t q = std::size_t(j0 + j) * std::size_t(width) + std::size_t(i0 + i);
                if (request.pixels && !request.pixels[q])
                    continue;
                const float* p = &xyz[(std::size_t(j) * w + i) * 3];
                const float* n = needNormals ? &nrm[(std::size_t(j) * w + i) * 3] : nullptr;
                std::optional<composite::detail::Reducer> reduce;
                if (request.composite)
                    reduce.emplace(*request.composite);
                std::int8_t level = Result::kNone;
                bool missing = false, inside = true;
                const auto one = [&](std::size_t k) {
                    float value = kNaN;
                    const int li = layer(p, n, k, value, request.reportInside ? &inside : nullptr);
                    if (li < 0)
                        return;  // no point in this layer
                    if (li == int(lookups.size())) {
                        missing = true;
                        return;
                    }
                    level = std::max(level, std::int8_t(li));
                    if (reduce)
                        reduce->add(value);
                    else
                        result.values[k * pixels + q] = value;
                };
                for (std::size_t k = 0; k < layers && !(reduce && reduce->done); ++k)
                    one(k);
                if (reduce)
                    result.values[q] = reduce->result();
                result.level[q] = missing ? Result::kMissing : level;
                if (request.reportInside)
                    result.inside[q] = !missing && level != Result::kNone && inside ? 1 : 0;
            }
        if (request.cachedOnly) {
            std::lock_guard lock(missesMutex);
            for (std::size_t li = 0; li < lookups.size(); ++li)
                result.missingChunks[li].insert(result.missingChunks[li].end(), lookups[li].misses.begin(),
                                                lookups[li].misses.end());
        }
    });
    for (auto& keys : result.missingChunks) {
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }
    return result;
}

void checkRequest(const Request& request, int width, int height)
{
    if (request.levels.empty())
        throw std::invalid_argument("a sample request needs at least one level");
    if (request.levels.size() > 127)
        throw std::invalid_argument("a sample request takes at most 127 levels");
    for (const auto& L : request.levels) {
        if (!L.array || L.array->ndim() != (L.channel ? 4 : 3))
            throw std::invalid_argument("sample levels must be ZYX arrays or selected CZYX channels");
        if (L.channel && (*L.channel < 0 || *L.channel >= L.array->spec().shape[0]))
            throw std::invalid_argument("sample channel is outside the array");
    }
    if (request.offsets.empty())
        throw std::invalid_argument("a sample request needs at least one layer");
    if (request.order != 0 && request.order != 1)
        throw std::invalid_argument("order must be 0 or 1");
    if (width < 0 || height < 0)
        throw std::invalid_argument("invalid raster");
    for (const auto& L : request.levels)
        if (L.type.kind != request.levels.front().type.kind || L.type.itemsize != request.levels.front().type.itemsize ||
            L.type.swap != request.levels.front().type.swap)
            throw std::invalid_argument("sample levels must share one element type");
    if (request.composite)
        composite::detail::checkLayers(request.offsets.size(), *request.composite);
}

// The tile loop with the levels' element load chosen once.
Result sampleRaster(int width, int height, const Request& request, const TilePoints& points, const float* centre,
                    const Plane* plane = nullptr)
{
    checkRequest(request, width, height);
    Result result;
    const bool general = std::any_of(request.levels.begin(), request.levels.end(), [](const Level& L) { return L.linear.has_value(); });
    request.levels.front().type.visit_load([&](auto load) {
        result = general ? sampleTiles<true>(width, height, request, points, centre, load, plane)
                         : sampleTiles<false>(width, height, request, points, centre, load, plane);
    });
    return result;
}

// The point at a surface raster's middle pixel (NaN where the surface has none there).
std::array<float, 3> centreOf(const Surface& surface, const Raster& raster)
{
    std::array<float, 3> centre{kNaN, kNaN, kNaN};
    if (raster.width > 0 && raster.height > 0)
        SurfaceAccess::of(surface).resampleRect(raster, raster.width / 2, raster.height / 2, 1, 1, centre.data(), nullptr);
    return centre;
}

std::array<float, 3> centreOf(const Plane& plane)
{
    std::array<float, 3> centre;
    for (std::size_t a = 0; a < 3; ++a)
        centre[a] = plane.origin[a] + plane.dx[a] * float(plane.width / 2) + plane.dy[a] * float(plane.height / 2);
    return centre;
}

}  // namespace

namespace {

// The CPU tile loop.
Result sampleHost(const Surface& surface, const Raster& raster, const Request& request)
{
    checkRequest(request, raster.width, raster.height);
    const auto& impl = SurfaceAccess::of(surface);
    const auto centre = centreOf(surface, raster);
    return sampleRaster(raster.width, raster.height, request, [&](int i0, int j0, int w, int h, float* xyz, float* nrm) {
        impl.resampleRect(raster, i0, j0, w, h, xyz, nrm);
    }, centre.data());
}

void checkPoints(const Points& points, const Request& request)
{
    checkRequest(request, points.width, points.height);
    if (points.width && points.height && !points.xyz)
        throw std::invalid_argument("prepared geometry needs XYZ positions");
    if (!points.normals && std::any_of(request.offsets.begin(), request.offsets.end(), [](float x) { return x != 0; }))
        throw std::invalid_argument("nonzero offsets need directions");
}

Result sampleHost(const Points& points, const Request& request)
{
    checkPoints(points, request);
    const float centre[3]{0, 0, 0};
    return sampleRaster(points.width, points.height, request, [&](int i0, int j0, int w, int h, float* xyz, float* nrm) {
        for (int j = 0; j < h; ++j) {
            const auto source = (std::size_t(j0 + j) * points.width + i0) * 3;
            std::copy_n(points.xyz + source, std::size_t(w) * 3, xyz + std::size_t(j) * w * 3);
            if (nrm) std::copy_n(points.normals + source, std::size_t(w) * 3, nrm + std::size_t(j) * w * 3);
        }
    }, centre);
}

Result sampleHost(const Plane& plane, const Request& request)
{
    const auto centre = centreOf(plane);
    return sampleRaster(plane.width, plane.height, request, [&](int i0, int j0, int w, int h, float* xyz, float* nrm) {
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i) {
                float* p = xyz + (std::size_t(j) * w + i) * 3;
                for (std::size_t a = 0; a < 3; ++a) {
                    p[a] = plane.origin[a] + plane.dy[a] * float(j0 + j) + plane.dx[a] * float(i0 + i);
                    if (nrm)
                        nrm[(std::size_t(j) * w + i) * 3 + a] = plane.normal[a];
                }
            }
    }, centre.data(), &plane);
}

}  // namespace

}  // namespace vcr::grid

#ifdef VC_READER_CUDA
#include "../reader_cuda/reader.hpp"
#include "cuda.hpp"

namespace vcr::grid::cuda {

namespace {

// f() with every reader's resident bricks pinned (locks taken in lock order).
template <class F>
void withResident(const std::vector<reader_cuda::Reader*>& readers, std::size_t i, std::vector<reader_cuda::Source>& sources,
                  const std::vector<reader_cuda::Reader*>& order, F&& f)
{
    if (i == order.size()) {
        f();
        return;
    }
    order[i]->with_resident([&](const reader_cuda::Source& source) {
        for (std::size_t k = 0; k < readers.size(); ++k)
            if (readers[k] == order[i])
                sources[k] = source;
        withResident(readers, i + 1, sources, order, f);
    });
}

device::Storage upload(const void* data, std::size_t bytes, int deviceId)
{
    auto storage = device::allocate(std::max<std::size_t>(bytes, 16), deviceId);
    if (bytes)
        device::check(cudaMemcpyAsync(storage->ptr, data, bytes, cudaMemcpyHostToDevice, device::stream()));
    return storage;
}

// A surface's vertex data on a device. Surfaces do not change, so the last few sampled
// stay there: uploading a whole grid per frame or tile costs far more than sampling it.
struct DeviceGrid {
    device::Storage xyz, valid, piece, normals, du, dv, duv;
    device::Storage coreDerivatives;
};
struct KeptGrid {
    std::uint64_t serial;
    int device;
    std::shared_ptr<const DeviceGrid> grid;
};
constexpr std::size_t kKeptDeviceGrids = 4;
std::mutex keptGridsMutex;
// Never destroyed: device memory must not be freed after the CUDA runtime's teardown.
std::list<KeptGrid>& keptGrids()
{
    static auto* kept = new std::list<KeptGrid>;
    return *kept;
}

std::shared_ptr<const DeviceGrid> deviceGrid(const Surface::Impl& impl, int id)
{
    std::lock_guard lock(keptGridsMutex);
    auto& kept = keptGrids();
    for (auto it = kept.begin(); it != kept.end(); ++it)
        if (it->serial == impl.serial && it->device == id) {
            kept.splice(kept.begin(), kept, it);
            return kept.front().grid;
        }
    if (kept.size() >= kKeptDeviceGrids)
        kept.pop_back();
    const std::size_t vertices = std::size_t(impl.v.rows) * std::size_t(impl.v.cols);
    const GridView host = impl.view();
    const bool bicubic = host.du != nullptr;
    auto grid = std::make_shared<DeviceGrid>();
    grid->xyz = upload(host.xyz, vertices * 12, id);
    grid->valid = upload(host.valid, vertices, id);
    grid->piece = upload(host.piece, host.piece ? std::size_t(impl.v.cols) * sizeof(int) : 0, id);
    grid->normals = upload(host.normals, host.normals ? vertices * 12 : 0, id);
    grid->du = upload(host.du, bicubic ? vertices * 12 : 0, id);
    grid->dv = upload(host.dv, bicubic ? vertices * 12 : 0, id);
    grid->duv = upload(host.duv, bicubic ? vertices * 12 : 0, id);
    grid->coreDerivatives = upload(host.coreDerivatives, impl.coreDerivatives.size() * sizeof(VertexDerivatives), id);
    device::complete();  // other threads' streams may read it as soon as it is listed
    kept.push_front({impl.serial, id, grid});
    return grid;
}

// Gives the kept grids' device memory back after a failed GPU pass.
void forgetDeviceGrids()
{
    std::lock_guard lock(keptGridsMutex);
    keptGrids().clear();
}

// Samples a raster on the readers' device. `base` carries the points: a plane, or a
// surface grid (device copies of its vertex data, kept alive by `keep`) with raster.
Result sampleDevice(int width, int height, const Request& request, const std::vector<reader_cuda::Reader*>& readers,
                    cuda_detail::Params base, const float* centre)
{
    checkRequest(request, width, height);
    if (readers.size() != request.levels.size())
        throw std::invalid_argument("one CUDA reader per request level");
    for (auto* r : readers)
        if (!r || r->device_id() != readers.front()->device_id())
            throw std::invalid_argument("CUDA readers must share one device");
    for (std::size_t i = 0; i < readers.size(); ++i)
        if (readers[i]->channel() != request.levels[i].channel ||
            readers[i]->array().spec().identity != request.levels[i].array->spec().identity)
            throw std::invalid_argument("CUDA reader must match the level's array and channel");
    const int deviceId = readers.front()->device_id();
    device::Guard guard(deviceId);
    const std::size_t pixels = std::size_t(width) * std::size_t(height);
    const std::size_t layers = request.offsets.size();
    Result result;
    result.width = width;
    result.height = height;
    result.layers = int(layers);
    result.values.resize(request.composite ? pixels : pixels * layers);
    result.level.resize(pixels);
    if (request.reportInside)
        result.inside.resize(pixels);
    if (!pixels)
        return result;

    const auto offsets = upload(request.offsets.data(), layers * sizeof(float), deviceId);
    const auto mask = request.pixels ? upload(request.pixels, pixels, deviceId) : device::Storage{};
    const auto values = device::allocate(result.values.size() * sizeof(float), deviceId);
    const auto levels = device::allocate(pixels, deviceId);
    const auto inside = request.reportInside ? device::allocate(pixels, deviceId) : device::Storage{};
    std::vector<cuda_detail::DeviceLevel> host(readers.size());
    for (std::size_t li = 0; li < readers.size(); ++li)
        host[li].map = levelMap(request.levels[li].scale, request.levels[li].offset,
                                request.levels[li].linear ? &*request.levels[li].linear : nullptr, centre);
    // Blocking requests note the first level's lacking bricks in a set sized by the
    // frame: at most one brick per pixel and corner is new to a pass, and a fuller set
    // only defers its overflow to the next load.
    constexpr unsigned kLackingCapacity = 1u << 18;
    device::Storage lacking;
    cuda_detail::LackingSet lackingSet;
    // Readers sharing a pool share its (recursive) lock: order by lock, then reader.
    std::vector<reader_cuda::Reader*> order = readers;
    std::sort(order.begin(), order.end(), [](const reader_cuda::Reader* a, const reader_cuda::Reader* b) {
        return std::pair(a->lock_id(), static_cast<const void*>(a)) < std::pair(b->lock_id(), static_cast<const void*>(b));
    });
    order.erase(std::unique(order.begin(), order.end()), order.end());
    std::vector<reader_cuda::Source> sources(readers.size());
    const auto pass = [&] {
        withResident(readers, 0, sources, order, [&] {
            for (std::size_t li = 0; li < readers.size(); ++li)
                host[li].source = sources[li];
            if (!request.cachedOnly) {
                const std::size_t table = std::size_t(kLackingCapacity) * sizeof(unsigned long long);
                if (!lacking) {
                    lacking = device::allocate(table + std::size_t(kLackingCapacity) * sizeof(long long) + 16, deviceId);
                    auto* base = static_cast<unsigned char*>(lacking->ptr);
                    lackingSet.table = reinterpret_cast<unsigned long long*>(base);
                    lackingSet.keys = reinterpret_cast<long long*>(base + table);
                    lackingSet.count = reinterpret_cast<unsigned*>(base + table + std::size_t(kLackingCapacity) * sizeof(long long));
                    lackingSet.capacity = kLackingCapacity;
                }
                device::check(cudaMemsetAsync(lackingSet.table, 0xFF, table, device::stream()));
                device::check(cudaMemsetAsync(lackingSet.count, 0, sizeof(unsigned), device::stream()));
            }
            const auto table = upload(host.data(), host.size() * sizeof(cuda_detail::DeviceLevel), deviceId);
            cuda_detail::Params P = base;
            P.width = width;
            P.height = height;
            P.layers = unsigned(layers);
            P.offsets = static_cast<const float*>(offsets->ptr);
            P.order = request.order;
            P.pixels = mask ? static_cast<const std::uint8_t*>(mask->ptr) : nullptr;
            P.reduce = request.composite.has_value();
            if (request.composite)
                P.composite = *request.composite;
            P.levels = static_cast<const cuda_detail::DeviceLevel*>(table->ptr);
            P.levelCount = int(readers.size());
            P.values = static_cast<float*>(values->ptr);
            P.level = static_cast<std::int8_t*>(levels->ptr);
            P.inside = inside ? static_cast<std::uint8_t*>(inside->ptr) : nullptr;
            P.lacking = lackingSet;
            cuda_detail::launch(P);
        });
        // Outside the readers' locks: other threads' passes enqueue while this one runs.
        device::complete();
    };
    pass();
    if (lacking) {
        // Load what the first level lacked and sample again, until nothing lacks: a load
        // may evict bricks the last pass found resident, and a blocking result has no holes.
        constexpr int kLoads = 4;
        for (int loads = 0;; ++loads) {
            unsigned noted = 0;
            device::check(cudaMemcpyAsync(&noted, lackingSet.count, sizeof(unsigned), cudaMemcpyDeviceToHost, device::stream()));
            device::complete();
            std::vector<std::int64_t> keys(std::min(noted, kLackingCapacity));
            if (keys.empty())
                break;
            device::check(cudaMemcpyAsync(keys.data(), lackingSet.keys, keys.size() * sizeof(long long),
                                          cudaMemcpyDeviceToHost, device::stream()));
            device::complete();
            if (loads == kLoads)
                throw std::runtime_error("a blocking request's bricks do not stay resident; increase the reader's budget");
            readers.front()->load_bricks(keys, request.cancel);
            pass();
        }
    }
    device::check(cudaMemcpyAsync(result.values.data(), values->ptr, result.values.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, device::stream()));
    device::check(cudaMemcpyAsync(result.level.data(), levels->ptr, pixels, cudaMemcpyDeviceToHost, device::stream()));
    if (inside)
        device::check(cudaMemcpyAsync(result.inside.data(), inside->ptr, pixels, cudaMemcpyDeviceToHost, device::stream()));
    device::complete();
    return result;
}

}  // namespace

Result sample(const Surface& surface, const Raster& raster, const Request& request,
              const std::vector<reader_cuda::Reader*>& readers)
{
    checkRequest(request, raster.width, raster.height);
    if (readers.empty())
        throw std::invalid_argument("one CUDA reader per request level");
    device::Guard guard(readers.front()->device_id());
    const int id = readers.front()->device_id();
    const auto& impl = SurfaceAccess::of(surface);
    const GridView host = impl.view();
    const bool bicubic = host.du != nullptr;
    const auto grid = deviceGrid(impl, id);
    cuda_detail::Params base;
    base.x0 = raster.x0;
    base.y0 = raster.y0;
    base.sx = raster.sx;
    base.sy = raster.sy;
    base.kx = raster.kx;
    base.ky = raster.ky;
    base.map = impl.map();
    base.grid.xyz = static_cast<const float*>(grid->xyz->ptr);
    base.grid.valid = static_cast<const bool*>(grid->valid->ptr);
    base.grid.piece = host.piece ? static_cast<const int*>(grid->piece->ptr) : nullptr;
    base.grid.normals = host.normals ? static_cast<const float*>(grid->normals->ptr) : nullptr;
    if (bicubic) {
        base.grid.du = static_cast<const float*>(grid->du->ptr);
        base.grid.dv = static_cast<const float*>(grid->dv->ptr);
        base.grid.duv = static_cast<const float*>(grid->duv->ptr);
        if (host.coreDerivatives) {
            base.grid.coreDerivatives = static_cast<const VertexDerivatives*>(grid->coreDerivatives->ptr);
            for (int k = 0; k < 4; ++k)
                base.grid.core[k] = host.core[k];
        }
    }
    const auto centre = centreOf(surface, raster);
    return sampleDevice(raster.width, raster.height, request, readers, base, centre.data());
}

Result sample(const Plane& plane, const Request& request, const std::vector<reader_cuda::Reader*>& readers)
{
    cuda_detail::Params base;
    base.plane = true;
    std::copy(plane.origin.begin(), plane.origin.end(), base.origin);
    std::copy(plane.dx.begin(), plane.dx.end(), base.dx);
    std::copy(plane.dy.begin(), plane.dy.end(), base.dy);
    std::copy(plane.normal.begin(), plane.normal.end(), base.normal);
    const auto centre = centreOf(plane);
    return sampleDevice(plane.width, plane.height, request, readers, base, centre.data());
}

Result sample(const Points& points, const Request& request, const std::vector<reader_cuda::Reader*>& readers)
{
    checkPoints(points, request);
    if (readers.empty()) throw std::invalid_argument("one CUDA reader per request level");
    const int id = readers.front()->device_id();
    device::Guard guard(id);
    const auto bytes = std::size_t(points.width) * points.height * 3 * sizeof(float);
    const auto xyz = upload(points.xyz, bytes, id);
    const auto normals = points.normals ? upload(points.normals, bytes, id) : device::Storage{};
    cuda_detail::Params base;
    base.prepared = true;
    base.xyz = xyz ? static_cast<const float*>(xyz->ptr) : nullptr;
    base.normals = normals ? static_cast<const float*>(normals->ptr) : nullptr;
    const float centre[3]{0, 0, 0};
    return sampleDevice(points.width, points.height, request, readers, base, centre);
}

void forgetKeptData()
{
    forgetDeviceGrids();
}

}  // namespace vcr::grid::cuda
#endif

namespace vcr::grid {

namespace {

// Samples on the GPU when every level has a CUDA reader, falling back to the CPU
// when a GPU pass fails; otherwise on the CPU.
template <class Host, class Device>
Result dispatch(const Request& request, Host&& host, Device&& device)
{
#ifdef VC_READER_CUDA
    std::vector<reader_cuda::Reader*> readers;
    for (const auto& L : request.levels)
        if (L.cuda)
            readers.push_back(L.cuda);
    if (!readers.empty() && readers.size() == request.levels.size()) {
        std::string failure;
        try {
            return device(readers);
        } catch (const Cancelled&) {
            throw;  // not a GPU failure
        } catch (const std::exception& e) {
            failure = e.what();
        }
        std::sort(readers.begin(), readers.end());
        readers.erase(std::unique(readers.begin(), readers.end()), readers.end());
        for (auto* reader : readers)
            reader->clear();
        cuda::forgetKeptData();
        Result result = host();
        result.cudaFailure = failure.empty() ? "GPU pass failed" : failure;
        return result;
    }
#else
    (void)device;
#endif
    return host();
}

}  // namespace

Result sample(const Surface& surface, const Raster& raster, const Request& request)
{
    checkRequest(request, raster.width, raster.height);
#ifdef VC_READER_CUDA
    return dispatch(request, [&] { return sampleHost(surface, raster, request); },
                    [&](const std::vector<reader_cuda::Reader*>& readers) { return cuda::sample(surface, raster, request, readers); });
#else
    return sampleHost(surface, raster, request);
#endif
}

Result sample(const Plane& plane, const Request& request)
{
    checkRequest(request, plane.width, plane.height);
#ifdef VC_READER_CUDA
    return dispatch(request, [&] { return sampleHost(plane, request); },
                    [&](const std::vector<reader_cuda::Reader*>& readers) { return cuda::sample(plane, request, readers); });
#else
    return sampleHost(plane, request);
#endif
}

Result sample(const Points& points, const Request& request)
{
    checkPoints(points, request);
#ifdef VC_READER_CUDA
    return dispatch(request, [&] { return sampleHost(points, request); },
                    [&](const std::vector<reader_cuda::Reader*>& readers) { return cuda::sample(points, request, readers); });
#else
    return sampleHost(points, request);
#endif
}

}  // namespace vcr::grid
