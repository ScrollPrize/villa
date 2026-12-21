#include "vc_tomography/gaussian_field.hpp"
#include "common/gaussian_adapt.hpp"
#include "core/gaussian_mixture.hpp"
#include "core/gaussian_scans.hpp"
#include "cpu/each.hpp"
#include <climits>

namespace vc_tomography::projection {
namespace kernel::gauss::field {

#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
template<class F> void launch(F, std::size_t);
void offsets(const int*, int*, int);
double detector_loss(DetectorTerms);
}
#endif

template<class F> void run(Device device, F f, std::size_t n) {
    if (device == Device::CPU) vc_tomography::cpu::each(n, f);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    else cuda::launch(f, n);
#endif
}

void offsets(Device device, const int* counts, int* index, int n) {
    if (device == Device::CPU) std::exclusive_scan(counts, counts+n, index, 0);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    else cuda::offsets(counts, index, n);
#endif
}

template<class T>
T scalar(Array<T>& array, std::size_t i = 0) {
    T value;
    array.get(&value, 1, i);
    return value;
}
double reduce(Device device, Array<double>& sums, std::size_t n) {
    run(device, SumLanes{sums.data(), n}, 1);
    return scalar(sums);
}

void check_groups(unsigned bits) {
    if (!bits || (bits & ~GaussianAll)) throw Error("expected nonempty Gaussian parameter groups");
}

unsigned check_optimizer(const GaussianOptimizer& opt) {
    using Method = GaussianOptimizer::Method;
    if (opt.method != Method::Adam && opt.method != Method::SGD)
        throw Error("unknown Gaussian optimizer");
    if (!(opt.beta1 >= 0 && opt.beta1 < 1 && opt.beta2 >= 0 && opt.beta2 < 1 &&
          opt.epsilon > 0 && finite(opt.epsilon) && opt.min_diagonal > 0 && finite(opt.min_diagonal)))
        throw Error("invalid Gaussian optimizer settings");
    unsigned active = 0;
    for (int j = 0; j < 10; ++j) {
        const auto rate = opt.rates[j];
        if (!finite(rate) || rate < 0) throw Error("expected finite nonnegative Gaussian learning rates");
        if (rate > 0) active |= group(j);
    }
    if (!active) throw Error("expected at least one positive Gaussian learning rate");
    return active;
}

struct Rows {
    Rows(Device d, std::size_t n) : count(n), g(d), masks(d) {
        if (!n || n > INT_MAX/10) throw Error("expected a nonempty Gaussian field of at most INT_MAX/10 components");
        g.ensure(n);
        masks.ensure(n);
    }
    // Reuse matching buffers on repeated restores. Allocate missing history
    // before changing any live parameter or moment.
    void load(Device device, Rows& src) {
        decltype(history) extra;
        for (std::size_t j = 0; j < history.size(); ++j) {
            if (src.history[j] && !history[j]) {
                extra[j] = std::make_unique<Array<Moment>>(device);
                extra[j]->ensure(count);
            }
        }
        g.copy(src.g.data(), count);
        masks.copy(src.masks.data(), count);
        for (std::size_t j = 0; j < history.size(); ++j) {
            if (!src.history[j]) history[j].reset();
            else {
                if (extra[j]) history[j] = std::move(extra[j]);
                history[j]->copy(src.history[j]->data(), count);
            }
        }
    }
    std::size_t count;
    Array<Gaussian> g;
    Array<std::uint8_t> masks;
    std::array<std::unique_ptr<Array<Moment>>, 10> history;
};

}  // namespace kernel::gauss::field

namespace gf = kernel::gauss::field;
namespace gauss = kernel::gauss;
using detail::Array;

struct GaussianCheckpoint::Impl {
    struct Origin {};
    std::uint64_t revision = 0;
    std::shared_ptr<Origin> origin;
    GaussianOptimizer last;
    gf::Rows rows;
    unsigned fresh = 0;
    Array<double> peaks;
    Array<Gaussian> gradients;

    Impl(std::shared_ptr<Origin> id, const GaussianOptimizer& opt, Device d, gf::Rows& src)
        : origin(std::move(id)), last(opt), rows(d, src.count), peaks(d), gradients(d) {
        rows.load(d, src);
    }
};

std::size_t GaussianCheckpoint::size() const { return impl_->rows.count; }
std::size_t GaussianCheckpoint::bytes() const {
    std::size_t stride = sizeof(Gaussian) + sizeof(std::uint8_t);
    for (const auto& h : impl_->rows.history) if (h) stride += sizeof(gf::Moment);
    if (impl_->fresh) stride += impl_->fresh == GaussianAmplitude ? sizeof(double) : sizeof(Gaussian);
    return stride * size();
}

struct GaussianField::Impl {
    std::shared_ptr<GaussianCheckpoint::Impl::Origin> origin = std::make_shared<GaussianCheckpoint::Impl::Origin>();
    Grid grid;
    Device device;
    double cutoff;
    std::unique_ptr<gf::Rows> rows;
    Array<kernel::Sum> sums{device};
    Array<float> volume{device};
    Array<double> partial{device}, peaks{device};
    Array<Gaussian> gradients{device};
    Array<GaussianGradientComparison> comparisons{device};
    // The revision follows a restore. New branches always get a fresh id.
    std::uint64_t revision = 0, serial = 0;
    Array<int> error{device};
    GaussianOptimizer last;
    unsigned fresh = 0;
    gf::Footprint footprint;
    Array<gf::Tap> taps{device};
    Array<gauss::Vector> local{device};
    Array<int> offsets{device};
    Array<int> order{device};
    bool dirty = true;
    std::size_t shared = 0;

    void remap(const int* count, const int* partner, const int* index,
               std::size_t output_size, double displacement);

    template<class F>
    void visit(gauss::Render render, F apply) {
        const auto n = rows->count;
        if (dirty && footprint.taps) {
            Array<int> flags(device), prefix(device);
            flags.zero(n+1);
            prefix.ensure(n+1);
            gf::run(device, gf::ClassifySupport{rows->g.data(), render, footprint, flags.data()}, n);
            gf::offsets(device, flags.data(), prefix.data(), int(n+1));
            shared = gf::scalar(prefix, n);
            if (shared && shared < n) {
                order.ensure(n);
                gf::run(device, gf::Partition{flags.data(), prefix.data(), int(shared), order.data()}, n);
            }
            dirty = false;
        }
        if (shared) apply(gf::Support<true>{render, rows->g.data(), footprint,
                                            shared == n ? nullptr : order.data()}, shared);
        if (shared < n) apply(gf::Support<false>{render, rows->g.data(), {},
                                               shared ? order.data()+shared : nullptr}, n-shared);
    }

    void cache_footprint(const gf::Seed& seed) {
        if (!cutoff || rows->count < 128) return;
        int radii[3];
        std::size_t cells = 1;
        for (int a = 0; a < 3; ++a) {
            const double extent = std::ceil(cutoff*seed.sigma[a] + .5);
            // A bounded cache for narrow, repeated footprints only.
            if (extent > 65536) return;
            radii[a] = std::min(int(extent), seed.n[a]-1);
            cells *= 2*radii[a]+1;
            if (cells > 65536 || (a < 2 && seed.n[a] <= 2*radii[a])) return;
            footprint.origin.v[a+1] = std::fmod(seed.centre(a, 0), 1.);
        }
        footprint.rx = radii[0];
        footprint.ry = radii[1];
        footprint.rz = radii[2];
        footprint.origin.v[4] = seed.sigma[0];
        footprint.origin.v[6] = seed.sigma[1];
        footprint.origin.v[9] = seed.sigma[2];
        Array<int> keep(device);
        keep.zero(cells+1);
        offsets.ensure(cells+1);
        gf::run(device, gf::BuildFootprint{footprint, seed.n[0], seed.n[1], cutoff, keep.data(), nullptr, nullptr}, cells);
        gf::offsets(device, keep.data(), offsets.data(), int(cells+1));
        taps.ensure(cells);
        local.ensure(cells);
        footprint.index = offsets.data();
        footprint.taps = taps.data();
        footprint.local = local.data();
        gf::run(device, gf::BuildFootprint{footprint, seed.n[0], seed.n[1], cutoff, keep.data(), taps.data(), local.data()}, cells);
    }

    Impl(const Grid& grid, Device device, double cutoff) : grid(grid), device(device), cutoff(cutoff) {
        grid.voxels();
        if (grid.slab_origins.size() > 1) throw Error("Gaussian field requires a contiguous grid");
        if (!(cutoff >= 0 && std::isfinite(cutoff))) throw Error("invalid Gaussian cutoff");
        if (device != Device::CPU && (device != Device::CUDA || !cuda_available()))
            throw Error("Gaussian field device unavailable");
    }

    void initialize(std::size_t count) {
        rows = std::make_unique<gf::Rows>(device, count);
        gf::run(device, gf::FillMasks{rows->masks.data()}, count);
    }
    void check(const Projector& plan) const {
        if (plan.device() != device || plan.grid().shape != grid.shape || plan.grid().slab_origins.size() > 1)
            throw Error("Gaussian field requires a plan on the same device and volume shape");
        if (!kernel::GaussianAccess::factor(plan).empty())
            throw Error("sampled fields require voxel plans without a second Gaussian kernel");
    }
    gauss::Render renderer() {
        const auto& n = grid.shape;
        return {nullptr, n[2], n[1], n[0], 0, cutoff, nullptr};
    }
};

GaussianField::GaussianField(const Grid& grid, std::span<const Gaussian> initial, Device d, double cutoff)
    : impl_(std::make_unique<Impl>(grid, d, cutoff)) {
    gauss::check(initial, cutoff);
    for (const auto& g : initial)
        if (!gf::valid(g)) throw Error("singular Gaussian shape");
    impl_->initialize(initial.size());
    impl_->rows->g.put(initial.data(), initial.size());
}

GaussianField::GaussianField(const Grid& grid, std::span<const float> x, const GaussianSeed& opt,
                             Device d, double cutoff, Device source)
    : impl_(std::make_unique<Impl>(grid, d, cutoff)) {
    auto& s = *impl_;
    if (x.size() != grid.voxels()) throw Error("Gaussian initialization volume does not match grid");
    const auto coarse = gaussian_lattice_grid(grid, opt.pitch);
    if (coarse.voxels() >= INT_MAX) throw Error("too many candidate Gaussian centres");
    if (!(opt.threshold >= 0 && std::isfinite(opt.threshold))) throw Error("invalid Gaussian seed threshold");
    gf::Seed seed{};
    seed.scale = 1;
    for (int a = 0; a < 3; ++a) {
        seed.n[a] = grid.shape[2-a];
        seed.coarse[a] = coarse.shape[2-a];
        seed.pitch[a] = opt.pitch[a];
        seed.sigma[a] = opt.sigma[a];
        if (!(seed.sigma[a] > 0 && std::isfinite(seed.sigma[a]) && std::isfinite(1/seed.sigma[a])))
            throw Error("Gaussian seed requires finite positive sigma");
        seed.scale *= opt.pitch[a] / (gauss::sqrt_tau * seed.sigma[a]);
    }
    if (!(seed.scale > 0 && std::isfinite(seed.scale))) throw Error("Gaussian seed normalization out of range");
    seed.threshold = opt.threshold;
    seed.positive = opt.positive;
    seed.avg_z = opt.average_z;
    const int n = int(coarse.voxels());
    Array<double> peaks(d);
    Array<int> keep(d), index(d);
    peaks.ensure(n);
    keep.zero(n+1);
    index.ensure(n+1);
    s.error.zero(1);
    if (source == d) seed.x = x.data();
    else if (source == Device::CPU) {
        s.volume.put(x.data(), x.size());
        seed.x = s.volume.data();
    } else throw Error("Gaussian seed volume must be on the host or on the field device");
    seed.peaks = peaks.data();
    seed.keep = keep.data();
    seed.error = s.error.data();
    gf::run(d, seed, n);
    if (gf::scalar(s.error)) throw Error("non-finite Gaussian initialization");
    gf::offsets(d, keep.data(), index.data(), n+1);
    s.initialize(gf::scalar(index, n));
    seed.index = index.data();
    seed.out = s.rows->g.data();
    gf::run(d, seed, n);
    s.cache_footprint(seed);
}

GaussianField::~GaussianField() = default;
Device GaussianField::device() const { return impl_->device; }
const Grid& GaussianField::grid() const { return impl_->grid; }
std::size_t GaussianField::size() const { return impl_->rows->count; }

std::vector<Gaussian> GaussianField::components() const {
    std::vector<Gaussian> out(size());
    impl_->rows->g.get(out.data(), size());
    return out;
}
std::vector<Gaussian> GaussianField::gradients() const {
    if (!impl_->fresh) throw Error("Gaussian gradients require a fresh backward pass");
    std::vector<Gaussian> out(size());
    if (impl_->fresh == GaussianAmplitude) {
        std::vector<double> peaks(size());
        impl_->peaks.get(peaks.data(), size());
        for (std::size_t i = 0; i < size(); ++i) out[i].v[0] = peaks[i];
    } else impl_->gradients.get(out.data(), size());
    return out;
}
std::vector<std::uint8_t> GaussianField::trainable() const {
    std::vector<std::uint8_t> out(size());
    impl_->rows->masks.get(out.data(), size());
    return out;
}
void GaussianField::set_trainable(std::span<const std::uint8_t> bits, Device source) {
    if (bits.size() != size()) throw Error("expected one trainable mask per Gaussian");
    if (source == Device::CPU) {
        if (std::any_of(bits.begin(), bits.end(), [](auto m) { return m > GaussianAll; }))
            throw Error("expected Gaussian trainable masks in [0,7]");
        impl_->rows->masks.put(bits.data(), size());
    } else {
        if (source != device()) throw Error("Gaussian mask must be on the host or on the field device");
        impl_->error.zero(1);
        gf::run(source, gf::CheckMasks{bits.data(), impl_->error.data()}, size());
        if (gf::scalar(impl_->error)) throw Error("expected Gaussian trainable masks in [0,7]");
        impl_->rows->masks.copy(bits.data(), size());
    }
    impl_->revision = ++impl_->serial;
    impl_->fresh = 0;
}
void GaussianField::copy_components(double* out) const {
    if (!out) throw Error("missing Gaussian table output");
    gf::run(device(), gf::CopyTable{impl_->rows->g.data(), nullptr, out}, size());
}
void GaussianField::copy_gradients(double* out) const {
    if (!out) throw Error("missing Gaussian table output");
    if (!impl_->fresh) throw Error("Gaussian gradients require a fresh backward pass");
    gf::run(device(), gf::CopyTable{impl_->gradients.data(),
            impl_->fresh == GaussianAmplitude ? impl_->peaks.data() : nullptr, out}, size());
}

float* GaussianField::workspace() {
    impl_->volume.ensure(grid().voxels());
    return impl_->volume.data();
}

const float* GaussianField::render() {
    auto* out = workspace();
    render_into(out);
    return out;
}
void GaussianField::render_into(float* out) {
    render_selected(out, nullptr);
}
void GaussianField::render_selected(float* out, const std::uint8_t* frozen_masks) {
    if (!out) throw Error("missing Gaussian render output");
    auto& s = *impl_;
    const auto n = grid().voxels();
    const auto lanes = std::min<std::size_t>(16384, size());
    auto render = s.renderer();
    const bool sample = device() == Device::CUDA && size() > 1 && render.nz > 1 &&
                        render.cutoff > 0 && render.cutoff <= 8;
    s.partial.ensure(sample ? 2*lanes : lanes);
    gf::run(device(), gf::PeakBound{s.rows->g.data(), size(), lanes, s.partial.data(), sample ? render.cutoff : 0}, lanes);
    gf::run(device(), gf::SumLanes{s.partial.data(), lanes, sample}, 1);
    double bounds[2]{};
    s.partial.get(bounds, sample ? 2 : 1);
    render.unit = gauss::Mixture::unit(bounds[0]);
    s.sums.zero(n);
    render.sums = s.sums.data();
    s.visit(render, [&](auto op, std::size_t count) {
        op.parallel_columns = bounds[1] > .5*lanes;
        op.frozen_masks = frozen_masks;
        gf::run(device(), op, count);
    });
    gauss::convert(device(), render.sums, out, n, render.unit);
}
std::size_t GaussianField::extract_frozen_into(float* out) {
    if (!out) throw Error("missing frozen Gaussian output");
    auto& s = *impl_;
    const auto n = size();
    const auto d = device();
    Array<int> count(d), index(d);
    count.zero(n+1);
    index.ensure(n+1);
    gf::run(d, gf::KeepActive{s.rows->masks.data(), count.data()}, n);
    gf::offsets(d, count.data(), index.data(), int(n+1));
    const auto keep = std::size_t(gf::scalar(index, n));
    if (!keep) throw Error("extracting frozen rows would empty the Gaussian field");
    // Use the original field's accumulation unit. Subtracting two rounded
    // volume renders can lose small contributions or make them negative.
    render_selected(out, s.rows->masks.data());
    if (keep < n) s.remap(count.data(), nullptr, index.data(), keep, 0.);
    return n-keep;
}
void GaussianField::forward(const Projector& plan, float* out) {
    impl_->check(plan);
    if (!out) throw Error("missing Gaussian projection output");
    plan.forward(render(), out);
}
void GaussianField::backward(const Projector& plan, const float* derivative, std::uint8_t groups) {
    impl_->check(plan);
    gf::check_groups(groups);
    if (!derivative) throw Error("missing projection derivative");
    plan.adjoint(derivative, workspace());
    backward_volume(impl_->volume.data(), groups);
}
void GaussianField::backward_volume(const float* derivative, std::uint8_t groups) {
    gf::check_groups(groups);
    if (!derivative) throw Error("missing volume derivative");
    auto& s = *impl_;
    s.fresh = 0;
    auto render = s.renderer();
    render.derivative = derivative;
    const bool peaks = groups == GaussianAmplitude;
    if (peaks) s.peaks.ensure(size());
    else s.gradients.ensure(size());
    s.visit(render, [&](auto op, std::size_t count) {
        gf::run(device(), gf::Gradient{op, s.rows->masks.data(), groups,
                              peaks ? nullptr : s.gradients.data(), peaks ? s.peaks.data() : nullptr}, count);
    });
    s.fresh = groups;
}

void GaussianField::reset_optimizer() {
    for (auto& h : impl_->rows->history) h.reset();
}

GaussianCheckpoint GaussianField::snapshot(bool include_gradient) const {
    auto& s = *impl_;
    if (include_gradient && !s.fresh) throw Error("Gaussian gradient snapshot requires a fresh backward pass");
    auto saved = std::make_shared<GaussianCheckpoint::Impl>(s.origin, s.last, device(), *s.rows);
    saved->revision = s.revision;
    if (include_gradient) {
        saved->fresh = s.fresh;
        if (s.fresh == GaussianAmplitude) saved->peaks.copy(s.peaks.data(), size());
        else saved->gradients.copy(s.gradients.data(), size());
    }
    return GaussianCheckpoint(std::move(saved));
}

void GaussianField::restore(const GaussianCheckpoint& checkpoint) {
    auto& s = *impl_;
    if (!checkpoint.impl_ || s.origin != checkpoint.impl_->origin)
        throw Error("Gaussian checkpoint must belong to this field");
    auto& saved = *checkpoint.impl_;
    if (size() != checkpoint.size()) {
        auto rows = std::make_unique<gf::Rows>(device(), checkpoint.size());
        rows->load(device(), saved.rows);
        s.rows = std::move(rows);
    } else {
        s.rows->load(device(), saved.rows);
    }
    s.revision = saved.revision;
    s.last = saved.last;
    s.fresh = 0;
    s.dirty = true;
    // Scratch can only grow on this field, so these copies reuse storage.
    if (saved.fresh == GaussianAmplitude) s.peaks.copy(saved.peaks.data(), size());
    else if (saved.fresh) s.gradients.copy(saved.gradients.data(), size());
    s.fresh = saved.fresh;
}

std::array<GaussianGradientComparison, 3> GaussianField::compare_gradient(
        const GaussianCheckpoint& reference, bool positive, double min_diagonal) const {
    auto& s = *impl_;
    if (!s.fresh || !reference.impl_ || !reference.impl_->fresh)
        throw Error("expected a fresh Gaussian gradient and a gradient checkpoint");
    auto& r = *reference.impl_;
    if (r.origin != s.origin || r.revision != s.revision)
        throw Error("Gaussian gradient comparison requires the same field state");
    if (!(min_diagonal >= 0 && gf::finite(min_diagonal))) throw Error("invalid Gaussian diagonal bound");
    const auto lanes = std::min<std::size_t>(16384, size());
    s.comparisons.ensure(3*lanes);
    const gf::GradientTable a{s.gradients.data(), s.fresh == GaussianAmplitude ? s.peaks.data() : nullptr};
    const gf::GradientTable b{r.gradients.data(), r.fresh == GaussianAmplitude ? r.peaks.data() : nullptr};
    gf::run(device(), gf::CompareGradients{s.rows->g.data(), a, b, positive, min_diagonal,
                                           size(), lanes, s.comparisons.data()}, lanes);
    gf::run(device(), gf::SumComparisons{s.comparisons.data(), lanes}, 3);
    std::array<GaussianGradientComparison, 3> result;
    s.comparisons.get(result.data(), result.size());
    return result;
}

void GaussianField::step(const GaussianOptimizer& opt) {
    auto& s = *impl_;
    if (!s.fresh) throw Error("Gaussian step requires a fresh backward pass");
    const unsigned active = s.fresh & gf::check_optimizer(opt);
    if (!active) throw Error("no positive learning rates for the differentiated groups");
    gf::Update update{};
    update.g = s.rows->g.data();
    update.masks = s.rows->masks.data();
    update.groups = active;
    update.grad = s.gradients.data();
    update.peaks = s.fresh == GaussianAmplitude ? s.peaks.data() : nullptr;
    update.beta1 = opt.beta1;
    update.beta2 = opt.beta2;
    update.eps = opt.epsilon;
    update.positive = opt.positive;
    update.min_diagonal = opt.min_diagonal;
    const bool reset = opt.method != s.last.method || opt.beta1 != s.last.beta1 || opt.beta2 != s.last.beta2;
    decltype(s.rows->history) replacement;
    auto& history = reset ? replacement : s.rows->history;
    for (int j = 0; j < 10; ++j) {
        if (!(active & gf::group(j)) || !opt.rates[j]) continue;
        update.rates.v[j] = opt.rates[j];
        if (opt.method == GaussianOptimizer::Method::Adam) {
            if (!history[j]) {
                auto h = std::make_unique<Array<gf::Moment>>(device());
                h->zero(size());
                history[j] = std::move(h);
            }
            update.moments[j] = history[j]->data();
        }
    }
    // Never partially apply an invalid step, including its moment updates.
    s.error.zero(1);
    update.error = s.error.data();
    gf::run(device(), update, size());
    if (gf::scalar(s.error)) throw Error("non-finite Gaussian update");
    update.commit = true;
    gf::run(device(), update, size());
    if (reset) s.rows->history = std::move(replacement);
    s.revision = ++s.serial;
    s.last = opt;
    if (active & GaussianGeometry) s.dirty = true;
    s.fresh = 0;
}

GaussianEdits GaussianField::adapt(const GaussianAdaptation& opt) {
    if (!gf::finite(opt.prune_below) || !gf::finite(opt.split_above) || !gf::finite(opt.merge_within) ||
        !(opt.displacement > 0 && opt.displacement < 1))
        throw Error("invalid Gaussian adaptation thresholds or displacement");
    auto& s = *impl_;
    auto& r = *s.rows;
    const auto d = device();
    const auto n = size();
    Array<int> count(d), partner(d), stats(d);
    count.ensure(n);
    stats.zero(3);
    if (opt.merge_within >= 0) partner.ensure(n);
    gf::run(d, gf::Classify{r.g.data(), r.masks.data(), opt.prune_below, opt.split_above,
                            count.data(), partner.data(), stats.data()}, n);
    if (partner.data()) {
        Array<int> head(d), next(d);
        head.zero(n);
        next.ensure(n);
        gf::Neighbours h{r.g.data(), r.masks.data(), count.data(), head.data(), next.data(),
                         partner.data(), unsigned(n), opt.merge_within};
        gf::run(d, gf::Insert{h}, n);
        gf::run(d, gf::Find{h}, n);
        gf::run(d, gf::Pairs{count.data(), partner.data(), stats.data()}, n);
    }
    int edits[3];
    stats.get(edits, 3);
    GaussianEdits result{std::size_t(edits[0]), std::size_t(edits[1]), std::size_t(edits[2])};
    if (!(result.pruned || result.split || result.merged)) return result;
    const auto m = n + result.split - result.pruned - result.merged;
    if (!m || (opt.max_components && m > opt.max_components))
        throw Error("Gaussian edit would empty the field or exceed the component cap");
    Array<int> index(d);
    index.ensure(n);
    gf::offsets(d, count.data(), index.data(), int(n));
    s.remap(count.data(), partner.data(), index.data(), m, opt.displacement);
    return result;
}

void GaussianField::Impl::remap(const int* count, const int* partner, const int* index,
                                std::size_t output_size, double displacement) {
    auto& r = *rows;
    auto dest = std::make_unique<gf::Rows>(device, output_size);
    error.zero(1);
    gf::run(device, gf::Edit{r.g.data(), r.masks.data(), count, partner, index, displacement,
                             dest->g.data(), dest->masks.data(), error.data()}, r.count);
    if (gf::scalar(error)) throw Error("Gaussian edit produced a singular or non-finite component");
    for (std::size_t j = 0; j < r.history.size(); ++j) {
        if (!r.history[j]) continue;
        auto& h = dest->history[j];
        h = std::make_unique<Array<gf::Moment>>(device);
        h->zero(output_size);
        gf::run(device, gf::Remap{count, partner, index, r.history[j]->data(), h->data()}, r.count);
    }
    rows = std::move(dest);
    revision = ++serial;
    dirty = true;
    fresh = 0;
}

double GaussianDetectorLoss::operator()(const GaussianPrediction& p) const {
    if (!(gf::finite(line) && line >= 0 && gf::finite(offset) && gf::finite(huber) && huber >= 0))
        throw Error("invalid detector loss line weight, offset or Huber threshold");
    if (p.scratch.empty()) throw Error("detector loss requires reduction scratch");
    gf::DetectorTerms op{p.prediction, p.target, p.weights, p.derivative, p.scratch.data(),
                         p.plan.pixels(), p.scratch.size(), p.plan.columns(), line, offset, huber};
    op.rows = int(p.plan.pixels() / p.plan.views() / op.cols);
    const auto add = [&](int dy, int dx, double scale) {
        if (dy < 0 || dy >= op.rows || (!dy && dx <= 0) || dx <= -op.cols || dx >= op.cols ||
            !gf::finite(scale) || scale < 0)
            throw Error("invalid detector lag or weight");
        if (!scale) return;
        if (op.count == op.capacity) throw Error("expected at most eight detector differences");
        op.vertical |= dy != 0;
        op.row_lag[op.count] = dy;
        op.lag[op.count] = dx;
        op.step[op.count] = std::size_t(std::ptrdiff_t(dy) * op.cols + dx);
        op.coefficient[op.count++] = scale;
    };
    for (const auto& [lag, scale] : differences) add(0, lag, scale);
    for (const auto& [dy, dx, scale] : differences_2d) add(dy, dx, scale);
    if (!line && !op.count) throw Error("expected at least one positive detector weight");
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (p.plan.device() == Device::CUDA) return gf::cuda::detector_loss(op);
#endif
    vc_tomography::cpu::each(op.lanes, op);
    return std::accumulate(p.scratch.begin(), p.scratch.end(), 0.);
}

struct GaussianDetectorResponse::Impl {
    Device device;
    GaussianDetectorLoss loss;
    std::unique_ptr<FourierFilter> filter;
    Array<float> prediction;

    Impl(Device d, const FourierFilterSpec& spec, GaussianDetectorLoss objective)
        : device(d), loss(std::move(objective)), filter(make_fourier_filter(d, spec)), prediction(d) {}
};

GaussianDetectorResponse::GaussianDetectorResponse(Device d, const FourierFilterSpec& spec, GaussianDetectorLoss loss) {
    if (spec.ndim != 2) throw Error("detector response requires a 2D filter");
    impl_ = std::make_shared<Impl>(d, spec, std::move(loss));
}

double GaussianDetectorResponse::operator()(const GaussianPrediction& p) const {
    auto& impl = *impl_;
    const auto& spec = impl.filter->spec();
    const auto n = p.plan.views();
    if (p.plan.device() != impl.device || n > INT_MAX || p.plan.columns() != spec.w ||
        p.plan.pixels() / n != std::size_t(spec.h) * spec.w)
        throw Error("detector response must match the projector device and window shape");
    impl.prediction.ensure(p.plan.pixels());
    impl.filter->apply(p.prediction, impl.prediction.data(), int(n));
    const auto cost = impl.loss({p.plan, impl.prediction.data(), p.target, p.weights, p.derivative, p.scratch});
    if (p.derivative) impl.filter->adjoint(p.derivative, p.derivative, int(n));
    return cost;
}

struct GaussianBatch::Impl : gauss::SampledScans {
    using gauss::SampledScans::SampledScans;
    Array<float> derivative{device};

    double evaluate(const float* predicted, float* gradient, const GaussianObjective& objective) {
        double value = 0;
        float* rhs = nullptr;
        if (!objective && predicted == prediction.data() && gradient) {
            // Keep the original one-buffer least-squares path for live fits.
            rhs = prediction.data();
            if (device == Device::CPU) vc_tomography::cpu::each(lanes, residual());
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            else gauss::cuda::run(residual(), lanes);
#endif
            value = gf::reduce(device, partial, lanes);
        } else {
            if (gradient) {
                derivative.ensure(pixels);
                rhs = derivative.data();
            }
            std::size_t i = 0;
            for (const auto& scan : scans) {
                const GaussianPrediction p{scan.plan, predicted+i, target.data()+i,
                    weight.data() ? weight.data()+i : nullptr, rhs ? rhs+i : nullptr, {partial.data(), lanes}};
                value += objective ? objective(p) : GaussianDetectorLoss{}(p);
                i += scan.plan.pixels();
            }
        }
        if (!std::isfinite(value)) throw Error("non-finite Gaussian objective");
        if (gradient) plan.adjoint(rhs, gradient);
        return value;
    }
};

struct GaussianProjection::Impl {
    std::shared_ptr<GaussianBatch::Impl> batch;
    Array<float> values;
    Impl(std::shared_ptr<GaussianBatch::Impl> b, const float* x) : batch(std::move(b)), values(batch->device) {
        values.ensure(batch->pixels);
        batch->plan.forward(x, values.data());
    }
};

Device GaussianProjection::device() const { return impl_->batch->device; }
const Grid& GaussianProjection::grid() const { return impl_->batch->grid; }
std::size_t GaussianProjection::bytes() const { return impl_->batch->pixels * sizeof(float); }
double GaussianProjection::score(const GaussianObjective& objective) const {
    return impl_->batch->evaluate(impl_->values.data(), nullptr, objective);
}
double GaussianProjection::adjoint_into(float* gradient, const GaussianObjective& objective) const {
    if (!gradient) throw Error("missing volume derivative output");
    return impl_->batch->evaluate(impl_->values.data(), gradient, objective);
}

GaussianBatch::GaussianBatch(std::span<const JointScan> scans) : impl_(std::make_shared<Impl>(scans)) {}
GaussianBatch::~GaussianBatch() = default;
Device GaussianBatch::device() const { return impl_->device; }
const Grid& GaussianBatch::grid() const { return impl_->grid; }

GaussianProjection GaussianBatch::project(GaussianField& field) {
    for (const auto& scan : impl_->scans) field.impl_->check(scan.plan);
    return project_volume(field.render());
}

GaussianProjection GaussianBatch::project_volume(const float* volume) {
    if (!volume) throw Error("missing projection volume");
    return GaussianProjection(std::make_shared<GaussianProjection::Impl>(impl_, volume));
}

double GaussianBatch::differentiate_volume_into(const float* volume, float* gradient, const GaussianObjective& objective) {
    if (!volume || !gradient) throw Error("missing volume input or derivative output");
    impl_->plan.forward(volume, impl_->prediction.data());
    return impl_->evaluate(impl_->prediction.data(), gradient, objective);
}

double GaussianBatch::differentiate(GaussianField& field, const GaussianObjective& objective, std::uint8_t groups) {
    gf::check_groups(groups);
    for (const auto& scan : impl_->scans) field.impl_->check(scan.plan);
    field.impl_->fresh = 0;
    field.render();
    auto* volume = field.workspace();
    const double value = differentiate_volume_into(volume, volume, objective);
    field.backward_volume(volume, groups);
    return value;
}

std::vector<double> GaussianBatch::optimize(GaussianField& field, const GaussianOptimizer& opt,
                                           std::span<const std::uint8_t> schedule, const GaussianObjective& objective) {
    const auto active = gf::check_optimizer(opt);
    if (schedule.empty()) throw Error("empty Gaussian schedule");
    for (auto groups : schedule) {
        gf::check_groups(groups);
        if (!(groups & active)) throw Error("no positive learning rates for a scheduled group");
    }
    std::vector<double> losses;
    losses.reserve(schedule.size());
    for (auto groups : schedule) {
        losses.push_back(differentiate(field, objective, groups & active));
        field.step(opt);
    }
    return losses;
}

}  // namespace vc_tomography::projection
