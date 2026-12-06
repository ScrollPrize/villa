#include "../../src/cpp/symmetric_eigen.hpp"
#include "../../src/cpp/transforms/cpu/structure_tensor.hpp"
#include "../../src/cpp/transforms/cpu/ridges.hpp"
#include "../../src/cpp/transforms/cpu/coherence_enhancing_diffusion.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vcr::transforms;

Sample make_sample_f32(const Shape& spatial, const std::vector<float>& vals) {
    Shape shape{1};
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    Array a(shape, 'f', 4);
    std::memcpy(a.data(), vals.data(), vals.size() * sizeof(float));
    Sample s;
    s["image"] = Field{std::move(a), Target{}, {}, {}};
    return s;
}

Sample make_sample_f64(const Shape& spatial, const std::vector<double>& vals) {
    Shape shape{1};
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    Array a(shape, 'f', 8);
    std::memcpy(a.data(), vals.data(), vals.size() * sizeof(double));
    Sample s;
    s["image"] = Field{std::move(a), Target{}, {}, {}};
    return s;
}

void check_eigen_3x3(const double a[9], double tol, const char* label) {
    double copy[9], vals[3], vecs[9], vals_only[3];
    std::memcpy(copy, a, sizeof(copy));
    vcr::math::symmetric_eigen(copy, 3, vals, vecs);
    std::memcpy(copy, a, sizeof(copy));
    vcr::math::symmetric_eigenvalues(copy, 3, vals_only);

    double frob = 0.0;
    for (int i = 0; i < 9; ++i) frob += a[i] * a[i];
    frob = std::sqrt(frob);
    const double scale = std::max(frob, 1.0);

    require(vals[0] <= vals[1] + 1e-15 * scale && vals[1] <= vals[2] + 1e-15 * scale,
            std::string("eigenvalue order: ") + label);
    for (int k = 0; k < 3; ++k) {
        require(std::fabs(vals[k] - vals_only[k]) <= tol * scale,
                std::string("eigenvalues vs eigen mismatch: ") + label);
        double norm2 = 0.0;
        int lead = 0;
        for (int r = 0; r < 3; ++r) {
            const double v = vecs[r * 3 + k];
            norm2 += v * v;
            if (std::fabs(v) > std::fabs(vecs[lead * 3 + k])) lead = r;
        }
        require(std::fabs(norm2 - 1.0) <= 1e-12, std::string("unit eigenvector: ") + label);
        require(vecs[lead * 3 + k] >= -1e-15, std::string("sign normalization: ") + label);
        for (int j = k + 1; j < 3; ++j) {
            double dot = 0.0;
            for (int r = 0; r < 3; ++r) dot += vecs[r * 3 + k] * vecs[r * 3 + j];
            require(std::fabs(dot) <= 1e-12, std::string("orthogonal eigenvectors: ") + label);
        }
        double res2 = 0.0;
        for (int r = 0; r < 3; ++r) {
            double av = 0.0;
            for (int c = 0; c < 3; ++c) av += a[r * 3 + c] * vecs[c * 3 + k];
            const double diff = av - vals[k] * vecs[r * 3 + k];
            res2 += diff * diff;
        }
        require(std::sqrt(res2) <= tol * scale, std::string("eigen residual: ") + label);
    }
}

void test_symmetric_eigen() {
    const double zero[9] = {};
    const double ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double neg_iso[9] = {-5, 0, 0, 0, -5, 0, 0, 0, -5};
    const double rank1[9] = {1, 2, -3, 2, 4, -6, -3, -6, 9};
    const double dbl_hi[9] = {5, 0, 0, 0, 5, 0, 0, 0, 1};
    const double dbl_lo[9] = {1, 0, 0, 0, 1, 0, 0, 0, 5};
    const double near_deg[9] = {1.0, 1e-12, 0.0, 1e-12, 1.0 + 1e-12, 0.0, 0.0, 0.0, 3.0};
    const double huge[9] = {2e150, -1e150, 0.5e150, -1e150, 3e150, 1e150, 0.5e150, 1e150, 4e150};
    const double tiny[9] = {2e-150, -1e-150, 0.5e-150, -1e-150, 3e-150, 1e-150, 0.5e-150, 1e-150, 4e-150};
    check_eigen_3x3(zero, 1e-12, "zero");
    check_eigen_3x3(ident, 1e-12, "identity");
    check_eigen_3x3(neg_iso, 1e-12, "neg_iso");
    check_eigen_3x3(rank1, 1e-12, "rank1");
    check_eigen_3x3(dbl_hi, 1e-12, "double_high");
    check_eigen_3x3(dbl_lo, 1e-12, "double_low");
    check_eigen_3x3(near_deg, 1e-11, "near_degenerate");
    check_eigen_3x3(huge, 1e-12, "huge_1e150");
    check_eigen_3x3(tiny, 1e-12, "tiny_1e-150");

    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u = [&]() -> double {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return double((rng >> 11) & ((1ULL << 53) - 1)) / double(1ULL << 53) * 2.0 - 1.0;
    };
    for (int k = 0; k < 512; ++k) {
        const double a00 = next_u(), a01 = next_u(), a02 = next_u();
        const double a11 = next_u(), a12 = next_u(), a22 = next_u();
        const double m[9] = {a00, a01, a02, a01, a11, a12, a02, a12, a22};
        check_eigen_3x3(m, 1e-12, "random_3x3");
    }

    // 2x2 double + 3x3 float + non-finite fallback safety
    {
        double m2[4] = {3.0, 2.0, 2.0, 6.0}, vals[2], vecs[4];
        vcr::math::symmetric_eigen(m2, 2, vals, vecs);
        require(std::fabs(vals[0] - 2.0) < 1e-12 && std::fabs(vals[1] - 7.0) < 1e-12, "2x2 eigenvalues");
        float mf[9] = {2.f, 1.f, 0.f, 1.f, 2.f, 0.f, 0.f, 0.f, 5.f}, vf[3], qf[9];
        vcr::math::symmetric_eigen(mf, 3, vf, qf);
        require(std::fabs(vf[0] - 1.f) < 1e-6f && std::fabs(vf[1] - 3.f) < 1e-6f && std::fabs(vf[2] - 5.f) < 1e-6f,
                "3x3 float eigenvalues");
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        // Verify NaN in every symmetric entry (finite diagonal + all-zero background) propagates NaN
        const int pairs3[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (int bg = 0; bg < 2; ++bg) {
            for (const auto& ij : pairs3) {
                double m3[9] = {bg ? 1.0 : 0.0, 0.0, 0.0, 0.0, bg ? 2.0 : 0.0, 0.0, 0.0, 0.0, bg ? 3.0 : 0.0};
                m3[ij[0] * 3 + ij[1]] = qnan;
                m3[ij[1] * 3 + ij[0]] = qnan;
                double m3_copy[9];
                for (int k = 0; k < 9; ++k) m3_copy[k] = m3[k];
                double nv[3], nq[9], ev_only[3];
                vcr::math::symmetric_eigen(m3, 3, nv, nq);
                vcr::math::symmetric_eigenvalues(m3_copy, 3, ev_only);
                require(std::isnan(nv[0]) || std::isnan(nv[1]) || std::isnan(nv[2]), "3x3 NaN propagates in symmetric_eigen");
                require(std::isnan(ev_only[0]) || std::isnan(ev_only[1]) || std::isnan(ev_only[2]), "3x3 NaN propagates in symmetric_eigenvalues");
            }
        }
        const int pairs2[3][2] = {{0, 0}, {0, 1}, {1, 1}};
        for (int bg = 0; bg < 2; ++bg) {
            for (const auto& ij : pairs2) {
                double m2n[4] = {bg ? 1.0 : 0.0, 0.0, 0.0, bg ? 2.0 : 0.0};
                m2n[ij[0] * 2 + ij[1]] = qnan;
                m2n[ij[1] * 2 + ij[0]] = qnan;
                double m2n_copy[4] = {m2n[0], m2n[1], m2n[2], m2n[3]};
                double nv2[2], nq2[4], ev2[2];
                vcr::math::symmetric_eigen(m2n, 2, nv2, nq2);
                vcr::math::symmetric_eigenvalues(m2n_copy, 2, ev2);
                require(std::isnan(nv2[0]) || std::isnan(nv2[1]), "2x2 NaN propagates in symmetric_eigen");
                require(std::isnan(ev2[0]) || std::isnan(ev2[1]), "2x2 NaN propagates in symmetric_eigenvalues");
            }
        }
    }
}

void test_structure_tensor() {
    Random rng(0);
    std::uint64_t state = 0x123456789ABCDEFULL;
    auto next_u = [&]() -> double {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return double((state >> 11) & ((1ULL << 53) - 1)) / double(1ULL << 53) * 2.0 - 1.0;
    };

    // 3D planar sheet normal, confidence, and at-point consistency
    {
        std::vector<float> vals(9 * 11 * 13);
        for (std::size_t z = 0; z < 9; ++z)
            for (std::size_t y = 0; y < 11; ++y)
                for (std::size_t x = 0; x < 13; ++x)
                    vals[(z * 11 + y) * 13 + x] = std::exp(-0.5f * float((int(z) - 4) * (int(z) - 4)));

        StructureTensor st;
        st.derivative = Derivative::Gaussian;
        st.sigma = 1.0; st.rho = 1.5; st.boundary = Boundary::Reflect;
        st.field = StructureField::Normal; st.output = "st_n"; st.confidence = "st_c";
        auto s = make_sample_f32({9, 11, 13}, vals);
        apply(st, s, sample(st, s, rng));
        const auto& normals = s.at("st_n").array;
        const auto& conf = s.at("st_c").array;
        const std::size_t mid = (3 * 11 + 5) * 13 + 6;
        const std::size_t vol = 9 * 11 * 13;
        const auto* np = static_cast<const float*>(normals.data());
        require(std::fabs(np[mid] - 1.0f) < 1e-5f && std::fabs(np[vol + mid]) < 1e-5f && std::fabs(np[2 * vol + mid]) < 1e-5f,
                "3D planar sheet normal aligns with z-axis");
        require(conf.get(mid) > 0.99, "3D planar sheet confidence near 1");

        StructureTensor st_at = st;
        st_at.field = StructureField::Components; st_at.confidence.clear(); st_at.output = "st_pt";
        st_at.at = {3.0, 5.0, 6.0};
        auto sat = make_sample_f32({9, 11, 13}, vals);
        apply(st_at, sat, sample(st_at, sat, rng));
        const auto& at_arr = sat.at("st_pt").array;
        require(at_arr.get(0) > 1e-4 && std::fabs(at_arr.get(4)) < 1e-10 && std::fabs(at_arr.get(8)) < 1e-10,
                "3D at-point structure tensor for z-sheet");
    }

    // Narrow at-point weights whose axis-sum product is subnormal stay finite
    {
        StructureTensor st;
        st.derivative = Derivative::Gaussian; st.boundary = Boundary::Nearest; st.output = "st_pt";
        std::vector<double> ramp(9 * 11);
        for (int y = 0; y < 9; ++y) for (int x = 0; x < 11; ++x) ramp[std::size_t(y * 11 + x)] = y + 2 * x;
        st.rho = 0.01155; st.at = {0.31, 0.31};
        auto s2 = make_sample_f64({9, 11}, ramp);
        apply(st, s2, sample(st, s2, rng));
        std::vector<double> plane(5 * 7 * 9);
        for (int z = 0; z < 5; ++z) for (int y = 0; y < 7; ++y) for (int x = 0; x < 9; ++x)
            plane[std::size_t((z * 7 + y) * 9 + x)] = 3 * z + y + 2 * x;
        st.rho = 0.01415; st.at = {0.31, 0.31, 0.31};
        auto s3 = make_sample_f64({5, 7, 9}, plane);
        apply(st, s3, sample(st, s3, rng));
        for (const Sample* s : {&s2, &s3}) {
            const auto& out = s->at("st_pt").array;
            for (std::size_t i = 0; i < out.size(); ++i) require(std::isfinite(out.get(i)), "narrow at-point ST finite");
        }
    }

    // 3D backward pass finite-difference check in float64 across non-cubic shape
    {
        std::vector<double> vals(4 * 5 * 6);
        for (auto& v : vals) v = next_u();
        std::vector<double> cot_v(6 * 4 * 5 * 6);
        for (auto& v : cot_v) v = next_u();

        StructureTensor st;
        st.derivative = Derivative::Pavel; st.sigma = 0.6; st.rho = 0.8;
        st.scale = 0.375; st.boundary = Boundary::Zero; st.output = "comp";
        Array cot({6, 4, 5, 6}, 'f', 8);
        std::memcpy(cot.data(), cot_v.data(), cot_v.size() * sizeof(double));
        auto sb = make_sample_f64({4, 5, 6}, vals);
        sb["cot"] = Field{std::move(cot), Target{}, {}, {}};
        StructureTensor st_bwd = st;
        st_bwd.gradient = "cot"; st_bwd.output = "grad";
        apply(st_bwd, sb, sample(st_bwd, sb, rng));
        const auto* grad = static_cast<const double*>(sb.at("grad").array.data());

        auto loss_of = [&](const std::vector<double>& in) {
            auto tmp = make_sample_f64({4, 5, 6}, in);
            apply(st, tmp, sample(st, tmp, rng));
            const auto* out = static_cast<const double*>(tmp.at("comp").array.data());
            double total = 0.0;
            for (std::size_t i = 0; i < cot_v.size(); ++i) total += out[i] * cot_v[i];
            return total;
        };
        const double eps = 1e-6;
        for (std::size_t probe : {std::size_t(0), std::size_t(37), std::size_t(73), std::size_t(119)}) {
            auto vp = vals, vm = vals;
            vp[probe] += eps; vm[probe] -= eps;
            const double fd = (loss_of(vp) - loss_of(vm)) / (2.0 * eps);
            require(std::fabs(grad[probe] - fd) < 1e-7 * (1.0 + std::fabs(fd)), "3D structure_backward finite-diff");
        }
    }

    // Derived filters retain double accumulation under large float32 cancellation
    {
        std::vector<float> vals(9);
        for (int i = 0; i < 9; ++i) vals[std::size_t(i)] = 16777216.f + 2.f * float(i);
        StructureTensor st;
        st.derivative = Derivative::Pavel; st.sigma = 0.0; st.rho = 0.0;
        st.boundary = Boundary::Nearest; st.output = "st";
        auto s = make_sample_f32({1, 1, 9}, vals);
        apply(st, s, sample(st, s, rng));
        require(std::fabs(s.at("st").array.get(5 * 9 + 4) - 4.0) < 1e-5,
                "3D structure tensor retains double accumulation");
    }

    // All four boundary modes and 2D normal/tangent/backward run cleanly without NaN
    {
        std::vector<float> v2(11 * 13);
        for (auto& x : v2) x = float(next_u());
        for (Boundary b : {Boundary::Zero, Boundary::Reflect, Boundary::Nearest, Boundary::Mirror}) {
            StructureTensor st;
            st.derivative = Derivative::Gaussian; st.sigma = 0.8; st.rho = 1.2; st.boundary = b;
            st.field = StructureField::Tangent; st.components = "yx"; st.output = "st"; st.confidence = "cf";
            auto s = make_sample_f32({11, 13}, v2);
            apply(st, s, sample(st, s, rng));
            const auto& out = s.at("st").array;
            for (std::size_t i = 0; i < out.size(); ++i) require(std::isfinite(out.get(i)), "2D ST finite");
        }
    }
}

void test_ridges() {
    Random rng(0);
    // 3D bright planar sheet crest responds > 0.5; inverted dark sheet responds 0
    std::vector<float> bright(9 * 9 * 9), dark(9 * 9 * 9);
    for (std::size_t z = 0; z < 9; ++z)
        for (std::size_t y = 0; y < 9; ++y)
            for (std::size_t x = 0; x < 9; ++x) {
                const float v = std::exp(-0.5f * float((int(z) - 4) * (int(z) - 4)) / 2.0f);
                bright[(z * 9 + y) * 9 + x] = v;
                dark[(z * 9 + y) * 9 + x] = 1.0f - v;
            }
    Ridges ridges;
    auto sb = make_sample_f32({9, 9, 9}, bright);
    apply(ridges, sb, sample(ridges, sb, rng));
    require(sb.at("image").array.get((4 * 9 + 4) * 9 + 4) > 0.5, "3D ridges detects bright sheet crest");

    auto sd = make_sample_f32({9, 9, 9}, dark);
    apply(ridges, sd, sample(ridges, sd, rng));
    require(sd.at("image").array.get((4 * 9 + 4) * 9 + 4) == 0.0, "3D ridges suppresses dark sheet trough");

    // Minimum 3x3x3 and 3x3 shapes on constant data
    auto smin3 = make_sample_f32({3, 3, 3}, std::vector<float>(27, 1.5f));
    apply(ridges, smin3, sample(ridges, smin3, rng));
    for (std::size_t i = 0; i < 27; ++i) require(smin3.at("image").array.get(i) == 0.0, "3D ridges zero on constant");

    auto smin2 = make_sample_f64({3, 3}, std::vector<double>(9, 1.5));
    apply(ridges, smin2, sample(ridges, smin2, rng));
    for (std::size_t i = 0; i < 9; ++i) require(smin2.at("image").array.get(i) == 0.0, "2D ridges zero on constant");
}

void test_ced() {
    Random rng(0);
    std::uint64_t state = 0xCAFEBABE12345678ULL;
    auto next_u = [&]() -> double {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return double((state >> 11) & ((1ULL << 53) - 1)) / double(1ULL << 53) * 2.0 - 1.0;
    };

    // Tiny shapes, exponents 1/2/3, mass conservation, L2 dissipation (float32 & float64)
    for (const Shape& sp : {Shape{1, 1}, Shape{7, 9}, Shape{1, 4, 6}, Shape{5, 7, 9}}) {
        const std::size_t n = product(sp);
        std::vector<double> vd(n);
        std::vector<float> vf(n);
        double mass0 = 0.0, norm0 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            vd[i] = next_u();
            vf[i] = float(vd[i]);
            mass0 += vd[i];
            norm0 += vd[i] * vd[i];
        }
        for (double ex : {1.0, 2.0, 3.0}) {
            CoherenceEnhancingDiffusion ced;
            ced.sigma = 0.7; ced.rho = 1.1; ced.lambda = 0.01; ced.exponent = ex; ced.num_steps = 2;
            auto s64 = make_sample_f64(sp, vd);
            apply(ced, s64, sample(ced, s64, rng));
            const auto& r64 = s64.at("image").array;
            double mass1 = 0.0, norm1 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double v = r64.get(i);
                require(std::isfinite(v), "CED f64 finite");
                mass1 += v; norm1 += v * v;
            }
            require(std::fabs(mass1 - mass0) <= 1e-11 * double(n), "CED f64 conserves mass");
            require(std::sqrt(norm1) <= std::sqrt(norm0) + 1e-11, "CED f64 dissipates energy");

            auto s32 = make_sample_f32(sp, vf);
            apply(ced, s32, sample(ced, s32, rng));
            const auto& r32 = s32.at("image").array;
            for (std::size_t i = 0; i < n; ++i)
                require(std::fabs(r32.get(i) - r64.get(i)) < 3e-5, "CED f32 matches f64");
        }
    }

    // Constant volume exact preservation and alpha=1 exact heat step
    {
        std::vector<float> cst(5 * 7 * 9, 2.5f);
        CoherenceEnhancingDiffusion ced; ced.num_steps = 3;
        auto s = make_sample_f32({5, 7, 9}, cst);
        apply(ced, s, sample(ced, s, rng));
        require(std::memcmp(cst.data(), s.at("image").array.data(), cst.size() * sizeof(float)) == 0,
                "CED preserves constant volume bit-identically");

        std::vector<float> ramp(3 * 4);
        for (std::size_t i = 0; i < 12; ++i) ramp[i] = float(i + 1);
        CoherenceEnhancingDiffusion iso; iso.alpha = 1.0; iso.step_size = 0.1; iso.num_steps = 1;
        auto si = make_sample_f32({3, 4}, ramp);
        apply(iso, si, sample(iso, si, rng));
        require(std::fabs(si.at("image").array.get(0) - 1.5) < 1e-6, "CED alpha=1 no-flux heat equation");
    }
}

} // namespace

int main() {
    try {
        test_symmetric_eigen();
        test_structure_tensor();
        test_ridges();
        test_ced();
        std::cout << "Symmetric eigen and derived filter tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
