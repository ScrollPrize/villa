#include "vc_tomography/calibration/transfer.hpp"
#include "calibration/ceres_support.hpp"
#include "calibration/model_math.hpp"
#include <array>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>

namespace vc_tomography::calibration {
namespace {
template <class T> T gain(const T* p, double frequency) {
    using std::exp;
    const T k2 = T(std::pow(2*M_PI*frequency,2));
    return (T(1)+p[0]*k2)*(p[1]*exp(-T(.5)*p[2]*p[2]*k2)+(T(1)-p[1])*exp(-T(.5)*p[3]*p[3]*k2));
}
struct FilmResidual {
    double frequency, observed;
    template <class T> bool operator()(const T* p,T* residual) const {
        using std::log;
        const T predicted = gain(p,frequency);
        if (!(predicted > T(0))) return false;
        residual[0] = T(std::log(observed))-log(predicted);
        return true;
    }
};
struct SmearResidual {
    double frequency, observed;
    template <class T> bool operator()(const T* p,T* residual) const {
        residual[0] = T(observed)-fitting::sinc_pi(p[0]*T(frequency));
        return true;
    }
};
struct PhaseResidual {
    double u, v, re, im, scale;
    template <class T> bool operator()(const T* p, T* residual) const {
        using std::atan2;
        T x(0), y(0);
        fitting::add_column_lobe(u, v, T(1), p[0], T(0), T(0), x, y);
        for (int j : {1, 5})
            fitting::add_column_lobe(u, v, p[j], p[j+1], p[j+2], p[j+3], x, y);
        // Opposing views see H and conj(H), respectively. Model H squared
        // directly to avoid a discontinuous half-angle unwrap.
        const T a = x*x - y*y, b = T(2)*x*y, floor = T(1.e-10)*(T(1) + p[1] + p[5]);
        if (!(x*x + y*y > floor*floor)) return false;
        residual[0] = T(scale)*atan2(T(im)*a - T(re)*b, T(re)*a + T(im)*b);
        return true;
    }
};
template <class Residual, int N>
TransferFit solve_curve(const std::vector<Residual>& data, std::array<double,N> initial,
                        const std::array<double,N>& lower, const std::array<double,N>& upper, const SolveOptions& options) {
    fitting::validate(options);
    ceres::Problem problem;
    ceres::LossFunction* loss = options.huber > 0 ? new ceres::HuberLoss(options.huber) : nullptr;
    for (const auto& r : data)
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Residual,1,N>(new Residual(r)),loss,initial.data());
    for (int i = 0; i < N; ++i) {
        problem.SetParameterLowerBound(initial.data(),i,lower[i]);
        problem.SetParameterUpperBound(initial.data(),i,upper[i]);
    }
    ceres::Solver::Summary summary;
    ceres::Solve(fitting::options(N,options),&problem,&summary);
    TransferFit out;
    static_cast<FitSummary&>(out) = fitting::summary(summary);
    out.x.assign(initial.begin(),initial.end());
    out.residual.resize(data.size());
    double ss = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!data[i](initial.data(),&out.residual[i])) out.usable = false;
        ss += out.residual[i]*out.residual[i];
    }
    out.rms = std::sqrt(ss/data.size());
    return out;
}
template <class Residual, int N>
TransferFit fit_curve(const std::vector<double>& frequency,const std::vector<double>& data,
                      std::array<double,N> initial,const std::array<double,N>& lower,const std::array<double,N>& upper,
                      const SolveOptions& options) {
    if (frequency.size() != data.size() || frequency.size() < N) throw Error("transfer fit: insufficient observations or mismatched sizes");
    std::set<double> distinct;
    std::vector<Residual> samples;
    samples.reserve(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(frequency[i]) || frequency[i] < 0 || !std::isfinite(data[i])) throw Error("transfer fit: invalid observation");
        if (frequency[i] > 0) distinct.insert(frequency[i]);
        samples.push_back({frequency[i],data[i]});
    }
    if (distinct.size() < N) throw Error("transfer fit: insufficient distinct positive frequencies");
    return solve_curve<Residual,N>(samples, initial, lower, upper, options);
}

// Check the actual phase Jacobian. A spectrum confined to the horizontal axis,
// for example, cannot identify either vertical spread.
void check_phase_rank(const std::vector<PhaseResidual>& rows, const double* parameters, double rcond) {
    constexpr int n = 9;
    ceres::Jet<double, n> p[n], residual;
    for (int j = 0; j < n; ++j) p[j] = ceres::Jet<double, n>(parameters[j], j);
    Eigen::MatrixXd J(rows.size(), n);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i](p, &residual) || !residual.v.allFinite()) throw Error("column_phase: invalid phase derivative");
        J.row(i) = residual.v.transpose();
    }
    for (int j = 0; j < n; ++j) J.col(j).normalize();
    if (fitting::design_rank(J.sparseView(), rcond) < n) throw Error("column_phase: rank deficient phase fit");
}
}

ColumnPhaseFit fit_column_phase(const std::vector<OpposedBin>& bins, const ColumnPhaseParameters& start,
                                const ColumnPhaseParameters& lower, const ColumnPhaseParameters& upper,
                                const SolveOptions& options) {
    fitting::validate(options);
    if (bins.size() < start.size()) throw Error("column_phase: insufficient frequency bins");
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) ||
            !(lower[i] < upper[i] && lower[i] <= start[i] && start[i] <= upper[i]) ||
            (i != 0 && i != 2 && i != 6 && lower[i] <= 0))
            throw Error("column_phase: invalid bounds or initial value");
    }
    std::vector<PhaseResidual> rows;
    rows.reserve(bins.size());
    double sum = 0;
    for (const auto& [u, v, re, im, a, b] : bins) {
        const double c = std::hypot(re, im);
        if (!(u > 0 && u < .5 && std::abs(v) <= .5 && a > 0 && b > 0 && c > 0))
            throw Error("column_phase: invalid frequency or spectral power");
        const double coherence = c / (std::sqrt(a) * std::sqrt(b));
        const double weight = coherence * c;
        sum += weight;
        if (!(coherence <= 1 + 1.e-6 && weight > 0 && std::isfinite(sum)))
            throw Error("column_phase: invalid cross spectrum");
        rows.push_back({u, v, re / c, im / c, weight});
    }
    for (auto& r : rows) r.scale = std::sqrt((r.scale / sum) * rows.size());
    check_phase_rank(rows, start.data(), options.rcond);
    ColumnPhaseFit out;
    static_cast<TransferFit&>(out) = solve_curve<PhaseResidual,9>(rows, start, lower, upper, options);
    if (out.usable) {
        check_phase_rank(rows, out.x.data(), options.rcond);
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text << std::setprecision(std::numeric_limits<double>::max_digits10) << "1:" << out.x[0] << ":0:0";
        for (int j : {1, 5})
            text << '/' << out.x[j] << ':' << out.x[j+1] << ':' << out.x[j+2] << ':' << out.x[j+3];
        out.column_phase = text.str();
    }
    return out;
}
TransferFit fit_transfer(const std::vector<double>& frequency,const std::vector<double>& observed,const SolveOptions& options) {
    for (double y : observed) if (!(y > 0)) throw Error("transfer fit: logarithmic gains must be positive");
    return fit_curve<FilmResidual,4>(frequency,observed,{18.,.5,.9,1.9},{1.,0.,.2,.2},{100.,1.,4.,6.},options);
}
TransferFit fit_smear(const std::vector<double>& frequency,const std::vector<double>& ratio,const SolveOptions& options) {
    return fit_curve<SmearResidual,1>(frequency,ratio,{1.},{0.},{2.},options);
}
std::vector<double> transfer_model(const std::vector<double>& p,const std::vector<double>& frequency) {
    if (p.size() != 4) throw Error("transfer_model: four parameters required");
    for (double v : p) if (!std::isfinite(v)) throw Error("transfer_model: nonfinite parameter");
    std::vector<double> values;
    values.reserve(frequency.size());
    for (double f : frequency) {
        if (!std::isfinite(f) || f < 0) throw Error("transfer_model: invalid frequency");
        values.push_back(gain(p.data(),f));
    }
    return values;
}
}
