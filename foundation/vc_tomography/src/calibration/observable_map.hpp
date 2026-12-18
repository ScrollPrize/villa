#pragma once

#include <ceres/manifold.h>
#include <Eigen/Dense>
#include "calibration/lens_terms.hpp"
#include "vc_tomography/calibration/geometry_calibration.hpp"

namespace vc_tomography::calibration::geometry_calibration::observable {

// Columns of U span a linear subspace in the full Eu, Ev coefficient vector. Ceres still
// evaluates the original polynomial and the original robust residual in detector pixels.
class Subspace final : public ceres::Manifold {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using V = Eigen::VectorXd;
    Matrix u;
public:
    explicit Subspace(const Eigen::MatrixXd& basis) : u(basis) {}
    int AmbientSize() const override { return static_cast<int>(u.rows()); }
    int TangentSize() const override { return static_cast<int>(u.cols()); }
    bool Plus(const double* x, const double* delta, double* y) const override {
        Eigen::Map<V>(y, u.rows()) = Eigen::Map<const V>(x, u.rows()) + u * Eigen::Map<const V>(delta, u.cols());
        return true;
    }
    bool Minus(const double* y, const double* x, double* delta) const override {
        Eigen::Map<V>(delta, u.cols()) = u.transpose() * (Eigen::Map<const V>(y, u.rows()) - Eigen::Map<const V>(x, u.rows()));
        return true;
    }
    bool PlusJacobian(const double*, double* j) const override {
        Eigen::Map<Matrix>(j, u.rows(), u.cols()) = u;
        return true;
    }
    bool MinusJacobian(const double*, double* j) const override {
        Eigen::Map<Matrix>(j, u.cols(), u.rows()) = u.transpose();
        return true;
    }
};

// Independent unit coefficient vectors in the normalized detector coordinates. One
// horizontal decentering coefficient changes three entries together. The linear scale
// and shear are gauges. Exclude the horizontal y^3 and x^3 y terms as in the prototype.
inline Eigen::MatrixXd decentering(const geometry::Map& m) {
    const int n = static_cast<int>(m.i.size());
    Eigen::MatrixXd u = Eigen::MatrixXd::Zero(2*n, 2*n);
    const auto terms = lens::decenter_x(m.vs / m.cs);
    int cols = 1;
    for (int k = 0; k < n; ++k) {
        const int i = m.i[k], j = m.j[k];
        if (i == 1 && j == 0) continue;
        bool tied[2]{};
        for (const auto& t : terms) {
            if (t.i != i || t.j != j) continue;
            u((t.vertical ? n : 0) + k, 0) = t.coefficient;
            tied[t.vertical] = true;
        }
        if (!tied[0] && !(i == 0 && j == 3) && !(i == 3 && j == 1)) u(k, cols++) = 1;
        if (!tied[1]) u(n+k, cols++) = 1;
    }
    u.col(0).normalize();
    return u.leftCols(cols);
}

// Integrated squared second derivatives of both displacements, in detector pixels.
// Each matrix entry is an exact integral of a monomial over the normalized frame.
inline Eigen::MatrixXd bending(const geometry::Map& m) {
    const int n = static_cast<int>(m.i.size());
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(2*n, 2*n);
    const auto moment = [](int degree) { return degree % 2 ? 0.0 : 1.0/(1+degree); };
    const auto falling = [](int i, int d) { return d == 0 ? 1 : d == 1 ? i : i*(i-1); };
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int dx = 0; dx <= 2; ++dx) {
                const int dy = 2 - dx;
                if (std::min(m.i[a], m.i[b]) < dx || std::min(m.j[a], m.j[b]) < dy) continue;
                const auto derivative = [&](int t) { return falling(m.i[t], dx) * falling(m.j[t], dy); };
                k(a,b) += (dx == 1 ? 2 : 1) * derivative(a) * derivative(b) * std::pow(m.cs/m.vs, 2*dy)
                          * moment(m.i[a] + m.i[b] - 2*dx) * moment(m.j[a] + m.j[b] - 2*dy);
            }
        }
    }
    k.bottomRightCorner(n,n) = k.topLeftCorner(n,n);
    return k;
}

struct Modes {
    Eigen::MatrixXd basis;
    std::vector<double> spectrum;
    double perturbation = 0;
    // Project away all free motion parameters first. The nominal design uses the
    // detector columns before registration. A shift measured by registration must
    // not by itself supply the leverage to measure a new distortion coefficient.
    void compute(const geometry::Map& m, const Eigen::MatrixXd& motion, const Eigen::MatrixXd& nominal,
                 const Eigen::MatrixXd& measured, double rcond) {
        const Eigen::MatrixXd u = decentering(m);
        Eigen::MatrixXd a = nominal * u;
        Eigen::MatrixXd delta = (measured - nominal) * u;
        if (motion.cols()) {
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(motion);
            qr.setThreshold(rcond);
            a -= (motion * qr.solve(a)).eval();
            delta -= (motion * qr.solve(delta)).eval();
        }
        if (a.rows() < a.cols() || !a.allFinite() || !delta.allFinite()) throw Error("observable map: insufficient or invalid measurements");
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeThinV);
        const auto& sigma = svd.singularValues();
        spectrum.assign(sigma.data(), sigma.data() + sigma.size());
        // Singular values can change by at most ||delta||_2 under the observed
        // perturbation. Retain those separated from zero by more than this bound.
        perturbation = Eigen::JacobiSVD<Eigen::MatrixXd>(delta).singularValues()[0];
        const int rank = (sigma.array() > std::max(perturbation, rcond * nominal.norm())).count();
        basis = u * svd.matrixV().leftCols(rank);
        if (rank > 0 && rank < u.cols()) {
            // Of the maps with the same retained coordinates, choose the smoothest.
            const Eigen::MatrixXd null = u * svd.matrixV().rightCols(u.cols() - rank);
            const Eigen::MatrixXd nk = null.transpose() * bending(m);
            const Eigen::MatrixXd correction = (nk * null).ldlt().solve(nk * basis);
            basis -= null * correction;
            basis = basis.householderQr().householderQ() * Eigen::MatrixXd::Identity(u.rows(), rank);
        }
    }
};

}  // namespace vc_tomography::calibration::geometry_calibration::observable
