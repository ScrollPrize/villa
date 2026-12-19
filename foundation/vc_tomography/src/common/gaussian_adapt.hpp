#pragma once

#include "common/gaussian_field.hpp"

namespace vc_tomography::projection::kernel::gauss::field {

HR_HD double mass(const Gaussian& a) { return a.v[0]*a.v[4]*a.v[6]*a.v[9]; }

HR_HD Vector column(const Gaussian& a, int j) {
    if (j == 0) return {a.v[4], a.v[5], a.v[7]};
    if (j == 1) return {0, a.v[6], a.v[8]};
    return {0, 0, a.v[9]};
}

HR_HD int longest(const Gaussian& g) {
    int j = 0;
    for (int k = 1; k < 3; ++k)
        if (column(g, k).norm2() > column(g, j).norm2()) j = k;
    return j;
}

// Displace two equal-mass children along one column of L. Scaling the
// same column by sqrt(1-d^2) preserves the parent's second moment.
HR_HD Gaussian child(Gaussian a, double d) {
    const int axis = longest(a);
    const auto delta = column(a, axis)*d;
    const double scale = ::sqrt(1-d*d);
    a.v[0] /= 2*scale;
    a.v[1] += delta.x;
    a.v[2] += delta.y;
    a.v[3] += delta.z;
    for (int row = axis; row < 3; ++row) a.v[4+row*(row+1)/2+axis] *= scale;
    return a;
}

HR_HD double cov(const Gaussian& a, int j, int k) {
    const auto* l = a.v+4;
    double sum = 0;
    for (int i = 0; i <= k; ++i) sum += l[j*(j+1)/2+i]*l[k*(k+1)/2+i];
    return sum;
}

// Cholesky factor of the within-component covariance plus the
// between-centre covariance. Use only pairs with matching mass signs.
HR_HD Gaussian merge(const Gaussian& a, const Gaussian& b) {
    const double ma = mass(a), mb = mass(b), total = ma + mb;
    const double u = ma/total, v = mb/total;
    Gaussian out{};
    auto* l = out.v + 4;
    for (int j = 0; j < 3; ++j) {
        const double delta = b.v[1+j] - a.v[1+j];
        out.v[1+j] = a.v[1+j] + v*delta;
        for (int k = 0; k <= j; ++k) {
            double c = u*cov(a,j,k) + v*cov(b,j,k) + u*v*delta*(b.v[1+k]-a.v[1+k]);
            for (int i = 0; i < k; ++i) c -= l[j*(j+1)/2+i]*l[k*(k+1)/2+i];
            l[j*(j+1)/2+k] = k == j ? ::sqrt(c) : c/l[k*(k+1)/2+k];
        }
    }
    out.v[0] = total/(l[0]*l[2]*l[5]);
    return out;
}

HR_HD void increment(int* n) {
#if defined(__CUDA_ARCH__)
    atomicAdd(n, 1);
#else
#if defined(_OPENMP)
#pragma omp atomic update
#endif
    ++*n;
#endif
}

// A collision can add candidates, never remove one. Select by squared
// distance then input row, independent of hash insertion order.
struct Neighbours {
    const Gaussian* g;
    const std::uint8_t* mask;
    const int* count;
    int* head;
    int* next;
    int* partner;
    unsigned n;
    double distance;
    HR_HD int cell(double x) const {
        return int(::fmax(-2147483646., ::fmin(2147483646., ::floor(x/(distance > 0 ? distance : 1.)))));
    }
    HR_HD unsigned bucket(int x, int y, int z) const {
        return (unsigned(x)*73856093u ^ unsigned(y)*19349663u ^ unsigned(z)*83492791u) % n;
    }
    HR_HD bool eligible(std::size_t i) const {
        return mask[i] == GaussianAll && count[i] == 1 && g[i].v[0] != 0;
    }
};
struct Insert {
    Neighbours h;
    HR_HD void operator()(std::size_t i) const {
        if (!h.eligible(i)) return;
        const auto a = vec(h.g[i].v + 1);
        const auto k = h.bucket(h.cell(a.x), h.cell(a.y), h.cell(a.z));
#if defined(__CUDA_ARCH__)
        h.next[i] = atomicExch(h.head+k, int(i)+1);
#else
#if defined(_OPENMP)
#pragma omp atomic capture
#endif
        { h.next[i] = h.head[k]; h.head[k] = int(i)+1; }
#endif
    }
};
struct Find {
    Neighbours h;
    HR_HD void operator()(std::size_t i) const {
        if (!h.eligible(i)) return;
        const auto a = vec(h.g[i].v + 1);
        double best = h.distance*h.distance;
        int partner = -1;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto k = h.bucket(h.cell(a.x)+x, h.cell(a.y)+y, h.cell(a.z)+z);
                    for (int j = h.head[k]-1; j >= 0; j = h.next[j]-1) {
                        if (j == int(i) || (h.g[i].v[0] > 0) != (h.g[j].v[0] > 0)) continue;
                        const double r = (vec(h.g[j].v + 1) - a).norm2();
                        if (r < best || (r == best && (partner < 0 || j < partner))) {
                            best = r;
                            partner = j;
                        }
                    }
                }
        h.partner[i] = partner;
    }
};

struct KeepActive {
    const std::uint8_t* masks;
    int* count;
    HR_HD void operator()(std::size_t i) const { count[i] = masks[i] != 0; }
};

struct Classify {
    const Gaussian* g;
    const std::uint8_t* masks;
    double prune, split;
    int *count, *partner, *stats;
    HR_HD void operator()(std::size_t i) const {
        int n = 1;
        if (masks[i] == GaussianAll) {
            if (::fabs(g[i].v[0]) < prune) n = 0;
            else if (split >= 0 && column(g[i], longest(g[i])).norm2() > split*split) n = 2;
        }
        if (n != 1) increment(stats+n/2);
        count[i] = n;
        if (partner) partner[i] = -1;
    }
};
struct Pairs {
    int* count;
    const int* partner;
    int* stats;
    HR_HD void operator()(std::size_t i) const {
        const int j = partner[i];
        if (j >= 0 && partner[j] == int(i) && j < int(i)) {
            count[i] = 0;
            increment(stats+2);
        }
    }
};

struct Edit {
    const Gaussian* g;
    const std::uint8_t* masks;
    const int *count, *partner, *index;
    double displacement;
    Gaussian* out;
    std::uint8_t* new_masks;
    int* error;
    HR_HD void operator()(std::size_t i) const {
        if (!count[i]) return;
        int k = index[i];
        const int j = partner ? partner[i] : -1;
        new_masks[k] = masks[i];
        if (count[i] == 2) {
            out[k] = child(g[i], -displacement);
            out[k+1] = child(g[i], displacement);
            new_masks[k+1] = masks[i];
            if (!valid(out[k+1])) fail(error);
        } else if (j >= 0 && partner[j] == int(i)) out[k] = merge(g[i], g[j]);
        else out[k] = g[i];
        if (!valid(out[k])) fail(error);
    }
};
struct Remap {
    const int *count, *partner, *index;
    const Moment* old;
    Moment* out;
    HR_HD void operator()(std::size_t i) const {
        if (count[i] != 1) return;
        const int j = partner ? partner[i] : -1;
        if (j < 0 || partner[j] != int(i)) out[index[i]] = old[i];
    }
};

}  // namespace vc_tomography::projection::kernel::gauss::field
