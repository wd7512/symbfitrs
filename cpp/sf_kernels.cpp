#include "sf_kernels.hpp"
#include "sf_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#define SF_INLINE static inline __attribute__((always_inline))

namespace sfk {
namespace {

typedef double v8 __attribute__((vector_size(64)));

// Vectors are passed by reference so no function has an ISA-dependent ABI.
SF_INLINE void load(v8 &v, const double *p) { std::memcpy(&v, p, sizeof(v8)); }
SF_INLINE void store(double *p, const v8 &v) { std::memcpy(p, &v, sizeof(v8)); }
SF_INLINE double hsum(const v8 &v) {
    return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
}

SF_INLINE double dot_impl(int m, const double *x, const double *y) {
    v8 s0 = {}, s1 = {}, a, b;
    int i = 0;
    for (; i + 16 <= m; i += 16) {
        load(a, x + i), load(b, y + i), s0 += a * b;
        load(a, x + i + 8), load(b, y + i + 8), s1 += a * b;
    }
    if (i + 8 <= m) {
        load(a, x + i), load(b, y + i), s0 += a * b;
        i += 8;
    }
    s0 += s1;
    double s = hsum(s0);
    for (; i < m; ++i) s += x[i] * y[i];
    return s;
}

// out[k] = dot(a + k * lda, x) for k in 0..3, loading x once.
SF_INLINE void dot4_impl(int m, const double *a, int lda, const double *x, double *out) {
    const double *a0 = a, *a1 = a + lda, *a2 = a + 2 * (long)lda, *a3 = a + 3 * (long)lda;
    v8 s0 = {}, s1 = {}, s2 = {}, s3 = {}, v, c;
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        load(v, x + i);
        load(c, a0 + i), s0 += c * v;
        load(c, a1 + i), s1 += c * v;
        load(c, a2 + i), s2 += c * v;
        load(c, a3 + i), s3 += c * v;
    }
    double r0 = hsum(s0), r1 = hsum(s1), r2 = hsum(s2), r3 = hsum(s3);
    for (; i < m; ++i) {
        r0 += a0[i] * x[i];
        r1 += a1[i] * x[i];
        r2 += a2[i] * x[i];
        r3 += a3[i] * x[i];
    }
    out[0] = r0, out[1] = r1, out[2] = r2, out[3] = r3;
}

SF_INLINE void axpy_impl(int m, double alpha, const double *x, double *y) {
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        v8 a, b;
        load(a, x + i), load(b, y + i);
        b += alpha * a;
        store(y + i, b);
    }
    for (; i < m; ++i) y[i] += alpha * x[i];
}

// y += sum of f[k] * a[:, k] for k in 0..3.
SF_INLINE void axpy4_impl(int m, const double *f, const double *a, int lda, double *y) {
    const double *a0 = a, *a1 = a + lda, *a2 = a + 2 * (long)lda, *a3 = a + 3 * (long)lda;
    const double f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        v8 c0, c1, c2, c3, b;
        load(c0, a0 + i), load(c1, a1 + i), load(c2, a2 + i), load(c3, a3 + i), load(b, y + i);
        b += (f0 * c0 + f1 * c1) + (f2 * c2 + f3 * c3);
        store(y + i, b);
    }
    for (; i < m; ++i) y[i] += (f0 * a0[i] + f1 * a1[i]) + (f2 * a2[i] + f3 * a3[i]);
}

SF_INLINE void gemv_t_impl(int m, int n, const double *a, int lda, const double *x, double *out) {
    int j = 0;
    for (; j + 4 <= n; j += 4) dot4_impl(m, a + (long)j * lda, lda, x, out + j);
    for (; j < n; ++j) out[j] = dot_impl(m, a + (long)j * lda, x);
}

SF_INLINE void rotate_impl(int m, double c, double s, double *p, double *q) {
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        v8 a, b;
        load(a, p + i), load(b, q + i);
        v8 np = c * a - s * b;
        v8 nq = s * a + c * b;
        store(p + i, np), store(q + i, nq);
    }
    for (; i < m; ++i) {
        double a = p[i], b = q[i];
        p[i] = c * a - s * b;
        q[i] = s * a + c * b;
    }
}

}  // namespace

SF_CLONES double dot(int m, const double *x, const double *y) { return dot_impl(m, x, y); }

SF_CLONES void axpy(int m, double alpha, const double *x, double *y) { axpy_impl(m, alpha, x, y); }

SF_CLONES void rotate(int m, double c, double s, double *p, double *q) {
    rotate_impl(m, c, s, p, q);
}

SF_CLONES void gram(const double *a, int m, int n, double *ata) {
    for (int j = 0; j < n; ++j) {
        double *col = ata + (long)j * n;
        gemv_t_impl(m, n - j, a + (long)j * m, m, a + (long)j * m, col + j);
        for (int i = j + 1; i < n; ++i) ata[(long)i * n + j] = col[i];
    }
}

SF_CLONES void gemv_t(int m, int n, const double *a, int lda, const double *x, double *out) {
    gemv_t_impl(m, n, a, lda, x, out);
}

SF_CLONES void gemm_tn(int k, int n, int m, const double *a, int lda, const double *b, int ldb,
                       double *c, int ldc) {
    for (int j = 0; j < n; ++j)
        gemv_t_impl(m, k, a, lda, b + (long)j * ldb, c + (long)j * ldc);
}

SF_CLONES void gemm_nn(int m, int n, int k, double alpha, const double *a, int lda,
                       const double *b, int ldb, double *c, int ldc) {
    for (int j = 0; j < n; ++j) {
        double *cj = c + (long)j * ldc;
        const double *bj = b + (long)j * ldb;
        int p = 0;
        for (; p + 4 <= k; p += 4) {
            double f[4] = {alpha * bj[p], alpha * bj[p + 1], alpha * bj[p + 2], alpha * bj[p + 3]};
            axpy4_impl(m, f, a + (long)p * lda, lda, cj);
        }
        for (; p < k; ++p) axpy_impl(m, alpha * bj[p], a + (long)p * lda, cj);
    }
}

SF_CLONES bool cholesky(double *a, int n) {
    for (int j = 0; j < n; ++j) {
        double *cj = a + (long)j * n;
        for (int k = 0; k < j; ++k) {
            const double *ck = a + (long)k * n;
            const double f = ck[j];
            for (int i = j; i < n; ++i) cj[i] -= f * ck[i];
        }
        const double d = cj[j];
        if (!(d > 0.0)) return false;
        const double r = std::sqrt(d);
        cj[j] = r;
        const double inv = 1.0 / r;
        for (int i = j + 1; i < n; ++i) cj[i] *= inv;
    }
    return true;
}

double tri_rcond(const double *l, int n, double *work) {
    double norm = 0.0, inv_norm = 0.0;
    for (int j = 0; j < n; ++j) {
        double sum = 0.0;
        for (int i = j; i < n; ++i) sum += std::fabs(l[(long)j * n + i]);
        norm = std::max(norm, sum);
        // column j of the inverse, by forward substitution
        double isum = 0.0;
        for (int i = j; i < n; ++i) {
            double v = (i == j) ? 1.0 : 0.0;
            for (int k = j; k < i; ++k) v -= l[(long)k * n + i] * work[k];
            work[i] = v / l[(long)i * n + i];
            isum += std::fabs(work[i]);
        }
        inv_norm = std::max(inv_norm, isum);
    }
    const double cond = norm * inv_norm;
    return (cond > 0.0 && std::isfinite(cond)) ? 1.0 / cond : 0.0;
}

SF_CLONES void qr(double *a, int m, int n, double *tau) {
    for (int k = 0; k < n; ++k) {
        double *col = a + (long)k * m + k;
        const int len = m - k - 1;
        double *tail = col + 1;
        const double alpha = col[0];
        double sq = dot_impl(len, tail, tail);
        double scale = 1.0;
        if (!(sq > 1e-280 && sq < 1e280)) {  // rescale to avoid over/underflow
            double big = 0.0;
            for (int i = 0; i < len; ++i) big = std::max(big, std::fabs(tail[i]));
            if (big == 0.0) {
                tau[k] = 0.0;
                continue;
            }
            scale = big;
            sq = 0.0;
            for (int i = 0; i < len; ++i) sq += (tail[i] / big) * (tail[i] / big);
        }
        const double sa = alpha / scale;
        const double beta = -std::copysign(std::sqrt(sa * sa + sq), sa) * scale;
        tau[k] = (beta - alpha) / beta;
        const double inv = 1.0 / (alpha - beta);
        for (int i = 0; i < len; ++i) tail[i] *= inv;
        col[0] = beta;
        int j = k + 1;
        for (; j + 4 <= n; j += 4) {
            double *c = a + (long)j * m + k;
            double w[4];
            dot4_impl(len, c + 1, m, tail, w);
            for (int q = 0; q < 4; ++q) {
                double *cq = c + (long)q * m;
                const double f = tau[k] * (cq[0] + w[q]);
                cq[0] -= f;
                axpy_impl(len, -f, tail, cq + 1);
            }
        }
        for (; j < n; ++j) {
            double *c = a + (long)j * m + k;
            const double f = tau[k] * (c[0] + dot_impl(len, tail, c + 1));
            c[0] -= f;
            axpy_impl(len, -f, tail, c + 1);
        }
    }
}

SF_CLONES void apply_q(const double *qr_a, const double *tau, int m, int n, double *c, int k,
                       int ldc) {
    for (int h = n - 1; h >= 0; --h) {
        if (tau[h] == 0.0) continue;
        const double *tail = qr_a + (long)h * m + h + 1;
        const int len = m - h - 1;
        for (int j = 0; j < k; ++j) {
            double *cj = c + (long)j * ldc + h;
            const double f = tau[h] * (cj[0] + dot_impl(len, tail, cj + 1));
            cj[0] -= f;
            axpy_impl(len, -f, tail, cj + 1);
        }
    }
}

// Jacobi on the rows of a (Drmac-Veselic preconditioning): the engine passes
// triangular factors, whose transposes are much closer to orthogonal columns,
// so this takes far fewer sweeps than working on a directly.
SF_CLONES bool svd_square(double *a, int n, double *s, double *v) {
    constexpr int max_sweeps = 40;
    const double tol = 1.1e-16 * n;
    const long nn = (long)n * n;
    static thread_local std::vector<double> buf;
    static thread_local std::vector<int> perm;
    buf.assign(2 * nn + n, 0.0);
    perm.resize(n);
    double *w = buf.data();   // rows of a, largest first
    double *z = w + nn;       // accumulated rotations
    double *nrm = z + nn;     // squared column norms of w
    // Column norms are squared below: rescale inputs that would leave the range.
    double amax = 0.0;
    for (long i = 0; i < nn; ++i) amax = std::max(amax, std::fabs(a[i]));
    const double unit = (amax > 1.0e100 || (amax > 0.0 && amax < 1.0e-100)) ? amax : 1.0;
    if (unit != 1.0)
        for (long i = 0; i < nn; ++i) a[i] /= unit;
    for (int i = 0; i < n; ++i) {
        perm[i] = i;
        double sq = 0.0;
        for (int j = 0; j < n; ++j) sq += a[(long)j * n + i] * a[(long)j * n + i];
        nrm[i] = sq;
    }
    std::stable_sort(perm.begin(), perm.end(), [&](int x, int y) { return nrm[x] > nrm[y]; });
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) w[(long)i * n + j] = a[(long)j * n + perm[i]];
        z[(long)i * n + i] = 1.0;
    }
    bool done = false;
    for (int sweep = 0; sweep < max_sweeps && !done; ++sweep) {
        double big = 0.0;
        for (int j = 0; j < n; ++j) {
            nrm[j] = dot_impl(n, w + (long)j * n, w + (long)j * n);
            big = std::max(big, nrm[j]);
        }
        const double floor = big * 1.0e-30;  // columns that are pure rounding noise
        done = true;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double ap = nrm[p], aq = nrm[q];
                if (ap <= floor || aq <= floor) continue;
                const double c = dot_impl(n, w + (long)p * n, w + (long)q * n);
                if (!(c * c > tol * tol * ap * aq)) continue;
                const double zeta = (aq - ap) / (2.0 * c);
                const double t = std::fabs(zeta) > 1.0e150
                                     ? 0.5 / zeta
                                     : std::copysign(1.0, zeta) /
                                           (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double cs = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = cs * t;
                rotate_impl(n, cs, sn, w + (long)p * n, w + (long)q * n);
                rotate_impl(n, cs, sn, z + (long)p * n, z + (long)q * n);
                nrm[p] = ap - t * c;
                nrm[q] = aq + t * c;
                done = false;
            }
        }
    }
    for (int j = 0; j < n; ++j) nrm[j] = std::sqrt(dot_impl(n, w + (long)j * n, w + (long)j * n));
    static thread_local std::vector<int> order;
    order.resize(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return nrm[x] > nrm[y]; });
    // a = P^T z diag(s) w^T: u from the rotations, v from the normalised columns
    for (int j = 0; j < n; ++j) {
        const int k = order[j];
        s[j] = nrm[k] * unit;
        const double inv = nrm[k] > 0.0 ? 1.0 / nrm[k] : 0.0;
        for (int i = 0; i < n; ++i) {
            v[(long)j * n + i] = w[(long)k * n + i] * inv;
            a[(long)j * n + perm[i]] = z[(long)k * n + i];
        }
    }
    return done;
}

}  // namespace sfk
