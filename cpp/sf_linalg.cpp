// Rank-revealing least-squares factorisation (LAPACK SVD), normal-equations
// fast paths, and the LM damped-step factor.
// Literal translation of fortran/sf_linalg.f90 (branch experimental-fortran).
#include "sf_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include "sf_kernels.hpp"
#include "sf_model.hpp"

namespace {

void ensure_r1(std::vector<double> &a, int n1) {
    if ((int)a.size() == n1) return;
    a.assign(n1, 0.0);
}

void ensure_r2(std::vector<double> &a, int n1, int n2) {
    size_t need = (size_t)n1 * (size_t)n2;
    if (a.size() == need) return;
    a.assign(need, 0.0);
}

void ensure_i1(std::vector<int> &a, int n1) {
    if ((int)a.size() == n1) return;
    a.assign(n1, 0);
}

inline double sign1(double x) { return x >= 0.0 ? 1.0 : -1.0; }

}  // namespace

void factor_free(SfFactor &f) {
    // NOTE: f.ws/f.iws, the scratch buffers and the lw_* cache intentionally
    // survive (see SfFactor); u is kept allocated too - has_u guards every
    // read, and the contents are rewritten before use.
    f.s.clear();
    f.v.clear();
    f.g.clear();
    f.qr_a.clear();
    f.qr_tau.clear();
    f.qr_ur.clear();
    f.ok = false;
    f.has_u = false;
    f.has_qr = false;
    f.warm = false;
}

// u(:, 0:ncol) = Q [ur(:, 0:ncol); 0]; the remaining columns are never read.
void factor_form_u_blocked(SfFactor &fac, int ncol) {
    if (fac.has_u || !fac.has_qr) return;
    const int m = fac.m;
    const int n = fac.n;
    const int cols = std::max(0, std::min(ncol, n));
    fac.u.assign((size_t)m * (size_t)n, 0.0);
    for (int j = 0; j < cols; ++j) {
        std::copy_n(fac.qr_ur.data() + (size_t)j * n, n, fac.u.data() + (size_t)j * m);
    }
    sfk::apply_q(fac.qr_a.data(), fac.qr_tau.data(), m, n, fac.u.data(), cols, m);
    fac.has_u = true;
}

void factor_form_u(SfFactor &fac) { factor_form_u_blocked(fac, fac.n); }

void proj_free(SfProjection &p) {
    p.L.clear();
    p.keep.clear();
    factor_free(p.fac);
    p.kind = 0;
}

void lmfac_free(SfLmfac &f) {
    f.fac.ok = false;
    f.fac.has_u = false;
    f.fac.has_qr = false;
    f.kind = 0;
    f.refine = false;
}

void lmfac_dispose(SfLmfac &f) {
    f.ata.clear();
    f.g.clear();
    f.damped.clear();
    f.wl.clear();
    f.rhs.clear();
    f.rvec.clear();
    factor_free(f.fac);
    f.kind = 0;
    f.refine = false;
}

double dot8(int m, const double *x, const double *y) { return sfk::dot(m, x, y); }

void gram_mat(const double *a, int m, int n, std::vector<double> &ata) {
    sfk::gram(a, m, n, ata.data());
}

void chol_factor(const std::vector<double> &ata, int n, std::vector<double> &L, bool &ok) {
    L = ata;
    ok = sfk::cholesky(L.data(), n);
}

void cho_solve_vec(const std::vector<double> &L, int n, const double *b, double *x) {
    for (int i = 0; i < n; ++i) x[i] = b[i];
    // forward: L * y = b  (lower triangular, unit? no - diagonal L(i,i))
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int k = 0; k < i; ++k) {
            sum += L[(size_t)k * n + i] * x[k];  // L(i,k)
        }
        x[i] = (x[i] - sum) / L[(size_t)i * n + i];  // L(i,i)
    }
    // backward: L^T * x = y
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int k = i + 1; k < n; ++k) {
            sum += L[(size_t)i * n + k] * x[k];  // L(k,i)
        }
        x[i] = (x[i] - sum) / L[(size_t)i * n + i];
    }
}

void cho_solve_mat(const std::vector<double> &L, int n, const std::vector<double> &B, int kcols,
                   std::vector<double> &X) {
    // copy B(1:n,1:kcols) into X
    if ((int)X.size() < n * kcols) X.assign((size_t)n * (size_t)kcols, 0.0);
    for (int j = 0; j < kcols; ++j) {
        for (int i = 0; i < n; ++i) {
            X[(size_t)j * n + i] = B[(size_t)j * n + i];
        }
    }
    // forward
    for (int i = 0; i < n; ++i) {
        double lii = L[(size_t)i * n + i];
        for (int j = 0; j < kcols; ++j) {
            double sum = 0.0;
            for (int p = 0; p < i; ++p) {
                sum += L[(size_t)p * n + i] * X[(size_t)j * n + p];  // L(i,p) * X(p,j)
            }
            X[(size_t)j * n + i] = (X[(size_t)j * n + i] - sum) / lii;
        }
    }
    // backward
    for (int i = n - 1; i >= 0; --i) {
        double lii = L[(size_t)i * n + i];
        for (int j = 0; j < kcols; ++j) {
            double sum = 0.0;
            for (int p = i + 1; p < n; ++p) {
                sum += L[(size_t)i * n + p] * X[(size_t)j * n + p];  // L(p,i) * X(p,j)
            }
            X[(size_t)j * n + i] = (X[(size_t)j * n + i] - sum) / lii;
        }
    }
}

void factor_solve_with_g(const SfFactor &fac, double *out) {
    for (int i = 0; i < fac.n; ++i) out[i] = 0.0;
    for (int i = 0; i < fac.r; ++i) {
        if (fac.s[i] > fac.tol) {
            double coef = fac.g[i] / fac.s[i];
            const double *vi = fac.v.data() + (size_t)i * fac.n;
            for (int j = 0; j < fac.n; ++j) out[j] += coef * vi[j];
        }
    }
}

double factor_step(const SfFactor &fac, double lam, double *out) {
    for (int i = 0; i < fac.n; ++i) out[i] = 0.0;
    double pred = 0.0;
    for (int i = 0; i < fac.r; ++i) {
        double s = fac.s[i];
        double g = fac.g[i];
        if (s <= fac.tol) continue;
        double coef = s / (s * s + lam);
        const double *vi = fac.v.data() + (size_t)i * fac.n;
        double cg = coef * g;
        for (int j = 0; j < fac.n; ++j) out[j] -= cg * vi[j];
        double resid = g * lam / (s * s + lam);
        pred = pred + g * g - resid * resid;
    }
    return pred;
}

static void factor_svd_jacobi(const double *a, int m, int n, const double *b,
                              SfFactor &fac, bool &ok) {
    const int max_sweeps = 5;
    ok = false;
    if (n > 24) return;
    if (!fac.warm || (int)fac.v.size() != n * n) return;

    std::vector<double> vv = fac.v;  // (n,n)
    std::vector<double> w((size_t)m * (size_t)n, 0.0);
    // w = matmul(a, vv)  (m x n) * (n x n) -> (m x n)
    for (int q = 0; q < n; ++q) {
        for (int p = 0; p < m; ++p) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += a[(size_t)k * m + p] * vv[(size_t)q * n + k]; // a(p,k)*vv(k,q)
            }
            w[(size_t)q * m + p] = sum;
        }
    }
    std::vector<double> nrm(n, 0.0);
    for (int q = 0; q < n; ++q) {
        nrm[q] = dot8(m, w.data() + (size_t)q * m, w.data() + (size_t)q * m);
    }
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int rot = 0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double c = dot8(m, w.data() + (size_t)p * m, w.data() + (size_t)q * m);
                double ap = nrm[p];
                double aq = nrm[q];
                if (std::abs(c) <= 1.0e-14 * std::sqrt(std::max(0.0, ap * aq))) continue;
                double zeta = (aq - ap) / (2.0 * c);
                double tsgn = (zeta >= 0.0) ? 1.0 : -1.0; // sign(1.0, zeta)
                double t = tsgn / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                double cs = 1.0 / std::sqrt(1.0 + t * t);
                double sn = cs * t;
                for (int i = 0; i < m; ++i) {
                    double wp = w[(size_t)p * m + i];
                    double wq = w[(size_t)q * m + i];
                    w[(size_t)p * m + i] = cs * wp - sn * wq;
                    w[(size_t)q * m + i] = sn * wp + cs * wq;
                }
                for (int i = 0; i < n; ++i) {
                    double vp = vv[(size_t)p * n + i];
                    double vq = vv[(size_t)q * n + i];
                    vv[(size_t)p * n + i] = cs * vp - sn * vq;
                    vv[(size_t)q * n + i] = sn * vp + cs * vq;
                }
                nrm[p] = cs * cs * ap - 2.0 * cs * sn * c + sn * sn * aq;
                nrm[q] = sn * sn * ap + 2.0 * cs * sn * c + cs * cs * aq;
                rot = rot + 1;
            }
        }
        if (rot == 0) { ok = true; break; }
    }
    if (!ok) return;
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);
    fac.r = n;
    for (int q = 0; q < n; ++q) {
        double s = std::sqrt(std::max(0.0, nrm[q]));
        fac.s[q] = s;
        // fac.v(:,q) = vv(:,q)
        for (int i = 0; i < n; ++i) fac.v[(size_t)q * n + i] = vv[(size_t)q * n + i];
        if (s > 0.0) {
            fac.g[q] = dot8(m, w.data() + (size_t)q * m, b) / s;
        } else {
            fac.g[q] = 0.0;
        }
    }
    fac.smax = 0.0;
    for (int i = 0; i < n; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    fac.has_u = false;
    fac.has_qr = false;
    fac.ok = true;
}

static void factor_rsvd_jacobi(const double *rmat, const double *qtb, int n,
                               SfFactor &fac, bool &ok) {
    const int max_sweeps = 30;
    const double jtol = 1.0e-15;
    ok = false;
    if (n == 0) return;
    if (n > 24) return;

    std::vector<double> vv((size_t)n * (size_t)n, 0.0);
    if ((int)fac.v_warm.size() == n * n) {
        vv = fac.v_warm;
    } else {
        for (int i = 0; i < n; ++i) vv[(size_t)i * n + i] = 1.0;
    }
    std::vector<double> w((size_t)n * (size_t)n, 0.0);
    sfk::gemm_nn(n, n, n, 1.0, rmat, n, vv.data(), n, w.data(), n);
    std::vector<double> sloc(n, 0.0);
    std::vector<double> nrm(n, 0.0);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        for (int q = 0; q < n; ++q) {
            nrm[q] = dot8(n, w.data() + (size_t)q * n, w.data() + (size_t)q * n);
        }
        int rot = 0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double c = dot8(n, w.data() + (size_t)p * n, w.data() + (size_t)q * n);
                double ap = nrm[p];
                double aq = nrm[q];
                if (ap <= 0.0 || aq <= 0.0) continue;
                if (std::abs(c) <= jtol * std::sqrt(ap) * std::sqrt(aq)) continue;
                double zeta = (aq - ap) / (2.0 * c);
                double t;
                if (std::abs(zeta) > 1.0e150) {
                    t = 0.5 / zeta;
                } else {
                    double tsgn = (zeta >= 0.0) ? 1.0 : -1.0;
                    t = tsgn / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                }
                double cs = 1.0 / std::sqrt(1.0 + t * t);
                double sn = cs * t;
                sfk::rotate(n, cs, sn, w.data() + (size_t)p * n, w.data() + (size_t)q * n);
                sfk::rotate(n, cs, sn, vv.data() + (size_t)p * n, vv.data() + (size_t)q * n);
                nrm[p] = cs * cs * ap - 2.0 * cs * sn * c + sn * sn * aq;
                nrm[q] = sn * sn * ap + 2.0 * cs * sn * c + cs * cs * aq;
                rot = rot + 1;
            }
        }
        if (rot == 0) { ok = true; break; }
    }
    if (!ok) return;
    for (int q = 0; q < n; ++q) {
        sloc[q] = std::sqrt(std::max(0.0, nrm[q]));
        if (!is_finite(sloc[q]) || sloc[q] <= 0.0) {
            ok = false;
            return;
        }
    }
    // Descending order
    for (int p = 0; p < n - 1; ++p) {
        int qmax = p;
        for (int i = p + 1; i < n; ++i) {
            if (sloc[i] > sloc[qmax]) qmax = i;
        }
        if (qmax != p) {
            double tmp = sloc[p]; sloc[p] = sloc[qmax]; sloc[qmax] = tmp;
            for (int i = 0; i < n; ++i) {
                tmp = w[(size_t)p * n + i]; w[(size_t)p * n + i] = w[(size_t)qmax * n + i]; w[(size_t)qmax * n + i] = tmp;
                tmp = vv[(size_t)p * n + i]; vv[(size_t)p * n + i] = vv[(size_t)qmax * n + i]; vv[(size_t)qmax * n + i] = tmp;
            }
        }
    }
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);
    ensure_r2(fac.qr_ur, n, n);
    fac.r = n;
    for (int q = 0; q < n; ++q) {
        double s = sloc[q];
        fac.s[q] = s;
        for (int i = 0; i < n; ++i) {
            fac.v[(size_t)q * n + i] = vv[(size_t)q * n + i];
            fac.qr_ur[(size_t)q * n + i] = w[(size_t)q * n + i] / s;
        }
        fac.g[q] = dot8(n, w.data() + (size_t)q * n, qtb) / s;
    }
    // store v_warm
    fac.v_warm = vv;
    fac.smax = 0.0;
    for (int i = 0; i < n; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(fac.m, fac.n) * RANK_RTOL_CONST;
    fac.has_u = false;
    fac.has_qr = true;
    fac.ok = true;
    ok = true;
}

static void factor_svd_tall(const double *a, int m, int n, const double *b, bool want_u, SfFactor &fac) {
    ensure_r2(fac.sc_awork, m, n);
    ensure_r1(fac.sc_tau, n);
    ensure_r1(fac.sc_qtb, m);
    ensure_r2(fac.sc_rwork, n, n);
    ensure_r2(fac.sc_ur, n, n);
    double *awork = fac.sc_awork.data();
    double *tau = fac.sc_tau.data();
    double *qtb = fac.sc_qtb.data();
    double *rwork = fac.sc_rwork.data();
    double *ur = fac.sc_ur.data();
    std::copy(a, a + (size_t)m * (size_t)n, awork);
    std::copy(b, b + m, qtb);
    std::fill_n(rwork, (size_t)n * (size_t)n, 0.0);
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);

    // QR: A = Q R
    sfk::qr(awork, m, n, tau);
    // Extract R (n x n upper triangle)
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            rwork[(size_t)j * n + i] = awork[(size_t)j * m + i];
        }
    }
    // qtb <- Q^T b by direct reflector application
    for (int j = 0; j < n; ++j) {
        if (tau[j] == 0.0) continue;
        int len = m - (j + 1);
        double dot = 0.0;
        if (len > 0) dot = dot8(len, awork + (size_t)j * m + (j + 1), qtb + (j + 1));
        double dqtb = tau[j] * (qtb[j] + dot);
        qtb[j] = qtb[j] - dqtb;
        if (len > 0) {
            double *qtail = qtb + (j + 1);
            const double *acol = awork + (size_t)j * m + (j + 1);
            for (int i = 0; i < len; ++i) qtail[i] -= dqtb * acol[i];
        }
    }

    // SVD of R: u overwrites rwork
    if (!sfk::svd_square(rwork, n, fac.s.data(), fac.v.data())) {
        factor_free(fac);
        return;
    }
    std::copy_n(rwork, (size_t)n * (size_t)n, ur);
    for (int i = 0; i < n; ++i) {
        if (!(fac.s[i] == fac.s[i]) || std::abs(fac.s[i]) > std::numeric_limits<double>::max()) {
            factor_free(fac);
            return;
        }
    }
    fac.r = n;
    for (int j = 0; j < n; ++j) {
        fac.g[j] = dot8(n, ur + (size_t)j * n, qtb);
    }
    fac.smax = 0.0;
    for (int i = 0; i < n; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    if (want_u) {
        fac.qr_a.assign(awork, awork + (size_t)m * (size_t)n);
        fac.qr_tau.assign(tau, tau + n);
        fac.qr_ur.assign(ur, ur + (size_t)n * (size_t)n);
        fac.has_qr = true;
    }
    fac.ok = true;
}

void factor_svd(const double *a, int m, int n, const double *b, bool want_u, SfFactor &fac) {
    fac.ok = false;
    fac.has_u = false;
    fac.has_qr = false;
    fac.m = m;
    fac.n = n;
    fac.u.clear();
    fac.qr_a.clear();
    fac.qr_tau.clear();
    fac.qr_ur.clear();
    if (n == 0) return;
    // finiteness scan (branchless form: accumulate, do not short-circuit, so
    // the loop vectorises; same predicate abs(v) <= huge && v == v)
    const double dmax = std::numeric_limits<double>::max();
    int bad = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double v = a[(size_t)j * m + i];
            bad |= (int)(!(std::abs(v) <= dmax)) | (int)(v != v);
        }
    }
    for (int i = 0; i < m; ++i) {
        double v = b[i];
        bad |= (int)(!(std::abs(v) <= dmax)) | (int)(v != v);
    }
    if (bad) return;
    if (m > n) {
        fac.s.clear();
        fac.v.clear();
        fac.g.clear();
        factor_svd_tall(a, m, n, b, want_u, fac);
        return;
    }
    if (m == n && n <= 32) {
        bool ok = false;
        factor_svd_jacobi(a, m, n, b, fac, ok);
        if (ok) return;
    }
    // Square, or wider than tall (rare: fewer points than columns). The wide
    // case factors a^T = Q R first and takes the SVD of R^T.
    int r = m;
    ensure_r1(fac.s, r);
    ensure_r2(fac.v, n, r);
    ensure_r1(fac.g, r);
    std::vector<double> u((size_t)m * (size_t)r, 0.0);
    if (m == n) {
        std::copy_n(a, (size_t)m * (size_t)n, u.begin());
        if (!sfk::svd_square(u.data(), m, fac.s.data(), fac.v.data())) return;
    } else {
        std::vector<double> at((size_t)n * (size_t)m), tau(m), w((size_t)m * (size_t)m);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) at[(size_t)i * n + j] = a[(size_t)j * m + i];
        sfk::qr(at.data(), n, m, tau.data());
        for (int j = 0; j < m; ++j)
            for (int i = 0; i <= j; ++i) u[(size_t)i * m + j] = at[(size_t)j * n + i];
        if (!sfk::svd_square(u.data(), m, fac.s.data(), w.data())) return;
        std::fill(fac.v.begin(), fac.v.end(), 0.0);
        for (int j = 0; j < m; ++j) std::copy_n(w.data() + (size_t)j * m, m, fac.v.data() + (size_t)j * n);
        sfk::apply_q(at.data(), tau.data(), n, m, fac.v.data(), m, n);
    }
    for (int i = 0; i < r; ++i) {
        if (!is_finite(fac.s[i])) return;
    }
    fac.r = r;
    for (int j = 0; j < r; ++j) fac.g[j] = dot8(m, u.data() + (size_t)j * m, b);
    fac.smax = 0.0;
    for (int i = 0; i < r; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    if (want_u) {
        fac.u = u;
        fac.has_u = true;
    }
    fac.ok = true;
    fac.warm = true;
}

static void projected_svd(const double *a, int m, int n, const double *b, SfFactor &fac) {
    factor_free(fac);
    fac.m = m;
    fac.n = n;
    if (n == 0) return;
    // finiteness scan (branchless accumulate form, vectorises)
    const double dmax = std::numeric_limits<double>::max();
    int bad = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double v = a[(size_t)j * m + i];
            bad |= (int)(!(std::abs(v) <= dmax)) | (int)(v != v);
        }
    }
    for (int i = 0; i < m; ++i) {
        double v = b[i];
        bad |= (int)(!(std::abs(v) <= dmax)) | (int)(v != v);
    }
    if (bad) return;
    if (m <= n) {
        factor_svd(a, m, n, b, true, fac);
        return;
    }

    ensure_r2(fac.sc_awork, m, n);
    ensure_r1(fac.sc_tau, n);
    ensure_r1(fac.sc_qtb, m);
    ensure_r2(fac.sc_rwork, n, n);
    ensure_r2(fac.sc_ur, n, n);
    double *awork = fac.sc_awork.data();
    double *tau = fac.sc_tau.data();
    double *qtb = fac.sc_qtb.data();
    double *rwork = fac.sc_rwork.data();
    double *ur = fac.sc_ur.data();
    std::copy(a, a + (size_t)m * (size_t)n, awork);
    std::copy(b, b + m, qtb);
    std::fill_n(rwork, (size_t)n * (size_t)n, 0.0);
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);

    sfk::qr(awork, m, n, tau);
    // qtb <- Q^T b by applying stored reflectors directly
    for (int j = 0; j < n; ++j) {
        if (tau[j] == 0.0) continue;
        int len = m - (j + 1);
        double dot = 0.0;
        if (len > 0) dot = dot8(len, awork + (size_t)j * m + (j + 1), qtb + (j + 1));
        double f = tau[j] * (qtb[j] + dot);
        qtb[j] = qtb[j] - f;
        if (len > 0) {
            double *qtail = qtb + (j + 1);
            const double *acol = awork + (size_t)j * m + (j + 1);
            for (int i = 0; i < len; ++i) qtail[i] -= f * acol[i];
        }
    }
    // Extract R (n x n upper triangle)
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            rwork[(size_t)j * n + i] = awork[(size_t)j * m + i];
        }
    }
    // Try Jacobi R-SVD
    {
        bool okj = false;
        factor_rsvd_jacobi(rwork, qtb, n, fac, okj);
        if (okj) {
            fac.qr_a.assign(awork, awork + (size_t)m * (size_t)n);
            fac.qr_tau.assign(tau, tau + n);
            return;
        }
    }
    if (!sfk::svd_square(rwork, n, fac.s.data(), fac.v.data())) {
        factor_free(fac);
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (!is_finite(fac.s[i])) {
            factor_free(fac);
            return;
        }
    }
    fac.r = n;
    for (int j = 0; j < n; ++j) fac.g[j] = dot8(n, rwork + (size_t)j * n, qtb);
    fac.smax = 0.0;
    for (int i = 0; i < n; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    fac.qr_a.assign(awork, awork + (size_t)m * (size_t)n);
    fac.qr_tau.assign(tau, tau + n);
    fac.qr_ur.assign(rwork, rwork + (size_t)n * (size_t)n);
    fac.has_qr = true;
    fac.ok = true;
}

static void normal_fit_body(const double *a, int m, int n, const double *b, double *x,
                            std::vector<double> &L, std::vector<double> &ata,
                            std::vector<double> &g, std::vector<double> &dr,
                            std::vector<double> &tmp, bool &ok) {
    ok = false;
    // gram matrix
    gram_mat(a, m, n, ata);
    chol_factor(ata, n, L, ok);
    if (!ok) return;
    double lo = L[(size_t)0 * n + 0];
    double hi = L[(size_t)0 * n + 0];
    for (int i = 1; i < n; ++i) {
        double d = L[(size_t)i * n + i];
        if (d < lo) lo = d;
        if (d > hi) hi = d;
    }
    for (int i = 0; i < n; ++i) {
        if (!is_finite(L[(size_t)i * n + i])) { ok = false; return; }
    }
    if (lo <= NORMAL_PIVOT * hi) {
        ok = false;
        return;
    }
    sfk::gemv_t(m, n, a, m, b, g.data());
    cho_solve_vec(L, n, g.data(), x);
    // tmp = A * x
    for (int i = 0; i < m; ++i) tmp[i] = 0.0;
    sfk::gemm_nn(m, 1, n, 1.0, a, m, x, n, tmp.data(), m);
    // dr(i) = dot8(m, a(:,i), tmp)
    sfk::gemv_t(m, n, a, m, tmp.data(), dr.data());
    // dr = g - dr
    for (int i = 0; i < n; ++i) dr[i] = g[i] - dr[i];
    // solve L * tmp(1:n) = dr  (reuse tmp)
    cho_solve_vec(L, n, dr.data(), tmp.data());
    // x = x + tmp(1:n)
    for (int i = 0; i < n; ++i) x[i] = x[i] + tmp[i];
    for (int i = 0; i < n; ++i) {
        if (!is_finite(x[i])) { ok = false; return; }
    }
    ok = true;
}

static void normal_fit_into(const double *a, int m, int n, const double *b, double *x,
                            std::vector<double> &L, std::vector<double> &ata,
                            std::vector<double> &g, std::vector<double> &dr,
                            std::vector<double> &tmp, bool &ok) {
    ok = false;
    if (n == 0 || m <= n) return;
    ensure_r2(L, n, n);
    ensure_r2(ata, n, n);
    ensure_r1(g, n);
    ensure_r1(dr, n);
    ensure_r1(tmp, m);
    normal_fit_body(a, m, n, b, x, L, ata, g, dr, tmp, ok);
}

void normal_fit(const double *a, int m, int n, const double *b, double *x,
                std::vector<double> &L, bool &ok) {
    std::vector<double> ata, g, dr, tmp;
    normal_fit_into(a, m, n, b, x, L, ata, g, dr, tmp, ok);
}

void projected_fit(const double *a, int m, int n, const double *b, double *alpha,
                   SfProjection &proj, bool &ok) {
    proj_free(proj);
    // try normal equations first; scratch and L live in proj across calls
    ok = false;
    normal_fit_into(a, m, n, b, alpha, proj.L, proj.nf_ata, proj.nf_g, proj.nf_dr,
                    proj.nf_tmp, ok);
    if (ok) {
        proj.kind = 1;
        return;
    }
    // fallback to SVD
    projected_svd(a, m, n, b, proj.fac);
    if (!proj.fac.ok) { ok = false; return; }
    factor_solve_with_g(proj.fac, alpha);
    int cnt = 0;
    for (int i = 0; i < proj.fac.r; ++i) {
        if (proj.fac.s[i] > proj.fac.tol) cnt++;
    }
    proj.keep.clear();
    proj.keep.reserve(cnt);
    for (int i = 0; i < proj.fac.r; ++i) {
        if (proj.fac.s[i] > proj.fac.tol) {
            proj.keep.push_back(i); // 0-based singular index
        }
    }
    proj.kind = 2;
    ok = true;
}

void linear_fit(const double *a, int m, int n, const double *b, double *residual,
                double *x, bool &ok) {
    std::vector<double> L((size_t)n * (size_t)n, 0.0);
    normal_fit(a, m, n, b, x, L, ok);
    if (!ok) {
        SfFactor fac;
        factor_svd(a, m, n, b, false, fac);
        if (!fac.ok) { ok = false; return; }
        factor_solve_with_g(fac, x);
        factor_free(fac);
    }
    // residual = b - A*x
    for (int i = 0; i < m; ++i) residual[i] = b[i];
    for (int j = 0; j < n; ++j) {
        const double *acol = a + (size_t)j * m;
        double xj = x[j];
        for (int i = 0; i < m; ++i) residual[i] -= acol[i] * xj;
    }
    ok = true;
    for (int i = 0; i < n; ++i) {
        if (!is_finite(x[i])) { ok = false; }
    }
}

void lmfac_new(const double *a, int m, int n, const double *b, const double *grad,
               bool has_grad, double &scale, SfLmfac &fac) {
    lmfac_free(fac);
    scale = 0.0;
    if (m > n && n > 0) {
        ensure_r2(fac.ata, n, n);
        gram_mat(a, m, n, fac.ata);
        ensure_r2(fac.wl, n, n);
        bool ok = false;
        chol_factor(fac.ata, n, fac.wl, ok);
        if (ok) {
            double lo = fac.wl[(size_t)0 * n + 0];
            double hi = fac.wl[(size_t)0 * n + 0];
            for (int i = 1; i < n; ++i) {
                double d = fac.wl[(size_t)i * n + i];
                if (d < lo) lo = d;
                if (d > hi) hi = d;
            }
            double thresh = std::max(1.0e-7, 1.0e5 * (double)std::max(m, n) * RANK_RTOL_CONST);
            bool accept1 = is_finite(hi) && (lo > thresh * hi);
            if (accept1 && lo <= FAST_PIVOT * hi) {
                ensure_r1(fac.dt_work, n);
                accept1 = sfk::tri_rcond(fac.wl.data(), n, fac.dt_work.data()) > 1.0e-8;
            }
            if (accept1) {
                ensure_r1(fac.g, n);
                ensure_r2(fac.damped, n, n);
                ensure_r1(fac.rhs, n);
                ensure_r1(fac.rvec, m);
                if (has_grad) {
                    for (int i = 0; i < n; ++i) fac.g[i] = grad[i];
                } else {
                    sfk::gemv_t(m, n, a, m, b, fac.g.data());
                }
                fac.refine = (n < 4);
                fac.kind = 1;
                double smax2 = 0.0;
                for (int i = 0; i < n; ++i) {
                    double rowsum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        rowsum += std::abs(fac.ata[(size_t)j * n + i]); // ata(i,j)
                    }
                    if (rowsum > smax2) smax2 = rowsum;
                }
                scale = std::sqrt(smax2);
                return;
            }
        }
    }
    factor_svd(a, m, n, b, false, fac.fac);
    if (!fac.fac.ok) { fac.kind = 0; return; }
    fac.kind = 2;
    scale = fac.fac.smax;
}

double lmfac_step(SfLmfac &fac, const double *a, int m, int n, double lam, double *out) {
    (void)m;
    if (fac.kind == 2) {
        return factor_step(fac.fac, lam, out);
    }
    if (fac.kind != 1) {
        for (int i = 0; i < n; ++i) out[i] = 0.0;
        return 0.0;
    }
    int nn = (int)fac.g.size();
    if ((int)fac.damped.size() != nn * nn) {
        fac.damped.assign((size_t)nn * (size_t)nn, 0.0);
        fac.wl.assign((size_t)nn * (size_t)nn, 0.0);
        fac.rhs.assign(nn, 0.0);
        fac.rvec.assign(m, 0.0);
    }
    // wl = ata + lam*I (copy ata then add lam on diagonal)
    fac.wl = fac.ata;
    for (int i = 0; i < nn; ++i) {
        fac.wl[(size_t)i * nn + i] = fac.wl[(size_t)i * nn + i] + lam;
    }
    bool ok = sfk::cholesky(fac.wl.data(), nn);
    if (!ok) {
        for (int i = 0; i < nn; ++i) out[i] = 0.0;
        return 0.0;
    }
    for (int i = 0; i < nn; ++i) fac.rhs[i] = -fac.g[i];
    cho_solve_vec(fac.wl, nn, fac.rhs.data(), out);
    if (fac.refine) {
        // rvec = A * out
        for (int i = 0; i < m; ++i) fac.rvec[i] = 0.0;
        sfk::gemm_nn(m, 1, nn, 1.0, a, m, out, nn, fac.rvec.data(), m);
        // rhs(i) = dot8(m, a(:,i), rvec)
        sfk::gemv_t(m, nn, a, m, fac.rvec.data(), fac.rhs.data());
        // rhs = (-rhs - g) - out * lam
        for (int i = 0; i < nn; ++i) {
            fac.rhs[i] = (-fac.rhs[i] - fac.g[i]) - out[i] * lam;
        }
        // solve into rvec(1:n)
        cho_solve_vec(fac.wl, nn, fac.rhs.data(), fac.rvec.data());
        for (int i = 0; i < nn; ++i) out[i] = out[i] + fac.rvec[i];
    }
    // pred = -dot(g,out) + lam*dot(out,out)
    double dotgo = 0.0;
    double dotoo = 0.0;
    for (int i = 0; i < nn; ++i) {
        dotgo += fac.g[i] * out[i];
        dotoo += out[i] * out[i];
    }
    double pred = -dotgo + lam * dotoo;
    if (!is_finite(pred)) {
        for (int i = 0; i < nn; ++i) out[i] = 0.0;
        pred = 0.0;
    }
    return pred;
}
