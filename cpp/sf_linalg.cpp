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

#include "sf_model.hpp"

extern "C" {
// LAPACK Fortran ABI (Accelerate on macOS). Each char* argument gets one
// trailing size_t length, appended in order after all normal arguments.
void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda,
             double *s, double *u, const int *ldu, double *vt, const int *ldvt,
             double *work, const int *lwork, int *iwork, int *info, size_t jobz_len);
void dgesvd_(const char *jobu, const char *jobvt, const int *m, const int *n, double *a,
             const int *lda, double *s, double *u, const int *ldu, double *vt, const int *ldvt,
             double *work, const int *lwork, int *info, size_t jobu_len, size_t jobvt_len);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info,
             size_t uplo_len);
void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau,
             double *work, const int *lwork, int *info);
void dorgqr_(const int *m, const int *n, const int *k, double *a, const int *lda,
             const double *tau, double *work, const int *lwork, int *info);
void dormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k,
             const double *a, const int *lda, const double *tau, double *c, const int *ldc,
             double *work, const int *lwork, int *info, size_t side_len, size_t trans_len);
void dtrcon_(const char *norm, const char *uplo, const char *diag, const int *n,
             const double *a, const int *lda, double *rcond, double *work, int *iwork,
             int *info, size_t norm_len, size_t uplo_len, size_t diag_len);
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *beta,
            double *c, const int *ldc, size_t uplo_len, size_t trans_len);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t transa_len,
            size_t transb_len);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy, size_t trans_len);
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
             double *w, double *work, const int *lwork, int *iwork, const int *liwork,
             int *info, size_t jobz_len, size_t uplo_len);
}

namespace {

// Grow the cached workspace buffers to at least need doubles / needi ints.
void fac_ws_grow(SfFactor &f, int need, int needi) {
    if ((int)f.ws.size() >= need && (needi <= 0 || (int)f.iws.size() >= needi)) return;
    if ((int)f.ws.size() < need) f.ws.assign(need, 0.0);
    if (needi > 0 && (int)f.iws.size() < needi) f.iws.assign(needi, 0);
}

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

void factor_form_u(SfFactor &fac) {
    if (fac.has_u || !fac.has_qr) return;
    int m = fac.m;
    int n = fac.n;
    // qthin = copy of qr_a (m x n)
    std::vector<double> qthin = fac.qr_a;
    if (fac.lw_org == 0 || fac.ws_m != m || fac.ws_n != n) {
        fac.ws_m = m;
        fac.ws_n = n;
        fac.lw_org = 0;
        double workq = 0.0;
        int lwork = -1;
        int info = 0;
        dorgqr_(&m, &n, &n, qthin.data(), &m, fac.qr_tau.data(), &workq, &lwork, &info);
        fac.lw_org = (int)workq + 1;
    }
    fac_ws_grow(fac, fac.lw_org, 0);
    int info = 0;
    int lwork = (int)fac.ws.size();
    dorgqr_(&m, &n, &n, qthin.data(), &m, fac.qr_tau.data(), fac.ws.data(), &lwork, &info);
    if (info != 0) return;
    // dgemm below writes every entry (beta = 0), so no zero-fill is needed.
    fac.u.resize((size_t)m * (size_t)n);
    const double alpha = 1.0;
    const double beta = 0.0;
    dgemm_("N", "N", &m, &n, &n, &alpha, qthin.data(), &m, fac.qr_ur.data(), &n, &beta,
           fac.u.data(), &m, (size_t)1, (size_t)1);
    fac.has_u = true;
}

void factor_form_u_blocked(SfFactor &fac, int ncol) {
    if (fac.has_u || !fac.has_qr) return;
    const int nb = 16;
    int m = fac.m;
    int n = fac.n;
    // Columns beyond ncol are never read; ncol columns are written below.
    fac.u.resize((size_t)m * (size_t)n);
    if (ncol > 0) {
        // fac.u(1:n,1:ncol) = fac.qr_ur(:,1:ncol) (different leading dims: m vs n)
        int cols = std::min(ncol, n);
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < n; ++i) {
                fac.u[(size_t)j * m + i] = fac.qr_ur[(size_t)j * n + i];
            }
        }
    }
    if (ncol <= 0 || n <= 0) {
        fac.has_u = true;
        return;
    }
    std::vector<double> vv((size_t)m * (size_t)nb, 0.0);
    std::vector<double> tt((size_t)nb * (size_t)nb, 0.0);
    std::vector<double> zz((size_t)nb * (size_t)ncol, 0.0);
    std::vector<double> z2((size_t)nb * (size_t)ncol, 0.0);
    std::vector<double> ww((size_t)nb, 0.0);

    int j2 = n;  // 1-based in logic
    while (j2 >= 1) {
        int j1 = std::max(1, j2 - nb + 1);
        int jb = j2 - j1 + 1;
        int mm = m - j1 + 1;
        bool any_tau = false;
        for (int jj = j1; jj <= j2; ++jj) {
            if (fac.qr_tau[jj - 1] != 0.0) { any_tau = true; break; }
        }
        if (any_tau) {
            // zero vv(1:mm,1:jb)
            for (int col = 0; col < jb; ++col)
                for (int row = 0; row < mm; ++row)
                    vv[(size_t)col * m + row] = 0.0;
            for (int k = 1; k <= jb; ++k) {
                vv[(size_t)(k - 1) * m + (k - 1)] = 1.0;  // vv(k,k)
                for (int ii = k + 1; ii <= mm; ++ii) {
                    // vv(ii,k) = fac.qr_a(j1-1+ii, j1-1+k)
                    int src_row = j1 - 1 + ii - 1;  // 0-based
                    int src_col = j1 - 1 + k - 1;
                    vv[(size_t)(k - 1) * m + (ii - 1)] = fac.qr_a[(size_t)src_col * m + src_row];
                }
            }
            // zero tt(1:jb,1:jb)
            for (int col = 0; col < jb; ++col)
                for (int row = 0; row < jb; ++row)
                    tt[(size_t)col * nb + row] = 0.0;
            for (int k = 1; k <= jb; ++k) {
                double tauk = fac.qr_tau[j1 - 1 + k - 1];
                tt[(size_t)(k - 1) * nb + (k - 1)] = tauk;
                if (k > 1) {
                    // dgemv('T', mm, k-1, 1.0, vv, m, vv(1,k), 1, 0.0, ww, 1)
                    const double one = 1.0;
                    const double zero = 0.0;
                    int km1 = k - 1;
                    int inc1 = 1;
                    dgemv_("T", &mm, &km1, &one, vv.data(), &m, vv.data() + (size_t)(k - 1) * m,
                           &inc1, &zero, ww.data(), &inc1, (size_t)1);
                    for (int jj1 = 1; jj1 <= k - 1; ++jj1) {
                        double f = 0.0;
                        for (int ii = jj1; ii <= k - 1; ++ii) {
                            f += tt[(size_t)(ii - 1) * nb + (jj1 - 1)] * ww[ii - 1];
                        }
                        tt[(size_t)(k - 1) * nb + (jj1 - 1)] = -tauk * f;
                    }
                }
            }
            const double one = 1.0;
            const double zero = 0.0;
            const double mone = -1.0;
            // dgemm('T','N', jb, ncol, mm, 1.0, vv, m, fac.u(j1,1), m, 0.0, zz, nb)
            dgemm_("T", "N", &jb, &ncol, &mm, &one, vv.data(), &m,
                   fac.u.data() + (size_t)0 * m + (j1 - 1), &m, &zero, zz.data(), &nb,
                   (size_t)1, (size_t)1);
            // dgemm('N','N', jb, ncol, jb, 1.0, tt, nb, zz, nb, 0.0, z2, nb)
            dgemm_("N", "N", &jb, &ncol, &jb, &one, tt.data(), &nb, zz.data(), &nb, &zero,
                   z2.data(), &nb, (size_t)1, (size_t)1);
            // dgemm('N','N', mm, ncol, jb, -1.0, vv, m, z2, nb, 1.0, fac.u(j1,1), m)
            dgemm_("N", "N", &mm, &ncol, &jb, &mone, vv.data(), &m, z2.data(), &nb, &one,
                   fac.u.data() + (size_t)0 * m + (j1 - 1), &m, (size_t)1, (size_t)1);
        }
        j2 = j1 - 1;
    }
    fac.has_u = true;
}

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

double dot8(int m, const double *x, const double *y) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    int kend = m - (m % 8);
    int k = 0;
    for (; k < kend; k += 8) {
        s0 = s0 + x[k] * y[k];
        s1 = s1 + x[k + 1] * y[k + 1];
        s2 = s2 + x[k + 2] * y[k + 2];
        s3 = s3 + x[k + 3] * y[k + 3];
        s4 = s4 + x[k + 4] * y[k + 4];
        s5 = s5 + x[k + 5] * y[k + 5];
        s6 = s6 + x[k + 6] * y[k + 6];
        s7 = s7 + x[k + 7] * y[k + 7];
    }
    double s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; k < m; ++k) {
        s = s + x[k] * y[k];
    }
    return s;
}

static void gram_syrk(const double *a, std::vector<double> &ata, int m, int n) {
    // BLAS syrk computes the lower triangle; mirror into the strict upper.
    const double alpha = 1.0;
    const double beta = 0.0;
    dsyrk_("L", "T", &n, &m, &alpha, a, &m, &beta, ata.data(), &n, (size_t)1, (size_t)1);
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) {
            ata[(size_t)i * n + j] = ata[(size_t)j * n + i];
        }
    }
}

void gram_mat(const double *a, int m, int n, std::vector<double> &ata) {
    // For small n the hand dot-product path beats dsyrk's dispatch overhead
    // (measured on Apple Accelerate: n<=12, m=200..2000 faster by hand;
    // dsyrk wins clearly at n>=16). The hot xps shapes are m~941, n<=12.
    if (n >= 16 && m >= 32) {
        gram_syrk(a, ata, m, n);
    } else {
        for (int j = 0; j < n; ++j) {
            for (int i = j; i < n; ++i) {
                double d = dot8(m, a + (size_t)i * m, a + (size_t)j * m);
                ata[(size_t)j * n + i] = d;
                ata[(size_t)i * n + j] = d;
            }
        }
    }
}

void chol_factor(const std::vector<double> &ata, int n, std::vector<double> &L, bool &ok) {
    L = ata;
    int info = 0;
    dpotrf_("L", &n, L.data(), &n, &info, (size_t)1);
    ok = (info == 0);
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

static void factor_svd_eig(const double *a, int m, int n, const double *b,
                           SfFactor &fac, bool &ok) {
    ok = false;
    std::vector<double> ata((size_t)n * (size_t)n, 0.0);
    std::vector<double> ev(n, 0.0);
    std::vector<double> gr(n, 0.0);
    std::vector<double> lch((size_t)n * (size_t)n, 0.0);

    gram_mat(a, m, n, ata);
    bool okc = false;
    chol_factor(ata, n, lch, okc);
    if (!okc) return;
    double lo = lch[(size_t)0 * n + 0];
    double hi = lch[(size_t)0 * n + 0];
    for (int i = 1; i < n; ++i) {
        double d = lch[(size_t)i * n + i];
        if (d < lo) lo = d;
        if (d > hi) hi = d;
    }
    if (!is_finite(hi) || lo <= 1.0e-10 * hi) return;

    // dsyevd('V','L', n, ata, n, ev, work, lwork, iwork, liwork, info)
    int lwork = 1 + 6 * n + 2 * n * n;
    int liwork = 3 + 5 * n;
    std::vector<double> work(lwork, 0.0);
    std::vector<int> iwork(liwork, 0);
    int info = 0;
    // ata already contains gram matrix; dsyevd overwrites with eigenvectors
    dsyevd_("V", "L", &n, ata.data(), &n, ev.data(), work.data(), &lwork, iwork.data(), &liwork,
            &info, (size_t)1, (size_t)1);
    if (info != 0) return;
    if (!is_finite(ev[n - 1]) || ev[n - 1] <= 0.0) return;
    if (!is_finite(ev[0]) || ev[0] <= 1.0e-10 * ev[n - 1]) return;
    double smax = std::sqrt(ev[n - 1]);
    for (int j = 0; j < n; ++j) {
        gr[j] = dot8(m, a + (size_t)j * m, b);
    }
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);
    fac.r = n;
    for (int j = n - 1; j >= 0; --j) {
        int i = (n - 1 - j); // 0-based: Fortran i = n-j+1 => 0-based n-1-j
        double s = std::sqrt(std::max(0.0, ev[j]));
        fac.s[i] = s;
        // fac.v(:,i) = ata(:,j) (eigenvector column j)
        for (int row = 0; row < n; ++row) {
            fac.v[(size_t)i * n + row] = ata[(size_t)j * n + row];
        }
        if (s > 0.0) {
            // dot_product(ata(:,j), gr)
            double sum = 0.0;
            for (int row = 0; row < n; ++row) sum += ata[(size_t)j * n + row] * gr[row];
            fac.g[i] = sum / s;
        } else {
            fac.g[i] = 0.0;
        }
    }
    fac.smax = smax;
    fac.tol = smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    fac.has_u = false;
    fac.has_qr = false;
    fac.ok = true;
    fac.warm = true;
    ok = true;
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
    // w = matmul(rmat, vv)  (n x n) * (n x n)
    for (int q = 0; q < n; ++q) {
        for (int p = 0; p < n; ++p) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += rmat[(size_t)k * n + p] * vv[(size_t)q * n + k];
            }
            w[(size_t)q * n + p] = sum;
        }
    }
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
                for (int i = 0; i < n; ++i) {
                    double wp = w[(size_t)p * n + i];
                    double wq = w[(size_t)q * n + i];
                    w[(size_t)p * n + i] = cs * wp - sn * wq;
                    w[(size_t)q * n + i] = sn * wp + cs * wq;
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
    ensure_r2(fac.sc_vt, n, n);
    double *awork = fac.sc_awork.data();
    double *tau = fac.sc_tau.data();
    double *qtb = fac.sc_qtb.data();
    double *rwork = fac.sc_rwork.data();
    double *ur = fac.sc_ur.data();
    double *vt = fac.sc_vt.data();
    std::copy(a, a + (size_t)m * (size_t)n, awork);
    std::copy(b, b + m, qtb);
    std::fill_n(rwork, (size_t)n * (size_t)n, 0.0);
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);

    if (fac.ws_m != m || fac.ws_n != n) {
        fac.ws_m = m; fac.ws_n = n; fac.lw_qrf = 0; fac.lw_svd = 0; fac.lw_org = 0;
    }
    int info = 0;
    // QR: A = Q R
    if (fac.lw_qrf == 0) {
        double workq = 0.0;
        int lwork = -1;
        dgeqrf_(&m, &n, awork, &m, tau, &workq, &lwork, &info);
        fac.lw_qrf = (int)workq + 1;
    }
    fac_ws_grow(fac, fac.lw_qrf, 0);
    {
        int lwork = (int)fac.ws.size();
        dgeqrf_(&m, &n, awork, &m, tau, fac.ws.data(), &lwork, &info);
    }
    if (info != 0) {
        factor_free(fac);
        return;
    }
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

    // SVD of R
    if (fac.lw_svd == 0) {
        std::vector<int> iworkq(8 * n, 0);
        double workq = 0.0;
        int lwork = -1;
        dgesdd_("S", &n, &n, rwork, &n, fac.s.data(), ur, &n, vt, &n,
                &workq, &lwork, iworkq.data(), &info, (size_t)1);
        fac.lw_svd = (int)workq + 1;
        // restore rwork
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                rwork[(size_t)j * n + i] = 0.0;
                if (i <= j) rwork[(size_t)j * n + i] = awork[(size_t)j * m + i];
            }
        }
    }
    fac_ws_grow(fac, fac.lw_svd, 8 * n);
    {
        int lwork = (int)fac.ws.size();
        dgesdd_("S", &n, &n, rwork, &n, fac.s.data(), ur, &n, vt, &n,
                fac.ws.data(), &lwork, fac.iws.data(), &info, (size_t)1);
    }
    // deallocate rwork (automatic)
    if (info != 0) {
        factor_free(fac);
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (!(fac.s[i] == fac.s[i]) || std::abs(fac.s[i]) > std::numeric_limits<double>::max()) {
            factor_free(fac);
            return;
        }
    }
    fac.r = n;
    for (int j = 0; j < n; ++j) {
        // fac.v(:,j) = vt(j,:)  => v[row i, col j] = vt[row j, col i]
        for (int i = 0; i < n; ++i) {
            fac.v[(size_t)j * n + i] = vt[(size_t)i * n + j];
        }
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
        factor_svd_eig(a, m, n, b, fac, ok);
        if (ok) return;
    }
    int r = std::min(m, n);
    ensure_r1(fac.s, r);
    ensure_r2(fac.v, n, r);
    ensure_r1(fac.g, r);
    std::vector<double> awork((size_t)m * (size_t)n);
    std::copy(a, a + (size_t)m * (size_t)n, awork.begin());
    std::vector<double> u((size_t)m * (size_t)r, 0.0);
    std::vector<double> vt((size_t)r * (size_t)n, 0.0);
    int info = 0;
    if (fac.ws_m != m || fac.ws_n != n || fac.lw_svd == 0) {
        fac.ws_m = m; fac.ws_n = n; fac.lw_qrf = 0; fac.lw_svd = 0; fac.lw_org = 0;
        int lwork = -1;
        double workq = 0.0;
        dgesvd_("S", "S", &m, &n, awork.data(), &m, fac.s.data(), u.data(), &m, vt.data(), &r,
                &workq, &lwork, &info, (size_t)1, (size_t)1);
        fac.lw_svd = (int)workq + 1;
        std::copy(a, a + (size_t)m * (size_t)n, awork.begin());
    }
    fac_ws_grow(fac, fac.lw_svd, 0);
    {
        int lwork = (int)fac.ws.size();
        dgesvd_("S", "S", &m, &n, awork.data(), &m, fac.s.data(), u.data(), &m, vt.data(), &r,
                fac.ws.data(), &lwork, &info, (size_t)1, (size_t)1);
    }
    if (info != 0) {
        fac.ok = false;
        return;
    }
    for (int i = 0; i < r; ++i) {
        if (!is_finite(fac.s[i])) {
            fac.ok = false;
            return;
        }
    }
    fac.r = r;
    for (int j = 0; j < r; ++j) {
        // fac.v(:,j) = vt(j,:)  => v[row i, col j] = vt[row j, col i]
        for (int i = 0; i < n; ++i) {
            fac.v[(size_t)j * n + i] = vt[(size_t)i * r + j];
        }
        fac.g[j] = dot8(m, u.data() + (size_t)j * m, b);
    }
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
    ensure_r2(fac.sc_vt, n, n);
    double *awork = fac.sc_awork.data();
    double *tau = fac.sc_tau.data();
    double *qtb = fac.sc_qtb.data();
    double *rwork = fac.sc_rwork.data();
    double *ur = fac.sc_ur.data();
    double *vt = fac.sc_vt.data();
    std::copy(a, a + (size_t)m * (size_t)n, awork);
    std::copy(b, b + m, qtb);
    std::fill_n(rwork, (size_t)n * (size_t)n, 0.0);
    ensure_r1(fac.s, n);
    ensure_r2(fac.v, n, n);
    ensure_r1(fac.g, n);

    if (fac.ws_m != m || fac.ws_n != n) {
        fac.ws_m = m; fac.ws_n = n; fac.lw_qrf = 0; fac.lw_svd = 0; fac.lw_org = 0;
    }
    int info = 0;
    if (fac.lw_qrf == 0) {
        double workq = 0.0;
        int lwork = -1;
        dgeqrf_(&m, &n, awork, &m, tau, &workq, &lwork, &info);
        fac.lw_qrf = (int)workq + 1;
    }
    fac_ws_grow(fac, fac.lw_qrf, 8 * n);
    {
        int lwork = (int)fac.ws.size();
        dgeqrf_(&m, &n, awork, &m, tau, fac.ws.data(), &lwork, &info);
    }
    if (info != 0) {
        factor_free(fac);
        return;
    }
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
    // DGESDD 'O' with fallback to DGESVD 'S'
    bool use_o = true;
    if (fac.ws_m != m || fac.ws_n != n) {
        fac.ws_m = m; fac.ws_n = n; fac.lw_psvd = 0;
    }
    if (fac.lw_psvd == 0) {
        double workq = 0.0;
        int lwork = -1;
        std::vector<double> qbuf(rwork, rwork + (size_t)n * (size_t)n);
        std::vector<int> qiwork(8 * n, 0);
        dgesdd_("O", &n, &n, qbuf.data(), &n, fac.s.data(), ur, &n, vt, &n,
                &workq, &lwork, qiwork.data(), &info, (size_t)1);
        if (info != 0 || !(workq > 0.0)) {
            fac.lw_psvd = std::max(1, 4 * n * n + 64 * n);
        } else {
            fac.lw_psvd = (int)workq + 1;
        }
    }
    fac_ws_grow(fac, fac.lw_psvd, 8 * n);
    {
        int lwork = fac.lw_psvd;
        dgesdd_("O", &n, &n, rwork, &n, fac.s.data(), ur, &n, vt, &n,
                fac.ws.data(), &lwork, fac.iws.data(), &info, (size_t)1);
    }
    if (info != 0) {
        use_o = false;
        // restore rwork
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                rwork[(size_t)j * n + i] = 0.0;
                if (i <= j) rwork[(size_t)j * n + i] = awork[(size_t)j * m + i];
            }
        }
        double workq = 0.0;
        int lwork = -1;
        dgesvd_("S", "S", &n, &n, rwork, &n, fac.s.data(), ur, &n, vt, &n,
                &workq, &lwork, &info, (size_t)1, (size_t)1);
        lwork = (int)workq + 1;
        std::vector<double> workv(lwork, 0.0);
        dgesvd_("S", "S", &n, &n, rwork, &n, fac.s.data(), ur, &n, vt, &n,
                workv.data(), &lwork, &info, (size_t)1, (size_t)1);
    }
    // rwork now holds Ur on the DGESDD 'O' path, ur on the DGESVD fallback.
    const double *ur_use = use_o ? rwork : ur;
    if (info != 0) {
        factor_free(fac);
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (!(fac.s[i] == fac.s[i]) || std::abs(fac.s[i]) > std::numeric_limits<double>::max()) {
            factor_free(fac);
            return;
        }
    }
    fac.r = n;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            fac.v[(size_t)j * n + i] = vt[(size_t)i * n + j]; // vt(j,:)
        }
        fac.g[j] = dot8(n, ur_use + (size_t)j * n, qtb);
    }
    fac.smax = 0.0;
    for (int i = 0; i < n; ++i) if (fac.s[i] > fac.smax) fac.smax = fac.s[i];
    fac.tol = fac.smax * (double)std::max(m, n) * RANK_RTOL_CONST;
    fac.qr_a.assign(awork, awork + (size_t)m * (size_t)n);
    fac.qr_tau.assign(tau, tau + n);
    fac.qr_ur.assign(ur_use, ur_use + (size_t)n * (size_t)n);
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
    for (int i = 0; i < n; ++i) {
        g[i] = dot8(m, a + (size_t)i * m, b);
    }
    cho_solve_vec(L, n, g.data(), x);
    // tmp = A * x
    for (int i = 0; i < m; ++i) tmp[i] = 0.0;
    for (int i = 0; i < n; ++i) {
        const double *acol = a + (size_t)i * m;
        double xi = x[i];
        for (int r = 0; r < m; ++r) tmp[r] += xi * acol[r];
    }
    // dr(i) = dot8(m, a(:,i), tmp)
    for (int i = 0; i < n; ++i) {
        dr[i] = dot8(m, a + (size_t)i * m, tmp.data());
    }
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
                double rcond = 0.0;
                int info_d = 0;
                ensure_r1(fac.dt_work, 3 * n);
                ensure_i1(fac.dt_iwork, n);
                dtrcon_("1", "L", "N", &n, fac.wl.data(), &n, &rcond, fac.dt_work.data(),
                        fac.dt_iwork.data(), &info_d, (size_t)1, (size_t)1, (size_t)1);
                accept1 = (info_d == 0 && rcond > 1.0e-8);
            }
            if (accept1) {
                ensure_r1(fac.g, n);
                ensure_r2(fac.damped, n, n);
                ensure_r1(fac.rhs, n);
                ensure_r1(fac.rvec, m);
                if (has_grad) {
                    for (int i = 0; i < n; ++i) fac.g[i] = grad[i];
                } else {
                    for (int i = 0; i < n; ++i) fac.g[i] = dot8(m, a + (size_t)i * m, b);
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
    int info_lm = 0;
    dpotrf_("L", &nn, fac.wl.data(), &nn, &info_lm, (size_t)1);
    bool ok = (info_lm == 0);
    if (!ok) {
        for (int i = 0; i < nn; ++i) out[i] = 0.0;
        return 0.0;
    }
    for (int i = 0; i < nn; ++i) fac.rhs[i] = -fac.g[i];
    cho_solve_vec(fac.wl, nn, fac.rhs.data(), out);
    if (fac.refine) {
        // rvec = A * out
        for (int i = 0; i < m; ++i) fac.rvec[i] = 0.0;
        for (int j = 0; j < nn; ++j) {
            const double *acol = a + (size_t)j * m;
            double oj = out[j];
            for (int i = 0; i < m; ++i) fac.rvec[i] += oj * acol[i];
        }
        // rhs(i) = dot8(m, a(:,i), rvec)
        for (int i = 0; i < nn; ++i) {
            fac.rhs[i] = dot8(m, a + (size_t)i * m, fac.rvec.data());
        }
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
