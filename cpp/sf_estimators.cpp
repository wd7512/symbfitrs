// Starting-value estimators: spectral (Hankel pencil), shape (peak/chirp/AM), tanh.
// Literal translation of fortran/sf_estimators.f90.
#include "sf_estimators.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "sf_model.hpp"

extern "C" {
void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau,
              double *work, const int *lwork, int *info);
void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda,
              double *s, double *u, const int *ldu, double *vt, const int *ldvt,
              double *work, const int *lwork, int *iwork, int *info, size_t jobz_len);
void dgesvd_(const char *jobu, const char *jobvt, const int *m, const int *n, double *a,
              const int *lda, double *s, double *u, const int *ldu, double *vt, const int *ldvt,
              double *work, const int *lwork, int *info, size_t jobu_len, size_t jobvt_len);
void dgeev_(const char *jobvl, const char *jobvr, const int *n, double *a, const int *lda,
             double *wr, double *wi, double *vl, const int *ldvl, double *vr, const int *ldvr,
             double *work, const int *lwork, int *info, size_t jobvl_len, size_t jobvr_len);
}

static const double HUGE_D = std::numeric_limits<double>::max();

double now_seconds() { return mono_now_seconds(); }

double fit_deadline_seconds(double t0, double budget_ms) {
    double b = budget_ms;
    if (!(b == b)) b = 0.0;
    if (b < 0.0) b = 0.0;
    if (!is_finite(b)) return std::numeric_limits<double>::max();
    return t0 + b / 1000.0;
}

bool est_expired(double deadline) { return now_seconds() >= deadline; }

// ---------- sort helpers ----------
static void quicksort_idx(const std::vector<double> &x, std::vector<int> &idx, int lo, int hi) {
    if (hi - lo < 1) return;
    int piv = idx[(lo + hi) / 2];
    double pv = x[piv];
    int i = lo, j = hi;
    while (i <= j) {
        while (x[idx[i]] < pv) ++i;
        while (x[idx[j]] > pv) --j;
        if (i <= j) {
            std::swap(idx[i], idx[j]);
            ++i; --j;
        }
    }
    if (lo < j) quicksort_idx(x, idx, lo, j);
    if (i < hi) quicksort_idx(x, idx, i, hi);
}

static void sort_indices(const std::vector<double> &x, std::vector<int> &idx) {
    int n = (int)x.size();
    idx.assign(n, 0);
    for (int i = 0; i < n; ++i) idx[i] = i;
    bool sorted = true;
    for (int i = 1; i < n; ++i) {
        if (x[i] < x[i - 1]) { sorted = false; break; }
    }
    if (!sorted) quicksort_idx(x, idx, 0, n - 1);
}

static void sort_values(std::vector<double> &v) {
    int n = (int)v.size();
    for (int i = 1; i < n; ++i) {
        double tmp = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > tmp) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = tmp;
    }
}

// ---------- solve_square ----------
static void solve_square(const std::vector<double> &a, const std::vector<double> &b,
                        std::vector<double> &x, bool &ok) {
    int n = (int)b.size();
    ok = false;
    x.assign(n, 0.0);
    if (n == 0) return;
    // a is n x n column-major
    std::vector<double> m((size_t)n * n);
    std::vector<double> rhs(n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            m[(size_t)j * n + i] = a[(size_t)j * n + i];
    for (int i = 0; i < n; ++i) rhs[i] = b[i];
    for (int k = 0; k < n; ++k) {
        // pivot
        int piv = k;
        double best = std::fabs(m[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double val = std::fabs(m[(size_t)k * n + i]);
            if (val > best) { best = val; piv = i; }
        }
        if (best == 0.0) return;
        if (piv != k) {
            for (int j = 0; j < n; ++j) {
                std::swap(m[(size_t)j * n + k], m[(size_t)j * n + piv]);
            }
            std::swap(rhs[k], rhs[piv]);
        }
        for (int i = k + 1; i < n; ++i) {
            double factor = m[(size_t)k * n + i] / m[(size_t)k * n + k];
            for (int j = k; j < n; ++j) {
                m[(size_t)j * n + i] -= factor * m[(size_t)j * n + k];
            }
            rhs[i] -= factor * rhs[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double tmp = rhs[i];
        for (int j = i + 1; j < n; ++j) {
            tmp -= m[(size_t)j * n + i] * x[j];
        }
        x[i] = tmp / m[(size_t)i * n + i];
    }
    for (int i = 0; i < n; ++i) {
        if (!is_finite(x[i])) return;
    }
    ok = true;
}

// ---------- linfit_solve ----------
static void linfit_solve(const std::vector<double> &cols, const std::vector<double> &y,
                        std::vector<double> &coef, double &sse, bool &ok) {
    // cols: m x nc column-major
    int m = (int)y.size();
    int nc = (coef.size() > 0) ? (int)coef.size() : 0;
    // infer nc from cols size if coef not sized
    if (nc == 0 && m > 0) nc = (int)cols.size() / m;
    ok = false;
    sse = HUGE_D;
    coef.assign(nc, 0.0);
    if (nc == 0) return;
    std::vector<double> gram((size_t)nc * nc, 0.0);
    gram_mat(cols.data(), m, nc, gram);
    std::vector<double> rhs(nc, 0.0);
    for (int j = 0; j < nc; ++j) {
        rhs[j] = dot8(m, cols.data() + (size_t)j * m, y.data());
    }
    solve_square(gram, rhs, coef, ok);
    if (ok) {
        double yy = dot8(m, y.data(), y.data());
        double cr = dot8(nc, coef.data(), rhs.data());
        sse = std::max(yy - cr, 0.0);
    }
}

// ---------- spectral_ordered ----------
static bool spectral_ordered(const std::vector<double> &x, const std::vector<double> &y,
                             std::vector<double> &seq, double &step) {
    int n = (int)x.size();
    bool ok = false;
    step = 0.0;
    seq.clear();
    if (n != (int)y.size() || n < 4) return false;
    for (int i = 0; i < n; ++i) {
        if (!is_finite(x[i]) || !is_finite(y[i])) return false;
    }
    std::vector<int> idx;
    sort_indices(x, idx);
    std::vector<double> xs(n), ys(n);
    for (int i = 0; i < n; ++i) {
        xs[i] = x[idx[i]];
        ys[i] = y[idx[i]];
    }
    step = xs[1] - xs[0];
    if (!(step > 0.0)) return false;
    for (int i = 1; i < n; ++i) {
        if (std::fabs((xs[i] - xs[i - 1]) - step) > std::fabs(step) * 1.0e-7 + 1.0e-12) {
            return false;
        }
    }
    int stride = (int)std::ceil((double)n / 256.0);
    int cnt = (n + stride - 1) / stride;
    seq.assign(cnt, 0.0);
    for (int i = 0; i < cnt; ++i) {
        seq[i] = ys[i * stride];
    }
    step = step * (double)stride;
    ok = true;
    return ok;
}

// ---------- pencil_modes ----------
static bool pencil_modes(const std::vector<double> &seq, int rank, double deadline,
                        std::vector<double> &wr, std::vector<double> &wi, int &nmodes) {
    nmodes = 0;
    int m = (int)seq.size();
    int rows = std::max(m / 3, 2 * rank + 2);
    if (rank == 0 || rows + rank > m) return false;
    int cols = m - rows + 1;
    std::vector<double> sub((size_t)rows * rank, 0.0);

    if (cols >= rows) {
        std::vector<double> ht((size_t)cols * rows, 0.0);
        bool finite_h = true;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                ht[(size_t)i * cols + j] = seq[i + j];
                if (!is_finite(ht[(size_t)i * cols + j])) finite_h = false;
            }
        }
        if (!finite_h) return false;
        if (est_expired(deadline)) return false;
        std::vector<double> tau(rows, 0.0);
        std::vector<double> work(1, 0.0);
        int lwork = -1, info = 0;
        dgeqrf_(&cols, &rows, ht.data(), &cols, tau.data(), work.data(), &lwork, &info);
        lwork = (int)work[0] + 1;
        work.assign(lwork, 0.0);
        dgeqrf_(&cols, &rows, ht.data(), &cols, tau.data(), work.data(), &lwork, &info);
        work.clear();
        if (info != 0) return false;
        std::vector<double> rt((size_t)rows * rows, 0.0);
        for (int j = 0; j < rows; ++j) {
            for (int i = j; i < rows; ++i) {
                rt[(size_t)j * rows + i] = ht[(size_t)i * cols + j];
            }
        }
        ht.clear(); tau.clear();
        std::vector<double> ur((size_t)rows * rows, 0.0);
        std::vector<double> vt((size_t)rows * rows, 0.0);
        std::vector<double> svals(rows, 0.0);
        std::vector<int> iwork((size_t)8 * rows, 0);
        work.assign(1, 0.0);
        lwork = -1;
        dgesdd_("S", &rows, &rows, rt.data(), &rows, svals.data(), ur.data(), &rows,
                vt.data(), &rows, work.data(), &lwork, iwork.data(), &info, (size_t)1);
        lwork = (int)work[0] + 1;
        work.assign(lwork, 0.0);
        // keep copy for fallback
        std::vector<double> ht2 = rt;
        dgesdd_("S", &rows, &rows, rt.data(), &rows, svals.data(), ur.data(), &rows,
                vt.data(), &rows, work.data(), &lwork, iwork.data(), &info, (size_t)1);
        work.clear();
        if (info != 0) {
            work.assign(1, 0.0);
            lwork = -1;
            dgesvd_("S", "S", &rows, &rows, ht2.data(), &rows, svals.data(), ur.data(), &rows,
                    vt.data(), &rows, work.data(), &lwork, &info, (size_t)1, (size_t)1);
            lwork = (int)work[0] + 1;
            work.assign(lwork, 0.0);
            dgesvd_("S", "S", &rows, &rows, ht2.data(), &rows, svals.data(), ur.data(), &rows,
                    vt.data(), &rows, work.data(), &lwork, &info, (size_t)1, (size_t)1);
            work.clear();
        }
        ht2.clear();
        iwork.clear();
        vt.clear();
        if (info != 0) {
            rt.clear(); ur.clear(); svals.clear(); sub.clear();
            return false;
        }
        rt.clear();
        if (!(svals[rank - 1] > 0.0)) {
            ur.clear(); svals.clear(); sub.clear();
            return false;
        }
        for (int j = 0; j < rank; ++j) {
            for (int i = 0; i < rows; ++i) {
                sub[(size_t)j * rows + i] = ur[(size_t)j * rows + i];
            }
        }
        ur.clear(); svals.clear();
    } else {
        std::vector<double> hankel((size_t)rows * cols, 0.0);
        std::vector<double> bvec(rows, 0.0);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                hankel[(size_t)i + (size_t)j * rows] = seq[i + j];
            }
        }
        if (est_expired(deadline)) { hankel.clear(); bvec.clear(); sub.clear(); return false; }
        SfFactor fac;
        factor_svd(hankel.data(), rows, cols, bvec.data(), true, fac);
        hankel.clear(); bvec.clear();
        if (!fac.ok || fac.r < rank) { factor_free(fac); sub.clear(); return false; }
        if (!(fac.s[rank - 1] > 0.0)) { factor_free(fac); sub.clear(); return false; }
        for (int j = 0; j < rank; ++j) {
            for (int i = 0; i < rows; ++i) {
                sub[(size_t)j * rows + i] = fac.u[(size_t)j * rows + i];
            }
        }
        factor_free(fac);
    }

    std::vector<double> top((size_t)(rows - 1) * rank, 0.0);
    std::vector<double> lower((size_t)(rows - 1) * rank, 0.0);
    for (int j = 0; j < rank; ++j) {
        for (int i = 0; i < rows - 1; ++i) {
            top[(size_t)j * (rows - 1) + i] = sub[(size_t)j * rows + i];
            lower[(size_t)j * (rows - 1) + i] = sub[(size_t)j * rows + (i + 1)];
        }
    }
    sub.clear();

    std::vector<double> gram((size_t)rank * rank, 0.0);
    gram_mat(top.data(), rows - 1, rank, gram);
    std::vector<double> L;
    bool ok = false;
    chol_factor(gram, rank, L, ok);
    gram.clear();
    if (!ok) { top.clear(); lower.clear(); L.clear(); return false; }

    std::vector<double> rhs((size_t)rank * rank, 0.0);
    for (int j = 0; j < rank; ++j) {
        for (int i = 0; i < rank; ++i) {
            rhs[(size_t)j * rank + i] = dot8(rows - 1, top.data() + (size_t)i * (rows - 1),
                                            lower.data() + (size_t)j * (rows - 1));
        }
    }
    top.clear(); lower.clear();
    std::vector<double> psi((size_t)rank * rank, 0.0);
    cho_solve_mat(L, rank, rhs, rank, psi);
    L.clear(); rhs.clear();

    if (est_expired(deadline)) { psi.clear(); return false; }

    std::vector<double> press = psi;
    wr.assign(rank, 0.0);
    wi.assign(rank, 0.0);
    std::vector<double> workq(1, 0.0);
    int lworkq = -1, infoq = 0;
    dgeev_("N", "N", &rank, press.data(), &rank, wr.data(), wi.data(), press.data(), &rank,
           press.data(), &rank, workq.data(), &lworkq, &infoq, (size_t)1, (size_t)1);
    if (infoq != 0) { psi.clear(); press.clear(); return false; }
    lworkq = (int)workq[0] + 1;
    workq.assign(lworkq, 0.0);
    press = psi;
    dgeev_("N", "N", &rank, press.data(), &rank, wr.data(), wi.data(), press.data(), &rank,
           press.data(), &rank, workq.data(), &lworkq, &infoq, (size_t)1, (size_t)1);
    psi.clear(); press.clear(); workq.clear();
    if (infoq != 0) return false;
    nmodes = rank;
    return true;
}

// ---------- spectral_readings ----------
static bool spectral_readings(std::vector<double> wr, std::vector<double> wi, int &nmodes,
                             const SfDetected &det, double step, std::vector<double> &vals) {
    // wr,wi passed by value copies; we operate on first nmodes
    std::vector<double> mwr(nmodes), mwi(nmodes);
    for (int i = 0; i < nmodes; ++i) { mwr[i] = wr[i]; mwi[i] = wi[i]; }
    if (det.offset) {
        double bd = HUGE_D; int besti = 0;
        for (int i = 0; i < nmodes; ++i) {
            double dist = (mwr[i] - 1.0) * (mwr[i] - 1.0) + mwi[i] * mwi[i];
            if (dist < bd) { bd = dist; besti = i; }
        }
        for (int i = besti; i < nmodes - 1; ++i) {
            mwr[i] = mwr[i + 1];
            mwi[i] = mwi[i + 1];
        }
        nmodes = nmodes - 1;
    }
    int nvals = 0;
    if (det.is_sin) {
        for (int i = 0; i < nmodes; ++i) {
            if (mwi[i] > 1.0e-9) {
                ++nvals;
                if (nvals <= (int)vals.size()) vals[nvals - 1] = std::atan2(mwi[i], mwr[i]) / step;
            }
        }
    } else {
        for (int i = 0; i < nmodes; ++i) {
            double re = mwr[i], im = mwi[i];
            if (re <= 0.0 || std::fabs(im) > 1.0e-6 * (1.0 + std::sqrt(re * re + im * im))) {
                return false;
            }
            ++nvals;
            if (nvals <= (int)vals.size()) vals[nvals - 1] = -std::log(re) / step;
        }
    }
    if (nvals != (int)det.slots.size()) return false;
    // insertion sort vals[0..nvals-1]
    for (int i = 1; i < nvals; ++i) {
        double tmp = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > tmp) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = tmp;
    }
    for (int i = 0; i < nvals; ++i) {
        if (!is_finite(vals[i])) return false;
    }
    return true;
}

// ---------- spectral_apply ----------
void spectral_apply(SfProblem &prob, std::vector<double> &theta, const SfDetected &det,
                   const SfOpts &opts, const std::vector<double> &x, const std::vector<double> &y,
                   double deadline) {
    if (est_expired(deadline)) return;
    if (!det.has) return;
    std::vector<double> buf(prob.m);
    double sse0, loss0;
    prob_residual(prob, theta, buf, sse0);
    loss0 = prob_loss(prob, sse0);
    double mean = 0.0;
    for (int i = 0; i < prob.m; ++i) mean += prob.y_eff[i];
    mean /= std::max(1, prob.m);
    double scale = 0.0;
    for (int i = 0; i < prob.m; ++i) scale += (prob.y_eff[i] - mean) * (prob.y_eff[i] - mean);
    scale /= std::max(1, prob.m);
    if (is_finite(loss0) && is_finite(scale) && loss0 <= 1.0e-4 * scale) return;

    std::vector<double> seq; double step;
    bool ok = spectral_ordered(x, y, seq, step);
    if (!ok) return;
    int rank = (int)det.slots.size() * (det.is_sin ? 2 : 1) + (det.offset ? 1 : 0);
    std::vector<double> wr(rank), wi(rank), est(det.slots.size());
    int nmodes = 0;
    ok = pencil_modes(seq, rank, deadline, wr, wi, nmodes);
    seq.clear();
    if (!ok) return;
    ok = spectral_readings(wr, wi, nmodes, det, step, est);
    wr.clear(); wi.clear();
    if (!ok || est_expired(deadline)) return;

    std::vector<double> cand(prob.p), best_cand(prob.p);
    double loss = 0.0;
    {
        double bl = HUGE_D, cl;
        bool hb = false;
        std::vector<int> ord2(det.slots.size());
        for (size_t i = 0; i < det.slots.size(); ++i) ord2[i] = det.slots[i];
        for (int best_order = 1; best_order <= 2; ++best_order) {
            if (best_order == 2) {
                ord2 = det.slots;
                for (size_t i = 1; i < det.slots.size(); ++i) {
                    int jj = ord2[i];
                    double tv = theta[jj];
                    int kk = (int)i - 1;
                    while (kk >= 0 && theta[ord2[kk]] > tv) {
                        ord2[kk + 1] = ord2[kk];
                        --kk;
                    }
                    ord2[kk + 1] = jj;
                }
                bool same = true;
                for (size_t i = 0; i < det.slots.size(); ++i) if (ord2[i] != det.slots[i]) { same = false; break; }
                if (same) break;
            }
            cand = theta;
            for (size_t i = 0; i < det.slots.size(); ++i) {
                if (best_order == 1) cand[det.slots[i]] = est[i];
                else cand[ord2[i]] = est[i];
            }
            if (opts.has_lo || opts.has_hi) {
                for (size_t i = 0; i < det.slots.size(); ++i) {
                    int j = det.slots[i];
                    if (opts.has_lo) cand[j] = std::max(cand[j], opts.lo[j]);
                    if (opts.has_hi) cand[j] = std::min(cand[j], opts.hi[j]);
                }
            }
            prob_residual(prob, cand, buf, sse0);
            cl = prob_loss(prob, sse0);
            if (!hb || cl < bl) {
                hb = true; bl = cl; best_cand = cand;
            }
        }
        loss = bl;
    }
    bool allfin = true;
    for (int i = 0; i < prob.p; ++i) if (!is_finite(best_cand[i])) allfin = false;
    if (allfin && is_finite(loss) && (!is_finite(loss0) || loss < loss0)) {
        theta = best_cand;
    }
}

// ---------- shape helpers ----------
static void shape_value(const SfShape &shape, const std::vector<double> &th,
                       const std::vector<double> &x, std::vector<double> &vals) {
    int n = (int)x.size();
    vals.assign(n, 0.0);
    switch (shape.kind) {
        case SHAPE_PEAK:
            for (int i = 0; i < n; ++i) {
                double u = (x[i] - th[shape.roles[0]]) / th[shape.roles[1]];
                double v = th[shape.roles[2]];
                if (shape.roles[3] != ROLE_NONE) v += th[shape.roles[3]] * std::exp(shape.alpha[0] * u * u);
                if (shape.roles[4] != ROLE_NONE) v += th[shape.roles[4]] / (1.0 + shape.alpha[1] * u * u);
                vals[i] = v;
            }
            break;
        case SHAPE_CHIRP:
            for (int i = 0; i < n; ++i) {
                vals[i] = th[shape.roles[0]] * std::sin(th[shape.roles[1]] * x[i] +
                          th[shape.roles[2]] * x[i] * x[i] + th[shape.roles[3]]);
            }
            break;
        default:
            for (int i = 0; i < n; ++i) {
                vals[i] = th[shape.roles[0]] * (1.0 + th[shape.roles[1]] * std::cos(th[shape.roles[2]] * x[i])) *
                          std::sin(th[shape.roles[3]] * x[i]);
            }
            break;
    }
}

static double shape_loss_over(const SfShape &shape, const std::vector<double> &th,
                             const std::vector<double> &xcol, const std::vector<double> &y,
                             int stride, int m) {
    int cnt = 0;
    double r = 0.0;
    switch (shape.kind) {
        case SHAPE_PEAK:
            for (int i = 0; i < m; i += stride) {
                ++cnt;
                double u = (xcol[i] - th[shape.roles[0]]) / th[shape.roles[1]];
                double v = th[shape.roles[2]];
                if (shape.roles[3] != ROLE_NONE) v += th[shape.roles[3]] * std::exp(shape.alpha[0] * u * u);
                if (shape.roles[4] != ROLE_NONE) v += th[shape.roles[4]] / (1.0 + shape.alpha[1] * u * u);
                r += (v - y[i]) * (v - y[i]);
            }
            break;
        case SHAPE_CHIRP:
            for (int i = 0; i < m; i += stride) {
                ++cnt;
                double v = th[shape.roles[0]] * std::sin(th[shape.roles[1]] * xcol[i] +
                          th[shape.roles[2]] * xcol[i] * xcol[i] + th[shape.roles[3]]);
                r += (v - y[i]) * (v - y[i]);
            }
            break;
        default:
            for (int i = 0; i < m; i += stride) {
                ++cnt;
                double v = th[shape.roles[0]] * (1.0 + th[shape.roles[1]] * std::cos(th[shape.roles[2]] * xcol[i])) *
                          std::sin(th[shape.roles[3]] * xcol[i]);
                r += (v - y[i]) * (v - y[i]);
            }
            break;
    }
    r /= (double)std::max(1, cnt);
    return r;
}

static double var_over(const std::vector<double> &vals, int stride) {
    int cnt = 0;
    double s = 0.0, sq = 0.0;
    for (size_t i = 0; i < vals.size(); i += stride) {
        ++cnt;
        s += vals[i];
        sq += vals[i] * vals[i];
    }
    double r = sq / (double)std::max(1, cnt) - (s / (double)std::max(1, cnt)) * (s / (double)std::max(1, cnt));
    if (r < 0.0) r = 0.0;
    return r;
}

static void sorted_xy(const std::vector<double> &x, const std::vector<double> &y,
                     std::vector<double> &xs, std::vector<double> &ys) {
    std::vector<int> idx;
    sort_indices(x, idx);
    int n = (int)x.size();
    xs.assign(n, 0.0);
    ys.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        xs[i] = x[idx[i]];
        ys[i] = y[idx[i]];
    }
}

static bool uniform_sorted(const std::vector<double> &x, const std::vector<double> &y,
                          std::vector<double> &xs, std::vector<double> &ys) {
    sorted_xy(x, y, xs, ys);
    bool ok = false;
    if ((int)xs.size() < 2) { xs.clear(); ys.clear(); return false; }
    double dx = xs[1] - xs[0];
    if ((int)xs.size() >= 8 && dx > 0.0) {
        ok = true;
        for (size_t i = 1; i < xs.size(); ++i) {
            if (std::fabs((xs[i] - xs[i - 1]) - dx) > 1.0e-6 * dx) ok = false;
        }
    }
    if (!ok) { xs.clear(); ys.clear(); }
    return ok;
}

static void compute_extrema(const std::vector<double> &xs, const std::vector<double> &ys,
                           std::vector<double> &ex, std::vector<double> &ey, int &nex) {
    int n = (int)xs.size();
    ex.assign(std::max(1, n), 0.0);
    ey.assign(std::max(1, n), 0.0);
    int cap = (int)ex.size();
    nex = 0;
    double dx = xs[1] - xs[0];
    for (int i = 1; i < (int)ys.size() - 1; ++i) {
        if ((ys[i] - ys[i - 1]) * (ys[i + 1] - ys[i]) < 0.0) {
            double denom = ys[i - 1] - 2.0 * ys[i] + ys[i + 1];
            double t = 0.5 * (ys[i - 1] - ys[i + 1]) / denom;
            ++nex;
            if (nex > cap) break;
            ex[nex - 1] = xs[i] + t * dx;
            ey[nex - 1] = ys[i] - 0.25 * (ys[i - 1] - ys[i + 1]) * t;
        }
    }
}

static double crossing_val(const std::vector<double> &xs, const std::vector<double> &ys,
                          int idx0, double level, int dir) {
    double sign0;
    double diff0 = ys[idx0] - level;
    if (diff0 == 0.0) sign0 = 1.0;
    else sign0 = (diff0 > 0.0) ? 1.0 : -1.0;
    int j = idx0 + dir;
    while (j >= 0 && j < (int)ys.size()) {
        double diffj = ys[j] - level;
        double sj = (diffj == 0.0) ? 1.0 : ((diffj > 0.0) ? 1.0 : -1.0);
        if (sj != sign0) {
            if (ys[j] == ys[j - dir]) return xs[j];
            return xs[j - dir] + (level - ys[j - dir]) * (xs[j] - xs[j - dir]) /
                   (ys[j] - ys[j - dir]);
        }
        j += dir;
    }
    return HUGE_D;
}

static bool peak_start(const SfShape &shape, const std::vector<double> &x,
                      const std::vector<double> &y, const std::vector<double> &p0,
                      std::vector<double> &out) {
    if (shape.kind != SHAPE_PEAK) return false;
    std::vector<double> xs, ys;
    sorted_xy(x, y, xs, ys);
    bool has_g = shape.roles[3] != ROLE_NONE;
    bool has_l = shape.roles[4] != ROLE_NONE;
    double factor;
    if (has_l) factor = std::sqrt(1.0 / shape.alpha[1]);
    else factor = std::sqrt(std::log(2.0) / std::fabs(shape.alpha[0]));
    if ((int)ys.size() < 8) return false;
    int k = std::max(3, std::min((int)ys.size() / 2, (int)ys.size() / 16));
    std::vector<double> ends(2 * k);
    for (int i = 0; i < k; ++i) ends[i] = ys[i];
    for (int i = 0; i < k; ++i) ends[k + i] = ys[(int)ys.size() - k + i];
    sort_values(ends);
    double b0 = ends[k]; // 0-based
    int idx0 = 0;
    for (int i = 1; i < (int)ys.size(); ++i) {
        if (std::fabs(ys[i] - b0) > std::fabs(ys[idx0] - b0)) idx0 = i;
    }
    double level = b0 + 0.5 * (ys[idx0] - b0);
    double left = crossing_val(xs, ys, idx0, level, -1);
    double right = crossing_val(xs, ys, idx0, level, 1);
    double half;
    if (left < HUGE_D && right < HUGE_D) half = (right - left) / 2.0;
    else if (left < HUGE_D) half = std::fabs(xs[idx0] - left);
    else if (right < HUGE_D) half = std::fabs(right - xs[idx0]);
    else return false;
    double width = half / factor;
    if (!(width > 0.0 && is_finite(width))) return false;
    double centre = xs[idx0];
    if (width > 0.25 * (xs.back() - xs.front())) return false;
    int nterms = (has_g ? 1 : 0) + (has_l ? 1 : 0);
    int m = (int)xs.size();
    std::vector<double> basis((size_t)m * (nterms + 1), 0.0);
    std::vector<double> coef(nterms + 1, 0.0);
    for (int i = 0; i < m; ++i) {
        double u2 = ((xs[i] - centre) / width) * ((xs[i] - centre) / width);
        int cidx = 0;
        if (has_g) { basis[(size_t)cidx * m + i] = std::exp(shape.alpha[0] * u2); ++cidx; }
        if (has_l) { basis[(size_t)cidx * m + i] = 1.0 / (1.0 + shape.alpha[1] * u2); ++cidx; }
        basis[(size_t)nterms * m + i] = 1.0;
    }
    double sse;
    bool ok;
    linfit_solve(basis, ys, coef, sse, ok);
    if (!ok) return false;
    out = p0;
    out[shape.roles[0]] = centre;
    out[shape.roles[1]] = width;
    int cidx = 0;
    if (has_g) { ++cidx; out[shape.roles[3]] = coef[cidx - 1]; }
    if (has_l) { ++cidx; out[shape.roles[4]] = coef[cidx - 1]; }
    out[shape.roles[2]] = coef[nterms];
    return true;
}

static bool chirp_start(const SfShape &shape, const std::vector<double> &x,
                       const std::vector<double> &y, const std::vector<double> &p0,
                       std::vector<double> &out) {
    if (shape.kind != SHAPE_CHIRP) return false;
    std::vector<double> xs, ys;
    bool ok = uniform_sorted(x, y, xs, ys);
    if (!ok) return false;
    std::vector<double> ex, ey;
    int nex;
    compute_extrema(xs, ys, ex, ey, nex);
    if (nex < 5) { xs.clear(); ys.clear(); ex.clear(); ey.clear(); return false; }
    std::vector<double> cols((size_t)nex * 3, 0.0);
    std::vector<double> coef(3, 0.0);
    std::vector<double> target(nex, 0.0);
    for (int i = 0; i < nex; ++i) {
        cols[(size_t)0 * nex + i] = ex[i] * ex[i];
        cols[(size_t)1 * nex + i] = ex[i];
        cols[(size_t)2 * nex + i] = 1.0;
        target[i] = PI_CONST / 2.0 + (double)i * PI_CONST;
    }
    double sse;
    linfit_solve(cols, target, coef, sse, ok);
    ex.clear(); ey.clear();
    if (!ok) { xs.clear(); ys.clear(); cols.clear(); coef.clear(); target.clear(); return false; }
    double b = coef[1];
    double c = coef[0];
    cols.clear(); coef.clear(); target.clear();
    std::vector<double> cols2((size_t)xs.size() * 2, 0.0);
    std::vector<double> pq(2, 0.0);
    for (size_t i = 0; i < xs.size(); ++i) {
        cols2[0 * xs.size() + i] = std::sin(b * xs[i] + c * xs[i] * xs[i]);
        cols2[1 * xs.size() + i] = std::cos(b * xs[i] + c * xs[i] * xs[i]);
    }
    linfit_solve(cols2, ys, pq, sse, ok);
    cols2.clear();
    if (!ok) { xs.clear(); ys.clear(); pq.clear(); return false; }
    double amp = std::sqrt(pq[0] * pq[0] + pq[1] * pq[1]);
    double phase = std::atan2(pq[1], pq[0]);
    pq.clear();
    double ssum = b + c * (xs[0] + xs.back());
    double flip;
    if (ssum > 0.0) flip = 1.0;
    else if (ssum < 0.0) flip = -1.0;
    else if (ssum != ssum) flip = ssum;
    else flip = 1.0;
    b *= flip; c *= flip; phase *= flip; amp *= flip;
    if (amp < 0.0) { amp = std::fabs(amp); phase += PI_CONST; }
    else amp = std::fabs(amp);
    out = p0;
    out[shape.roles[0]] = amp;
    out[shape.roles[1]] = b;
    out[shape.roles[2]] = c;
    out[shape.roles[3]] = std::atan2(std::sin(phase), std::cos(phase));
    xs.clear(); ys.clear();
    return true;
}

static bool carrier_freq(const std::vector<double> &xs, const std::vector<double> &ys, double &freq) {
    std::vector<double> cross(ys.size(), 0.0);
    int nc = 0;
    for (size_t i = 0; i + 1 < ys.size(); ++i) {
        if (ys[i] == 0.0) {
            cross[nc] = xs[i];
            ++nc;
        } else if (ys[i] * ys[i + 1] < 0.0) {
            cross[nc] = xs[i] + (xs[i + 1] - xs[i]) * ys[i] / (ys[i] - ys[i + 1]);
            ++nc;
        }
    }
    if (nc < 5) return false;
    std::vector<double> cols((size_t)nc * 2, 0.0);
    std::vector<double> coef(2, 0.0);
    for (int i = 0; i < nc; ++i) {
        cols[0 * nc + i] = (double)i;
        cols[1 * nc + i] = 1.0;
    }
    std::vector<double> ysub(cross.begin(), cross.begin() + nc);
    double sse;
    bool ok;
    linfit_solve(cols, ysub, coef, sse, ok);
    cross.clear(); cols.clear();
    if (!ok) { coef.clear(); return false; }
    double slope = coef[0];
    coef.clear();
    if (slope > 0.0) {
        freq = PI_CONST / slope;
        return true;
    }
    return false;
}

static bool am_start(const SfShape &shape, const std::vector<double> &x,
                    const std::vector<double> &y, const std::vector<double> &p0,
                    double deadline, std::vector<double> &out) {
    if (shape.kind != SHAPE_AM) return false;
    std::vector<double> xs, ys;
    bool ok = uniform_sorted(x, y, xs, ys);
    if (!ok) return false;
    double d0;
    ok = carrier_freq(xs, ys, d0);
    if (!ok) { xs.clear(); ys.clear(); return false; }
    std::vector<double> ex, ey;
    int nex;
    compute_extrema(xs, ys, ex, ey, nex);
    if (nex < 5) { xs.clear(); ys.clear(); ex.clear(); ey.clear(); return false; }
    int nn = std::max(1, std::min(48, (int)std::ceil(d0 / 0.25)));
    double step = d0 / (double)nn;
    double bestf = HUGE_D;
    int best_i = 1; // 1-based
    for (int i = 1; i <= nn; ++i) {
        if (i % 16 == 0 && est_expired(deadline)) {
            xs.clear(); ys.clear(); ex.clear(); ey.clear();
            return false;
        }
        std::vector<double> cols((size_t)nex * 3, 0.0);
        std::vector<double> coef3(3, 0.0);
        for (int r = 0; r < nex; ++r) {
            cols[0 * nex + r] = 1.0;
            cols[1 * nex + r] = std::cos((double)i * step * ex[r]);
            cols[2 * nex + r] = std::sin((double)i * step * ex[r]);
        }
        std::vector<double> absy(nex);
        for (int r = 0; r < nex; ++r) absy[r] = std::fabs(ey[r]);
        double f;
        linfit_solve(cols, absy, coef3, f, ok);
        if (!ok) f = HUGE_D;
        cols.clear();
        if (f < bestf) { bestf = f; best_i = i; }
    }
    double cmod = (double)best_i * step;
    double carrier = d0;
    ex.clear(); ey.clear();
    std::vector<double> cols2((size_t)xs.size() * 2, 0.0);
    std::vector<double> pq(2, 0.0);
    for (size_t i = 0; i < xs.size(); ++i) {
        cols2[0 * xs.size() + i] = std::sin(carrier * xs[i]);
        cols2[1 * xs.size() + i] = std::cos(cmod * xs[i]) * std::sin(carrier * xs[i]);
    }
    double sse;
    linfit_solve(cols2, ys, pq, sse, ok);
    cols2.clear();
    if (!ok) { xs.clear(); ys.clear(); pq.clear(); return false; }
    if (std::fabs(pq[0]) < 1.0e-300) { xs.clear(); ys.clear(); pq.clear(); return false; }
    out = p0;
    out[shape.roles[0]] = pq[0];
    out[shape.roles[1]] = pq[1] / pq[0];
    out[shape.roles[2]] = cmod;
    out[shape.roles[3]] = carrier;
    xs.clear(); ys.clear(); pq.clear();
    return true;
}

static bool shape_staged(const SfShape &shape, SfProblem &prob,
                        const std::vector<double> &p0, double deadline,
                        std::vector<double> &cand) {
    if (est_expired(deadline)) return false;
    if (prob.has_w) return false;
    int stride = std::max(prob.m / 32, 1);
    std::vector<double> xcol(prob.m);
    for (int i = 0; i < prob.m; ++i) xcol[i] = prob.xmat[i];
    double var_sub = var_over(prob.y_eff, stride);
    double sub_ratio;
    if (var_sub == 0.0) sub_ratio = HUGE_D;
    else sub_ratio = shape_loss_over(shape, p0, xcol, prob.y_eff, stride, prob.m) / var_sub;
    if (!(var_sub > 0.0 && is_finite(var_sub) && sub_ratio >= 0.25)) return false;
    double var_full = var_over(prob.y_eff, 1);
    double loss0 = shape_loss_over(shape, p0, xcol, prob.y_eff, 1, prob.m);
    if (!(var_full > 0.0 && is_finite(var_full))) return false;
    if (!is_finite(loss0) || loss0 / var_full < 0.75) return false;
    switch (shape.kind) {
        case SHAPE_PEAK:
            if (!peak_start(shape, xcol, prob.y_eff, p0, cand)) return false;
            break;
        case SHAPE_CHIRP:
            if (!chirp_start(shape, xcol, prob.y_eff, p0, cand)) return false;
            break;
        default:
            if (!am_start(shape, xcol, prob.y_eff, p0, deadline, cand)) return false;
            break;
    }
    double cand_loss = shape_loss_over(shape, cand, xcol, prob.y_eff, 1, prob.m);
    bool allfin = true;
    for (size_t i = 0; i < cand.size(); ++i) if (!is_finite(cand[i])) allfin = false;
    if (allfin && is_finite(cand_loss) && cand_loss < loss0) return true;
    return false;
}

void shape_staged_start(const SfModelState &model, SfProblem &prob,
                       std::vector<double> &theta0, const SfOpts &opts,
                       double deadline) {
    if (!model.shape.has) return;
    if (prob.m * (int)theta0.size() < 384) return;
    std::vector<double> cand(theta0.size()), clamped(theta0.size());
    if (!shape_staged(model.shape, prob, theta0, deadline, cand)) return;
    clamped = cand;
    if (opts.has_lo || opts.has_hi) {
        for (size_t i = 0; i < theta0.size(); ++i) {
            if (opts.has_lo) clamped[i] = std::max(clamped[i], opts.lo[i]);
            if (opts.has_hi) clamped[i] = std::min(clamped[i], opts.hi[i]);
        }
    }
    bool changed = false;
    for (size_t i = 0; i < theta0.size(); ++i) if (clamped[i] != cand[i]) { changed = true; break; }
    if (changed) {
        cand = clamped;
        std::vector<double> buf(prob.m);
        double sc, s0;
        prob_residual(prob, cand, buf, sc);
        prob_residual(prob, theta0, buf, s0);
        if (!(is_finite(prob_loss(prob, sc)) && prob_loss(prob, sc) < prob_loss(prob, s0))) return;
    }
    theta0 = cand;
}

// ---------- tanh helpers ----------
static void dependence_prog(const SfProgram &prog, std::vector<int> &dep) {
    int nops = prog.nops;
    dep.assign(nops + 1, 0);
    for (int i = 1; i <= nops; ++i) {
        switch (prog.kind[i]) {
            case OP_CONST:
            case OP_VAR:
                dep[i] = 0;
                break;
            case OP_PARAM:
                dep[i] = 1;
                break;
            case OP_UN:
                if (prog.sub[i] == UN_NEG) {
                    if (prog.a[i] < i) dep[i] = dep[prog.a[i]];
                    else dep[i] = 2;
                } else {
                    int cl_a;
                    if (prog.a[i] < i) cl_a = dep[prog.a[i]];
                    else cl_a = 2;
                    if (cl_a != 0) dep[i] = 2;
                    else dep[i] = 0;
                }
                break;
            case OP_POWI: {
                int cl_a;
                if (prog.a[i] < i) cl_a = dep[prog.a[i]];
                else cl_a = 2;
                if (cl_a == 0 || prog.sub[i] == 0) dep[i] = 0;
                else if (prog.sub[i] == 1) dep[i] = cl_a;
                else dep[i] = 2;
                break;
            }
            case OP_SELECT:
                dep[i] = 2;
                break;
            case OP_BIN: {
                int sa, sb;
                if (prog.a[i] < i) sa = dep[prog.a[i]]; else sa = 2;
                if (prog.b[i] < i) sb = dep[prog.b[i]]; else sb = 2;
                double ex_val = 0.0;
                bool has_ex = false;
                if (prog.b[i] >= 1 && prog.b[i] <= prog.nops) {
                    if (prog.kind[prog.b[i]] == OP_CONST) {
                        ex_val = prog.konst[prog.b[i]];
                        has_ex = true;
                    }
                }
                switch (prog.sub[i]) {
                    case BIN_ADD:
                    case BIN_SUB:
                        dep[i] = std::max(sa, sb);
                        break;
                    case BIN_MUL:
                    case BIN_MULZ:
                        dep[i] = std::min(sa + sb, 2);
                        break;
                    case BIN_DIV:
                        if (sb == 0) dep[i] = sa;
                        else dep[i] = 2;
                        break;
                    case BIN_POW:
                        if (has_ex && ex_val == 0.0) dep[i] = 0;
                        else if (sa == 0 && sb == 0) dep[i] = 0;
                        else if (sb == 0 && has_ex && ex_val == 1.0) dep[i] = sa;
                        else dep[i] = 2;
                        break;
                    default:
                        if (sa == 0 && sb == 0) dep[i] = 0;
                        else dep[i] = 2;
                        break;
                }
                break;
            }
            default:
                dep[i] = 0;
                break;
        }
    }
    // dummy ex_kind
    (void)0;
}

bool tanh_root_sign(const SfProgram &prog, double &sign_out) {
    sign_out = 1.0;
    if (prog.nout != 1) return false;
    int out_reg = prog.out_reg.size() > 1 ? prog.out_reg[1] : 0;
    if (out_reg < 1 || out_reg > prog.nops) return false;
    int arg = 0;
    if (prog.kind[out_reg] == OP_UN && prog.sub[out_reg] == UN_TANH) {
        sign_out = 1.0;
        arg = prog.a[out_reg];
    } else if (prog.kind[out_reg] == OP_UN && prog.sub[out_reg] == UN_NEG) {
        int inner = prog.a[out_reg];
        if (inner < 1 || inner > prog.nops) return false;
        if (prog.kind[inner] != OP_UN || prog.sub[inner] != UN_TANH) return false;
        sign_out = -1.0;
        arg = prog.a[inner];
    } else {
        return false;
    }
    std::vector<int> dep;
    dependence_prog(prog, dep);
    if (arg >= 1 && arg <= prog.nops && dep[arg] == 1) return true;
    return false;
}

static void tanh_values(SfProblem &prob, const std::vector<double> &theta,
                       const std::vector<double> &w, bool has_w,
                       const std::vector<char> &dead, std::vector<double> &vals) {
    std::vector<double> out(prob.m);
    double sse_dummy;
    prob_residual(prob, theta, out, sse_dummy);
    for (int i = 0; i < prob.m; ++i) {
        if (!dead[i]) {
            if (has_w) vals[i] = (out[i] + prob.y_eff[i]) / w[i];
            else vals[i] = out[i] + prob.y_eff[i];
        } else {
            vals[i] = out[i];
        }
    }
}

static void probe_point(int64_t seed, int p, std::vector<double> &pt) {
    int64_t s = seed;
    pt.assign(p, 0.0);
    const double denom = std::pow(2.0, 53.0);
    for (int i = 0; i < p; ++i) {
        s = s ^ (s << 13);
        s = s ^ (s >> 7);
        s = s ^ (s << 17);
        int64_t masked = (s >> 11) & (int64_t)0x001FFFFFFFFFFFFFLL;
        pt[i] = 2.0 * ((double)masked / denom) - 1.0;
    }
}

// We need a single probe_point function. Define it as probe_point2 renamed.
// To avoid name conflicts, undefine the bad probe_point by making it call probe_point2? 
// C++ can't overload by same signature. We'll just rename all calls to probe_point2.
// But tanh_candidate calls probe_point. We'll change calls accordingly.

static bool cgls_solve(const std::vector<double> &a, const std::vector<double> &b,
                      double deadline, std::vector<double> &x) {
    int m = (int)b.size();
    int p = (int)x.size();
    bool ok = false;
    if (p == 0 || (int)b.size() != m) return false;
    if ((int)a.size() != m * p) return false;
    std::vector<double> r(m), s(p), dir(p), q(m), sn(p);
    x.assign(p, 0.0);
    r = b;
    for (int jj = 0; jj < p; ++jj) {
        s[jj] = dot8(m, a.data() + (size_t)jj * m, r.data());
    }
    double gamma = 0.0;
    for (int i = 0; i < p; ++i) gamma += s[i] * s[i];
    if (!is_finite(gamma)) return false;
    double s0 = std::sqrt(gamma);
    dir = s;
    int maxit = std::min(4 * p, 200);
    for (int iter = 0; iter < maxit; ++iter) {
        if (est_expired(deadline)) return false;
        q.assign(m, 0.0);
        for (int jj = 0; jj < p; ++jj) {
            double hj = dir[jj];
            if (hj != 0.0) {
                for (int kk = 0; kk < m; ++kk) {
                    q[kk] += hj * a[(size_t)kk + (size_t)jj * m];
                }
            }
        }
        double qq = 0.0;
        for (int i = 0; i < m; ++i) qq += q[i] * q[i];
        if (qq == 0.0) return false;
        double alpha = gamma / qq;
        if (!is_finite(alpha)) return false;
        for (int i = 0; i < p; ++i) x[i] += alpha * dir[i];
        for (int i = 0; i < m; ++i) r[i] -= alpha * q[i];
        for (int jj = 0; jj < p; ++jj) {
            sn[jj] = dot8(m, a.data() + (size_t)jj * m, r.data());
        }
        double gn = 0.0;
        for (int i = 0; i < p; ++i) gn += sn[i] * sn[i];
        if (!is_finite(gn)) return false;
        if (std::sqrt(gn) <= 1.0e-12 * s0) {
            ok = true;
            for (int ii = 0; ii < p; ++ii) if (!is_finite(x[ii])) ok = false;
            return ok;
        }
        double beta = gn / gamma;
        for (int i = 0; i < p; ++i) dir[i] = sn[i] + beta * dir[i];
        s = sn;
        gamma = gn;
    }
    return false;
}

static bool tanh_candidate(SfProblem &prob, const std::vector<double> &y,
                          const std::vector<double> &w, bool has_w, double sign,
                          double deadline, std::vector<double> &cand) {
    int m = prob.m;
    int p = prob.p;
    if (p < 16 || prob.model->nonlin.empty() || (int)y.size() != m) return false;
    if (est_expired(deadline)) return false;
    if (has_w) {
        if ((int)w.size() != m) return false;
        for (int i = 0; i < m; ++i) if (!is_finite(w[i])) return false;
    }
    std::vector<char> dead(m, 0);
    std::vector<double> f0(m), z0(m), vals(m);
    if (has_w) for (int i = 0; i < m; ++i) dead[i] = (w[i] == 0.0) ? 1 : 0;
    else for (int i = 0; i < m; ++i) dead[i] = 0;
    {
        std::vector<double> zero(p, 0.0);
        tanh_values(prob, zero, w, has_w, dead, f0);
    }
    for (int i = 0; i < m; ++i) {
        if (dead[i]) z0[i] = 0.0;
        else {
            double cl = sign * f0[i];
            cl = std::max(-0.999, std::min(0.999, cl));
            z0[i] = std::atanh(cl);
        }
    }
    std::vector<double> a((size_t)m * p, 0.0);
    {
        std::vector<double> zero(p, 0.0);
        prob_jacobian(prob, zero, a);
    }
    double energy = 0.0;
    for (int i = 0; i < m; ++i) {
        if (dead[i]) vals[i] = 0.0;
        else {
            double slope = sign * (1.0 - f0[i] * f0[i]);
            if (has_w) vals[i] = 1.0 / (w[i] * slope);
            else vals[i] = 1.0 / slope;
        }
    }
    for (int j = 0; j < p; ++j) {
        if (j % 16 == 0 && est_expired(deadline)) {
            return false;
        }
        for (int i = 0; i < m; ++i) {
            a[(size_t)i + (size_t)j * m] *= vals[i];
        }
    }
    if (std::any_of(dead.begin(), dead.end(), [](char c){ return c != 0; })) {
        for (int i = 0; i < m; ++i) {
            if (dead[i]) {
                for (int j = 0; j < p; ++j) a[(size_t)i + (size_t)j * m] = 0.0;
            }
        }
    }
    for (int j = 0; j < p; ++j) {
        energy += dot8(m, a.data() + (size_t)j * m, a.data() + (size_t)j * m);
    }
    if (!(is_finite(energy) && energy > 0.0)) return false;

    int probes = (p >= 64) ? 3 : 1;
    std::vector<double> pt(p);
    for (int kk = 0; kk < probes; ++kk) {
        if (est_expired(deadline)) return false;
        probe_point((int64_t)0x0A0761D6478BD642FLL + (int64_t)kk, p, pt);
        tanh_values(prob, pt, w, has_w, dead, vals);
        f0 = z0;
        for (int j = 0; j < p; ++j) {
            for (int i = 0; i < m; ++i) {
                f0[i] += a[(size_t)i + (size_t)j * m] * pt[j];
            }
        }
        double diff = 0.0, norm = 0.0;
        for (int i = 0; i < m; ++i) {
            if (dead[i]) continue;
            double pred = f0[i];
            double zp = sign * vals[i];
            zp = std::max(-0.999, std::min(0.999, zp));
            zp = std::atanh(zp);
            diff += (zp - pred) * (zp - pred);
            norm += zp * zp;
        }
        if (!(is_finite(diff) && std::sqrt(diff) / (1.0 + std::sqrt(norm)) < 1.0e-10)) return false;
    }
    std::vector<double> bvec(m);
    for (int i = 0; i < m; ++i) {
        if (has_w) {
            if (dead[i]) bvec[i] = 0.0;
            else {
                double yi = sign * y[i];
                yi = std::max(-0.999, std::min(0.999, yi));
                bvec[i] = w[i] * (std::atanh(yi) - z0[i]);
            }
            for (int j = 0; j < p; ++j) a[(size_t)i + (size_t)j * m] *= w[i];
        } else {
            double yi = sign * y[i];
            yi = std::max(-0.999, std::min(0.999, yi));
            bvec[i] = std::atanh(yi) - z0[i];
        }
    }
    bool ok = cgls_solve(a, bvec, deadline, cand);
    if (!ok && !est_expired(deadline)) {
        std::vector<double> resid(m);
        linear_fit(a.data(), m, p, bvec.data(), resid.data(), cand.data(), ok);
    }
    if (ok) {
        for (int i = 0; i < p; ++i) if (!is_finite(cand[i])) ok = false;
    }
    return ok;
}

void tanh_try_start(SfProblem &prob, std::vector<double> &theta0, const SfOpts &opts,
                   bool has_gate, double sign, const std::vector<double> &y,
                   const std::vector<double> &w, bool has_w, double deadline) {
    if (!has_gate) return;
    std::vector<double> cand(theta0.size());
    std::vector<double> buf(prob.m);
    bool ok = tanh_candidate(prob, y, w, has_w, sign, deadline, cand);
    if (!ok) return;
    if (opts.has_lo || opts.has_hi) {
        for (size_t i = 0; i < theta0.size(); ++i) {
            if (opts.has_lo) cand[i] = std::max(cand[i], opts.lo[i]);
            if (opts.has_hi) cand[i] = std::min(cand[i], opts.hi[i]);
        }
    }
    double sc, s0;
    prob_residual(prob, cand, buf, sc);
    prob_residual(prob, theta0, buf, s0);
    double lc = prob_loss(prob, sc);
    double l0 = prob_loss(prob, s0);
    bool allfin = true;
    for (size_t i = 0; i < cand.size(); ++i) if (!is_finite(cand[i])) allfin = false;
    if (allfin && is_finite(lc) && lc < l0 && lc <= 1.0e-6 * l0) {
        theta0 = cand;
    }
}


