// Tracker, the LM loop, variable projection, and solver routing.
// Literal translation of fortran/sf_solver.f90 (branch experimental-fortran).
#include "sf_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

#include "sf_model.hpp"

// LAPACK (Fortran ABI) used directly in jac_cb (projected Jacobian path).
extern "C" {
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t transa_len,
            size_t transb_len);
void dormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k,
             const double *a, const int *lda, const double *tau, double *c, const int *ldc,
             double *work, const int *lwork, int *info, size_t side_len, size_t trans_len);
}

namespace {

int64_t elapsed_ns(const SfTracker &tr) {
    int64_t cnt = mono_now_ns();
    int64_t diff = cnt - tr.t0_count;
    int64_t rate = tr.rate;
    return (diff / rate) * 1000000000LL + ((diff - (diff / rate) * rate) * 1000000000LL) / rate;
}

int64_t deadline_ns_from_ms(double ms) {
    if (!(ms == ms) || ms <= 0.0) return 0;
    double prod = ms * 1.0e6;
    if (!is_finite(prod) || prod >= 1.8446744073709552e19) {
        return std::numeric_limits<int64_t>::max();
    }
    return (int64_t)prod;
}

} // namespace

void clock_count(int64_t &cnt, int64_t &rate) {
    cnt = mono_now_ns();
    rate = 1000000000LL;
}

double tracker_elapsed_ms(const SfTracker &tr) {
    return (double)elapsed_ns(tr) / 1.0e6;
}

void tracker_init(SfTracker &tr, double deadline_ms, double inv_scale) {
    tr.t0_count = mono_now_ns();
    tr.rate = 1000000000LL;
    tr.deadline_ns = deadline_ns_from_ms(deadline_ms);
    tr.check_every = 0;
    tr.checks_to_skip = 0;
    tr.inv_scale = inv_scale;
    tr.best_loss = std::numeric_limits<double>::max(); // huge(1.0_real64)
    tr.has_best = false;
    tr.best_theta.clear();
    tr.hist_t.clear();
    tr.hist_loss.clear();
    tr.hist_n = 0;
    tr.hist_cap = 0;
    tr.nfev = 0;
    tr.steps = 0;
    tr.n_nonfinite = 0;
    tr.record_history = true;
    tr.reason = RS_NONE;
}

void tracker_free(SfTracker &tr) {
    tr.best_theta.clear();
    tr.hist_t.clear();
    tr.hist_loss.clear();
}

void tracker_size_check(SfTracker &tr, int m, int p) {
    if (tr.check_every != 0) return;
    int w = m * p;
    if (w <= 128) tr.check_every = 8;
    else if (w <= 512) tr.check_every = 4;
    else if (w <= 2048) tr.check_every = 2;
    else tr.check_every = 1;
    tr.checks_to_skip = 0;
}

void tracker_check_now(const SfTracker &tr, bool &hit) {
    hit = elapsed_ns(tr) >= tr.deadline_ns;
}

void tracker_sampled_check(SfTracker &tr, bool &hit) {
    hit = false;
    if (tr.checks_to_skip > 0) {
        tr.checks_to_skip = tr.checks_to_skip - 1;
        return;
    }
    tracker_check_now(tr, hit);
    if (hit) return;
    int every = tr.check_every;
    if (every <= 0) every = 1;
    tr.checks_to_skip = every - 1;
}

static void hist_append(SfTracker &tr, double tms, double loss) {
    if (tr.hist_n >= tr.hist_cap) {
        int new_cap = std::max(16, 2 * tr.hist_cap);
        std::vector<double> nt(new_cap, 0.0);
        std::vector<double> nl(new_cap, 0.0);
        for (int i = 0; i < tr.hist_n; ++i) {
            nt[i] = tr.hist_t[i];
            nl[i] = tr.hist_loss[i];
        }
        tr.hist_t = std::move(nt);
        tr.hist_loss = std::move(nl);
        tr.hist_cap = new_cap;
    }
    tr.hist_t[tr.hist_n] = tms;
    tr.hist_loss[tr.hist_n] = loss;
    tr.hist_n = tr.hist_n + 1;
}

double tracker_record(SfTracker &tr, const std::vector<double> &theta, double sse) {
    double loss = sse * tr.inv_scale;
    if (!is_finite(loss)) {
        tr.n_nonfinite = tr.n_nonfinite + 1;
        return loss;
    }
    if (loss < tr.best_loss) {
        if (tr.record_history) hist_append(tr, tracker_elapsed_ms(tr), loss);
        tr.best_loss = loss;
        if (!tr.has_best || tr.best_theta.size() != theta.size()) {
            tr.best_theta = theta;
            tr.has_best = true;
        } else {
            for (size_t i = 0; i < theta.size(); ++i) tr.best_theta[i] = theta[i];
        }
    }
    return loss;
}

void opts_free(SfOpts &o) {
    o.lo.clear();
    o.hi.clear();
    o.has_lo = false;
    o.has_hi = false;
}

void lm_solve(SfProblem &prob, SfTracker &tr, int mode, const std::vector<double> &x0,
              const SfOpts &o, int &status, int &reason, std::string &msg, bool &zero_rank) {
    msg.clear();
    reason = RS_NONE;
    status = ST_FAILURE;
    zero_rank = false;

    const std::vector<int> &nl = prob.model->nonlin;
    int p = prob.p;
    int m = prob.m;
    int k = (int)prob.model->linear.size();
    int n = (mode == MODE_VARPRO) ? (int)nl.size() : p;
    bool bounded = o.has_lo || o.has_hi;

    std::vector<double> x = x0;
    std::vector<double> r(m, 0.0);
    std::vector<double> js((size_t)m * (size_t)n, 0.0);
    std::vector<double> d(n, 0.0);
    std::vector<double> cnorm(n, 0.0);
    std::vector<double> grad(n, 0.0);
    std::vector<double> step(n, 0.0);
    std::vector<double> xt(n, 0.0);
    std::vector<double> rt(m, 0.0);
    std::vector<double> delta(n, 0.0);

    std::vector<double> theta_full(p, 0.0);
    std::vector<double> phi((size_t)m * (size_t)std::max(1, k), 0.0);
    std::vector<double> xtd_buf((size_t)std::max(1, k) * (size_t)std::max(1, n), 0.0);
    std::vector<double> bmat_buf((size_t)std::max(1, k) * (size_t)std::max(1, n), 0.0);
    std::vector<double> utd_buf((size_t)std::max(1, k) * (size_t)std::max(1, n), 0.0);
    std::vector<double> jd(m, 0.0);
    std::vector<double> sub_buf(std::max(1, n), 0.0);
    std::vector<double> alpha_cur(std::max(1, k), 0.0);
    std::vector<double> alpha_trial(std::max(1, k), 0.0);

    SfProjection proj_cur;
    SfProjection proj_trial;
    bool has_cur = false;
    bool has_trial = false;
    SfLmfac fac;

    double sse = 0.0;
    double sse_t = 0.0;
    double floor_sse = 0.0;
    double pred = 0.0;
    double rho = 0.0;
    double cosine = 0.0;
    double xs_norm = 0.0;
    double lambda = -1.0;
    double growth = 2.0;
    bool progressed = false;
    bool hit = false;
    bool ok = true;
    bool clipped = false;
    bool small_f = false;
    int free_list[1024];
    int nfree = n;

    auto nonfinite_abort = [&](bool prog_flag) {
        tr.n_nonfinite = tr.n_nonfinite + 1;
        if (prog_flag) {
            status = ST_STALLED;
            msg.clear();
        } else {
            status = ST_FAILURE;
            msg = "non-finite Jacobian";
        }
    };

    auto resid_cb = [&](const std::vector<double> &xv, std::vector<double> &rv,
                        double &ssev, bool &hitv) {
        ssev = 0.0;
        hitv = false;
        if (mode == MODE_FULL) {
            tracker_sampled_check(tr, hitv);
            if (hitv) return;
            tr.nfev = tr.nfev + 1;
            prob_residual(prob, xv, rv, ssev);
            (void)tracker_record(tr, xv, ssev);
        } else {
            tracker_sampled_check(tr, hitv);
            if (hitv) return;
            for (int ii = 0; ii < (int)nl.size(); ++ii) {
                theta_full[nl[ii]] = xv[ii];
            }
            for (int ii = 0; ii < k; ++ii) {
                theta_full[prob.model->linear[ii]] = 0.0;
            }
            prob_sep_target(prob, theta_full, rv, phi);
            proj_free(proj_trial);
            bool okp = false;
            // projected_fit only reads b, so rv itself is the target buffer
            projected_fit(phi.data(), m, k, rv.data(), alpha_trial.data(), proj_trial, okp);
            if (!okp) {
                has_trial = false;
                double infv = inf_value();
                for (int i = 0; i < m; ++i) rv[i] = infv;
                ssev = infv;
            } else {
                has_trial = true;
                for (int i = 0; i < m; ++i) rv[i] = -rv[i];
                for (int ii = 0; ii < k; ++ii) {
                    const double *phicol = phi.data() + (size_t)ii * m;
                    double ai = alpha_trial[ii];
                    for (int i = 0; i < m; ++i) rv[i] += ai * phicol[i];
                }
                ssev = dot8(m, rv.data(), rv.data());
                for (int ii = 0; ii < k; ++ii) {
                    theta_full[prob.model->linear[ii]] = alpha_trial[ii];
                }
            }
            tr.nfev = tr.nfev + 1;
            if (has_trial) {
                (void)tracker_record(tr, theta_full, ssev);
            } else {
                tr.n_nonfinite = tr.n_nonfinite + 1;
                ssev = inf_value();
            }
        }
    };

    auto accept_cb = [&]() {
        if (mode != MODE_VARPRO) return;
        if (has_trial) {
            proj_free(proj_cur);
            proj_cur.kind = proj_trial.kind;
            proj_cur.L = std::move(proj_trial.L);
            proj_cur.keep = std::move(proj_trial.keep);
            proj_cur.fac.ok = proj_trial.fac.ok;
            proj_cur.fac.m = proj_trial.fac.m;
            proj_cur.fac.n = proj_trial.fac.n;
            proj_cur.fac.r = proj_trial.fac.r;
            proj_cur.fac.s = std::move(proj_trial.fac.s);
            proj_cur.fac.v = std::move(proj_trial.fac.v);
            proj_cur.fac.g = std::move(proj_trial.fac.g);
            proj_cur.fac.u = std::move(proj_trial.fac.u);
            proj_cur.fac.has_u = proj_trial.fac.has_u;
            proj_cur.fac.smax = proj_trial.fac.smax;
            proj_cur.fac.tol = proj_trial.fac.tol;
            proj_cur.fac.has_qr = proj_trial.fac.has_qr;
            proj_cur.fac.qr_a = std::move(proj_trial.fac.qr_a);
            proj_cur.fac.qr_tau = std::move(proj_trial.fac.qr_tau);
            proj_cur.fac.qr_ur = std::move(proj_trial.fac.qr_ur);
            // preserve warm/ws caches in proj_cur.fac as they are (they survive factor_free)
            proj_cur.fac.warm = proj_trial.fac.warm;
            proj_cur.fac.v_warm = std::move(proj_trial.fac.v_warm);
            proj_cur.fac.ws = std::move(proj_trial.fac.ws);
            proj_cur.fac.iws = std::move(proj_trial.fac.iws);
            proj_cur.fac.ws_m = proj_trial.fac.ws_m;
            proj_cur.fac.ws_n = proj_trial.fac.ws_n;
            proj_cur.fac.lw_qrf = proj_trial.fac.lw_qrf;
            proj_cur.fac.lw_svd = proj_trial.fac.lw_svd;
            proj_cur.fac.lw_org = proj_trial.fac.lw_org;
            proj_cur.fac.lw_psvd = proj_trial.fac.lw_psvd;

            proj_trial.fac.ok = false;
            proj_trial.fac.has_u = false;
            proj_trial.fac.has_qr = false;
            proj_trial.fac.warm = false;
            // keep proj_trial caches cleared by moves; that's fine (fresh next time)

            for (int i = 0; i < k; ++i) alpha_cur[i] = alpha_trial[i];
            has_cur = true;
            has_trial = false;
        }
    };

    auto jac_cb = [&](const std::vector<double> &xv, std::vector<double> &jac,
                      bool &okv, bool &hitv) {
        okv = true;
        hitv = false;
        tracker_sampled_check(tr, hitv);
        if (hitv) return;
        if (mode == MODE_FULL) {
            prob_jacobian(prob, xv, jac);
            return;
        }
        if (!has_cur) { okv = false; return; }
        for (int ii = 0; ii < (int)nl.size(); ++ii) {
            theta_full[nl[ii]] = xv[ii];
        }
        for (int ii = 0; ii < k; ++ii) {
            theta_full[prob.model->linear[ii]] = alpha_cur[ii];
        }
        // projected Jacobian is built in place in jac
        prob_jacobian_nonlin(prob, theta_full, jac);
        int nn2 = (int)nl.size();
        if (proj_cur.kind == 1) {
            const double one = 1.0;
            const double zero = 0.0;
            const double mone = -1.0;
            // bmat = Phi^T D  (k x nn2)
            dgemm_("T", "N", &k, &nn2, &m, &one, phi.data(), &m, jac.data(), &m, &zero,
                   bmat_buf.data(), &k, (size_t)1, (size_t)1);
            // solve L * xtd = bmat
            // cho_solve_mat expects (L, n=k, B(k,nn2), kcols=nn2, X)
            cho_solve_mat(proj_cur.L, k, bmat_buf, nn2, xtd_buf);
            // jac = jac - Phi * xtd
            dgemm_("N", "N", &m, &nn2, &k, &mone, phi.data(), &m, xtd_buf.data(), &k, &one,
                   jac.data(), &m, (size_t)1, (size_t)1);
        } else if (proj_cur.kind == 2) {
            if (!proj_cur.fac.has_u) {
                int nn3 = proj_cur.fac.n;
                int mm3 = proj_cur.fac.m;
                int ncol3 = nn3;
                if (!proj_cur.keep.empty()) {
                    int nk3 = (int)proj_cur.keep.size();
                    if (nk3 > 0 && nk3 < nn3 && proj_cur.keep[nk3 - 1] == nk3 - 1) ncol3 = nk3;
                }
                if (proj_cur.fac.has_qr && ncol3 < nn3 && nn3 >= 24 && nn3 < 40) {
                    factor_form_u_blocked(proj_cur.fac, ncol3);
                } else if (proj_cur.fac.has_qr && (nn3 >= 40 || ncol3 < nn3)) {
                    proj_cur.fac.u.resize((size_t)mm3 * (size_t)nn3);
                    // u(1:nn3,1:ncol3) = qr_ur(:,1:ncol3); dormqr below
                    // overwrites exactly those columns, and the rest are unread.
                    for (int col = 0; col < ncol3; ++col) {
                        for (int row = 0; row < nn3; ++row) {
                            proj_cur.fac.u[(size_t)col * mm3 + row] = proj_cur.fac.qr_ur[(size_t)col * nn3 + row];
                        }
                    }
                    double workq = 0.0;
                    int lw = -1;
                    int inf3 = 0;
                    dormqr_("L", "N", &mm3, &ncol3, &nn3, proj_cur.fac.qr_a.data(), &mm3,
                            proj_cur.fac.qr_tau.data(), proj_cur.fac.u.data(), &mm3, &workq, &lw,
                            &inf3, (size_t)1, (size_t)1);
                    lw = (int)workq + 1;
                    if ((int)proj_cur.fac.qr_wk.size() < lw) proj_cur.fac.qr_wk.assign(lw, 0.0);
                    dormqr_("L", "N", &mm3, &ncol3, &nn3, proj_cur.fac.qr_a.data(), &mm3,
                            proj_cur.fac.qr_tau.data(), proj_cur.fac.u.data(), &mm3,
                            proj_cur.fac.qr_wk.data(), &lw, &inf3, (size_t)1, (size_t)1);
                    if (inf3 == 0) {
                        proj_cur.fac.has_u = true;
                    } else {
                        proj_cur.fac.u.clear();
                        factor_form_u(proj_cur.fac);
                    }
                } else {
                    factor_form_u(proj_cur.fac);
                }
            }
            if (!proj_cur.fac.has_u) { okv = false; return; }
            int nk = (int)proj_cur.keep.size();
            if (nk > 0) {
                if (proj_cur.keep[nk - 1] == nk - 1) {
                    // leading prefix
                    const double one = 1.0;
                    const double zero = 0.0;
                    const double mone = -1.0;
                    // utd = U(:,1:nk)^T * jac  (nk x nn2)
                    dgemm_("T", "N", &nk, &nn2, &m, &one, proj_cur.fac.u.data(), &m, jac.data(), &m,
                           &zero, utd_buf.data(), &k, (size_t)1, (size_t)1);
                    // jac = jac - U(:,1:nk) * utd
                    dgemm_("N", "N", &m, &nn2, &nk, &mone, proj_cur.fac.u.data(), &m, utd_buf.data(), &k,
                           &one, jac.data(), &m, (size_t)1, (size_t)1);
                } else {
                    // non-prefix keep: manual loops
                    for (int jj = 0; jj < nn2; ++jj) {
                        for (int ii = 0; ii < nk; ++ii) {
                            int col = proj_cur.keep[ii]; // 0-based singular index
                            utd_buf[(size_t)jj * k + ii] = dot8(m,
                                proj_cur.fac.u.data() + (size_t)col * m,
                                jac.data() + (size_t)jj * m);
                        }
                    }
                    for (int jj = 0; jj < nn2; ++jj) {
                        for (int kk2 = 0; kk2 < nk; ++kk2) {
                            int col = proj_cur.keep[kk2];
                            double coeff = utd_buf[(size_t)jj * k + kk2];
                            double *jcol = jac.data() + (size_t)jj * m;
                            const double *ucol = proj_cur.fac.u.data() + (size_t)col * m;
                            for (int i = 0; i < m; ++i) jcol[i] -= coeff * ucol[i];
                        }
                    }
                }
            }
        } else {
            okv = false;
        }
    };

    auto scale_cosine = [&](std::vector<double> &jsv, std::vector<double> &dv,
                            const std::vector<double> &rv, double ssev,
                            std::vector<double> &cnv, std::vector<double> &grv,
                            double &cosv, bool &okv) {
        okv = true;
        cosv = 0.0;
        int nn3 = n;
        int mm3 = m;
        for (int jj = 0; jj < nn3; ++jj) {
            double *col = jsv.data() + (size_t)jj * mm3;
            double norm = std::sqrt(dot8(mm3, col, col));
            if (!is_finite(norm)) {
                double big = 0.0;
                for (int i = 0; i < mm3; ++i) {
                    double av = std::abs(col[i]);
                    if (av > big) big = av;
                }
                bool any_nonfinite = false;
                for (int i = 0; i < mm3; ++i) {
                    if (!is_finite(col[i])) { any_nonfinite = true; break; }
                }
                if (any_nonfinite) { okv = false; return; }
                if (big == 0.0) { okv = false; return; }
                double sumsq = 0.0;
                for (int i = 0; i < mm3; ++i) {
                    double v = col[i] / big;
                    sumsq += v * v;
                }
                norm = big * std::sqrt(sumsq);
            }
            if (norm > 0.0) {
                if (norm > dv[jj]) dv[jj] = norm;
            } else {
                if (1.0 > dv[jj]) dv[jj] = 1.0;
            }
            double invd = 1.0 / dv[jj];
            for (int i = 0; i < mm3; ++i) col[i] *= invd;
            if (norm > 0.0) cnv[jj] = norm / dv[jj];
            else cnv[jj] = 0.0;
            grv[jj] = dot8(mm3, col, rv.data());
        }
        double rn = std::sqrt(ssev);
        for (int jj = 0; jj < nn3; ++jj) {
            if (cnv[jj] > 0.0) {
                double v = std::abs(grv[jj]) / (cnv[jj] * rn);
                if (v > cosv) cosv = v;
            }
        }
    };

    auto free_cosine = [&](const std::vector<double> &xv, const std::vector<double> &jsv,
                           const std::vector<double> &rv, const std::vector<double> &grv,
                           const SfOpts &ov, int *freev, int &nfreev, double &cosv) {
        int nn4 = (int)xv.size();
        double rn = std::sqrt(dot8((int)rv.size(), rv.data(), rv.data()));
        nfreev = 0;
        cosv = 0.0;
        for (int jj = 0; jj < nn4; ++jj) {
            double lo = -std::numeric_limits<double>::max();
            double hi = std::numeric_limits<double>::max();
            if (ov.has_lo) lo = ov.lo[jj];
            if (ov.has_hi) hi = ov.hi[jj];
            if ((xv[jj] <= lo && grv[jj] > 0.0) || (xv[jj] >= hi && grv[jj] < 0.0)) continue;
            freev[nfreev] = jj; // 0-based
            nfreev = nfreev + 1;
            double cn = std::sqrt(dot8((int)rv.size(), jsv.data() + (size_t)jj * (int)rv.size(), jsv.data() + (size_t)jj * (int)rv.size()));
            if (cn > 0.0 && rn > 0.0) {
                double v = std::abs(grv[jj]) / (cn * rn);
                if (v > cosv) cosv = v;
            }
        }
    };

    // initial residual
    resid_cb(x, r, sse, hit);
    if (hit) { status = ST_DEADLINE; goto cleanup; }
    if (!is_finite(sse)) { status = ST_FAILURE; msg = "non-finite initial residual"; goto cleanup; }
    accept_cb();
    if (tr.inv_scale != 0.0) {
        floor_sse = o.loss_floor / tr.inv_scale;
    } else {
        floor_sse = std::numeric_limits<double>::max();
    }
    lambda = -1.0;
    growth = 2.0;
    progressed = false;

    while (true) {
        if (sse <= floor_sse) {
            status = ST_CONVERGED; reason = RS_EXACT; tr.reason = RS_EXACT;
            break;
        }
        jac_cb(x, js, ok, hit);
        if (hit) { status = ST_DEADLINE; break; }
        if (!ok) { nonfinite_abort(progressed); break; }
        scale_cosine(js, d, r, sse, cnorm, grad, cosine, ok);
        if (!ok) { nonfinite_abort(progressed); break; }
        nfree = n;
        if (bounded) {
            free_cosine(x, js, r, grad, o, free_list, nfree, cosine);
        }
        if (cosine <= o.gtol) {
            status = ST_CONVERGED; reason = RS_GTOL; tr.reason = RS_GTOL;
            break;
        }
        // factorise selected columns
        {
            std::vector<double> jsr;
            const double *jmat_ptr = js.data();
            bool use_grad_flag = true;
            int sel_n = n;
            if (bounded && nfree < n) {
                sel_n = nfree;
                jsr.assign((size_t)m * (size_t)sel_n, 0.0);
                for (int jj = 0; jj < sel_n; ++jj) {
                    int src = free_list[jj]; // 0-based
                    std::copy(js.data() + (size_t)src * m,
                              js.data() + (size_t)src * m + m,
                              jsr.data() + (size_t)jj * m);
                }
                jmat_ptr = jsr.data();
                use_grad_flag = false;
            } else {
                sel_n = n;
                jmat_ptr = js.data();
                use_grad_flag = true;
            }
            double scale = 0.0;
            lmfac_new(jmat_ptr, m, sel_n, r.data(), grad.data(), use_grad_flag, scale, fac);
            if (fac.kind == 0) {
                status = ST_FAILURE;
                msg = "factorisation failed";
                break;
            }
            // xs_norm = sqrt(dot8(n, delta, delta)) where delta = x*d
            for (int i = 0; i < n; ++i) delta[i] = x[i] * d[i];
            xs_norm = std::sqrt(dot8(n, delta.data(), delta.data()));
            if (lambda < 0.0) lambda = o.tau * scale * scale;

            bool inner_break_outer = false;
            while (true) {
                if (bounded && nfree < n) {
                    // step on selected free columns
                    pred = lmfac_step(fac, jmat_ptr, m, sel_n, lambda, sub_buf.data());
                    for (int i = 0; i < n; ++i) step[i] = 0.0;
                    for (int jj = 0; jj < sel_n; ++jj) {
                        step[free_list[jj]] = sub_buf[jj];
                    }
                } else {
                    pred = lmfac_step(fac, jmat_ptr, m, sel_n, lambda, step.data());
                }
                if (std::sqrt(dot8(n, step.data(), step.data())) <= o.xtol * (o.xtol + xs_norm)) {
                    status = ST_CONVERGED; reason = RS_XTOL; tr.reason = RS_XTOL;
                    inner_break_outer = true;
                    break;
                }
                for (int i = 0; i < n; ++i) xt[i] = x[i] + step[i] / d[i];
                clipped = false;
                if (bounded) {
                    for (int jj = 0; jj < nfree; ++jj) {
                        int i = free_list[jj];
                        double lo = -std::numeric_limits<double>::max();
                        double hi = std::numeric_limits<double>::max();
                        if (o.has_lo) lo = o.lo[i];
                        if (o.has_hi) hi = o.hi[i];
                        double v = std::min(std::max(xt[i], lo), hi);
                        if (v != xt[i]) clipped = true;
                        xt[i] = v;
                    }
                }
                if (clipped) {
                    for (int i = 0; i < n; ++i) delta[i] = xt[i] - x[i];
                    for (int i = 0; i < n; ++i) step[i] = delta[i] * d[i];
                    // jd = js * step  (m x n) * (n)
                    for (int i = 0; i < m; ++i) {
                        double sum = 0.0;
                        for (int jcol = 0; jcol < n; ++jcol) {
                            sum += js[(size_t)jcol * m + i] * step[jcol];
                        }
                        jd[i] = sum;
                    }
                    // pred = -2*dot(r,jd) - dot(jd,jd)  (dot_product, not dot8)
                    double dotrjd = 0.0;
                    double dotjdjd = 0.0;
                    for (int i = 0; i < m; ++i) { dotrjd += r[i] * jd[i]; dotjdjd += jd[i] * jd[i]; }
                    pred = -2.0 * dotrjd - dotjdjd;
                }
                resid_cb(xt, rt, sse_t, hit);
                if (hit) {
                    status = ST_DEADLINE;
                    inner_break_outer = true;
                    break;
                }
                if (is_finite(sse_t) && sse_t < sse) {
                    if (clipped && pred <= 0.0) {
                        rho = 0.0;
                    } else if (pred == 0.0) {
                        rho = std::numeric_limits<double>::max(); // huge
                    } else {
                        rho = (sse - sse_t) / pred;
                    }
                    double t = 2.0 * rho - 1.0;
                    double cube = t * t * t;
                    lambda = lambda * std::max(1.0 / 3.0, 1.0 - cube);
                    growth = 2.0;
                    break; // exit inner
                }
                lambda = lambda * growth;
                growth = growth * 2.0;
                if (!is_finite(lambda) || lambda > LAMBDA_CEIL_CONST * scale * scale) {
                    status = ST_STALLED; reason = RS_NONE;
                    inner_break_outer = true;
                    break;
                }
            }
            lmfac_free(fac);
            if (inner_break_outer) break;
        }
        small_f = (sse - sse_t <= o.ftol * sse) && (pred <= o.ftol * sse);
        // xt/rt are fully overwritten by the next resid_cb, so swap instead of
        // copying the m-vectors (x = xt; r = rt touched O(m) per accepted step)
        x.swap(xt);
        r.swap(rt);
        sse = sse_t;
        accept_cb();
        tr.steps = tr.steps + 1;
        progressed = true;
        if (small_f) {
            status = ST_CONVERGED; reason = RS_FTOL; tr.reason = RS_FTOL;
            break;
        }
    }

    if (mode == MODE_VARPRO) {
        if (has_cur && proj_cur.kind == 2) {
            zero_rank = proj_cur.keep.empty();
        }
    }

cleanup:
    proj_free(proj_cur);
    proj_free(proj_trial);
    lmfac_dispose(fac);
    return;
}

static void solve_linear(SfProblem &prob, SfTracker &tr, int &status, int &reason, std::string &msg) {
    msg.clear(); reason = RS_NONE; status = ST_FAILURE;
    bool hit = false;
    tracker_sampled_check(tr, hit);
    if (hit) { status = ST_DEADLINE; return; }
    tr.nfev = tr.nfev + 1;
    int m = prob.m;
    int k = (int)prob.model->linear.size();
    std::vector<double> theta0(prob.p, 0.0);
    std::vector<double> target(m, 0.0);
    std::vector<double> phi((size_t)m * (size_t)k, 0.0);
    std::vector<double> residual(m, 0.0);
    std::vector<double> alpha(k, 0.0);
    std::vector<double> theta(prob.p, 0.0);

    prob_sep_target(prob, theta0, target, phi);
    bool ok = false;
    linear_fit(phi.data(), m, k, target.data(), residual.data(), alpha.data(), ok);
    if (!ok) {
        tr.n_nonfinite = tr.n_nonfinite + 1;
        status = ST_FAILURE; msg = "non-finite linear solve";
        return;
    }
    for (int i = 0; i < k; ++i) {
        theta[prob.model->linear[i]] = alpha[i];
    }
    double sse = 0.0;
    for (int i = 0; i < m; ++i) sse += residual[i] * residual[i];
    (void)tracker_record(tr, theta, sse);
    if (is_finite(sse)) {
        status = ST_CONVERGED; reason = RS_LINEAR; tr.reason = RS_LINEAR;
    } else {
        status = ST_FAILURE; msg = "non-finite linear solve";
    }
}

void fit_with_opts(SfProblem &prob, const std::vector<double> &theta0, SfTracker &tr,
                   const SfOpts &o, int &status, int &reason, std::string &msg) {
    msg.clear(); reason = RS_NONE; status = ST_FAILURE;
    tracker_size_check(tr, prob.m, prob.p);
    bool lin_bounded = false;
    for (int i = 0; i < (int)prob.model->linear.size(); ++i) {
        int kpar = prob.model->linear[i]; // 0-based
        if (o.has_lo && o.lo[kpar] != -std::numeric_limits<double>::max() &&
            o.lo[kpar] != -inf_value()) lin_bounded = true;
        if (o.has_hi && o.hi[kpar] != std::numeric_limits<double>::max() &&
            o.hi[kpar] != inf_value()) lin_bounded = true;
    }
    bool zr = false;
    if (prob.model->linear.empty() || !prob.model->has_sep || lin_bounded) {
        lm_solve(prob, tr, MODE_FULL, theta0, o, status, reason, msg, zr);
        return;
    }
    const std::vector<int> &nl = prob.model->nonlin;
    if (nl.empty()) {
        solve_linear(prob, tr, status, reason, msg);
        return;
    }
    SfOpts vp_opts = o;
    if (o.has_lo) {
        vp_opts.lo.assign(nl.size(), 0.0);
        for (int i = 0; i < (int)nl.size(); ++i) {
            vp_opts.lo[i] = o.lo[nl[i]];
        }
    }
    if (o.has_hi) {
        vp_opts.hi.assign(nl.size(), 0.0);
        for (int i = 0; i < (int)nl.size(); ++i) {
            vp_opts.hi[i] = o.hi[nl[i]];
        }
    }
    std::vector<double> beta0(nl.size(), 0.0);
    for (int i = 0; i < (int)nl.size(); ++i) {
        beta0[i] = theta0[nl[i]];
    }
    lm_solve(prob, tr, MODE_VARPRO, beta0, vp_opts, status, reason, msg, zr);
    opts_free(vp_opts);
    if ((status == ST_CONVERGED || status == ST_STALLED) && zr) {
        lm_solve(prob, tr, MODE_FULL, theta0, o, status, reason, msg, zr);
    }
}
