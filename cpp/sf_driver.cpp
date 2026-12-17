// Compile orchestration and the single-fit driver (fit_one), evaluate.
// Literal translation of fortran/sf_driver.f90.
#include "sf_driver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "sf_graph.hpp"
#include "sf_model.hpp"

// LAPACK
extern "C" {
void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau,
             double *work, const int *lwork, int *info);
}

double nan_value() {
    uint64_t bits = 0x7FF8000000000000ULL;
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void model_free(SfModelState *&model) {
    if (!model) return;
    model->prog_f.free();
    model->prog_fj.free();
    model->prog_fj_nonlin.free();
    model->prog_sep.free();
    delete model;
    model = nullptr;
}

void compile_model(const std::string &expr, const std::vector<std::string> &vars128, int nvars,
                  bool has_params, const std::vector<std::string> &params128, int nparams_in,
                  SfModelState *&model, std::string &err, bool &ok) {
    ok = false;
    err.clear();
    model = nullptr;
    // check param/var name collision
    if (has_params) {
        for (int i = 0; i < nparams_in; ++i) {
            for (int j = 0; j < nvars; ++j) {
                if (params128[i] == vars128[j]) {
                    err = "'" + params128[i] + "' is both a variable and a parameter";
                    return;
                }
            }
        }
    }
    SfGraphT g;
    graph_init(g);
    SfParser parser;
    int nparams_arg = has_params ? nparams_in : 0;
    parser_init(parser, g, (int)expr.size() + 16, vars128, nvars, params128, nparams_arg, has_params);
    bool lexok = false;
    lex_expr(expr, (int)expr.size(), parser, lexok);
    if (!lexok) {
        err = parser.err;
        parser_free(parser);
        // graph dealloc
        if (g.kind.size()) { g.kind.clear(); g.sub.clear(); g.a.clear(); g.b.clear(); g.c.clear(); g.konst.clear(); }
        g.n = 0; g.cap = 0;
        return;
    }
    int f = parser_expression(parser);
    if (parser.failed) {
        err = parser.err;
        parser_free(parser);
        if (g.kind.size()) { g.kind.clear(); g.sub.clear(); g.a.clear(); g.b.clear(); g.c.clear(); g.konst.clear(); }
        g.n = 0; g.cap = 0;
        return;
    }
    if (parser.pos < parser.ntok) {
        err = "unexpected token after the expression";
        parser_free(parser);
        if (g.kind.size()) { g.kind.clear(); g.sub.clear(); g.a.clear(); g.b.clear(); g.c.clear(); g.konst.clear(); }
        g.n = 0; g.cap = 0;
        return;
    }
    int n = parser.nparams;
    if (n == 0) {
        err = "the expression has no parameters";
        parser_free(parser);
        if (g.kind.size()) { g.kind.clear(); g.sub.clear(); g.a.clear(); g.b.clear(); g.c.clear(); g.konst.clear(); }
        g.n = 0; g.cap = 0;
        return;
    }
    model = new SfModelState();
    model->params.assign(n + 1, std::string());
    model->variables.assign(std::max(1, nvars) + 1, std::string()); // 1-based; store at 1..nvars
    // Actually model->variables is vector<string> 1-based per types (params/variables 1-based). types use vector<string> params, variables; indexing 1-based implies size n+1? Existing code? Let's check: SfModelState has vector<string> params, variables; comments 1-based. Existing model code likely sizes n+1? Let's check sf_model.cpp compile? Search.
    for (int i = 1; i <= n; ++i) model->params[i] = parser.params[i]; // parser.params is 1-based vector? Need check size.
    for (int i = 1; i <= nvars; ++i) model->variables[i] = vars128[i - 1]; // vars128 0-based vector
    model->nparams = n;
    model->nvars = nvars;
    parser_free(parser);
    std::vector<int> grads(n + 1, 0);
    for (int j = 0; j < n; ++j) {
        int nmemo = 0;
        std::vector<int> mkeys, mvals;
        grads[j + 1] = graph_diff(g, f, j, mkeys, mvals, nmemo);
    }
    std::vector<int> gvec(n);
    for (int i = 0; i < n; ++i) gvec[i] = grads[i + 1];
    std::vector<int> linall;
    int nlin = 0;
    graph_linear_params(g, f, gvec, n, linall, nlin);
    model->linear.assign(nlin, 0);
    for (int i = 0; i < nlin; ++i) model->linear[i] = linall[i]; // linall 0-based? Fortran model%linear = linall(1:nlin) where linall 1-based Fortran -> C++ vector 0-based? graph_linear_params likely returns 0-based indices? Need check. Let's inspect.
    // complement nonlin
    {
        std::vector<char> islin(n + 1, 0);
        for (int i = 0; i < nlin; ++i) islin[model->linear[i] + 1] = 1;
        int cnt2 = 0;
        for (int i = 1; i <= n; ++i) if (!islin[i]) ++cnt2;
        model->nonlin.assign(cnt2, 0);
        int kk2 = 0;
        for (int i = 1; i <= n; ++i) if (!islin[i]) model->nonlin[kk2++] = i - 1;
    }
    if (nlin > 0) {
        std::vector<char> zero(n + 1, 0);
        for (int i = 0; i < nlin; ++i) zero[model->linear[i] + 1] = 1;
        int nmemo = 0;
        std::vector<int> mkeys, mvals;
        int c_id = graph_zeroed(g, f, std::vector<bool>(zero.begin(), zero.end()), mkeys, mvals, nmemo);
      // after build_program prog_sep, print out_reg

        std::vector<int> outs(nlin + 1);
        outs[0] = c_id;
        for (int i = 0; i < nlin; ++i) outs[i + 1] = grads[model->linear[i] + 1];
        build_program(g, outs, nlin + 1, model->prog_sep);
        model->has_sep = true;
    }
    if (nlin >= 4 && nlin < n) {
        std::vector<char> islin(n + 1, 0);
        for (int i = 0; i < nlin; ++i) islin[model->linear[i] + 1] = 1;
        int cnt = 0;
        for (int i = 1; i <= n; ++i) if (!islin[i]) ++cnt;
        std::vector<int> nouts(cnt);
        int kk = 0;
        for (int i = 1; i <= n; ++i) if (!islin[i]) nouts[kk++] = grads[i];
        build_program(g, nouts, cnt, model->prog_fj_nonlin);
        model->has_fj_nonlin = true;
    }
    {
        std::vector<int> outs(1);
        outs[0] = f;
        build_program(g, outs, 1, model->prog_f);
    }
    {
        std::vector<int> outs(n + 1);
        outs[0] = f;
        for (int i = 0; i < n; ++i) outs[i + 1] = grads[i + 1];
        build_program(g, outs, n + 1, model->prog_fj);
    }
    // spectral/shape
    detect_spectral_prog(model->prog_f, n, model->spectral);
    detect_shape_prog(model->prog_f, nvars, n, model->shape);
    model->tanh_has = tanh_root_sign(model->prog_f, model->tanh_sign);
    // graph dealloc
    g.kind.clear(); g.sub.clear(); g.a.clear(); g.b.clear(); g.c.clear(); g.konst.clear();
    g.n = 0; g.cap = 0;
    ok = true;
    err.clear();
}

bool make_opts(int p, bool has_lo, int lo_len, const double *lo, bool has_hi, int hi_len,
              const double *hi, SfOpts &opts, std::string &err) {
    err.clear();
    opts = SfOpts();
    if (has_lo && lo_len != p) {
        err = "lower bounds must have " + std::to_string(p) + " values, one per parameter";
        return false;
    }
    if (has_hi && hi_len != p) {
        err = "upper bounds must have " + std::to_string(p) + " values, one per parameter";
        return false;
    }
    auto itoa = [](int n) { char buf[32]; std::snprintf(buf, sizeof(buf), "%d", n); return std::string(buf); };
    auto rust_float = [](double v) {
        char buf[64];
        if (!(v == v)) return std::string("NaN");
        if (!is_finite(v)) return v > 0 ? std::string("inf") : std::string("-inf");
        std::snprintf(buf, sizeof(buf), "%.16G", v);
        return std::string(buf);
    };
    if (has_lo && has_hi) {
        for (int i = 0; i < p; ++i) {
            double l = lo[i], h = hi[i];
            if (!(l == l) || !(h == h) || l > h || (l == h && !is_finite(l))) {
                err = "invalid bounds for parameter " + itoa(i) + ": " + rust_float(l) + ".." + rust_float(h);
                return false;
            }
        }
    } else if (has_lo) {
        for (int i = 0; i < p; ++i) {
            if (!(lo[i] == lo[i])) {
                err = "bounds for parameter " + itoa(i) + " are NaN";
                return false;
            }
        }
    } else if (has_hi) {
        for (int i = 0; i < p; ++i) {
            if (!(hi[i] == hi[i])) {
                err = "bounds for parameter " + itoa(i) + " are NaN";
                return false;
            }
        }
    }
    opts.has_lo = has_lo;
    opts.has_hi = has_hi;
    if (has_lo || has_hi) {
        opts.lo.assign(p, -std::numeric_limits<double>::max()); // huge? Fortran -huge
        opts.hi.assign(p, std::numeric_limits<double>::max());
        if (has_lo) for (int i = 0; i < p; ++i) opts.lo[i] = lo[i];
        if (has_hi) for (int i = 0; i < p; ++i) opts.hi[i] = hi[i];
    }
    return true;
}

void fit_one(SfModelState *model, int ncols, const int *col_lens, const double *xflat, int ylen,
             const double *y, bool has_w, int wlen, const double *w, bool has_p0, int p0len,
             const double *p0, double budget_ms, bool history, bool has_lo, int lo_len,
             const double *lo, bool has_hi, int hi_len, const double *hi, double *params_out,
             double &loss, int &status, int &reason, std::string &msg, int &nfev, double &time_ms,
             int &steps, int &nonfinite, std::string &err, bool &okrun) {
    okrun = false;
    err.clear();
    msg.clear();
    status = ST_FAILURE;
    reason = RS_NONE;
    loss = nan_value();
    nfev = 0; steps = 0; nonfinite = 0; time_ms = 0.0;
    int p = model->nparams;
    double t0s = now_seconds(); // Fortran now_seconds() = mono_now_seconds()
    std::vector<double> theta0(p);
    if (has_p0) {
        if (p0len != p) {
            err = "p0 has " + std::to_string(p0len) + " values, the model has " + std::to_string(p) + " parameters";
            return;
        }
        for (int i = 0; i < p; ++i) theta0[i] = p0[i];
    } else {
        for (int i = 0; i < p; ++i) theta0[i] = 1.0;
    }
    SfOpts opts;
    bool needs_opts = has_lo || has_hi;
    if (needs_opts) {
        if (!make_opts(p, has_lo, lo_len, lo, has_hi, hi_len, hi, opts, err)) {
            return;
        }
    } else {
        opts.has_lo = false; opts.has_hi = false;
    }
    if (needs_opts) {
        for (int i = 0; i < p; ++i) {
            if (has_lo) theta0[i] = std::max(theta0[i], opts.lo[i]);
            if (has_hi) theta0[i] = std::min(theta0[i], opts.hi[i]);
        }
    }
    double deadline_s = fit_deadline_seconds(t0s, budget_ms);
    // problem validation
    if (ncols != model->nvars) {
        err = "expected " + std::to_string(model->nvars) + " variable columns, got " + std::to_string(ncols);
        opts_free(opts); return;
    }
    int m = ylen;
    for (int i = 0; i < ncols; ++i) {
        if (col_lens[i] != m) {
            err = "x has a column of length " + std::to_string(col_lens[i]) + ", y has length " + std::to_string(m);
            opts_free(opts); return;
        }
    }
    if (has_w && wlen != m) {
        err = "weights must have length " + std::to_string(m);
        opts_free(opts); return;
    }
    if (m == 0) {
        err = "no data points";
        opts_free(opts); return;
    }
    std::vector<double> yw(m);
    for (int i = 0; i < m; ++i) yw[i] = y[i];
    std::vector<double> ww;
    if (has_w) { ww.assign(m,0); for (int i=0;i<m;++i) ww[i]=w[i]; }
    SfProblem prob;
    {
        // build xmat m x ncols
        std::vector<double> xm2((size_t)m * std::max(1, ncols), 0.0);
        int off = 0;
        for (int j = 0; j < ncols; ++j) {
            for (int r = 0; r < m; ++r) xm2[(size_t)j * m + r] = xflat[off + r];
            off += col_lens[j];
        }
        if (has_w) problem_init(prob, *model, xm2, yw, &ww, true);
        else problem_init(prob, *model, xm2, yw, nullptr, false);
    }
    // spectral start:
    if (p >= 2 && p <= 10 && model->nvars == 1 && model->spectral.has) {
        std::vector<double> xcol(m);
        for (int i = 0; i < m; ++i) xcol[i] = prob.xmat[i]; // column 0
        spectral_apply(prob, theta0, model->spectral, opts, xcol, yw, deadline_s);
    }
    // tanh gate
    bool has_gate = false;
    double gate_sign = 1.0;
    if (p >= 16 && (int)model->linear.size() < p) {
        has_gate = model->tanh_has;
        gate_sign = model->tanh_sign;
    }
    if (has_w) {
        tanh_try_start(prob, theta0, opts, has_gate, gate_sign, yw, ww, true, deadline_s);
    } else {
        tanh_try_start(prob, theta0, opts, has_gate, gate_sign, yw, yw, false, deadline_s);
    }
    // shape
    shape_staged_start(*model, prob, theta0, opts, deadline_s);
    double left_ms = budget_ms - (now_seconds() - t0s) * 1000.0;
    SfTracker tr;
    tracker_init(tr, left_ms, prob.inv_scale);
    tr.record_history = history;
    int st = 0, rs = 0;
    fit_with_opts(prob, theta0, tr, opts, st, rs, msg);
    status = st;
    reason = rs;
    if (status == ST_CONVERGED) {
        tr.reason = reason;
    } else {
        reason = RS_NONE;
    }
    if (status != ST_FAILURE) msg.clear();
    if (tr.has_best) {
        loss = tr.best_loss;
        for (int i = 0; i < p; ++i) params_out[i] = tr.best_theta[i];
    } else {
        loss = nan_value();
        for (int i = 0; i < p; ++i) params_out[i] = theta0[i];
    }
    // store history
    if (model->hist_t.size()) model->hist_t.clear();
    if (model->hist_loss.size()) model->hist_loss.clear();
    model->hist_n = tr.hist_n;
    if (tr.hist_n > 0) {
        model->hist_t.assign(tr.hist_n, 0.0);
        model->hist_loss.assign(tr.hist_n, 0.0);
        for (int i = 0; i < tr.hist_n; ++i) {
            model->hist_t[i] = tr.hist_t[i];
            model->hist_loss[i] = tr.hist_loss[i];
        }
    }
    nfev = tr.nfev;
    steps = tr.steps;
    nonfinite = tr.n_nonfinite;
    time_ms = (now_seconds() - t0s) * 1000.0;
    tracker_free(tr);
    problem_free(prob);
    if (has_w && ww.size()) {}
    opts_free(opts);
    okrun = true;
}

void evaluate_arrays(SfModelState *model, int ncols, const int *col_lens, const double *xflat,
                     const double *params, int plen, bool jac, double *outflat, int &outcount,
                     std::string &err, bool &ok) {
    ok = false;
    err.clear();
    outcount = 0;
    int m = 1;
    if (ncols > 0) m = col_lens[0];
    if (plen != model->nparams) {
        err = "inconsistent parameter count or column lengths";
        return;
    }
    for (int i = 0; i < ncols; ++i) {
        if (col_lens[i] != m) {
            err = "inconsistent parameter count or column lengths";
            return;
        }
    }
    std::vector<double> theta(plen);
    if (plen > 0) for (int i = 0; i < plen; ++i) theta[i] = params[i];
    std::vector<double> xmat((size_t)std::max(1, m) * std::max(1, ncols), 0.0);
    int off = 0;
    for (int j = 0; j < ncols; ++j) {
        if (m > 0) for (int r = 0; r < m; ++r) xmat[(size_t)j * m + r] = xflat[off + r];
        off += col_lens[j];
    }
    SfProgram *prog = jac ? &model->prog_fj : &model->prog_f;
    SfWorkspace ws;
    ws_init(ws, *prog, m);
    std::vector<double> outmat((size_t)std::max(1, m) * prog->nout, 0.0);
    eval_prog(ws, *prog, xmat, theta, outmat);
    int nout = prog->nout - (jac ? 1 : 0);
    outcount = nout;
    for (int i = 0; i < nout; ++i) {
        if (m > 0) for (int r = 0; r < m; ++r) outflat[(size_t)i * m + r] = outmat[(size_t)(i + (jac ? 1 : 0)) * m + r];
    }
    // deallocate
    ws_free(ws);
    ok = true;
}
