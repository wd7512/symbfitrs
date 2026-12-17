// C ABI (iso_c_binding) between the CPython shim and the C++ core.
// Translated from fortran/sf_capi.f90.
#include "sf_driver.hpp"
#include "sf_types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

extern "C" {

static void write_err(char *buf, int cap, const std::string &msg) {
    if (cap <= 0 || !buf) return;
    int n = (int)msg.size();
    // Fortran len_trim; assume msg has no trailing spaces? Use size.
    int lim = std::min(n, cap - 1);
    for (int i = 0; i < lim; ++i) buf[i] = msg[i];
    buf[lim] = '\0';
}

static std::string buf_to_string(const char *ptr, int n) {
    if (n <= 0 || !ptr) return std::string();
    return std::string(ptr, n);
}

static void packed_names(const char *bufptr, const int *lensptr, int count, std::vector<std::string> &names) {
    names.assign(std::max(1, count), std::string());
    if (count <= 0) return;
    int total = 0;
    for (int i = 0; i < count; ++i) total += lensptr[i];
    if (total <= 0) return;
    int off = 0;
    for (int i = 0; i < count; ++i) {
        int ln = lensptr[i];
        int lim = std::min(ln, 128);
        if (lim > 0) names[i].assign(bufptr + off, lim);
        else names[i].clear();
        off += ln;
    }
}

double sf_rank_rtol(void) { return RANK_RTOL_CONST; }

int sf_compile(const char *expr, int expr_len, int nvars, const char *vars_buf,
              const int *vars_lens, int has_params, int nparams,
              const char *params_buf, const int *params_lens, void **handle,
              char *err, int errcap) {
    *handle = nullptr;
    std::string exprs = buf_to_string(expr, expr_len);
    std::vector<std::string> vars128(std::max(1, nvars));
    std::vector<std::string> params128(std::max(1, nparams));
    for (auto &s : vars128) s.clear();
    for (auto &s : params128) s.clear();
    if (nvars > 0) packed_names(vars_buf, vars_lens, nvars, vars128);
    if (has_params && nparams > 0) packed_names(params_buf, params_lens, nparams, params128);
    SfModelState *model = nullptr;
    std::string errstr;
    bool ok = false;
    compile_model(exprs, vars128, nvars, has_params != 0, params128, nparams, model, errstr, ok);
    if (!ok) {
        write_err(err, errcap, errstr);
        if (model) model_free(model);
        return 1;
    }
    *handle = model;
    return 0;
}

void sf_free(void *handle) {
    if (!handle) return;
    SfModelState *model = (SfModelState *)handle;
    model_free(model);
}

int sf_param_count(void *handle) {
    if (!handle) return 0;
    return ((SfModelState *)handle)->nparams;
}

int sf_var_count(void *handle) {
    if (!handle) return 0;
    return ((SfModelState *)handle)->nvars;
}

int sf_linear_count(void *handle) {
    if (!handle) return 0;
    return (int)((SfModelState *)handle)->linear.size();
}

int sf_linear_index(void *handle, int idx) {
    if (!handle) return -1;
    SfModelState *model = (SfModelState *)handle;
    if (idx >= 0 && idx < (int)model->linear.size()) return model->linear[idx];
    return -1;
}

int sf_get_name(void *handle, int which, int idx, char *buf, int cap) {
    if (!handle) return 0;
    SfModelState *model = (SfModelState *)handle;
    std::string s;
    if (which == 0) {
        if (idx < 0 || idx >= model->nparams) return 0;
        s = model->params[idx + 1];
    } else {
        if (idx < 0 || idx >= model->nvars) return 0;
        s = model->variables[idx + 1];
    }
    // trim
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.pop_back();
    // also leading? Fortran trim both sides? trim removes both leading/trailing? Fortran trim removes trailing only. len_trim. Use trailing only. But params stored trimmed? compile stored trim? parser params trimmed? Let's not trim leading.
    int n = (int)s.size();
    if (cap > 0 && buf) {
        int lim = std::min(n, cap - 1);
        for (int i = 0; i < lim; ++i) buf[i] = s[i];
        buf[lim] = '\0';
    }
    return n;
}

int sf_evaluate(void *handle, int ncols, const int *col_lens, const double *cols,
               const double *params, int plen, int jac, double *out, int outcap,
               int *outcount, char *err, int errcap) {
    if (!handle) { write_err(err, errcap, "null model handle"); return 1; }
    SfModelState *model = (SfModelState *)handle;
    // total
    int total = 0;
    for (int i = 0; i < ncols; ++i) total += col_lens[i];
    // evaluate_arrays expects col_lens pointer (int*) - okay
    int oc = (jac != 0) ? model->nparams : 1;
    std::string errstr;
    bool ok = false;
    int outc = 0;
    if (outcap >= oc * std::max(1, total) && out) {
        evaluate_arrays(model, ncols, col_lens, cols, params, plen, jac != 0, out, outc, errstr, ok);
    } else {
        std::vector<double> outflat(std::max(1, oc * std::max(1, total)));
        int outc = 0;
        evaluate_arrays(model, ncols, col_lens, cols, params, plen, jac != 0, outflat.data(), outc, errstr, ok);
        if (ok) {
            if (outcap > 0 && out) {
                int lim = std::min(outcap, (int)outflat.size());
                for (int i = 0; i < lim; ++i) out[i] = outflat[i];
            }
        }
    }
    if (!ok) {
        write_err(err, errcap, errstr);
        return 1;
    }
    if (outcount) *outcount = outc ? outc : oc;
    // Actually set oc count: Fortran out_count = nout = prog%nout - merge(1,0,jac). For jac, nout = nparams? prog_fj nout = nparams+1, minus 1 = nparams. For non-jac, nout=1. Good.
    return 0;
}

int sf_fit(void *handle, int ncols, const int *col_lens, const double *cols,
          const double *y, int y_len, const double *w, int w_len,
          const double *p0, int p0_len, double budget_ms, int history,
          int has_lo, int lo_len, const double *lo, int has_hi, int hi_len,
          const double *hi, double *params_out, int params_cap,
          double *loss, int *status, int *reason, char *msg, int msgcap,
          int *nfev, double *time_ms, int *steps, int *nonfinite,
          char *err, int errcap) {
    if (!handle) { write_err(err, errcap, "null model handle"); return 1; }
    SfModelState *model = (SfModelState *)handle;
    int total = 0;
    for (int i = 0; i < ncols; ++i) total += col_lens[i];
    // pointers already
    std::vector<double> out_params;
    bool use_caller = (params_cap >= model->nparams && params_out);
    double loss_v = 0; int st = 0, rs = 0, nf = 0, steps_i = 0, nonf_i = 0; double time_v = 0;
    std::string msgstr, errstr;
    bool okrun = false;
    if (use_caller) {
        fit_one(model, ncols, col_lens, cols, y_len, y, w_len > 0, w_len, w, p0_len > 0, p0_len, p0,
                budget_ms, history != 0, has_lo != 0, lo_len, lo, has_hi != 0, hi_len, hi,
                params_out, loss_v, st, rs, msgstr, nf, time_v, steps_i, nonf_i, errstr, okrun);
    } else {
        out_params.assign(model->nparams, 0.0);
        fit_one(model, ncols, col_lens, cols, y_len, y, w_len > 0, w_len, w, p0_len > 0, p0_len, p0,
                budget_ms, history != 0, has_lo != 0, lo_len, lo, has_hi != 0, hi_len, hi,
                out_params.data(), loss_v, st, rs, msgstr, nf, time_v, steps_i, nonf_i, errstr, okrun);
    }
    // nullify not needed
    if (!okrun) {
        write_err(err, errcap, errstr);
        return 1;
    }
    if (!use_caller && params_cap > 0 && params_out) {
        int lim = std::min(params_cap, model->nparams);
        for (int i = 0; i < lim; ++i) params_out[i] = out_params[i];
    }
    if (loss) *loss = loss_v;
    if (status) *status = st;
    if (reason) *reason = rs;
    if (nfev) *nfev = nf;
    if (time_ms) *time_ms = time_v;
    if (steps) *steps = steps_i;
    if (nonfinite) *nonfinite = nonf_i;
    write_err(msg, msgcap, msgstr);
    return 0;
}

int sf_fit_history_count(void *handle) {
    if (!handle) return 0;
    return ((SfModelState *)handle)->hist_n;
}

int sf_copy_history(void *handle, double *t, double *l, int cap) {
    if (!handle) return 0;
    SfModelState *model = (SfModelState *)handle;
    int n = model->hist_n;
    int lim = std::min(n, cap);
    if (lim > 0) {
        for (int i = 0; i < lim; ++i) {
            if (t) t[i] = model->hist_t[i];
            if (l) l[i] = model->hist_loss[i];
        }
    }
    return n;
}

} // extern C