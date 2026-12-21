// Tape evaluation and the bound fitting problem (residual / Jacobian assembly).
// Literal translation of fortran/sf_eval.f90 (branch experimental-fortran).
#include "sf_eval.hpp"
#include "sf_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

#include "sf_model.hpp"

// fortran/sf_vec.c: vectorised exp/sin/cos over one register column.
// Offsets are element offsets into the flat register file.
extern "C" {
void sf_vec_exp(double *base, int64_t out_off, int64_t in_off, int n);
void sf_vec_sin(double *base, int64_t out_off, int64_t in_off, int n);
void sf_vec_cos(double *base, int64_t out_off, int64_t in_off, int n);
}

namespace {

bool op_expensive(int kind, int sub) {
    // Ops whose per-element cost is a libm call: worth a donor copy instead
    // of recomputation (a column copy is a few streaming accesses).
    if (kind == OP_UN) {
        switch (sub) {
            case UN_EXP:
            case UN_LOG:
            case UN_SIN:
            case UN_COS:
            case UN_TAN:
            case UN_TANH:
            case UN_SINH:
            case UN_COSH:
            case UN_ATAN:
            case UN_ASIN:
            case UN_ACOS:
            case UN_ERF:
            case UN_ERFC: return true;
            default: break;
        }
    } else if (kind == OP_BIN) {
        if (sub == BIN_POW || sub == BIN_ATAN2 || sub == BIN_EXPWERFC) return true;
    } else if (kind == OP_POWI) {
        if (sub > 3 || sub < -2) return true;
    }
    return false;
}

bool ws_theta_matches(const SfWorkspace &ws, const std::vector<double> &theta) {
    if (!ws.theta_valid) return false;
    if (ws.last_theta.size() != theta.size()) return false;
    if (theta.empty()) return true;
    for (size_t k = 0; k < theta.size(); ++k)
        if (ws.last_theta[k] != theta[k]) return false;
    return true;
}

SF_CLONES void eval_tape(SfWorkspace &ws, const SfProgram &prog, const std::vector<double> &xmat,
               const std::vector<double> &theta, const SfWorkspace &donor, bool use_donor) {
    const int m = ws.m;
    double *const regs = ws.regs.data();
    // Donor mismatch words: params where the donor's theta differs from the
    // current one. A donor register may be copied iff its dependency bits
    // avoid every mismatched param (bit-identical by construction).
    bool donor_ok = false;
    if (use_donor && donor.theta_valid && !donor.dep.empty() &&
        donor.last_theta.size() == theta.size()) {
        donor_ok = true;
        if (ws.mism_words.size() != (size_t)donor.dep_words) {
            ws.mism_words.assign(donor.dep_words, 0);
        } else {
            std::fill(ws.mism_words.begin(), ws.mism_words.end(), 0);
        }
        for (int kk = 0; kk < (int)theta.size(); ++kk) {
            if (donor.last_theta[kk] != theta[kk]) {
                int widx = kk / 64;
                if (widx < donor.dep_words) ws.mism_words[widx] |= (int64_t)1 << (kk % 64);
            }
        }
    }
    for (int i = 1; i <= prog.nops; ++i) {
        if (use_donor) {
            bool reuse = false;
            int dreg = 0;
            if (!prog.gid.empty() && !donor.reg_of_gid.empty()) {
                // reg_of_gid is 1-based (index 0 unused): the largest valid
                // index is size() - 1, matching Fortran's size(reg_of_gid).
                if (prog.gid[i] >= 1 && prog.gid[i] < (int)donor.reg_of_gid.size()) {
                    dreg = donor.reg_of_gid[prog.gid[i]];
                    if (dreg > 0 && donor_ok && (donor.is_scal[dreg] == ws.is_scal[i])) {
                        if (op_expensive(prog.kind[i], prog.sub[i])) {
                            reuse = true;
                            for (int widx = 0; widx < donor.dep_words; ++widx) {
                                if ((donor.dep[(size_t)(dreg - 1) * donor.dep_words + widx] &
                                     ws.mism_words[widx]) != 0) {
                                    reuse = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (reuse) {
                if (ws.is_scal[i]) {
                    ws.sval[i] = donor.sval[dreg];
                } else if (m > 0) {
                    std::memcpy(regs + (size_t)(i - 1) * m,
                                donor.regs.data() + (size_t)(dreg - 1) * m,
                                sizeof(double) * (size_t)m);
                }
                continue;
            }
        }
        switch (prog.kind[i]) {
            case OP_CONST: ws.sval[i] = prog.konst[i]; break;
            case OP_PARAM: ws.sval[i] = theta[prog.sub[i]]; break;
            case OP_VAR:
                if (m > 0) {
                    const double *xcol = xmat.data() + (size_t)prog.sub[i] * m;
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    std::memcpy(dst, xcol, sizeof(double) * (size_t)m);
                }
                break;
            case OP_UN: {
                int a = prog.a[i];
                if (ws.is_scal[i]) {
                    ws.sval[i] = un_scalar(prog.sub[i], ws.sval[a]);
                } else {
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    const double *src = regs + (size_t)(a - 1) * m;
                    switch (prog.sub[i]) {
                        case UN_NEG:
                            for (int r = 0; r < m; ++r) dst[r] = -src[r];
                            break;
                        case UN_SQRT:
                            for (int r = 0; r < m; ++r) dst[r] = std::sqrt(src[r]);
                            break;
                        case UN_EXP:
                            if (m >= 16) {
                                sf_vec_exp(ws.regs.data(), (int64_t)(i - 1) * m,
                                           (int64_t)(a - 1) * m, m);
                            } else {
                                for (int r = 0; r < m; ++r) dst[r] = std::exp(src[r]);
                            }
                            break;
                        case UN_LOG:
                            for (int r = 0; r < m; ++r) dst[r] = std::log(src[r]);
                            break;
                        case UN_SIN:
                            if (m >= 16) {
                                sf_vec_sin(ws.regs.data(), (int64_t)(i - 1) * m,
                                           (int64_t)(a - 1) * m, m);
                            } else {
                                for (int r = 0; r < m; ++r) dst[r] = std::sin(src[r]);
                            }
                            break;
                        case UN_COS:
                            if (m >= 16) {
                                sf_vec_cos(ws.regs.data(), (int64_t)(i - 1) * m,
                                           (int64_t)(a - 1) * m, m);
                            } else {
                                for (int r = 0; r < m; ++r) dst[r] = std::cos(src[r]);
                            }
                            break;
                        case UN_TAN:
                            for (int r = 0; r < m; ++r) dst[r] = std::tan(src[r]);
                            break;
                        case UN_TANH:
                            for (int r = 0; r < m; ++r) dst[r] = std::tanh(src[r]);
                            break;
                        case UN_SINH:
                            for (int r = 0; r < m; ++r) dst[r] = std::sinh(src[r]);
                            break;
                        case UN_COSH:
                            for (int r = 0; r < m; ++r) dst[r] = std::cosh(src[r]);
                            break;
                        case UN_ATAN:
                            for (int r = 0; r < m; ++r) dst[r] = std::atan(src[r]);
                            break;
                        case UN_ASIN:
                            for (int r = 0; r < m; ++r) dst[r] = std::asin(src[r]);
                            break;
                        case UN_ACOS:
                            for (int r = 0; r < m; ++r) dst[r] = std::acos(src[r]);
                            break;
                        case UN_ABS:
                            for (int r = 0; r < m; ++r) dst[r] = std::fabs(src[r]);
                            break;
                        case UN_SIGN:
                            for (int r = 0; r < m; ++r) dst[r] = sign_sf(src[r]);
                            break;
                        case UN_ERF:
                            for (int r = 0; r < m; ++r) dst[r] = std::erf(src[r]);
                            break;
                        case UN_ERFC:
                            for (int r = 0; r < m; ++r) dst[r] = std::erfc(src[r]);
                            break;
                        case UN_STEP:
                            for (int r = 0; r < m; ++r) dst[r] = step_sf(src[r]);
                            break;
                        case UN_WRAP:
                            for (int r = 0; r < m; ++r) dst[r] = wrap_sf(src[r]);
                            break;
                        default:
                            for (int r = 0; r < m; ++r)
                                dst[r] = un_scalar(prog.sub[i], src[r]);
                            break;
                    }
                }
                break;
            }
            case OP_POWI: {
                int a = prog.a[i];
                if (ws.is_scal[i]) {
                    ws.sval[i] = powi_scalar(ws.sval[a], prog.sub[i]);
                } else {
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    const double *src = regs + (size_t)(a - 1) * m;
                    switch (prog.sub[i]) {
                        case 2:
                            for (int r = 0; r < m; ++r) dst[r] = src[r] * src[r];
                            break;
                        case 3:
                            for (int r = 0; r < m; ++r)
                                dst[r] = src[r] * src[r] * src[r];
                            break;
                        case -1:
                            for (int r = 0; r < m; ++r) dst[r] = 1.0 / src[r];
                            break;
                        case -2:
                            for (int r = 0; r < m; ++r)
                                dst[r] = 1.0 / (src[r] * src[r]);
                            break;
                        default:
                            for (int r = 0; r < m; ++r)
                                dst[r] = powi_scalar(src[r], prog.sub[i]);
                            break;
                    }
                }
                break;
            }
            case OP_BIN: {
                int a = prog.a[i], b = prog.b[i];
                if (ws.is_scal[i]) {
                    ws.sval[i] = bin_scalar(prog.sub[i], ws.sval[a], ws.sval[b]);
                } else if (ws.is_scal[a]) {
                    double av = ws.sval[a];
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    if (ws.is_scal[b]) {
                        // unreachable (both scalar => scal(i)), kept for safety
                        for (int r = 0; r < m; ++r)
                            dst[r] = bin_scalar(prog.sub[i], av, ws.sval[b]);
                    } else {
                        const double *rb = regs + (size_t)(b - 1) * m;
                        switch (prog.sub[i]) {
                            case BIN_ADD:
                                for (int r = 0; r < m; ++r) dst[r] = av + rb[r];
                                break;
                            case BIN_SUB:
                                for (int r = 0; r < m; ++r) dst[r] = av - rb[r];
                                break;
                            case BIN_MUL:
                                for (int r = 0; r < m; ++r) dst[r] = av * rb[r];
                                break;
                            case BIN_MULZ:
                                if (av == 0.0) {
                                    for (int r = 0; r < m; ++r) dst[r] = 0.0;
                                } else {
                                    for (int r = 0; r < m; ++r) dst[r] = av * rb[r];
                                }
                                break;
                            case BIN_DIV:
                                for (int r = 0; r < m; ++r) dst[r] = av / rb[r];
                                break;
                            default:
                                for (int r = 0; r < m; ++r)
                                    dst[r] = bin_scalar(prog.sub[i], av, rb[r]);
                                break;
                        }
                    }
                } else if (ws.is_scal[b]) {
                    double bv = ws.sval[b];
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    const double *ra = regs + (size_t)(a - 1) * m;
                    switch (prog.sub[i]) {
                        case BIN_ADD:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] + bv;
                            break;
                        case BIN_SUB:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] - bv;
                            break;
                        case BIN_MUL:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] * bv;
                            break;
                        case BIN_MULZ:
                            for (int r = 0; r < m; ++r)
                                dst[r] = (ra[r] == 0.0) ? 0.0 : ra[r] * bv;
                            break;
                        case BIN_DIV:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] / bv;
                            break;
                        default:
                            for (int r = 0; r < m; ++r)
                                dst[r] = bin_scalar(prog.sub[i], ra[r], bv);
                            break;
                    }
                } else {
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    const double *ra = regs + (size_t)(a - 1) * m;
                    const double *rb = regs + (size_t)(b - 1) * m;
                    switch (prog.sub[i]) {
                        case BIN_ADD:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] + rb[r];
                            break;
                        case BIN_SUB:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] - rb[r];
                            break;
                        case BIN_MUL:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] * rb[r];
                            break;
                        case BIN_MULZ:
                            for (int r = 0; r < m; ++r)
                                dst[r] = (ra[r] == 0.0) ? 0.0 : ra[r] * rb[r];
                            break;
                        case BIN_DIV:
                            for (int r = 0; r < m; ++r) dst[r] = ra[r] / rb[r];
                            break;
                        default:
                            for (int r = 0; r < m; ++r)
                                dst[r] = bin_scalar(prog.sub[i], ra[r], rb[r]);
                            break;
                    }
                }
                break;
            }
            case OP_SELECT: {
                // prog operands are (a=condition, b=true branch, c=false branch)
                int a = prog.a[i], b = prog.b[i], c = prog.c[i];
                if (ws.is_scal[i]) {
                    double cv = ws.sval[a];
                    if (!(cv == cv)) {
                        ws.sval[i] = cv;
                    } else if (cv != 0.0) {
                        ws.sval[i] = ws.sval[b];
                    } else {
                        ws.sval[i] = ws.sval[c];
                    }
                } else {
                    double *__restrict dst = regs + (size_t)(i - 1) * m;
                    for (int r = 0; r < m; ++r) {
                        double cv;
                        if (ws.is_scal[a]) {
                            cv = ws.sval[a];
                        } else {
                            cv = regs[(size_t)(a - 1) * m + r];
                        }
                        if (!(cv == cv)) {
                            dst[r] = cv;
                        } else if (cv != 0.0) {
                            if (ws.is_scal[b]) {
                                dst[r] = ws.sval[b];
                            } else {
                                dst[r] = regs[(size_t)(b - 1) * m + r];
                            }
                        } else {
                            if (ws.is_scal[c]) {
                                dst[r] = ws.sval[c];
                            } else {
                                dst[r] = regs[(size_t)(c - 1) * m + r];
                            }
                        }
                    }
                }
                break;
            }
            default: break;
        }
    }
    ws.last_theta = theta;
    ws.theta_valid = true;
}

void emit_col(const SfWorkspace &ws, int reg, double *dest) {
    // Copy register reg (length ws.m) into dest(1:ws.m) -> dest[0..m-1].
    if (ws.is_scal[reg]) {
        std::fill_n(dest, ws.m, ws.sval[reg]);
    } else {
        const double *src = ws.regs.data() + (size_t)(reg - 1) * ws.m;
        std::memcpy(dest, src, sizeof(double) * (size_t)ws.m);
    }
}

void emit_col_scaled(const SfWorkspace &ws, int reg, double *dest, const double *w) {
    if (ws.is_scal[reg]) {
        for (int r = 0; r < ws.m; ++r) dest[r] = ws.sval[reg] * w[r];
    } else {
        const double *src = ws.regs.data() + (size_t)(reg - 1) * ws.m;
        double *__restrict d = dest;
        const double *__restrict srcr = src;
        const double *__restrict wr = w;
        for (int r = 0; r < ws.m; ++r) d[r] = srcr[r] * wr[r];
    }
}

double weighted_diff(double a, double b, double w) {
    double d = a - b;
    if (is_finite(d)) {
        return d * w;
    }
    return a * w - b * w;
}

void ensure_ws_f(SfProblem &prob) {
    if (prob.ws_f_ready) return;
    ws_init(prob.ws_f, prob.model->prog_f, prob.m);
    prob.ws_f_ready = true;
}

void ensure_ws_fj(SfProblem &prob) {
    if (prob.ws_fj_ready) return;
    ws_init(prob.ws_fj, prob.model->prog_fj, prob.m);
    prob.ws_fj_ready = true;
}

void ensure_ws_fjn(SfProblem &prob) {
    if (prob.ws_fjn_ready) return;
    ws_init(prob.ws_fjn, prob.model->prog_fj_nonlin, prob.m);
    prob.ws_fjn_ready = true;
}

void ensure_ws_sep(SfProblem &prob) {
    if (prob.ws_sep_ready) return;
    ws_init(prob.ws_sep, prob.model->prog_sep, prob.m);
    prob.ws_sep_ready = true;
}

int prob_nlin(const SfProblem &prob) { return (int)prob.model->linear.size(); }

int prob_lin_idx(const SfProblem &prob, int k) { return prob.model->linear[k - 1]; }

}  // namespace

void ws_init(SfWorkspace &ws, const SfProgram &prog, int m) {
    ws.m = m;
    ws.nops = prog.nops;
    ws.sval.assign(prog.nops + 1, 0.0);
    int rows, cols;
    if (m > 0 && prog.nops > 0) {
        rows = m;
        cols = prog.nops;
    } else {
        rows = std::max(1, m);
        cols = std::max(1, prog.nops);
    }
    ws.regs.clear();
    ws.regs.resize((size_t)rows * cols);
    std::fill(ws.sval.begin(), ws.sval.end(), 0.0);
    if (!prog.is_scal.empty()) {
        ws.is_scal.assign(prog.nops + 1, false);
        ws.owns_scal = true;
        for (int i = 1; i <= prog.nops; ++i) ws.is_scal[i] = prog.is_scal[i];
    } else {
        // fallback for a hand-built program: propagate here as before
        ws.is_scal.assign(prog.nops + 1, false);
        ws.owns_scal = true;
        for (int i = 1; i <= prog.nops; ++i) {
            switch (prog.kind[i]) {
                case OP_CONST:
                case OP_PARAM: ws.is_scal[i] = true; break;
                case OP_VAR: ws.is_scal[i] = false; break;
                case OP_UN:
                case OP_POWI: ws.is_scal[i] = ws.is_scal[prog.a[i]]; break;
                case OP_BIN:
                    ws.is_scal[i] = ws.is_scal[prog.a[i]] && ws.is_scal[prog.b[i]];
                    break;
                case OP_SELECT:
                    ws.is_scal[i] = ws.is_scal[prog.a[i]] && ws.is_scal[prog.b[i]] &&
                                    ws.is_scal[prog.c[i]];
                    break;
                default: break;
            }
        }
    }
    if (!prog.gid.empty() && prog.nops > 0) {
        int maxgid = 0;
        for (int i = 1; i <= prog.nops; ++i) maxgid = std::max(maxgid, prog.gid[i]);
        ws.reg_of_gid.assign(maxgid + 1, 0);  // 1-based
        for (int i = 1; i <= prog.nops; ++i) ws.reg_of_gid[prog.gid[i]] = i;
    } else {
        ws.reg_of_gid.assign(2, 0);  // Fortran allocates reg_of_gid(1)
    }
    // Parameter-dependency bitsets per register (for donor reuse).
    int maxpar = 0;
    for (int i = 1; i <= prog.nops; ++i) {
        if (prog.kind[i] == OP_PARAM) maxpar = std::max(maxpar, prog.sub[i] + 1);
    }
    ws.dep_words = std::max(1, (maxpar + 63) / 64);
    ws.dep.assign((size_t)ws.dep_words * std::max(1, prog.nops), 0);
    for (int i = 1; i <= prog.nops; ++i) {
        switch (prog.kind[i]) {
            case OP_PARAM: {
                int widx = prog.sub[i] / 64;
                int64_t bit = (int64_t)1 << (prog.sub[i] % 64);
                ws.dep[(size_t)(i - 1) * ws.dep_words + widx] |= bit;
                break;
            }
            case OP_UN:
            case OP_POWI:
                for (int widx = 0; widx < ws.dep_words; ++widx)
                    ws.dep[(size_t)(i - 1) * ws.dep_words + widx] =
                        ws.dep[(size_t)(prog.a[i] - 1) * ws.dep_words + widx];
                break;
            case OP_BIN:
                for (int widx = 0; widx < ws.dep_words; ++widx)
                    ws.dep[(size_t)(i - 1) * ws.dep_words + widx] =
                        ws.dep[(size_t)(prog.a[i] - 1) * ws.dep_words + widx] |
                        ws.dep[(size_t)(prog.b[i] - 1) * ws.dep_words + widx];
                break;
            case OP_SELECT:
                for (int widx = 0; widx < ws.dep_words; ++widx)
                    ws.dep[(size_t)(i - 1) * ws.dep_words + widx] =
                        ws.dep[(size_t)(prog.a[i] - 1) * ws.dep_words + widx] |
                        ws.dep[(size_t)(prog.b[i] - 1) * ws.dep_words + widx] |
                        ws.dep[(size_t)(prog.c[i] - 1) * ws.dep_words + widx];
                break;
            default: break;
        }
    }
    ws.theta_valid = false;
}

void ws_free(SfWorkspace &ws) {
    if (ws.owns_scal) {
        ws.is_scal.clear();
        ws.owns_scal = false;
    }
    ws.is_scal.clear();
    ws.sval.clear();
    ws.regs.clear();
    ws.reg_of_gid.clear();
    ws.dep.clear();
    ws.mism_words.clear();
    ws.dep_words = 0;
    ws.last_theta.clear();
    ws.theta_valid = false;
    ws.m = 0;
    ws.nops = 0;
}

void eval_prog(SfWorkspace &ws, const SfProgram &prog, const std::vector<double> &xmat,
               const std::vector<double> &theta, std::vector<double> &outmat) {
    eval_tape(ws, prog, xmat, theta, ws, false);
    outmat.assign((size_t)ws.m * prog.nout, 0.0);
    for (int i = 1; i <= prog.nout; ++i) {
        int a = prog.out_reg[i];
        double *dst = outmat.data() + (size_t)(i - 1) * ws.m;
        if (ws.is_scal[a]) {
            double v = ws.sval[a];
            for (int r = 0; r < ws.m; ++r) dst[r] = v;
        } else {
            const double *src = ws.regs.data() + (size_t)(a - 1) * ws.m;
            for (int r = 0; r < ws.m; ++r) dst[r] = src[r];
        }
    }
}

void problem_init(SfProblem &prob, SfModelState &model, std::vector<double> &xmat,
                  const std::vector<double> &y, const std::vector<double> *w, bool has_w) {
    prob.model = &model;
    prob.p = model.nparams;
    prob.m = (int)y.size();
    int m = prob.m;
    prob.has_w = has_w;
    // xm2 is built once at the right shape: take it over (the flat layout is
    // column-major m x nvars, so a total-size check is the shape check).
    if ((int)xmat.size() == m * model.nvars) {
        prob.xmat = std::move(xmat);
    } else {
        prob.xmat.assign((size_t)m * model.nvars, 0.0);
        if (model.nvars > 0 && m > 0 && (int)xmat.size() >= m * model.nvars) {
            for (int j = 1; j <= model.nvars; ++j)
                for (int r = 1; r <= m; ++r)
                    prob.xmat[(size_t)(j - 1) * m + (r - 1)] =
                        xmat[(size_t)(j - 1) * m + (r - 1)];
        }
    }
    prob.y.assign(m, 0.0);
    prob.y_eff.assign(m, 0.0);
    for (int i = 0; i < m; ++i) prob.y[i] = y[i];
    if (has_w) {
        prob.raw_y.assign(m, 0.0);
        prob.w.assign(m, 0.0);
        for (int i = 0; i < m; ++i) {
            prob.raw_y[i] = y[i];
            prob.w[i] = (*w)[i];
            prob.y_eff[i] = y[i] * prob.w[i];
        }
    } else {
        for (int i = 0; i < m; ++i) prob.y_eff[i] = y[i];
    }
    prob.inv_scale = 1.0 / (double)m;
    prob.ws_f_ready = false;
    prob.ws_fj_ready = false;
    prob.ws_fjn_ready = false;
    prob.ws_sep_ready = false;
}

void problem_free(SfProblem &prob) {
    prob.xmat.clear();
    prob.y.clear();
    prob.y_eff.clear();
    prob.raw_y.clear();
    prob.w.clear();
    ws_free(prob.ws_f);
    ws_free(prob.ws_fj);
    ws_free(prob.ws_fjn);
    ws_free(prob.ws_sep);
    prob.nl_list.clear();
    prob.ws_f_ready = false;
    prob.ws_fj_ready = false;
    prob.ws_fjn_ready = false;
    prob.ws_sep_ready = false;
    prob.model = nullptr;
}

double prob_loss(const SfProblem &prob, double sse) { return sse * prob.inv_scale; }

double prob_weighted_sse(SfProblem &prob, std::vector<double> &arr) {
    double sse = 0.0;
    if (prob.has_w) {
        for (int i = 0; i < prob.m; ++i) {
            arr[i] = weighted_diff(arr[i], prob.raw_y[i], prob.w[i]);
            sse = sse + arr[i] * arr[i];
        }
    } else {
        for (int i = 0; i < prob.m; ++i) {
            arr[i] = arr[i] - prob.y_eff[i];
            sse = sse + arr[i] * arr[i];
        }
    }
    return sse;
}

void prob_residual(SfProblem &prob, const std::vector<double> &theta, std::vector<double> &out,
                   double &sse) {
    ensure_ws_f(prob);
    if (!ws_theta_matches(prob.ws_f, theta)) {
        if (prob.ws_fj_ready && prob.ws_fj.theta_valid) {
            eval_tape(prob.ws_f, prob.model->prog_f, prob.xmat, theta, prob.ws_fj, true);
        } else if (prob.ws_sep_ready && prob.ws_sep.theta_valid) {
            eval_tape(prob.ws_f, prob.model->prog_f, prob.xmat, theta, prob.ws_sep, true);
        } else if (prob.ws_fjn_ready && prob.ws_fjn.theta_valid) {
            eval_tape(prob.ws_f, prob.model->prog_f, prob.xmat, theta, prob.ws_fjn, true);
        } else {
            eval_tape(prob.ws_f, prob.model->prog_f, prob.xmat, theta, prob.ws_f, false);
        }
    }
    emit_col(prob.ws_f, prob.model->prog_f.out_reg[1], out.data());
    sse = prob_weighted_sse(prob, out);
}

void prob_jacobian(SfProblem &prob, const std::vector<double> &theta,
                   std::vector<double> &jac) {
    ensure_ws_fj(prob);
    if (!ws_theta_matches(prob.ws_fj, theta)) {
        if (prob.ws_f_ready && prob.ws_f.theta_valid) {
            eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_f, true);
        } else if (prob.ws_sep_ready && prob.ws_sep.theta_valid) {
            eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_sep, true);
        } else if (prob.ws_fjn_ready && prob.ws_fjn.theta_valid) {
            eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_fjn, true);
        } else {
            eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_fj, false);
        }
    }
    if (prob.has_w) {
        for (int j = 1; j <= prob.p; ++j) {
            emit_col_scaled(prob.ws_fj, prob.model->prog_fj.out_reg[j + 1],
                            jac.data() + (size_t)(j - 1) * prob.m, prob.w.data());
        }
    } else {
        for (int j = 1; j <= prob.p; ++j) {
            emit_col(prob.ws_fj, prob.model->prog_fj.out_reg[j + 1],
                     jac.data() + (size_t)(j - 1) * prob.m);
        }
    }
}

void prob_jacobian_nonlin(SfProblem &prob, const std::vector<double> &theta,
                         std::vector<double> &out) {
    // Fortran caches nl_list once (allocated check); an empty list simply
    // recopies the (empty) vector each call.
    if (prob.nl_list.empty()) prob.nl_list = prob.model->nonlin;
    int nn = (int)prob.nl_list.size();
    if (prob.model->has_fj_nonlin) {
        ensure_ws_fjn(prob);
        if (!ws_theta_matches(prob.ws_fjn, theta)) {
            if (prob.ws_sep_ready && prob.ws_sep.theta_valid) {
                eval_tape(prob.ws_fjn, prob.model->prog_fj_nonlin, prob.xmat, theta,
                          prob.ws_sep, true);
            } else if (prob.ws_fj_ready && prob.ws_fj.theta_valid) {
                eval_tape(prob.ws_fjn, prob.model->prog_fj_nonlin, prob.xmat, theta,
                          prob.ws_fj, true);
            } else if (prob.ws_f_ready && prob.ws_f.theta_valid) {
                eval_tape(prob.ws_fjn, prob.model->prog_fj_nonlin, prob.xmat, theta,
                          prob.ws_f, true);
            } else {
                eval_tape(prob.ws_fjn, prob.model->prog_fj_nonlin, prob.xmat, theta,
                          prob.ws_fjn, false);
            }
        }
        if (prob.has_w) {
            for (int k = 1; k <= nn; ++k) {
                emit_col_scaled(prob.ws_fjn, prob.model->prog_fj_nonlin.out_reg[k],
                                out.data() + (size_t)(k - 1) * prob.m, prob.w.data());
            }
        } else {
            for (int k = 1; k <= nn; ++k) {
                emit_col(prob.ws_fjn, prob.model->prog_fj_nonlin.out_reg[k],
                         out.data() + (size_t)(k - 1) * prob.m);
            }
        }
    } else {
        ensure_ws_fj(prob);
        if (!ws_theta_matches(prob.ws_fj, theta)) {
            if (prob.ws_sep_ready && prob.ws_sep.theta_valid) {
                eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_sep, true);
            } else if (prob.ws_f_ready && prob.ws_f.theta_valid) {
                eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_f, true);
            } else {
                eval_tape(prob.ws_fj, prob.model->prog_fj, prob.xmat, theta, prob.ws_fj, false);
            }
        }
        if (prob.has_w) {
            for (int k = 1; k <= nn; ++k) {
                emit_col_scaled(prob.ws_fj,
                                prob.model->prog_fj.out_reg[prob.nl_list[k - 1] + 2],
                                out.data() + (size_t)(k - 1) * prob.m, prob.w.data());
            }
        } else {
            for (int k = 1; k <= nn; ++k) {
                emit_col(prob.ws_fj, prob.model->prog_fj.out_reg[prob.nl_list[k - 1] + 2],
                         out.data() + (size_t)(k - 1) * prob.m);
            }
        }
    }
}

void prob_sep_target(SfProblem &prob, const std::vector<double> &theta,
                     std::vector<double> &target, std::vector<double> &phi) {
    int kk = (int)prob.model->linear.size();
    ensure_ws_sep(prob);
    if (!ws_theta_matches(prob.ws_sep, theta)) {
        if (prob.ws_fj_ready && ws_theta_matches(prob.ws_fj, theta)) {
            eval_tape(prob.ws_sep, prob.model->prog_sep, prob.xmat, theta, prob.ws_fj, true);
        } else if (prob.ws_f_ready && ws_theta_matches(prob.ws_f, theta)) {
            eval_tape(prob.ws_sep, prob.model->prog_sep, prob.xmat, theta, prob.ws_f, true);
        } else if (prob.ws_fjn_ready && ws_theta_matches(prob.ws_fjn, theta)) {
            eval_tape(prob.ws_sep, prob.model->prog_sep, prob.xmat, theta, prob.ws_fjn, true);
        } else {
            eval_tape(prob.ws_sep, prob.model->prog_sep, prob.xmat, theta, prob.ws_sep, false);
        }
    }
    int reg1 = prob.model->prog_sep.out_reg[1];
    if (prob.has_w) {
        if (prob.ws_sep.is_scal[reg1]) {
            for (int r = 0; r < prob.m; ++r)
                target[r] = weighted_diff(prob.raw_y[r], prob.ws_sep.sval[reg1], prob.w[r]);
        } else {
            const double *src = prob.ws_sep.regs.data() + (size_t)(reg1 - 1) * prob.m;
            for (int r = 0; r < prob.m; ++r)
                target[r] = weighted_diff(prob.raw_y[r], src[r], prob.w[r]);
        }
        for (int k = 1; k <= kk; ++k) {
            emit_col_scaled(prob.ws_sep, prob.model->prog_sep.out_reg[k + 1],
                            phi.data() + (size_t)(k - 1) * prob.m, prob.w.data());
        }
    } else {
        if (prob.ws_sep.is_scal[reg1]) {
            for (int r = 0; r < prob.m; ++r)
                target[r] = prob.y_eff[r] - prob.ws_sep.sval[reg1];
        } else {
            const double *src = prob.ws_sep.regs.data() + (size_t)(reg1 - 1) * prob.m;
            for (int r = 0; r < prob.m; ++r) target[r] = prob.y_eff[r] - src[r];
        }
        for (int k = 1; k <= kk; ++k) {
            emit_col(prob.ws_sep, prob.model->prog_sep.out_reg[k + 1],
                     phi.data() + (size_t)(k - 1) * prob.m);
        }
    }
}
