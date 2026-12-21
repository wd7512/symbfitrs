// Tape evaluation and the bound fitting problem (residual / Jacobian assembly).
// Translated from the Fortran branch's `module sf_eval` (fortran/sf_eval.f90).
#pragma once

#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "sf_types.hpp"

// std::allocator that leaves new doubles uninitialised.
template <class T>
struct SfUninit : std::allocator<T> {
    template <class U>
    struct rebind { using other = SfUninit<U>; };
    template <class U>
    void construct(U *p) noexcept { ::new (static_cast<void *>(p)) U; }
    template <class U, class... A>
    void construct(U *p, A &&...a) { ::new (static_cast<void *>(p)) U(std::forward<A>(a)...); }
};

// One evaluation workspace for a program. Register-indexed arrays are 1-based
// (index 0 unused); matrices are flat column-major exactly like Fortran, i.e.
// column i (1-based) of an m-row matrix starts at element (i - 1) * m -- the
// same offsets sf_vec.c receives.
struct SfWorkspace {
    int m = 0;
    int nops = 0;
    std::vector<unsigned char> is_scal;  // 1-based copy of the program's flag
    bool owns_scal = false;
    // (m, nops) column-major. Uninitialised: a column is read only after its op has
    // written it, and zeroing it per fit showed up in profiles of small fits.
    std::vector<double, SfUninit<double>> regs;
    std::vector<double> sval;   // 1-based
    std::vector<int> reg_of_gid;  // 1-based: graph node id -> register (0 = absent)
    std::vector<double> last_theta;  // 0-based parameter vector
    bool theta_valid = false;
    std::vector<int64_t> dep;  // (dep_words, nops) column-major, word index 0-based
    int dep_words = 0;
    std::vector<int64_t> mism_words;  // scratch, dep_words entries
};

struct SfProblem {
    SfModelState *model = nullptr;
    int m = 0;
    int p = 0;
    std::vector<double> xmat;  // (m, nvars) column-major
    std::vector<double> y, y_eff, raw_y, w;  // 0-based, length m
    bool has_w = false;
    double inv_scale = 0.0;
    SfWorkspace ws_f, ws_fj, ws_fjn, ws_sep;
    bool ws_f_ready = false, ws_fj_ready = false;
    bool ws_fjn_ready = false, ws_sep_ready = false;
    std::vector<int> nl_list;  // cached non-linear parameter indices (0-based)
};

void ws_init(SfWorkspace &ws, const SfProgram &prog, int m);
void ws_free(SfWorkspace &ws);
void eval_prog(SfWorkspace &ws, const SfProgram &prog, const std::vector<double> &xmat,
               const std::vector<double> &theta, std::vector<double> &outmat);

// xmat is taken over by move when it already has the right size (m x nvars).
void problem_init(SfProblem &prob, SfModelState &model, std::vector<double> &xmat,
                  const std::vector<double> &y, const std::vector<double> *w, bool has_w);
void problem_free(SfProblem &prob);
void prob_residual(SfProblem &prob, const std::vector<double> &theta, std::vector<double> &out,
                   double &sse);
void prob_jacobian(SfProblem &prob, const std::vector<double> &theta,
                   std::vector<double> &jac);
void prob_jacobian_nonlin(SfProblem &prob, const std::vector<double> &theta,
                         std::vector<double> &out);
void prob_sep_target(SfProblem &prob, const std::vector<double> &theta,
                     std::vector<double> &target, std::vector<double> &phi);
double prob_loss(const SfProblem &prob, double sse);
double prob_weighted_sse(SfProblem &prob, std::vector<double> &arr);
