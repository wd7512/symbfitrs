// Tracker, the LM loop, variable projection, and solver routing.
// Mirrors fortran/sf_solver.f90.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sf_eval.hpp"
#include "sf_linalg.hpp"
#include "sf_types.hpp"

struct SfOpts {
    double ftol = FTOL_CONST;
    double xtol = XTOL_CONST;
    double gtol = GTOL_CONST;
    double tau = TAU_CONST;
    double loss_floor = LOSS_FLOOR_CONST;
    bool has_lo = false;
    bool has_hi = false;
    std::vector<double> lo;  // 0-based by param index
    std::vector<double> hi;
};

struct SfTracker {
    int64_t t0_count = 0;
    int64_t rate = 1000000000LL;
    int64_t deadline_ns = 0;
    int check_every = 0;  // 0 = unsized
    int checks_to_skip = 0;
    double inv_scale = 1.0;
    double best_loss = 1.0e300;  // huge
    bool has_best = false;
    std::vector<double> best_theta;
    std::vector<double> hist_t;
    std::vector<double> hist_loss;
    int hist_n = 0;
    int hist_cap = 0;
    int nfev = 0;
    int steps = 0;
    int n_nonfinite = 0;
    bool record_history = true;
    int reason = RS_NONE;
};

constexpr int MODE_FULL = 1;
constexpr int MODE_VARPRO = 2;

void clock_count(int64_t &cnt, int64_t &rate);
void tracker_init(SfTracker &tr, double deadline_ms, double inv_scale);
void tracker_free(SfTracker &tr);
void tracker_size_check(SfTracker &tr, int m, int p);
void tracker_sampled_check(SfTracker &tr, bool &hit);
void tracker_check_now(const SfTracker &tr, bool &hit);
double tracker_record(SfTracker &tr, const std::vector<double> &theta, double sse);
double tracker_elapsed_ms(const SfTracker &tr);

void opts_free(SfOpts &o);

void lm_solve(SfProblem &prob, SfTracker &tr, int mode, const std::vector<double> &x0,
              const SfOpts &o, int &status, int &reason, std::string &msg, bool &zero_rank);

void fit_with_opts(SfProblem &prob, const std::vector<double> &theta0, SfTracker &tr,
                   const SfOpts &o, int &status, int &reason, std::string &msg);
