// Starting-value estimators: spectral (Hankel pencil), shape (peak/chirp/AM), tanh.
// Translated from fortran/sf_estimators.f90.
#pragma once

#include <cstdint>
#include <vector>

#include "sf_eval.hpp"
#include "sf_solver.hpp"
#include "sf_types.hpp"

double now_seconds();
double fit_deadline_seconds(double t0, double budget_ms);
bool est_expired(double deadline);

void spectral_apply(SfProblem &prob, std::vector<double> &theta, const SfDetected &det,
                   const SfOpts &opts, const std::vector<double> &x, const std::vector<double> &y,
                   double deadline);

void shape_staged_start(const SfModelState &model, SfProblem &prob, std::vector<double> &theta0,
                       const SfOpts &opts, double deadline);

bool tanh_root_sign(const SfProgram &prog, double &sign_out);

void tanh_try_start(SfProblem &prob, std::vector<double> &theta0, const SfOpts &opts,
                    bool has_gate, double sign, const std::vector<double> &y,
                    const std::vector<double> &w, bool has_w, double deadline);