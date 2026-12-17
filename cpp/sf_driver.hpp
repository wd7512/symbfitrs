// Compile orchestration and the single-fit driver (fit_one), evaluate.
// Translated from fortran/sf_driver.f90.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sf_estimators.hpp"
#include "sf_eval.hpp"
#include "sf_types.hpp"

struct SfOpts;

double nan_value();

void model_free(SfModelState *&model);

void compile_model(const std::string &expr, const std::vector<std::string> &vars128, int nvars,
                  bool has_params, const std::vector<std::string> &params128, int nparams_in,
                  SfModelState *&model, std::string &err, bool &ok);

bool make_opts(int p, bool has_lo, int lo_len, const double *lo, bool has_hi, int hi_len,
              const double *hi, SfOpts &opts, std::string &err);

void fit_one(SfModelState *model, int ncols, const int *col_lens, const double *xflat, int ylen,
             const double *y, bool has_w, int wlen, const double *w, bool has_p0, int p0len,
             const double *p0, double budget_ms, bool history, bool has_lo, int lo_len,
             const double *lo, bool has_hi, int hi_len, const double *hi, double *params_out,
             double &loss, int &status, int &reason, std::string &msg, int &nfev, double &time_ms,
             int &steps, int &nonfinite, std::string &err, bool &okrun);

void evaluate_arrays(SfModelState *model, int ncols, const int *col_lens, const double *xflat,
                     const double *params, int plen, bool jac, double *outflat, int &outcount,
                     std::string &err, bool &ok);