// Scalar special functions and clock helpers, translated from the Fortran
// branch's `module sf_model` (fortran/sf_model.f90).
#pragma once

#include <cstdint>

#include "sf_types.hpp"

int64_t mono_now_ns();
double mono_now_seconds();
double inf_value();

bool is_finite(double x);
double erfcx_sf(double x);
double expwerfc_sf(double a, double b);
double sign_sf(double x);
double step_sf(double x);
double wrap_sf(double x);

double un_scalar(int op, double x);
double bin_scalar(int op, double a, double b);
double powi_scalar(double x, int n);
