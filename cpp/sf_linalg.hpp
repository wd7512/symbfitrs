// Rank-revealing least-squares factorisation (LAPACK SVD), normal-equations
// fast paths, and the LM damped-step factor. Mirrors fortran/sf_linalg.f90.
#pragma once

#include <cstddef>
#include <vector>

#include "sf_types.hpp"

struct SfFactor {
    bool ok = false;
    int m = 0, n = 0, r = 0;
    std::vector<double> s;   // (r)
    std::vector<double> v;   // (n, r) column-major
    std::vector<double> g;   // (r)
    std::vector<double> u;   // (m, r) column-major
    bool has_u = false;
    double smax = 0.0;
    double tol = 0.0;
    // Deferred U for the tall QR path (see factor_form_u).
    bool has_qr = false;
    std::vector<double> qr_a;    // (m, n)
    std::vector<double> qr_tau;  // (n)
    std::vector<double> qr_ur;   // (n, n)
    // Warm-start right vectors (survive factor_free).
    bool warm = false;
    std::vector<double> v_warm;  // (n, n)
    // Cached LAPACK workspace (survives factor_free).
    std::vector<double> ws;
    std::vector<int> iws;
    int ws_m = 0, ws_n = 0;
    int lw_qrf = 0, lw_svd = 0, lw_org = 0;
    int lw_psvd = 0;  // projected_svd's DGESDD workspace size
    // Reused per-call scratch for the tall / projected SVD paths (survives
    // factor_free; sized once per shape instead of malloc/free per call).
    std::vector<double> sc_awork, sc_tau, sc_qtb, sc_rwork, sc_ur, sc_vt;
    std::vector<double> qr_wk;  // dormqr workspace in the projected-Jacobian path
};

struct SfProjection {
    int kind = 0;  // 0 none, 1 normal, 2 svd
    std::vector<double> L;  // (n, n)
    SfFactor fac;
    std::vector<int> keep;  // 0-based singular indices (kept)
    // Reused scratch for the normal-equations attempt (one per projection).
    std::vector<double> nf_ata, nf_g, nf_dr, nf_tmp;
};

struct SfLmfac {
    int kind = 0;  // 1 normal, 2 svd
    std::vector<double> ata;  // (n, n)
    std::vector<double> g;    // (n)
    bool refine = false;
    SfFactor fac;
    // Reused step workspaces (allocated in lmfac_new's normal branch).
    std::vector<double> damped;  // (n, n)
    std::vector<double> wl;      // (n, n)
    std::vector<double> rhs;     // (n)
    std::vector<double> rvec;    // (m)
    // Reused DTRCON workspaces (sized once per n).
    std::vector<double> dt_work;
    std::vector<int> dt_iwork;
};

constexpr double FAST_PIVOT = 1.0e-2;
constexpr double NORMAL_PIVOT = 1.0e-5;

void factor_free(SfFactor &f);
void proj_free(SfProjection &p);
void lmfac_free(SfLmfac &f);
void lmfac_dispose(SfLmfac &f);

void gram_mat(const double *a, int m, int n, std::vector<double> &ata);
void chol_factor(const std::vector<double> &ata, int n, std::vector<double> &L, bool &ok);
void cho_solve_vec(const std::vector<double> &L, int n, const double *b, double *x);
void cho_solve_mat(const std::vector<double> &L, int n, const std::vector<double> &B, int k,
                   std::vector<double> &X);

void factor_svd(const double *a, int m, int n, const double *b, bool want_u, SfFactor &fac);
void factor_solve_with_g(const SfFactor &fac, double *out);
double factor_step(const SfFactor &fac, double lam, double *out);
void factor_form_u(SfFactor &fac);
void factor_form_u_blocked(SfFactor &fac, int ncol);

double dot8(int m, const double *x, const double *y);

void normal_fit(const double *a, int m, int n, const double *b, double *x,
                std::vector<double> &L, bool &ok);
void projected_fit(const double *a, int m, int n, const double *b, double *alpha,
                   SfProjection &proj, bool &ok);
void linear_fit(const double *a, int m, int n, const double *b, double *residual,
                double *x, bool &ok);

void lmfac_new(const double *a, int m, int n, const double *b, const double *grad,
               bool has_grad, double &scale, SfLmfac &fac);
double lmfac_step(SfLmfac &fac, const double *a, int m, int n, double lam, double *out);
