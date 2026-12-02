/* Native GSL multifit_nlinear baseline for symbfitrs-bench: exact Jacobian from the Rust
 * derivative tape (callbacks), trust-region method chosen by `mode`:
 * 0 Levenberg-Marquardt, 1 LM with geodesic acceleration, 2 dogleg, 3 2D subspace.
 * Tolerances 1e-15 and up to 1000 iterations, like ceres_rs_tight. */
#include <gsl/gsl_multifit_nlinear.h>
#include <gsl/gsl_errno.h>

typedef int (*f_cb)(void *ctx, const double *x, double *f);
typedef int (*df_cb)(void *ctx, const double *x, double *jac_colmajor);
typedef int (*stop_cb)(void *ctx);

typedef struct { void *ctx; f_cb f; df_cb df; size_t n, p; double *xb, *fb, *jb; } Shim;

static int f_wrap(const gsl_vector *x, void *data, gsl_vector *f) {
    Shim *s = data;
    for (size_t i = 0; i < s->p; i++) s->xb[i] = gsl_vector_get(x, i);
    if (s->f(s->ctx, s->xb, s->fb)) return GSL_EBADFUNC;
    for (size_t i = 0; i < s->n; i++) gsl_vector_set(f, i, s->fb[i]);
    return GSL_SUCCESS;
}

static int df_wrap(const gsl_vector *x, void *data, gsl_matrix *J) {
    Shim *s = data;
    for (size_t i = 0; i < s->p; i++) s->xb[i] = gsl_vector_get(x, i);
    if (s->df(s->ctx, s->xb, s->jb)) return GSL_EBADFUNC;
    for (size_t j = 0; j < s->p; j++)
        for (size_t i = 0; i < s->n; i++) gsl_matrix_set(J, i, j, s->jb[j * s->n + i]);
    return GSL_SUCCESS;
}

/* 0 converged, 1 not converged, 2 failure (incl. stop by callback) */
int symbfitrs_gsl_fit(size_t n, size_t p, double *x, int mode, void *ctx, f_cb f, df_cb df, stop_cb stop,
                      double *xb, double *fb, double *jb) {
    gsl_set_error_handler_off();
    gsl_multifit_nlinear_parameters params = gsl_multifit_nlinear_default_parameters();
    if (mode == 1) params.trs = gsl_multifit_nlinear_trs_lmaccel;
    if (mode == 2) params.trs = gsl_multifit_nlinear_trs_dogleg;
    if (mode == 3) params.trs = gsl_multifit_nlinear_trs_subspace2D;
    gsl_multifit_nlinear_workspace *w =
        gsl_multifit_nlinear_alloc(gsl_multifit_nlinear_trust, &params, n, p);
    if (!w) return 2;
    Shim s = {ctx, f, df, n, p, xb, fb, jb};
    gsl_multifit_nlinear_fdf fdf = {0};
    fdf.f = f_wrap;
    fdf.df = df_wrap;
    fdf.fvv = NULL; /* geodesic acceleration uses finite differences of f */
    fdf.n = n;
    fdf.p = p;
    fdf.params = &s;
    gsl_vector_view x0 = gsl_vector_view_array(x, p);
    int info, status = gsl_multifit_nlinear_init(&x0.vector, &fdf, w);
    /* the driver loop of gsl_multifit_nlinear_driver, plus a stop check at the deadline
     * (GSL treats a failed evaluation as a rejected step and would keep retrying) */
    int iter = 0;
    if (status == GSL_SUCCESS) {
        do {
            status = gsl_multifit_nlinear_iterate(w);
            if (stop(ctx)) { status = GSL_EBADFUNC; break; }
            if (status == GSL_ENOPROG && iter == 0) { status = GSL_EMAXITER; break; }
            if (status != GSL_SUCCESS && status != GSL_ENOPROG) break;
            ++iter;
            status = gsl_multifit_nlinear_test(1e-15, 1e-15, 1e-15, &info, w);
        } while (status == GSL_CONTINUE && iter < 1000);
        if (iter >= 1000 && status != GSL_SUCCESS) status = GSL_EMAXITER;
    }
    gsl_vector *sol = gsl_multifit_nlinear_position(w);
    for (size_t i = 0; i < p; i++) x[i] = gsl_vector_get(sol, i);
    gsl_multifit_nlinear_free(w);
    return status == GSL_SUCCESS ? 0 : (status == GSL_EMAXITER ? 1 : 2);
}
