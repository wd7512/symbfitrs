/* GSL multifit_nlinear (trust-region Levenberg-Marquardt) at its library defaults, driven
 * through a residual callback; the Jacobian is GSL's own forward difference (df = NULL).
 * Built on first use by bench/baselines.py: cc -O2 -shared -fPIC gsl_fit.c -lgsl -lgslcblas */
#include <gsl/gsl_multifit_nlinear.h>
#include <gsl/gsl_errno.h>
#include <stdlib.h>

typedef int (*resid_cb)(const double *x, double *f);

/* GSL's finite-difference Jacobian passes strided views (a column of J), so copy through
 * contiguous buffers when needed. */
static int f_wrap(const gsl_vector *x, void *data, gsl_vector *f) {
    double *xb = malloc(x->size * sizeof(double)), *fb = malloc(f->size * sizeof(double));
    for (size_t i = 0; i < x->size; i++) xb[i] = gsl_vector_get(x, i);
    int bad = ((resid_cb)data)(xb, fb);
    if (!bad)
        for (size_t i = 0; i < f->size; i++) gsl_vector_set(f, i, fb[i]);
    free(xb);
    free(fb);
    return bad ? GSL_EBADFUNC : GSL_SUCCESS;
}

/* Returns the GSL status; the fitted parameters are written to x (in and out). */
int gsl_lm_fit(size_t n, size_t p, double *x, resid_cb cb, size_t maxiter,
               double xtol, double gtol, double ftol) {
    gsl_set_error_handler_off();
    gsl_multifit_nlinear_parameters params = gsl_multifit_nlinear_default_parameters();
    gsl_multifit_nlinear_workspace *w =
        gsl_multifit_nlinear_alloc(gsl_multifit_nlinear_trust, &params, n, p);
    gsl_multifit_nlinear_fdf fdf;
    fdf.f = f_wrap;
    fdf.df = NULL; /* GSL's forward-difference Jacobian */
    fdf.fvv = NULL;
    fdf.n = n;
    fdf.p = p;
    fdf.params = (void *)cb;
    gsl_vector_view x0 = gsl_vector_view_array(x, p);
    int info, status = gsl_multifit_nlinear_init(&x0.vector, &fdf, w);
    /* The stock driver can keep iterating after f_wrap returns GSL_EBADFUNC
     * on a Python deadline. Check each step before testing convergence. */
    if (status == GSL_SUCCESS) {
        status = GSL_CONTINUE;
        for (size_t i = 0; i < maxiter && status == GSL_CONTINUE; ++i) {
            status = gsl_multifit_nlinear_iterate(w);
            if (status != GSL_SUCCESS) break;
            status = gsl_multifit_nlinear_test(xtol, gtol, ftol, &info, w);
        }
        if (status == GSL_CONTINUE) status = GSL_EMAXITER;
    }
    gsl_vector *sol = gsl_multifit_nlinear_position(w);
    for (size_t i = 0; i < p; i++) x[i] = gsl_vector_get(sol, i);
    gsl_multifit_nlinear_free(w);
    return status;
}
