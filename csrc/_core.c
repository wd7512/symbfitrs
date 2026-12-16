/* Thin CPython shim over the Fortran core C ABI (sf_* in fortran/sf_capi.f90).
 * Converts Python objects to plain buffers and back; no fitting logic here. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stdlib.h>

extern double sf_rank_rtol(void);
extern int sf_compile(const char *expr, int expr_len, int nvars, const char *vars_buf,
                      const int *vars_lens, int has_params, int nparams,
                      const char *params_buf, const int *params_lens, void **handle,
                      char *err, int errcap);
extern void sf_free(void *handle);
extern int sf_param_count(void *handle);
extern int sf_var_count(void *handle);
extern int sf_linear_count(void *handle);
extern int sf_linear_index(void *handle, int idx);
extern int sf_get_name(void *handle, int which, int idx, char *buf, int cap);
extern int sf_evaluate(void *handle, int ncols, const int *col_lens, const double *cols,
                       const double *params, int plen, int jac, double *out, int outcap,
                       int *outcount, char *err, int errcap);
extern int sf_fit(void *handle, int ncols, const int *col_lens, const double *cols,
                  const double *y, int y_len, const double *w, int w_len,
                  const double *p0, int p0_len, double budget_ms, int history,
                  int has_lo, int lo_len, const double *lo, int has_hi, int hi_len,
                  const double *hi, double *params_out, int params_cap,
                  double *loss, int *status, int *reason, char *msg, int msgcap,
                  int *nfev, double *time_ms, int *steps, int *nonfinite,
                  char *err, int errcap);
extern int sf_fit_history_count(void *handle);
extern int sf_copy_history(void *handle, double *t, double *loss, int cap);

typedef struct {
    PyObject_HEAD
    void *handle;
    PyObject *param_names; /* tuple of names, built once at compile */
} ModelObject;

static PyTypeObject ModelType;

static const char *status_str(int s) {
    switch (s) {
        case 0: return "converged";
        case 1: return "stalled";
        case 2: return "deadline";
        default: return "failure";
    }
}

typedef struct {
    Py_buffer view;
    int active;
    const double *ptr;
    Py_ssize_t count;
} DBuf;

static void dbuf_release(DBuf *b) {
    if (b->active) PyBuffer_Release(&b->view);
    b->active = 0;
    b->ptr = NULL;
    b->count = 0;
}

static int dbuf_from_obj(PyObject *obj, DBuf *b) {
    memset(b, 0, sizeof(*b));
    if (PyBytes_Check(obj)) {
        Py_ssize_t n = PyBytes_GET_SIZE(obj);
        if (n % 8 != 0) {
            PyErr_SetString(PyExc_ValueError, "array buffer is not float64");
            return -1;
        }
        b->ptr = (const double *)PyBytes_AS_STRING(obj);
        b->count = n / 8;
        return 0;
    }
    if (PyObject_GetBuffer(obj, &b->view, PyBUF_ANY_CONTIGUOUS) < 0) return -1;
    if (b->view.itemsize != 8) {
        PyBuffer_Release(&b->view);
        PyErr_SetString(PyExc_ValueError, "array buffer is not float64");
        return -1;
    }
    b->active = 1;
    b->ptr = (const double *)b->view.buf;
    b->count = b->view.len / 8;
    return 0;
}

typedef struct {
    DBuf *cols;
    int ncols;
    int *col_lens;
    double *cols_flat;
    int cols_flat_alias; /* borrowed from cols[0]: do not free */
    DBuf ybuf, wbuf;
    int has_w;
    double *p0;
    int p0_len;
    int has_p0;
} RawParsed;

static void raw_free(RawParsed *r) {
    if (r->cols) {
        for (int i = 0; i < r->ncols; i++) dbuf_release(&r->cols[i]);
        free(r->cols);
    }
    free(r->col_lens);
    if (!r->cols_flat_alias) free(r->cols_flat);
    dbuf_release(&r->ybuf);
    dbuf_release(&r->wbuf);
    free(r->p0);
    memset(r, 0, sizeof(*r));
}

static int parse_double_seq(PyObject *obj, double **out, int *len) {
    PyObject *seq = PySequence_Fast(obj, "expected a sequence of floats");
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    double *arr = NULL;
    if (n > 0) {
        arr = (double *)malloc(sizeof(double) * (size_t)n);
        if (!arr) { Py_DECREF(seq); PyErr_NoMemory(); return -1; }
        for (Py_ssize_t i = 0; i < n; i++) {
            double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
            if (v == -1.0 && PyErr_Occurred()) {
                free(arr); Py_DECREF(seq); return -1;
            }
            arr[i] = v;
        }
    }
    Py_DECREF(seq);
    *out = arr;
    *len = (int)n;
    return 0;
}

static int parse_raw(PyObject *raw, RawParsed *out) {
    memset(out, 0, sizeof(*out));
    PyObject *xs, *yb, *wb, *p0obj;
    if (!PyArg_ParseTuple(raw, "OOOO", &xs, &yb, &wb, &p0obj)) return -1;
    PyObject *seq = PySequence_Fast(xs, "x columns must be a sequence");
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    out->ncols = (int)n;
    size_t total = 0;
    if (n > 0) {
        out->cols = (DBuf *)calloc((size_t)n, sizeof(DBuf));
        out->col_lens = (int *)malloc(sizeof(int) * (size_t)n);
        if (!out->cols || !out->col_lens) { Py_DECREF(seq); PyErr_NoMemory(); raw_free(out); return -1; }
        for (Py_ssize_t i = 0; i < n; i++) {
            if (dbuf_from_obj(PySequence_Fast_GET_ITEM(seq, i), &out->cols[i]) < 0) {
                Py_DECREF(seq); raw_free(out); return -1;
            }
            out->col_lens[i] = (int)out->cols[i].count;
            total += (size_t)out->cols[i].count;
        }
    }
    Py_DECREF(seq);
    if (total > 0 && n == 1) {
        /* single column (the common case): borrow the buffer, no copy */
        out->cols_flat = (double *)out->cols[0].ptr;
        out->cols_flat_alias = 1;
    } else if (total > 0) {
        out->cols_flat = (double *)malloc(sizeof(double) * total);
        if (!out->cols_flat) { PyErr_NoMemory(); raw_free(out); return -1; }
        size_t off = 0;
        for (int i = 0; i < out->ncols; i++) {
            if (out->cols[i].count > 0)
                memcpy(out->cols_flat + off, out->cols[i].ptr, sizeof(double) * (size_t)out->cols[i].count);
            off += (size_t)out->cols[i].count;
        }
    }
    if (dbuf_from_obj(yb, &out->ybuf) < 0) { raw_free(out); return -1; }
    if (wb != Py_None) {
        out->has_w = 1;
        if (dbuf_from_obj(wb, &out->wbuf) < 0) { raw_free(out); return -1; }
    }
    if (p0obj != Py_None) {
        out->has_p0 = 1;
        if (parse_double_seq(p0obj, &out->p0, &out->p0_len) < 0) { raw_free(out); return -1; }
    }
    return 0;
}

typedef struct {
    double budget_ms;
    int history;
    int has_lo, lo_len;
    double *lo;
    int has_hi, hi_len;
    double *hi;
} FitOpts;

static void fit_opts_free(FitOpts *o) { free(o->lo); free(o->hi); o->lo = o->hi = NULL; }


static PyObject *name_to_py(void *handle, int which, int idx) {
    char stackbuf[256];
    int need = sf_get_name(handle, which, idx, stackbuf, (int)sizeof(stackbuf));
    if (need < 0) need = 0;
    if (need < (int)sizeof(stackbuf)) return PyUnicode_FromStringAndSize(stackbuf, need);
    char *buf = (char *)malloc((size_t)need + 1);
    if (!buf) return PyErr_NoMemory();
    int got = sf_get_name(handle, which, idx, buf, need + 1);
    PyObject *s = PyUnicode_FromStringAndSize(buf, got < 0 ? need : got);
    free(buf);
    return s;
}

static PyObject *build_raw_result(void *handle, PyObject *param_names, const double *params, int p, double loss,
                                  int status, const char *msg, int nfev,
                                  double time_ms, int steps, int nonfinite) {
    PyObject *names = NULL;
    if (param_names) {
        names = PySequence_List(param_names);
        if (!names) return NULL;
    } else {
        names = PyList_New(p);
        if (!names) return NULL;
        for (int i = 0; i < p; i++) {
            PyObject *s = name_to_py(handle, 0, i);
            if (!s) { Py_DECREF(names); return NULL; }
            PyList_SET_ITEM(names, i, s);
        }
    }
    PyObject *plist = PyList_New(p);
    if (!plist) { Py_DECREF(names); return NULL; }
    for (int i = 0; i < p; i++) {
        PyObject *f = PyFloat_FromDouble(params[i]);
        if (!f) { Py_DECREF(names); Py_DECREF(plist); return NULL; }
        PyList_SET_ITEM(plist, i, f);
    }
    PyObject *history = Py_None;
    int hn = sf_fit_history_count(handle);
    if (hn > 0) {
        double *ht = (double *)malloc(sizeof(double) * (size_t)hn);
        double *hl = (double *)malloc(sizeof(double) * (size_t)hn);
        if (!ht || !hl) { free(ht); free(hl); Py_DECREF(names); Py_DECREF(plist); return PyErr_NoMemory(); }
        int got = sf_copy_history(handle, ht, hl, hn);
        PyObject *tl = PyList_New(got), *ll = PyList_New(got);
        if (!tl || !ll) { free(ht); free(hl); Py_DECREF(names); Py_DECREF(plist); Py_XDECREF(tl); Py_XDECREF(ll); return NULL; }
        for (int i = 0; i < got; i++) {
            PyObject *a = PyFloat_FromDouble(ht[i]), *b = PyFloat_FromDouble(hl[i]);
            if (!a || !b) { Py_XDECREF(a); Py_XDECREF(b); free(ht); free(hl); Py_DECREF(names); Py_DECREF(plist); Py_DECREF(tl); Py_DECREF(ll); return NULL; }
            PyList_SET_ITEM(tl, i, a);
            PyList_SET_ITEM(ll, i, b);
        }
        free(ht); free(hl);
        history = PyTuple_Pack(2, tl, ll);
        Py_DECREF(tl); Py_DECREF(ll);
        if (!history) { Py_DECREF(names); Py_DECREF(plist); return NULL; }
    }
    PyObject *stats = PyTuple_New(5);
    if (!stats) { Py_DECREF(names); Py_DECREF(plist); if (history != Py_None) Py_DECREF(history); return NULL; }
    PyTuple_SET_ITEM(stats, 0, PyLong_FromLong(nfev));
    PyTuple_SET_ITEM(stats, 1, PyFloat_FromDouble(time_ms));
    PyTuple_SET_ITEM(stats, 2, PyLong_FromLong(steps));
    PyTuple_SET_ITEM(stats, 3, PyLong_FromLong(nonfinite));
    Py_INCREF(history);
    PyTuple_SET_ITEM(stats, 4, history);
    if (history != Py_None) Py_DECREF(history);
    /* v0.3.5 RawResult: (names, params, loss, status, message, stats) -- no separate reason. */
    PyObject *res = PyTuple_New(6);
    if (!res) { Py_DECREF(names); Py_DECREF(plist); Py_DECREF(stats); return NULL; }
    PyTuple_SET_ITEM(res, 0, names);
    PyTuple_SET_ITEM(res, 1, plist);
    PyTuple_SET_ITEM(res, 2, PyFloat_FromDouble(loss));
    PyTuple_SET_ITEM(res, 3, PyUnicode_FromString(status_str(status)));
    PyTuple_SET_ITEM(res, 4, PyUnicode_FromString(msg ? msg : ""));
    PyTuple_SET_ITEM(res, 5, stats);
    return res;
}

/* returns 0 ok (*out result), -2 on ValueError-style failure (errbuf filled), -1 python error */
static int run_fit(void *handle, PyObject *param_names, RawParsed *raw, FitOpts *o, PyObject **out,
                   char *errbuf, int errcap) {
    int p = sf_param_count(handle);
    double *params = (double *)malloc(sizeof(double) * (size_t)(p > 0 ? p : 1));
    if (!params) { PyErr_NoMemory(); return -1; }
    double loss = 0, time_ms = 0;
    int status = 3, reason = 0, nfev = 0, steps = 0, nonfinite = 0;
    char msg[1024]; msg[0] = '\0';
    char ferr[1024]; ferr[0] = '\0';
    int rc = sf_fit(handle, raw->ncols, raw->col_lens, raw->cols_flat,
                    raw->ybuf.ptr, (int)raw->ybuf.count,
                    raw->has_w ? raw->wbuf.ptr : NULL, raw->has_w ? (int)raw->wbuf.count : 0,
                    raw->has_p0 ? raw->p0 : NULL, raw->has_p0 ? raw->p0_len : 0,
                    o->budget_ms, o->history,
                    o->has_lo, o->lo_len, o->lo, o->has_hi, o->hi_len, o->hi,
                    params, p, &loss, &status, &reason, msg, (int)sizeof(msg),
                    &nfev, &time_ms, &steps, &nonfinite, ferr, (int)sizeof(ferr));
    if (rc != 0) {
        free(params);
        snprintf(errbuf, (size_t)errcap, "%s", ferr);
        return -2;
    }
    (void)reason; /* internal convergence reason; v0.3.5 exposes only status/message */
    PyObject *res = build_raw_result(handle, param_names, params, p, loss, status, msg,
                                     nfev, time_ms, steps, nonfinite);
    free(params);
    if (!res) return -1;
    *out = res;
    return 0;
}

static void model_dealloc(PyObject *self) {
    ModelObject *m = (ModelObject *)self;
    Py_XDECREF(m->param_names);
    if (m->handle) sf_free(m->handle);
    Py_TYPE(self)->tp_free(self);
}

static PyObject *model_get_params(PyObject *self, void *closure) {
    (void)closure;
    ModelObject *m = (ModelObject *)self;
    int n = sf_param_count(m->handle);
    PyObject *list = PyList_New(n);
    if (!list) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *s = name_to_py(m->handle, 0, i);
        if (!s) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, i, s);
    }
    return list;
}
static PyObject *model_get_variables(PyObject *self, void *closure) {
    (void)closure;
    ModelObject *m = (ModelObject *)self;
    int n = sf_var_count(m->handle);
    PyObject *list = PyList_New(n);
    if (!list) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *s = name_to_py(m->handle, 1, i);
        if (!s) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, i, s);
    }
    return list;
}
static PyObject *model_get_linear(PyObject *self, void *closure) {
    (void)closure;
    ModelObject *m = (ModelObject *)self;
    int n = sf_linear_count(m->handle);
    PyObject *list = PyList_New(n);
    if (!list) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *v = PyLong_FromLong(sf_linear_index(m->handle, i));
        if (!v) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, i, v);
    }
    return list;
}

static PyGetSetDef model_getsets[] = {
    {"params", model_get_params, NULL, NULL, NULL},
    {"variables", model_get_variables, NULL, NULL, NULL},
    {"linear", model_get_linear, NULL, NULL, NULL},
    {NULL}
};

static PyObject *model_fit(PyObject *self, PyObject *args, PyObject *kwargs) {
    static char *kwlist[] = {"raw", "budget_ms", "history", "lower", "upper", NULL};
    PyObject *rawobj;
    double budget = 5.0;
    int history = 0;
    PyObject *lower = Py_None, *upper = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Odp|OO", kwlist, &rawobj, &budget,
                                     &history, &lower, &upper))
        return NULL;
    RawParsed raw;
    if (parse_raw(rawobj, &raw) < 0) return NULL;
    FitOpts o; memset(&o, 0, sizeof(o));
    o.budget_ms = budget; o.history = history;
    int bad = 0;
    if (lower != Py_None && parse_double_seq(lower, &o.lo, &o.lo_len) < 0) bad = 1;
    if (!bad && lower != Py_None) o.has_lo = 1;
    if (!bad && upper != Py_None && parse_double_seq(upper, &o.hi, &o.hi_len) < 0) bad = 1;
    if (!bad && upper != Py_None) o.has_hi = 1;
    if (bad) { fit_opts_free(&o); raw_free(&raw); return NULL; }
    char errbuf[1024];
    PyObject *res = NULL;
    int rc = run_fit(((ModelObject *)self)->handle, ((ModelObject *)self)->param_names, &raw, &o, &res, errbuf, (int)sizeof(errbuf));
    fit_opts_free(&o);
    raw_free(&raw);
    if (rc == -2) { PyErr_SetString(PyExc_ValueError, errbuf); return NULL; }
    if (rc < 0) return NULL;
    return res;
}

static PyObject *model_evaluate(PyObject *self, PyObject *args) {
    PyObject *xobj, *pobj;
    int jac = 0;
    if (!PyArg_ParseTuple(args, "OOp", &xobj, &pobj, &jac)) return NULL;
    ModelObject *m = (ModelObject *)self;
    void *handle = m->handle;
    int p = sf_param_count(handle);
    PyObject *seq = PySequence_Fast(xobj, "x must be a sequence");
    if (!seq) return NULL;
    Py_ssize_t ncols = PySequence_Fast_GET_SIZE(seq);
    DBuf *cols = NULL;
    int *lens = NULL;
    double *flat = NULL, *params = NULL;
    PyObject *result = NULL;
    size_t total = 0;
    if (ncols > 0) {
        cols = (DBuf *)calloc((size_t)ncols, sizeof(DBuf));
        lens = (int *)malloc(sizeof(int) * (size_t)ncols);
        if (!cols || !lens) { PyErr_NoMemory(); goto done; }
        for (Py_ssize_t i = 0; i < ncols; i++) {
            if (dbuf_from_obj(PySequence_Fast_GET_ITEM(seq, i), &cols[i]) < 0) goto done;
            lens[i] = (int)cols[i].count;
            total += (size_t)cols[i].count;
        }
        if (total > 0) {
            flat = (double *)malloc(sizeof(double) * total);
            if (!flat) { PyErr_NoMemory(); goto done; }
            size_t off = 0;
            for (Py_ssize_t i = 0; i < ncols; i++) {
                memcpy(flat + off, cols[i].ptr, sizeof(double) * (size_t)cols[i].count);
                off += (size_t)cols[i].count;
            }
        }
    }
    {
        int plen = 0;
        if (parse_double_seq(pobj, &params, &plen) < 0) goto done;
        long mlen = ncols > 0 ? lens[0] : 1;
        int bad = (plen != p);
        for (Py_ssize_t i = 0; i < ncols; i++) if (lens[i] != mlen) bad = 1;
        if (bad) {
            PyErr_SetString(PyExc_ValueError, "inconsistent parameter count or column lengths");
            free(params);
            goto done;
        }
        int nout = jac ? p : 1;
        size_t outcap = (size_t)(nout > 0 ? nout : 1) * (size_t)(mlen > 0 ? mlen : 1);
        double *outflat = (double *)malloc(sizeof(double) * (outcap ? outcap : 1));
        if (!outflat) { PyErr_NoMemory(); free(params); goto done; }
        int outcount = 0;
        char errbuf[1024]; errbuf[0] = '\0';
        int rc = sf_evaluate(handle, (int)ncols, lens, flat, params, plen, jac,
                             outflat, (int)outcap, &outcount, errbuf, (int)sizeof(errbuf));
        free(params);
        if (rc != 0) {
            PyErr_SetString(PyExc_ValueError, errbuf);
            free(outflat);
            goto done;
        }
        result = PyList_New(outcount);
        if (result) {
            for (int i = 0; i < outcount; i++) {
                PyObject *row = PyList_New(mlen);
                if (!row) { Py_DECREF(result); result = NULL; break; }
                for (long j = 0; j < mlen; j++) {
                    PyObject *f = PyFloat_FromDouble(outflat[(size_t)i * (size_t)mlen + (size_t)j]);
                    if (!f) { Py_DECREF(row); Py_DECREF(result); result = NULL; break; }
                    PyList_SET_ITEM(row, j, f);
                }
                if (!result) break;
                PyList_SET_ITEM(result, i, row);
            }
        }
        free(outflat);
    }
done:
    if (cols) {
        for (Py_ssize_t i = 0; i < ncols; i++) dbuf_release(&cols[i]);
        free(cols);
    }
    free(lens);
    free(flat);
    Py_DECREF(seq);
    return result;
}

static PyMethodDef model_methods[] = {
    {"fit", (PyCFunction)(void *)model_fit, METH_VARARGS | METH_KEYWORDS, NULL},
    {"evaluate", model_evaluate, METH_VARARGS, NULL},
    {NULL}
};

static PyTypeObject ModelType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "symbfitrs._core.Model",
    .tp_basicsize = sizeof(ModelObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_dealloc = model_dealloc,
    .tp_getset = model_getsets,
    .tp_methods = model_methods,
};

static PyObject *make_model(const char *expr, Py_ssize_t expr_len, PyObject *variables,
                            PyObject *params) {
    PyObject *vseq = PySequence_Fast(variables, "variables must be a sequence");
    if (!vseq) return NULL;
    Py_ssize_t nvars = PySequence_Fast_GET_SIZE(vseq);
    int has_params = params != Py_None;
    PyObject *pseq = NULL;
    Py_ssize_t nparams = 0;
    if (has_params) {
        pseq = PySequence_Fast(params, "params must be a sequence");
        if (!pseq) { Py_DECREF(vseq); return NULL; }
        nparams = PySequence_Fast_GET_SIZE(pseq);
    }
    size_t vtotal = 0, ptotal = 0;
    const char **vptrs = NULL, **pptrs = NULL;
    int *vlens = NULL, *plens = NULL;
    if (nvars > 0) {
        vptrs = (const char **)malloc(sizeof(char *) * (size_t)nvars);
        vlens = (int *)malloc(sizeof(int) * (size_t)nvars);
        for (Py_ssize_t i = 0; i < nvars; i++) {
            PyObject *s = PySequence_Fast_GET_ITEM(vseq, i);
            Py_ssize_t ln = 0;
            const char *u = PyUnicode_AsUTF8AndSize(s, &ln);
            if (!u) { Py_DECREF(vseq); Py_XDECREF(pseq); free(vptrs); free(vlens); return NULL; }
            vptrs[i] = u; vlens[i] = (int)ln; vtotal += (size_t)ln;
        }
    }
    if (has_params && nparams > 0) {
        pptrs = (const char **)malloc(sizeof(char *) * (size_t)nparams);
        plens = (int *)malloc(sizeof(int) * (size_t)nparams);
        for (Py_ssize_t i = 0; i < nparams; i++) {
            PyObject *s = PySequence_Fast_GET_ITEM(pseq, i);
            Py_ssize_t ln = 0;
            const char *u = PyUnicode_AsUTF8AndSize(s, &ln);
            if (!u) { Py_DECREF(vseq); Py_DECREF(pseq); free(vptrs); free(vlens); free(pptrs); free(plens); return NULL; }
            pptrs[i] = u; plens[i] = (int)ln; ptotal += (size_t)ln;
        }
    }
    char *vbuf = (char *)malloc(vtotal ? vtotal : 1);
    char *pbuf = (char *)malloc(ptotal ? ptotal : 1);
    if (!vbuf || !pbuf) { PyErr_NoMemory(); Py_DECREF(vseq); Py_XDECREF(pseq); free(vptrs); free(vlens); free(pptrs); free(plens); free(vbuf); free(pbuf); return NULL; }
    size_t off = 0;
    for (Py_ssize_t i = 0; i < nvars; i++) { memcpy(vbuf + off, vptrs[i], (size_t)vlens[i]); off += (size_t)vlens[i]; }
    off = 0;
    for (Py_ssize_t i = 0; i < nparams; i++) { memcpy(pbuf + off, pptrs[i], (size_t)plens[i]); off += (size_t)plens[i]; }
    void *handle = NULL;
    char errbuf[1024]; errbuf[0] = '\0';
    int rc = sf_compile(expr, (int)expr_len, (int)nvars, vbuf, vlens, has_params, (int)nparams,
                        pbuf, plens, &handle, errbuf, (int)sizeof(errbuf));
    free(vbuf); free(pbuf); free(vptrs); free(vlens); free(pptrs); free(plens);
    Py_DECREF(vseq);
    Py_XDECREF(pseq);
    if (rc != 0) {
        PyErr_SetString(PyExc_ValueError, errbuf);
        return NULL;
    }
    ModelObject *m = PyObject_New(ModelObject, &ModelType);
    if (!m) { sf_free(handle); return NULL; }
    m->handle = handle;
    m->param_names = NULL;
    {
        int np = sf_param_count(handle);
        PyObject *names = PyTuple_New(np);
        if (!names) { Py_DECREF(m); return NULL; }
        for (int i = 0; i < np; i++) {
            PyObject *s = name_to_py(handle, 0, i);
            if (!s) { Py_DECREF(names); Py_DECREF(m); return NULL; }
            PyTuple_SET_ITEM(names, i, s);
        }
        m->param_names = names;
    }
    return (PyObject *)m;
}

static PyObject *core_compile(PyObject *self, PyObject *args, PyObject *kwargs) {
    (void)self;
    static char *kwlist[] = {"expr", "variables", "params", NULL};
    PyObject *expr_obj, *vars_obj, *params_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|O", kwlist, &expr_obj, &vars_obj, &params_obj))
        return NULL;
    Py_ssize_t elen = 0;
    const char *expr = PyUnicode_AsUTF8AndSize(expr_obj, &elen);
    if (!expr) return NULL;
    return make_model(expr, elen, vars_obj, params_obj);
}

typedef struct {
    PyObject *modelobj; /* borrowed or owned cache ref handled by caller */
    void *handle;
    char *err;
    RawParsed raw;
    int has_bounds;
    int lo_len, hi_len;
    double *lo, *hi;
} PreparedJob;

static void prepared_free(PreparedJob *j) {
    raw_free(&j->raw);
    free(j->err);
    free(j->lo); free(j->hi);
    j->lo = j->hi = NULL; j->err = NULL;
}

static PyObject *core_fit_many(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *jobs_obj, *options_obj, *progress_obj = Py_None;
    long threads = 1;
    if (!PyArg_ParseTuple(args, "OOlO", &jobs_obj, &options_obj, &threads, &progress_obj)) {
        /* progress is optional keyword in pyi; __init__ passes positionally */
        PyErr_Clear();
        if (!PyArg_ParseTuple(args, "OOl", &jobs_obj, &options_obj, &threads)) return NULL;
        progress_obj = Py_None;
    }
    (void)threads; /* sequential execution: results are identical for any thread count */
    double budget = 5.0;
    int history = 0;
    if (!PyArg_ParseTuple(options_obj, "dp", &budget, &history)) return NULL;
    PyObject *jobseq = PySequence_Fast(jobs_obj, "jobs must be a sequence");
    if (!jobseq) return NULL;
    Py_ssize_t njobs = PySequence_Fast_GET_SIZE(jobseq);
    PreparedJob *jobs = NULL;
    if (njobs > 0) {
        jobs = (PreparedJob *)calloc((size_t)njobs, sizeof(PreparedJob));
        if (!jobs) { Py_DECREF(jobseq); return PyErr_NoMemory(); }
    }
    PyObject *cache = PyDict_New();
    if (!cache) { free(jobs); Py_DECREF(jobseq); return NULL; }
    /* pass 1: convert raw data for every job (a malformed buffer fails the call) */
    for (Py_ssize_t i = 0; i < njobs; i++) {
        PyObject *job = PySequence_Fast_GET_ITEM(jobseq, i);
        PyObject *modelobj, *expr_obj, *vars_obj, *raw_obj, *bounds_obj;
        if (!PyArg_ParseTuple(job, "OOOOO", &modelobj, &expr_obj, &vars_obj, &raw_obj, &bounds_obj)) {
            for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
            free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
            return NULL;
        }
        jobs[i].modelobj = modelobj;
        if (bounds_obj != Py_None) {
            PyObject *lo_obj, *hi_obj;
            if (!PyArg_ParseTuple(bounds_obj, "OO", &lo_obj, &hi_obj)) {
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            jobs[i].has_bounds = 1;
            if (parse_double_seq(lo_obj, &jobs[i].lo, &jobs[i].lo_len) < 0 ||
                parse_double_seq(hi_obj, &jobs[i].hi, &jobs[i].hi_len) < 0) {
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
        }
        if (parse_raw(raw_obj, &jobs[i].raw) < 0) {
            for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
            free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
            return NULL;
        }
        if (modelobj != Py_None) {
            if (!PyObject_TypeCheck(modelobj, &ModelType)) {
                PyErr_SetString(PyExc_TypeError, "job model must be a compiled Model");
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            jobs[i].handle = ((ModelObject *)modelobj)->handle;
        } else {
            Py_ssize_t elen = 0;
            const char *expr = PyUnicode_AsUTF8AndSize(expr_obj, &elen);
            if (!expr) {
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            PyObject *vkey = PySequence_Tuple(vars_obj);
            if (!vkey) {
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            PyObject *key = PyTuple_Pack(2, expr_obj, vkey);
            Py_DECREF(vkey);
            if (!key) {
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            PyObject *cached = PyDict_GetItemWithError(cache, key);
            if (!cached && PyErr_Occurred()) {
                Py_DECREF(key);
                for (Py_ssize_t k = 0; k <= i; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            }
            if (cached) {
                if (PyUnicode_Check(cached)) {
                    const char *es = PyUnicode_AsUTF8(cached);
                    jobs[i].err = strdup(es ? es : "");
                    jobs[i].handle = NULL;
                } else {
                    jobs[i].handle = ((ModelObject *)cached)->handle;
                    jobs[i].modelobj = cached;
                }
                Py_DECREF(key);
            } else {
                PyObject *made = make_model(expr, elen, vars_obj, Py_None);
                if (!made) {
                    PyObject *etype, *eval_, *etb;
                    PyErr_Fetch(&etype, &eval_, &etb);
                    PyObject *estr = eval_ ? PyObject_Str(eval_) : PyUnicode_FromString("");
                    Py_XDECREF(etype); Py_XDECREF(eval_); Py_XDECREF(etb);
                    const char *es = estr ? PyUnicode_AsUTF8(estr) : "";
                    jobs[i].err = strdup(es ? es : "");
                    if (estr) {
                        PyDict_SetItem(cache, key, estr);
                        Py_DECREF(estr);
                    }
                    jobs[i].handle = NULL;
                } else {
                    PyDict_SetItem(cache, key, made);
                    jobs[i].handle = ((ModelObject *)made)->handle;
                    jobs[i].modelobj = made;
                    Py_DECREF(made);
                }
                Py_DECREF(key);
            }
        }
        (void)expr_obj;
    }
    PyObject *results = PyList_New(njobs);
    if (!results) {
        for (Py_ssize_t k = 0; k < njobs; k++) prepared_free(&jobs[k]);
        free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
        return NULL;
    }
    FitOpts o; memset(&o, 0, sizeof(o));
    o.budget_ms = budget; o.history = history;
    for (Py_ssize_t i = 0; i < njobs; i++) {
        PyObject *entry = NULL;
        if (jobs[i].err) {
            entry = PyTuple_New(2);
            if (entry) {
                Py_INCREF(Py_None);
                PyTuple_SET_ITEM(entry, 0, Py_None);
                PyTuple_SET_ITEM(entry, 1, PyUnicode_FromString(jobs[i].err));
            }
        } else {
            o.has_lo = jobs[i].has_bounds; o.lo = jobs[i].lo; o.lo_len = jobs[i].lo_len;
            o.has_hi = jobs[i].has_bounds; o.hi = jobs[i].hi; o.hi_len = jobs[i].hi_len;
            char errbuf[1024];
            PyObject *res = NULL;
            PyObject *pnames = jobs[i].modelobj ? ((ModelObject *)jobs[i].modelobj)->param_names : NULL;
            int rc = run_fit(jobs[i].handle, pnames, &jobs[i].raw, &o, &res, errbuf, (int)sizeof(errbuf));
            if (rc == -2) {
                PyObject *es = PyUnicode_FromString(errbuf);
                if (!es) { Py_DECREF(results); for (Py_ssize_t k = i; k < njobs; k++) prepared_free(&jobs[k]); free(jobs); Py_DECREF(cache); Py_DECREF(jobseq); return NULL; }
                entry = PyTuple_New(2);
                if (!entry) { Py_DECREF(es); Py_DECREF(results); for (Py_ssize_t k = i; k < njobs; k++) prepared_free(&jobs[k]); free(jobs); Py_DECREF(cache); Py_DECREF(jobseq); return NULL; }
                Py_INCREF(Py_None);
                PyTuple_SET_ITEM(entry, 0, Py_None);
                PyTuple_SET_ITEM(entry, 1, es);
            } else if (rc < 0) {
                Py_DECREF(results);
                for (Py_ssize_t k = i; k < njobs; k++) prepared_free(&jobs[k]);
                free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
                return NULL;
            } else {
                entry = PyTuple_New(2);
                if (!entry) { Py_DECREF(res); Py_DECREF(results); for (Py_ssize_t k = i; k < njobs; k++) prepared_free(&jobs[k]); free(jobs); Py_DECREF(cache); Py_DECREF(jobseq); return NULL; }
                PyTuple_SET_ITEM(entry, 0, res);
                PyTuple_SET_ITEM(entry, 1, PyUnicode_FromString(""));
            }
        }
        if (!entry) {
            Py_DECREF(results);
            for (Py_ssize_t k = i; k < njobs; k++) prepared_free(&jobs[k]);
            free(jobs); Py_DECREF(cache); Py_DECREF(jobseq);
            return NULL;
        }
        PyList_SET_ITEM(results, i, entry);
        if (progress_obj != Py_None && progress_obj) {
            PyObject *delta = PyLong_FromLong(1);
            if (!delta) { Py_DECREF(results); for (Py_ssize_t k = i + 1; k < njobs; k++) prepared_free(&jobs[k]); free(jobs); Py_DECREF(cache); Py_DECREF(jobseq); return NULL; }
            PyObject *r = PyObject_CallOneArg(progress_obj, delta);
            Py_DECREF(delta);
            if (!r) { Py_DECREF(results); for (Py_ssize_t k = i + 1; k < njobs; k++) prepared_free(&jobs[k]); free(jobs); Py_DECREF(cache); Py_DECREF(jobseq); return NULL; }
            Py_DECREF(r);
        }
    }
    for (Py_ssize_t k = 0; k < njobs; k++) prepared_free(&jobs[k]);
    free(jobs);
    Py_DECREF(cache);
    Py_DECREF(jobseq);
    return results;
}

static PyMethodDef module_methods[] = {
    {"compile", (PyCFunction)(void *)core_compile, METH_VARARGS | METH_KEYWORDS, NULL},
    {"fit_many", core_fit_many, METH_VARARGS, NULL},
    {NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_core", NULL, -1, module_methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__core(void) {
    if (PyType_Ready(&ModelType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    Py_INCREF(&ModelType);
    if (PyModule_AddObject(m, "Model", (PyObject *)&ModelType) < 0) {
        Py_DECREF(&ModelType);
        Py_DECREF(m);
        return NULL;
    }
    if (PyModule_AddObject(m, "RANK_RTOL", PyFloat_FromDouble(sf_rank_rtol())) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
