/* Vectorised exp/sin/cos over one tape register column.
 *
 * exp: on AArch64 a NEON polynomial (range reduction by ln2 with an
 * FMA hi/lo split, Taylor through r^13 for |r| <= ln2/2, scaling by
 * 2^k built in the exponent field). Measured <= 1 ulp vs libm exp
 * over dense grids in [-50, 50] and random grids in [-700, 700]
 * (see commit message). Any lane outside [-700, 700] or NaN makes
 * the whole column fall back to libm exp, so overflow, underflow to
 * subnormals and non-finite inputs keep libm semantics exactly.
 *
 * sin/cos: on macOS the Accelerate vForce routines (vvsin/vvcos,
 * already linked for LAPACK), measured <= 3 ulp vs libm over
 * [-1000, 1000] including edge cases (0, inf, 1e300). Elsewhere the
 * column is evaluated with libm, i.e. unchanged numerics.
 *
 * All loops redo with libm when they are not the fast path, so the
 * only numerics change is the fast-path rounding above.
 */
#include <stdint.h>
#include <math.h>

#if defined(__APPLE__)
void vvexp(double *, const double *, const int *);
void vvsin(double *, const double *, const int *);
void vvcos(double *, const double *, const int *);
#endif

#if defined(__aarch64__)
#include <arm_neon.h>

static void sf_exp_neon(double *out, const double *in, int n)
{
  static const double ln2_hi = 6.93147180369123816490e-01;
  static const double ln2_lo = 1.90821492927058770002e-10;
  static const double inv_ln2 = 1.44269504088896340736e+00;
  static const double lim = 700.0;
  /* Taylor coefficients 1/13! .. 1/2!, then 1, 1 (Horner in r). */
  static const double coef[14] = {
    1.0 / 6227020800.0,          /* 1/13! */
    1.0 / 479001600.0,           /* 1/12! */
    1.0 / 39916800.0,            /* 1/11! */
    1.0 / 3628800.0,             /* 1/10! */
    1.0 / 362880.0,              /* 1/9! */
    1.0 / 40320.0,               /* 1/8! */
    1.0 / 5040.0,                /* 1/7! */
    1.0 / 720.0,                 /* 1/6! */
    1.0 / 120.0,                 /* 1/5! */
    1.0 / 24.0,                  /* 1/4! */
    1.0 / 6.0,                   /* 1/3! */
    0.5,                         /* 1/2! */
    1.0,
    1.0
  };
  float64x2_t vh = vld1q_dup_f64(&ln2_hi);
  float64x2_t vl = vld1q_dup_f64(&ln2_lo);
  float64x2_t vi = vld1q_dup_f64(&inv_ln2);
  float64x2_t vlim = vld1q_dup_f64(&lim);
  int64x2_t vbias = vdupq_n_s64(1023);
  float64x2_t cv[14];
  uint64x2_t bad = vdupq_n_u64(0);
  int i = 0;
  int j;
  for (j = 0; j < 14; j++)
    cv[j] = vld1q_dup_f64(&coef[j]);
  for (; i + 1 < n; i += 2) {
    float64x2_t xv = vld1q_f64(in + i);
    float64x2_t kf = vrndnq_f64(vmulq_f64(xv, vi));
    int64x2_t ki = vcvtq_s64_f64(kf);
    /* vfmaq_f64(a, b, c) = a + b * c */
    float64x2_t r = vfmaq_f64(xv, vnegq_f64(kf), vh);
    float64x2_t p;
    int64x2_t bits;
    float64x2_t sc;
    uint64x2_t m = vcgtq_f64(vabsq_f64(xv), vlim);
    m = vorrq_u64(m, veorq_u64(vceqq_f64(xv, xv), vdupq_n_u64(~0ULL)));
    bad = vorrq_u64(bad, m);
    r = vfmaq_f64(r, vnegq_f64(kf), vl);
    p = cv[0];
    for (j = 1; j < 14; j++)
      p = vfmaq_f64(cv[j], p, r);
    bits = vshlq_n_s64(vaddq_s64(ki, vbias), 52);
    sc = vreinterpretq_f64_s64(bits);
    vst1q_f64(out + i, vmulq_f64(p, sc));
  }
  if (vgetq_lane_u64(bad, 0) != 0 || vgetq_lane_u64(bad, 1) != 0) {
    for (i = 0; i < n; i++)
      out[i] = exp(in[i]);
    return;
  }
  for (; i < n; i++)
    out[i] = exp(in[i]);
}
#endif

void sf_vec_exp(double *base, int64_t out_off, int64_t in_off, int n)
{
  double *out = base + out_off;
  const double *in = base + in_off;
  int i;
  if (n <= 0)
    return;
#if defined(__aarch64__)
  sf_exp_neon(out, in, n);
#elif defined(__APPLE__)
  vvexp(out, in, &n);
#else
  for (i = 0; i < n; i++)
    out[i] = exp(in[i]);
#endif
}

void sf_vec_sin(double *base, int64_t out_off, int64_t in_off, int n)
{
  double *out = base + out_off;
  const double *in = base + in_off;
  int i;
  if (n <= 0)
    return;
#if defined(__APPLE__)
  vvsin(out, in, &n);
#else
  for (i = 0; i < n; i++)
    out[i] = sin(in[i]);
#endif
}

void sf_vec_cos(double *base, int64_t out_off, int64_t in_off, int n)
{
  double *out = base + out_off;
  const double *in = base + in_off;
  int i;
  if (n <= 0)
    return;
#if defined(__APPLE__)
  vvcos(out, in, &n);
#else
  for (i = 0; i < n; i++)
    out[i] = cos(in[i]);
#endif
}

/* Elementwise register arithmetic for the tape. Short registers use an AVX2
 * copy of the loop on x86-64 CPUs that have it; long ones stay on the baseline
 * copy, because the AVX2 one made fits with thousands of rows about 10% slower.
 * FMA is not enabled and each element is one IEEE operation, so both copies
 * give identical results. x and y may be the same register: both are only
 * read. */
#define SF_AVX2_MAX_N 256
#if defined(__x86_64__) && defined(__GNUC__)
#define SF_DISPATCH(name, params, args)                                      \
  __attribute__((target("avx2"))) static void name##_avx2 params            \
  {                                                                          \
    name##_body args;                                                        \
  }                                                                          \
  void name params                                                           \
  {                                                                          \
    if (n <= SF_AVX2_MAX_N && __builtin_cpu_supports("avx2"))                \
      name##_avx2 args;                                                      \
    else                                                                     \
      name##_body args;                                                      \
  }
#define SF_INLINE static inline __attribute__((always_inline)) void
#else
#define SF_DISPATCH(name, params, args)                                      \
  void name params                                                           \
  {                                                                          \
    name##_body args;                                                        \
  }
#define SF_INLINE static inline void
#endif

#define SF_BINOP(name, expr)                                                 \
  SF_INLINE name##_body(const double *restrict x, const double *restrict y,  \
                        double *restrict z, int n)                           \
  {                                                                          \
    for (int i = 0; i < n; i++)                                              \
      z[i] = expr;                                                           \
  }                                                                          \
  SF_DISPATCH(name,                                                          \
              (const double *restrict x, const double *restrict y,           \
               double *restrict z, int n),                                   \
              (x, y, z, n))
#define SF_SCALOP(name, expr)                                                \
  SF_INLINE name##_body(const double *restrict x, double s,                  \
                        double *restrict z, int n)                           \
  {                                                                          \
    for (int i = 0; i < n; i++)                                              \
      z[i] = expr;                                                           \
  }                                                                          \
  SF_DISPATCH(name,                                                          \
              (const double *restrict x, double s, double *restrict z,       \
               int n),                                                       \
              (x, s, z, n))

SF_BINOP(sf_add_vv, x[i] + y[i])
SF_BINOP(sf_mul_vv, x[i] * y[i])
SF_BINOP(sf_sub_vv, x[i] - y[i])
SF_SCALOP(sf_add_vs, x[i] + s)
SF_SCALOP(sf_mul_vs, x[i] * s)
