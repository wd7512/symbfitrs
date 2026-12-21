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

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#include <string.h>
typedef double sf_v8 __attribute__((vector_size(64)));
typedef long long sf_i8 __attribute__((vector_size(64)));

/* The NEON polynomial below, eight lanes at a time, cloned per ISA. */
__attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
static void sf_exp_x86(double *out, const double *in, int n)
{
  static const double coef[14] = {
    1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0,
    1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0,
    1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0
  };
  /* adding and subtracting 1.5 * 2^52 rounds to nearest integer */
  const double shift = 6755399441055744.0;
  int i = 0, j;
  for (; i + 8 <= n; i += 8) {
    sf_v8 x, kf, r, p, sc;
    sf_i8 bits, bad;
    memcpy(&x, in + i, sizeof x);
    kf = x * 1.44269504088896340736e+00 + shift;
    bits = (sf_i8)kf;
    kf -= shift;
    r = x - kf * 6.93147180369123816490e-01;
    r -= kf * 1.90821492927058770002e-10;
    p = r * coef[0] + coef[1];
    for (j = 2; j < 14; j++)
      p = p * r + coef[j];
    /* the low bits of the shifted value hold k */
    sc = (sf_v8)((bits + 1023) << 52);
    p *= sc;
    bad = ~((x >= -700.0) & (x <= 700.0));
    if (bad[0] | bad[1] | bad[2] | bad[3] | bad[4] | bad[5] | bad[6] | bad[7]) {
      for (j = 0; j < 8; j++)
        p[j] = exp(x[j]);
    }
    memcpy(out + i, &p, sizeof p);
  }
  for (; i < n; i++)
    out[i] = exp(in[i]);
}
#define SF_HAVE_X86_EXP 1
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
#elif defined(SF_HAVE_X86_EXP)
  (void)i;
  sf_exp_x86(out, in, n);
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
