// Scalar special functions and clock helpers, translated literally from
// fortran/sf_model.f90 (branch experimental-fortran).
#include "sf_model.hpp"

#include <cmath>
#include <cstring>
#include <limits>

// fortran/sf_clock.c
extern "C" {
int64_t sf_mono_now_ns(void);
double sf_mono_now_seconds(void);
}

int64_t mono_now_ns() { return sf_mono_now_ns(); }

double mono_now_seconds() { return sf_mono_now_seconds(); }

double inf_value() {
    // transfer(int(z'7FF0000000000000', int64), v)
    const uint64_t bits = UINT64_C(0x7FF0000000000000);
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void SfProgram::free() {
    kind.clear();
    sub.clear();
    a.clear();
    b.clear();
    c.clear();
    konst.clear();
    gid.clear();
    out_reg.clear();
    is_scal.clear();
    nops = 0;
    nout = 0;
}

bool is_finite(double x) {
    return (x == x) && (x <= std::numeric_limits<double>::max()) &&
           (x >= -std::numeric_limits<double>::max());
}

double erfcx_sf(double x) {
    if (x < 2.0) return std::exp(x * x) * std::erfc(x);
    double k = x;
    int terms;
    if (x >= 8.0) {
        terms = 12;
    } else {
        terms = 80;
    }
    for (int n = terms; n >= 1; --n) {
        k = x + ((double)n * 0.5) / k;
    }
    return 1.0 / (SQRT_PI_CONST * k);
}

double expwerfc_sf(double a, double b) {
    if (b >= 0.0) {
        return std::exp(a - b * b) * erfcx_sf(b);
    }
    return std::exp(a) * std::erfc(b);
}

double sign_sf(double x) {
    if (x == 0.0) {
        return 0.0;
    } else if (!(x == x)) {
        return x;
    } else if (x > 0.0) {
        return 1.0;
    }
    return -1.0;
}

double step_sf(double x) {
    if (!(x == x)) {
        return x;
    } else if (x >= 0.0) {
        return 1.0;
    }
    return 0.0;
}

double wrap_sf(double x) {
    const double tau = 2.0 * PI_CONST;
    if (!is_finite(x)) {
        return std::atan2(std::sin(x), std::cos(x));
    }
    double y = x - tau * std::floor((x + PI_CONST) / tau);
    if (std::fabs(x) <= 1.0e6 && y >= -PI_CONST && y < PI_CONST) {
        return y;
    }
    return std::atan2(std::sin(x), std::cos(x));
}

double un_scalar(int op, double x) {
    switch (op) {
        case UN_NEG: return -x;
        case UN_SQRT: return std::sqrt(x);
        case UN_EXP: return std::exp(x);
        case UN_LOG: return std::log(x);
        case UN_SIN: return std::sin(x);
        case UN_COS: return std::cos(x);
        case UN_TAN: return std::tan(x);
        case UN_TANH: return std::tanh(x);
        case UN_SINH: return std::sinh(x);
        case UN_COSH: return std::cosh(x);
        case UN_ATAN: return std::atan(x);
        case UN_ASIN: return std::asin(x);
        case UN_ACOS: return std::acos(x);
        case UN_ABS: return std::fabs(x);
        case UN_SIGN: return sign_sf(x);
        case UN_ERF: return std::erf(x);
        case UN_ERFC: return std::erfc(x);
        case UN_STEP: return step_sf(x);
        case UN_WRAP: return wrap_sf(x);
        default: return x;
    }
}

double bin_scalar(int op, double a, double b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_MULZ:
            if (a == 0.0) {
                return 0.0;
            }
            return a * b;
        case BIN_DIV: return a / b;
        case BIN_POW: return std::pow(a, b);
        case BIN_MAX:
            if (!(a == a)) {
                return b;
            } else if (!(b == b)) {
                return a;
            }
            return std::fmax(a, b);  // gfortran lowers max(a,b) to fmaxnm
        case BIN_MIN:
            if (!(a == a)) {
                return b;
            } else if (!(b == b)) {
                return a;
            }
            return std::fmin(a, b);  // gfortran lowers min(a,b) to fminnm
        case BIN_ATAN2: return std::atan2(a, b);
        case BIN_EXPWERFC: return expwerfc_sf(a, b);
        case BIN_LT:
            if (!(a == a) || !(b == b)) {
                return a / a + b / b;
            } else if (a < b) {
                return 1.0;
            }
            return 0.0;
        case BIN_LE:
            if (!(a == a) || !(b == b)) {
                return a / a + b / b;
            } else if (a <= b) {
                return 1.0;
            }
            return 0.0;
        default: return a;
    }
}

// libgcc's __powidf2: the arithmetic order gfortran uses for x**n with a
// runtime integer n (GCC 16 emits a call to __powidf2, not pow).
static double powidf2(double a, int b) {
    double res = 1.0;
    unsigned int u = (unsigned int)b;
    if (b < 0) u = 0u - u;
    while (u) {
        if (u & 1u) res *= a;
        u >>= 1;
        if (u) a *= a;
    }
    return b < 0 ? 1.0 / res : res;
}

double powi_scalar(double x, int n) {
    if (n == 2) {
        return x * x;
    } else if (n == 3) {
        return x * x * x;
    } else if (n == -1) {
        return 1.0 / x;
    } else if (n == -2) {
        return 1.0 / (x * x);
    }
    return powidf2(x, n);
}
