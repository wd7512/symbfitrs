// Shared types for the symbfitrs C++ core.
//
// Translated from the Fortran branch's `module sf_model`
// (fortran/sf_model.f90). The engine is a literal port: names keep the
// Fortran spelling modulo case, enum values keep the Fortran numbers (the C
// ABI and the tests see them), and arithmetic order is preserved.
//
// Indexing policy (documented once, followed everywhere):
//   * Register-indexed arrays (program registers, tape registers, scalar
//     registers, workspace columns) keep Fortran's 1-based indexing: index 0
//     is unused. Every `prog%kind(i)` / `regs(r, i)` expression is then copied
//     verbatim and loop bounds never change.
//   * 2-D arrays are flat and column-major, exactly like Fortran: element
//     (row, col), both 1-based, lives at (col - 1) * rows + (row - 1). This is
//     also the layout sf_vec.c expects (it takes element offsets).
//   * Free lists held in a vector with a running count (memo tables, token
//     streams, leaf lists, the parser stack) are 0-based C++ containers; the
//     Fortran `do i = 1, n` becomes `for (i = 0; i < n; ++i)`.
//   * The parameter vector `theta` is 0-based, because tape operands store
//     0-based parameter indices (`prog.sub(i)` is already 0-based) and the C
//     ABI hands parameter arrays over 0-based.
//   * Observation vectors in sf_eval (y, w, residuals) are 0-based: they are
//     plain C arrays at the ABI boundary and are passed to sf_vec.c-style
//     helpers as contiguous columns.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// ---- sf_model.f90 constants -------------------------------------------------

constexpr double RANK_RTOL_CONST = 2.220446049250313e-16;
constexpr double FTOL_CONST = 1.0e-12;
constexpr double XTOL_CONST = 1.0e-12;
constexpr double GTOL_CONST = 1.0e-15;
constexpr double TAU_CONST = 1.0e-3;
constexpr double LOSS_FLOOR_CONST = 1.0e-32;
constexpr double LAMBDA_CEIL_CONST = 1.0e32;
constexpr double POWI_MAX_CONST = 64.0;
constexpr double PI_CONST = 3.14159265358979323846264338327950288;
constexpr double SQRT_PI_CONST = 1.7724538509055160272981674833411462;

// Op codes (`kind` of a program register).
constexpr int OP_CONST = 1;
constexpr int OP_VAR = 2;
constexpr int OP_PARAM = 3;
constexpr int OP_UN = 4;
constexpr int OP_BIN = 5;
constexpr int OP_POWI = 6;
constexpr int OP_SELECT = 7;

// Unary codes (`sub` of an OP_UN register).
constexpr int UN_NEG = 1;
constexpr int UN_SQRT = 2;
constexpr int UN_EXP = 3;
constexpr int UN_LOG = 4;
constexpr int UN_SIN = 5;
constexpr int UN_COS = 6;
constexpr int UN_TAN = 7;
constexpr int UN_TANH = 8;
constexpr int UN_SINH = 9;
constexpr int UN_COSH = 10;
constexpr int UN_ATAN = 11;
constexpr int UN_ASIN = 12;
constexpr int UN_ACOS = 13;
constexpr int UN_ABS = 14;
constexpr int UN_SIGN = 15;
constexpr int UN_ERF = 16;
constexpr int UN_ERFC = 17;
constexpr int UN_STEP = 18;
constexpr int UN_WRAP = 19;

// Binary codes (`sub` of an OP_BIN register).
constexpr int BIN_ADD = 1;
constexpr int BIN_SUB = 2;
constexpr int BIN_MUL = 3;
constexpr int BIN_MULZ = 4;
constexpr int BIN_DIV = 5;
constexpr int BIN_POW = 6;
constexpr int BIN_MAX = 7;
constexpr int BIN_MIN = 8;
constexpr int BIN_ATAN2 = 9;
constexpr int BIN_EXPWERFC = 10;
constexpr int BIN_LT = 11;
constexpr int BIN_LE = 12;

// Fit status / convergence reason.
constexpr int ST_CONVERGED = 0;
constexpr int ST_STALLED = 1;
constexpr int ST_DEADLINE = 2;
constexpr int ST_FAILURE = 3;
constexpr int RS_NONE = 0;
constexpr int RS_FTOL = 1;
constexpr int RS_XTOL = 2;
constexpr int RS_GTOL = 3;
constexpr int RS_EXACT = 4;
constexpr int RS_LINEAR = 5;

// Shape-detection kinds and the "absent role" sentinel.
constexpr int SHAPE_PEAK = 0;
constexpr int SHAPE_CHIRP = 1;
constexpr int SHAPE_AM = 2;
constexpr int ROLE_NONE = -1;

// ---- sf_model.f90 types -----------------------------------------------------

// A compiled register program. All register arrays are 1-based (index 0
// unused), matching the Fortran source exactly.
struct SfProgram {
    int nops = 0;
    std::vector<int> kind;  // OP_*
    std::vector<int> sub;   // un/bin code, var/param index, powi exponent
    std::vector<int> a, b, c;
    std::vector<double> konst;
    std::vector<int> gid;  // graph node id (1-based) per register
    int nout = 0;
    std::vector<int> out_reg;  // 1-based
    // Per-register scalar flag, computed once at compile (build_program).
    std::vector<unsigned char> is_scal;  // 1-based
    void free();               // sf_model.f90: program_free
};

struct SfDetected {
    bool has = false;
    bool is_sin = false;
    bool offset = false;
    std::vector<int> slots;  // 0-based parameter indices, program order
};

struct SfShape {
    bool has = false;
    int kind = -1;
    std::array<int, 5> roles = {ROLE_NONE, ROLE_NONE, ROLE_NONE, ROLE_NONE, ROLE_NONE};
    std::array<double, 2> alpha = {0.0, 0.0};
};

struct SfModelState {
    int nparams = 0;
    int nvars = 0;
    std::vector<std::string> params;     // 1-based
    std::vector<std::string> variables;  // 1-based
    std::vector<int> linear;             // 0-based parameter indices
    std::vector<int> nonlin;             // 0-based complement of linear, ascending
    bool tanh_has = false;
    double tanh_sign = 1.0;
    SfProgram prog_f, prog_fj;
    SfProgram prog_fj_nonlin;
    bool has_fj_nonlin = false;
    SfProgram prog_sep;
    bool has_sep = false;
    SfDetected spectral;
    SfShape shape;
    // last fit history (for the C ABI history copy-out)
    int hist_n = 0;
    std::vector<double> hist_t, hist_loss;  // 1-based
};
