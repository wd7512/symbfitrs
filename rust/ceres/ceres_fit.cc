// Baseline: native Ceres Solver with automatic differentiation (ceres::Jet) on the
// benchmark's compiled expression tapes. Built only with the `ceres` cargo feature.
//
// The tape (straight-line SSA ops from rust/src/expr.rs) is evaluated per observation by a
// functor templated on the scalar type, as a hand-written Ceres functor would be, inside a
// DynamicAutoDiffCostFunction (one residual block, m residuals). Data-only registers are
// evaluated once per row up front, like constants a C++ compiler would fold.
//
// Setup (the functor's data-only registers, the cost function, the ceres::Problem) is not
// timed: `ready` restarts the fit's clock just before ceres::Solve, as symbfitrs binds its data
// before its clock starts. Every evaluation is reported to Rust (deadline check before it,
// timing and loss after it); once the deadline passes, the evaluation fails and an iteration
// callback aborts the solve.

#include <ceres/ceres.h>
#include <glog/logging.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// opcodes; keep in step with rust/src/ceres_native.rs
enum Code : int32_t {
  kConst, kVar, kParam, kAdd, kSub, kMul, kDiv, kPowF, kMax, kMin, kExpWErfc, kAtan2, kPowI,
  kNeg, kSqrt, kExp, kLog, kSin, kCos, kTan, kTanh, kSinh, kCosh, kAtan, kAsin, kAcos, kAbs,
  kSign, kErf, kErfc, kWrap, kStep,
};

// before(ctx) != 0: stop (deadline). after(ctx, theta, sse) != 0: stop.
typedef int (*BeforeFn)(void* ctx);
typedef int (*AfterFn)(void* ctx, const double* theta, double sse);
typedef void (*ReadyFn)(void* ctx);

struct Tape {
  int32_t n, m, p, out;
  const int32_t *code, *a, *b;
  const double* c;
  const double* const* x;  // variable columns, each of length m
  const double* y;         // weighted target w*y
  const double* w;         // weights or null
};

inline double Val(double v) { return v; }
template <typename T, int N>
inline double Val(const ceres::Jet<T, N>& v) { return v.a; }

// f(x) with known derivative df at Val(x), for functions Jet does not provide.
inline double Chain(double, double f, double) { return f; }
template <typename T, int N>
inline ceres::Jet<T, N> Chain(const ceres::Jet<T, N>& x, double f, double df) {
  return ceres::Jet<T, N>(f, x.v * df);
}

const double kSqrtPi = 1.772453850905516;

double Erfcx(double x) {  // exp(x^2) erfc(x), as rust/src/special.rs
  if (x < 2.0) return std::exp(x * x) * std::erfc(x);
  double k = x;
  for (int n = 80; n >= 1; --n) k = x + (n * 0.5) / k;
  return 1.0 / (kSqrtPi * k);
}

template <typename T>
T Op(int32_t code, const T& u, const T& v, double c, int32_t ib) {
  using std::abs; using std::acos; using std::asin; using std::atan; using std::atan2;
  using std::cos; using std::cosh; using std::erf; using std::erfc; using std::exp;
  using std::fmax; using std::fmin; using std::log; using std::pow; using std::sin;
  using std::sinh; using std::sqrt; using std::tan; using std::tanh;
  switch (code) {
    case kConst: return T(c);
    case kAdd: return u + v;
    case kSub: return u - v;
    case kMul: return u * v;
    case kDiv: return u / v;
    case kPowF: return pow(u, v);
    case kMax: return fmax(u, v);
    case kMin: return fmin(u, v);
    case kExpWErfc: {
      double bv = Val(v);
      if (bv >= 0.0) {  // exp(a - b^2) erfcx(b); erfcx' = 2x erfcx - 2/sqrt(pi)
        double ex = Erfcx(bv);
        return exp(u - v * v) * Chain(v, ex, 2.0 * bv * ex - 2.0 / kSqrtPi);
      }
      return exp(u) * erfc(v);
    }
    case kAtan2: return atan2(u, v);
    case kPowI:
      switch (ib) {
        case 2: return u * u;
        case 3: return u * u * u;
        case -1: return T(1.0) / u;
        case -2: return T(1.0) / (u * u);
        default: return pow(u, static_cast<double>(ib));
      }
    case kNeg: return -u;
    case kSqrt: return sqrt(u);
    case kExp: return exp(u);
    case kLog: return log(u);
    case kSin: return sin(u);
    case kCos: return cos(u);
    case kTan: return tan(u);
    case kTanh: return tanh(u);
    case kSinh: return sinh(u);
    case kCosh: return cosh(u);
    case kAtan: return atan(u);
    case kAsin: return asin(u);
    case kAcos: return acos(u);
    case kAbs: return abs(u);
    case kSign: {
      double x = Val(u);
      return T(x > 0 ? 1.0 : x < 0 ? -1.0 : x == 0 ? 0.0 : NAN);
    }
    case kErf: return erf(u);
    case kErfc: return erfc(u);
    case kWrap: return atan2(sin(u), cos(u));
    case kStep: {
      double x = Val(u);
      return T(x >= 0 ? 1.0 : x < 0 ? 0.0 : NAN);
    }
  }
  return T(NAN);
}

struct Functor {
  const Tape* t;
  std::vector<int32_t> dyn;      // parameter-dependent ops, in order
  std::vector<char> is_dyn;
  std::vector<double> sv;        // static registers, op-major: sv[i * m + row]
  std::vector<char> is_vec;      // static register depends on the row

  explicit Functor(const Tape* tape) : t(tape) {
    const int n = t->n, m = t->m;
    is_dyn.assign(n, 0);
    is_vec.assign(n, 0);
    for (int i = 0; i < n; ++i) {
      int32_t k = t->code[i];
      bool unary = k >= kPowI, leaf = k <= kParam;
      if (k == kParam) is_dyn[i] = 1;
      if (k == kVar) is_vec[i] = 1;
      if (!leaf) {
        is_dyn[i] = is_dyn[t->a[i]] || (!unary && is_dyn[t->b[i]]);
        is_vec[i] = is_vec[t->a[i]] || (!unary && is_vec[t->b[i]]);
      }
      if (is_dyn[i]) dyn.push_back(i);
    }
    sv.assign(static_cast<size_t>(n) * m, 0.0);
    for (int i = 0; i < n; ++i) {
      if (is_dyn[i]) continue;
      int32_t k = t->code[i];
      int rows = is_vec[i] ? m : 1;
      for (int r = 0; r < rows; ++r) {
        double& o = sv[static_cast<size_t>(i) * m + r];
        if (k == kVar) { o = t->x[t->a[i]][r]; continue; }
        auto at = [&](int32_t j) { return sv[static_cast<size_t>(j) * m + (is_vec[j] ? r : 0)]; };
        bool unary = k >= kPowI;
        o = Op<double>(k, k == kConst ? 0.0 : at(t->a[i]), (unary || k == kConst) ? 0.0 : at(t->b[i]),
                       t->c[i], t->b[i]);
      }
    }
  }

  template <typename T>
  bool operator()(T const* const* params, T* residuals) const {
    const int n = t->n, m = t->m;
    thread_local std::vector<T> reg;
    reg.resize(n);
    auto get = [&](int32_t j, int r) -> T {
      return is_dyn[j] ? reg[j] : T(sv[static_cast<size_t>(j) * m + (is_vec[j] ? r : 0)]);
    };
    const T* theta = params[0];
    for (int r = 0; r < m; ++r) {
      // scalar-only dynamic registers would be recomputed per row; cheap next to the rest
      for (int32_t i : dyn) {
        int32_t k = t->code[i];
        if (k == kParam) { reg[i] = theta[t->a[i]]; continue; }
        bool unary = k >= kPowI;
        reg[i] = Op<T>(k, get(t->a[i], r), unary ? T(0.0) : get(t->b[i], r), t->c[i], t->b[i]);
      }
      T f = get(t->out, r);
      residuals[r] = t->w ? f * t->w[r] - T(t->y[r]) : f - T(t->y[r]);
    }
    return true;
  }
};

// The autodiff cost, timed and recorded through the Rust callbacks.
class Recorded : public ceres::CostFunction {
 public:
  Recorded(ceres::CostFunction* inner, int m, int p, void* ctx, BeforeFn before, AfterFn after,
           bool* stop)
      : inner_(inner), m_(m), p_(p), ctx_(ctx), before_(before), after_(after), stop_(stop) {
    set_num_residuals(m);
    mutable_parameter_block_sizes()->push_back(p);
  }
  ~Recorded() override { delete inner_; }

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    if (*stop_ || before_(ctx_)) { *stop_ = true; return false; }
    bool ok = inner_->Evaluate(parameters, residuals, jacobians);
    double sse = 0.0;
    for (int i = 0; i < m_; ++i) sse += residuals[i] * residuals[i];
    if (!ok) sse = NAN;
    if (after_(ctx_, parameters[0], sse)) *stop_ = true;
    return ok && std::isfinite(sse);
  }

 private:
  ceres::CostFunction* inner_;
  int m_, p_;
  void* ctx_;
  BeforeFn before_;
  AfterFn after_;
  bool* stop_;
};

class Abort : public ceres::IterationCallback {
 public:
  explicit Abort(const bool* stop) : stop_(stop) {}
  ceres::CallbackReturnType operator()(const ceres::IterationSummary&) override {
    return *stop_ ? ceres::SOLVER_ABORT : ceres::SOLVER_CONTINUE;
  }
 private:
  const bool* stop_;
};

template <int Stride>
ceres::CostFunction* MakeAutoDiff(const Tape* tape) {
  auto* ad = new ceres::DynamicAutoDiffCostFunction<Functor, Stride>(new Functor(tape));
  ad->AddParameterBlock(tape->p);
  ad->SetNumResiduals(tape->m);
  return ad;
}

}  // namespace

// Returns 0 converged, 1 no convergence (iteration limit), 2 stopped by the callbacks,
// 3 failure. `theta` holds the start on entry and Ceres's final iterate on return.
// tight = 0: Ceres's default Solver::Options; 1: tolerances near machine precision and
// up to 1000 iterations.
extern "C" int symbfitrs_ceres_fit(int32_t n, const int32_t* code, const int32_t* a,
                                   const int32_t* b, const double* c, int32_t out, int32_t m,
                                   int32_t p, int32_t n_vars, const double* const* x,
                                   const double* y, const double* w, double* theta, int tight,
                                   void* ctx, ReadyFn ready, BeforeFn before, AfterFn after) {
  static bool quiet = [] { FLAGS_minloglevel = 2; return true; }();  // no "step failed" spam
  (void)quiet;
  (void)n_vars;
  Tape tape{n, m, p, out, code, a, b, c, x, y, w};
  // Jet stride: each Jacobian takes ceil(p / stride) passes over the tape, so wider jets
  // for more parameters (the passes, not the jet width, dominate an interpreted tape).
  ceres::CostFunction* ad;
  if (p <= 4) ad = MakeAutoDiff<4>(&tape);
  else if (p <= 8) ad = MakeAutoDiff<8>(&tape);
  else if (p <= 16) ad = MakeAutoDiff<16>(&tape);
  else ad = MakeAutoDiff<32>(&tape);
  bool stop = false;
  ceres::Problem problem;
  problem.AddResidualBlock(new Recorded(ad, m, p, ctx, before, after, &stop), nullptr, theta);

  ceres::Solver::Options opt;  // defaults: LM trust region, DENSE_QR, 50 iterations
  opt.logging_type = ceres::SILENT;
  opt.minimizer_progress_to_stdout = false;
  opt.num_threads = 1;
  if (tight) {
    opt.max_num_iterations = 1000;
    opt.function_tolerance = 1e-15;
    opt.gradient_tolerance = 1e-15;
    opt.parameter_tolerance = 1e-15;
  }
  if (tight & 2) opt.trust_region_strategy_type = ceres::DOGLEG;
  if (tight & 4) opt.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
  Abort abort_cb(&stop);
  opt.callbacks.push_back(&abort_cb);
  ceres::Solver::Summary summary;
  ready(ctx);  // the fit's clock starts here
  ceres::Solve(opt, &problem, &summary);
  if (stop) return 2;
  switch (summary.termination_type) {
    case ceres::CONVERGENCE: return 0;
    case ceres::NO_CONVERGENCE: return 1;
    default: return 3;
  }
}
