// Ceres Solver on a compiled kernel: one residual block with an analytic Jacobian.
// `eval` (Rust) checks the deadline, runs the kernel, records the loss and returns 0 to go on.
#include <ceres/ceres.h>
#include <glog/logging.h>

typedef int (*EvalFn)(void* ctx, const double* theta, double* residuals, double* jacobian);

namespace {

class Cost : public ceres::CostFunction {
 public:
  Cost(int m, int p, void* ctx, EvalFn eval, bool* stop) : ctx_(ctx), eval_(eval), stop_(stop) {
    set_num_residuals(m);
    mutable_parameter_block_sizes()->push_back(p);
  }
  bool Evaluate(double const* const* theta, double* residuals, double** jac) const override {
    if (*stop_) return false;
    int rc = eval_(ctx_, theta[0], residuals, jac ? jac[0] : nullptr);
    if (rc == 1) *stop_ = true;  // deadline or target reached
    return rc == 0;              // 2: non-finite loss, so Ceres rejects the step
  }

 private:
  void* ctx_;
  EvalFn eval_;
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

}  // namespace

// Settings of `ceres_rs_tight` in bench/native (tolerances 1e-15, up to 1000 iterations), with
// DENSE_QR or, for cholesky != 0, DENSE_NORMAL_CHOLESKY.
extern "C" void rival_ceres(int m, int p, double* theta, int cholesky, void* ctx, EvalFn eval) {
  static bool quiet = [] { FLAGS_minloglevel = 3; return true; }();
  (void)quiet;
  bool stop = false;
  ceres::Problem problem;
  problem.AddResidualBlock(new Cost(m, p, ctx, eval, &stop), nullptr, theta);
  ceres::Solver::Options opt;
  opt.logging_type = ceres::SILENT;
  opt.num_threads = 1;
  opt.max_num_iterations = 1000;
  opt.function_tolerance = opt.gradient_tolerance = opt.parameter_tolerance = 1e-15;
  opt.linear_solver_type = cholesky ? ceres::DENSE_NORMAL_CHOLESKY : ceres::DENSE_QR;
  Abort abort_cb(&stop);
  opt.callbacks.push_back(&abort_cb);
  ceres::Solver::Summary summary;
  ceres::Solve(opt, &problem, &summary);
}
