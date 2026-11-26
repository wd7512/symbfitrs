//! Named fitting policies.
//!
//! `auto` is the accepted incumbent. **V0 = VarPro+LM** with its structural degenerate cases:
//! no eligible linear parameters → ordinary LM; all parameters linear → one linear solve.
//! Challengers are tested against it before any routing rule is adopted.
//!
//! `auto_lm` / `auto_gn_lm` are challengers: V0, then, if it stops with time left, a second
//! fit over all parameters from the original start (the tracker keeps the better of the two).

use nalgebra::DVector;

use crate::problem::Problem;
use crate::solvers::core::{solve, solve_in_place, solve_watched, Opts, Watch};
use crate::solvers::full::FullLsq;
use crate::solvers::varpro::VarPro;
use crate::solvers::{Lsq, Mode, Status};
use crate::tracker::{Stop, Tracker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    pub projected: bool,
    pub mode: Mode,
    /// second, unprojected fit from the start point if the first stops before the deadline
    pub fallback: Option<Mode>,
    experiment: Experiment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Experiment {
    None,
    EarlyStop,
    Reuse,
    PhaseRestart,
    PhaseWarm,
    FastRestart { limit_ns: u64 },
    Watched { watch: Watch, cap_ns: Option<u64> },
    Speed(Speed),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Speed {
    InPlace,
    Scalar,
    JacobianScratch,
    Combined,
    CombinedRestart,
}

pub const NAMES: &[&str] = &[
    "auto", "auto_lm", "auto_gn_lm", "lm", "gn", "gn_lm", "varpro_lm", "varpro_gn", "varpro_gn_lm",
    "exp_v2_early", "exp_v2_early_gn_lm", "exp_v3_reuse",
    "exp_v4_phase_restart", "exp_v4_phase_warm",
    "exp_v5_restart_1ms", "exp_v5_restart_2ms", "exp_v5_restart_3ms",
    "exp_v6_progress_stop", "exp_v7_progress_restart", "exp_v8_rejection_restart",
    "exp_v9_dual_restart", "exp_v10_dual_restart_4ms",
    "exp_v11_in_place", "exp_v12_scalar", "exp_v13_jac_scratch", "exp_v14_combined",
    "exp_v15_combined_restart",
];

impl Policy {
    pub fn parse(name: &str) -> Result<Policy, String> {
        let experiment = match name {
            "exp_v2_early" | "exp_v2_early_gn_lm" => Experiment::EarlyStop,
            "exp_v3_reuse" => Experiment::Reuse,
            "exp_v4_phase_restart" => Experiment::PhaseRestart,
            "exp_v4_phase_warm" => Experiment::PhaseWarm,
            "exp_v5_restart_1ms" => Experiment::FastRestart { limit_ns: 1_000_000 },
            "exp_v5_restart_2ms" => Experiment::FastRestart { limit_ns: 2_000_000 },
            "exp_v5_restart_3ms" => Experiment::FastRestart { limit_ns: 3_000_000 },
            "exp_v6_progress_stop" => Experiment::Watched { watch: Watch::Progress, cap_ns: None },
            "exp_v7_progress_restart" => Experiment::Watched { watch: Watch::Progress, cap_ns: Some(3_000_000) },
            "exp_v8_rejection_restart" => Experiment::Watched { watch: Watch::Rejections, cap_ns: Some(3_000_000) },
            "exp_v9_dual_restart" => Experiment::Watched { watch: Watch::Both, cap_ns: Some(3_000_000) },
            "exp_v10_dual_restart_4ms" => Experiment::Watched { watch: Watch::Both, cap_ns: Some(4_000_000) },
            "exp_v11_in_place" => Experiment::Speed(Speed::InPlace),
            "exp_v12_scalar" => Experiment::Speed(Speed::Scalar),
            "exp_v13_jac_scratch" => Experiment::Speed(Speed::JacobianScratch),
            "exp_v14_combined" => Experiment::Speed(Speed::Combined),
            "exp_v15_combined_restart" => Experiment::Speed(Speed::CombinedRestart),
            _ => Experiment::None,
        };
        let (projected, mode, fallback) = match name {
            "auto" => (true, Mode::Lm, None),
            "auto_lm" => (true, Mode::Lm, Some(Mode::Lm)),
            "auto_gn_lm" => (true, Mode::Lm, Some(Mode::GnLm)),
            "lm" => (false, Mode::Lm, None),
            "gn" => (false, Mode::Gn, None),
            "gn_lm" => (false, Mode::GnLm, None),
            "varpro_lm" => (true, Mode::Lm, None),
            "varpro_gn" => (true, Mode::Gn, None),
            "varpro_gn_lm" => (true, Mode::GnLm, None),
            "exp_v2_early" | "exp_v3_reuse" => (true, Mode::Lm, None),
            "exp_v2_early_gn_lm" => (true, Mode::Lm, Some(Mode::GnLm)),
            "exp_v4_phase_restart" | "exp_v4_phase_warm" => (true, Mode::Lm, None),
            _ if experiment != Experiment::None => (true, Mode::Lm, None),
            _ => return Err(format!("unknown policy {name:?}; choose from {NAMES:?}")),
        };
        Ok(Policy { projected, mode, fallback, experiment })
    }
}

/// Fit `prob` from `theta0` under `tr`'s deadline. Returns (status, label describing the path).
pub fn run(policy: Policy, prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> (Status, &'static str) {
    if prob.sep.is_some() && !prob.lin.is_empty() && !prob.nonlin.is_empty() {
        let limit = match policy.experiment {
            Experiment::PhaseRestart | Experiment::PhaseWarm => Some(2_000_000),
            Experiment::FastRestart { limit_ns } => Some(limit_ns),
            Experiment::Watched { cap_ns, .. } => cap_ns,
            Experiment::Speed(Speed::CombinedRestart) => Some(3_000_000),
            _ => None,
        };
        if let Some(limit_ns) = limit {
            return phase_fallback(policy, prob, theta0, tr, limit_ns);
        }
    }
    let (status, path) = first_fit(policy, prob, theta0, tr);
    let Some(mode) = policy.fallback else {
        return (status, path);
    };
    // Nothing to add after a deadline, an exact fit, or when the first fit was already unprojected.
    let opts = Opts { mode, ..Opts::default() };
    let unprojected = path != "varpro" && mode == policy.mode;
    if status == Status::Deadline || path == "linear solve" || unprojected || tr.best_loss <= opts.loss_floor {
        return (status, path);
    }
    tr.event("fallback");
    let mut full = FullLsq { prob, tr };
    match solve(&mut full, &DVector::from_column_slice(theta0), &opts) {
        Status::Failure(_) => (status, path),
        second => (second, path),
    }
}

fn phase_fallback(
    policy: Policy, prob: &mut Problem, theta0: &[f64], tr: &mut Tracker, limit_ns: u64,
) -> (Status, &'static str) {
    // Reserve the rest of the 5 ms decision window for full-space GN→LM.
    let (status, path) = tr.with_phase_deadline(limit_ns, |tr| first_fit(policy, prob, theta0, tr));
    if !matches!(status, Status::Deadline | Status::Stalled | Status::Failure(_)) || tr.check().is_err() {
        return (status, path);
    }
    let seed = if policy.experiment == Experiment::PhaseWarm {
        tr.best_theta.as_deref().unwrap_or(theta0)
    } else {
        theta0
    };
    let seed = DVector::from_column_slice(seed);
    tr.event("phase->gn_lm");
    let mut full = FullLsq { prob, tr };
    let opts = Opts { mode: Mode::GnLm, ..Opts::default() };
    match solve(&mut full, &seed, &opts) {
        Status::Failure(_) if full.tr.best_theta.is_some() => (Status::Stalled, path),
        second => (second, path),
    }
}

fn first_fit(policy: Policy, prob: &mut Problem, theta0: &[f64], tr: &mut Tracker) -> (Status, &'static str) {
    let mut opts = Opts { mode: policy.mode, ..Opts::default() };
    let k = prob.lin.len();
    if policy.projected && k > 0 && prob.sep.is_some() {
        let mut vp = match policy.experiment {
            Experiment::Reuse | Experiment::FastRestart { .. } | Experiment::Watched { .. } => {
                VarPro::with_reuse(prob, tr)
            }
            Experiment::Speed(speed) => {
                let scalar = matches!(speed, Speed::Scalar | Speed::Combined | Speed::CombinedRestart);
                let scratch = matches!(speed, Speed::JacobianScratch | Speed::Combined | Speed::CombinedRestart);
                VarPro::with_fast_projection(prob, tr, scalar, scratch)
            }
            _ => VarPro::new(prob, tr),
        };
        let beta0 = vp.beta_of(theta0);
        if beta0.is_empty() {
            // fully linear: the single projected solve is the exact answer
            let mut r = DVector::zeros(vp.m());
            return match vp.residual(&beta0, &mut r) {
                Ok(sse) if sse.is_finite() => (Status::Converged, "linear solve"),
                Ok(_) => (Status::Failure("non-finite linear solve".into()), "linear solve"),
                Err(Stop::Deadline) => (Status::Deadline, "linear solve"),
            };
        }
        if policy.experiment == Experiment::EarlyStop {
            opts.ftol = 1e-8;
        }
        let status = match policy.experiment {
            Experiment::Watched { watch, .. } => solve_watched(&mut vp, &beta0, &opts, watch),
            Experiment::Speed(Speed::InPlace | Speed::Combined | Speed::CombinedRestart) => {
                solve_in_place(&mut vp, &beta0, &opts)
            }
            _ => solve(&mut vp, &beta0, &opts),
        };
        (status, "varpro")
    } else {
        let mut full = FullLsq { prob, tr };
        let x0 = DVector::from_column_slice(theta0);
        let label = if policy.projected { "no linear params" } else { "full" };
        (solve(&mut full, &x0, &opts), label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incumbent_policy_settings_are_not_experimental() {
        for (name, projected, mode, fallback) in [
            ("auto", true, Mode::Lm, None),
            ("varpro_lm", true, Mode::Lm, None),
            ("varpro_gn", true, Mode::Gn, None),
            ("varpro_gn_lm", true, Mode::GnLm, None),
            ("lm", false, Mode::Lm, None),
            ("gn", false, Mode::Gn, None),
            ("gn_lm", false, Mode::GnLm, None),
            ("auto_lm", true, Mode::Lm, Some(Mode::Lm)),
            ("auto_gn_lm", true, Mode::Lm, Some(Mode::GnLm)),
        ] {
            let p = Policy::parse(name).unwrap();
            assert_eq!((p.projected, p.mode, p.fallback, p.experiment), (projected, mode, fallback, Experiment::None));
        }
    }

    #[test]
    fn new_versions_are_distinct_and_opt_in() {
        let mut versions = Vec::new();
        for &name in &NAMES[NAMES.len() - 10..] {
            let version = Policy::parse(name).unwrap().experiment;
            assert_ne!(version, Experiment::None);
            assert!(!versions.contains(&version), "duplicate configuration: {name}");
            versions.push(version);
        }
    }
}
