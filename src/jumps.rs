//! The search for the place of a step or sign. Moving a jump a little changes nothing, so its
//! derivative is zero and no solver can find it.

use nalgebra::{DMatrix, DVector};

use crate::constants::REAL_GAIN;
use crate::finish::better;
use crate::fit::{clamp_start, fit_with};
use crate::linalg::linear_fit;
use crate::problem::Problem;
use crate::solvers::core::Opts;
use crate::solvers::Status;
use crate::tape::Bound;
use crate::tracker::{valid_trial, Res, Stop, Tracker};

/// Fit again from the best place of a jump while that helps.
pub(crate) fn search_jumps(
    prob: &mut Problem,
    tr: &mut Tracker,
    opts: &Opts,
    mut status: Status,
) -> Status {
    let spent = |used: usize, most: Option<usize>| most.is_some_and(|most| used >= most);
    while status != Status::Deadline
        && !spent(tr.nfev, tr.max_nfev)
        && !spent(tr.steps, tr.max_iterations)
    {
        let (reason, before) = (tr.reason, tr.best_loss);
        let start = match best_place(prob, tr, opts) {
            Ok(Some(start)) => start,
            Ok(None) => break,
            Err(Stop::Deadline) => return Status::Deadline,
        };
        // Keep this place even if there is no time left for a fit.
        let sse = prob.residual(&start, &mut vec![0.0; prob.m]);
        tr.nfev += 1;
        tr.steps += usize::from(tr.record(&start, sse) < before);
        let again = fit_with(prob, &start, tr, opts);
        if !better(prob, tr, before, reason) {
            break;
        }
        status = match again {
            Status::Failure(_) => Status::Stalled,
            again => again,
        };
    }
    status
}

/// `theta` with one parameter moved so that a jump falls halfway between two other data points, and
/// the linear parameters solved again. `None` if no place can beat the best so far. The search may
/// go past the deadline for as long as the fit has taken, or a right answer would lose its label.
fn best_place(prob: &mut Problem, tr: &Tracker, opts: &Opts) -> Res<Option<Vec<f64>>> {
    let (m, limit) = (prob.m, 2 * tr.elapsed_ns());
    let check = || {
        if tr.elapsed_ns() > limit {
            tr.check()
        } else {
            Ok(())
        }
    };
    let (Some(mut theta), loss) = (tr.best_theta.clone(), tr.best_loss) else {
        return Ok(None);
    };
    let rounding = f64::EPSILON * prob.y_eff.iter().map(|y| y * y).sum::<f64>();
    let mut best = (loss * (1.0 - REAL_GAIN) / prob.inv_scale - rounding, None);
    let Some(mut args) = prob
        .step_args()
        .filter(|args| best.0 > 0.0 && args.n_outputs() > 0)
    else {
        return Ok(None);
    };
    let here = values(&mut args, &theta, m);
    let crossings = (0..prob.p).map(|j| check().map(|()| crossings(&mut args, &here, &theta, j)));
    let crossings: Vec<_> = crossings.collect::<Res<_>>()?;
    let mut linear = prob.lin.clone();
    linear.retain(|&k| {
        let (low, high) = bounds(k, opts);
        crossings[k].is_empty() && low < high
    });
    let jumps = crossings.iter().enumerate().filter(|(_, c)| !c.is_empty());
    for (j, crossings) in jumps {
        // Between its crossings a data point's row stays the same, so each is worked out once.
        let rows = (0..=crossings.len())
            .map(|s| check().map(|()| between(crossings, s, theta[j], m)))
            .map(|at| at.map(|at| prob.rows(&theta, j, at, &linear)))
            .collect::<Res<Option<Vec<_>>>>()?;
        let Some(rows) = rows else {
            return Ok(None);
        };
        if let Some((sse, place)) = scan(&rows, crossings, bounds(j, opts), best.0, &check)? {
            best = (sse, Some((j, place)));
        }
    }
    let Some((j, place)) = best.1 else {
        return Ok(None);
    };
    theta[j] = place;
    let (mut jac, mut r) = (crate::room::zeros(m, prob.p), DVector::zeros(m));
    prob.residual(&theta, r.as_mut_slice());
    prob.jacobian(&theta, &mut jac);
    let step = linear_fit(&jac.select_columns(&linear), &r, &mut DVector::zeros(m));
    for (&k, step) in linear.iter().zip(step.iter().flatten()) {
        theta[k] -= step;
    }
    clamp_start(&mut theta, Some(opts));
    let valid = (opts.transforms.as_deref()).is_none_or(|t| valid_trial(t, &theta));
    Ok(valid.then_some(theta))
}

/// The least sum of squares below `least` and the place that gives it. `rows[s]` holds every data
/// point's row after its first `s` crossings, the target last.
fn scan(
    rows: &[DMatrix<f64>],
    crossings: &[Vec<f64>],
    (low, high): (f64, f64),
    mut least: f64,
    check: &impl Fn() -> Res<()>,
) -> Res<Option<(f64, f64)>> {
    // Columns that no crossing changes are projected out here, not again at every place.
    let last = rows[0].ncols() - 1;
    let (moving, still): (Vec<_>, Vec<_>) = (0..=last)
        .partition(|&c| c == last || rows.iter().any(|r| r.column(c) != rows[0].column(c)));
    check()?;
    let still = basis(rows[0].select_columns(&still));
    let rows = rows.iter().map(|r| r.select_columns(&moving).transpose());
    let rows: Vec<_> = rows.collect();
    let mut events: Vec<_> = (crossings.iter().enumerate())
        .flat_map(|(s, t)| t.iter().enumerate().map(move |(i, &t)| (t, s, i)))
        .filter(|event| event.0.is_finite())
        .collect();
    events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut gram = &rows[0] * rows[0].transpose();
    let mut cross = &still * rows[0].transpose();
    let (mut work, mut best) = (gram.clone(), None);
    for (k, &(t, s, i)) in events.iter().enumerate() {
        if k % 256 == 0 {
            check()?;
        }
        let (old, new) = (rows[s].column(i), rows[s + 1].column(i));
        for a in 0..moving.len() {
            for b in 0..=a {
                gram[(a, b)] += new[a] * new[b] - old[a] * old[b];
            }
            let mut cross = cross.column_mut(a);
            cross.axpy(new[a] - old[a], &still.column(i), 1.0);
        }
        let Some(next) = events.get(k + 1).filter(|next| next.0 > t) else {
            continue;
        };
        let place = 0.5 * (t + next.0);
        if low <= place && place <= high {
            let sse = least_squares(&gram, &cross, &mut work);
            if sse < least {
                (least, best) = (sse, Some((sse, place)));
            }
        }
    }
    Ok(best)
}

/// A value of the moving parameter for every data point after its first `s` crossings.
fn between(crossings: &[Vec<f64>], s: usize, now: f64, m: usize) -> Vec<f64> {
    let at = |s: usize, i: usize| crossings.get(s).map(|t| t[i]).filter(|t| t.is_finite());
    (0..m)
        .map(|i| match (at(s.wrapping_sub(1), i), at(s, i)) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            (Some(a), None) => a + a.abs() + 1.0,
            (None, Some(b)) => b - b.abs() - 1.0,
            (None, None) => now,
        })
        .collect()
}

/// Where parameter `j` puts a jump on each data point: the first crossing of every point, then
/// the second, and so on; infinite where there is none. `here` holds the jumps' arguments now.
fn crossings(args: &mut Bound, here: &[Vec<f64>], theta: &[f64], j: usize) -> Vec<Vec<f64>> {
    let mut moved = theta.to_vec();
    moved[j] += 1.0;
    let mut at = values(args, &moved, here[0].len());
    for (at, here) in at.iter_mut().zip(here) {
        for (at, here) in at.iter_mut().zip(here) {
            let place = Some(theta[j] - here / (*at - here));
            *at = place.filter(|t| t.is_finite()).unwrap_or(f64::INFINITY);
        }
    }
    for s in 1..at.len() {
        let (before, rest) = at.split_at_mut(s);
        for before in before {
            for (a, b) in before.iter_mut().zip(&mut rest[0]) {
                (*a, *b) = (a.min(*b), a.max(*b));
            }
        }
    }
    at.retain(|at| at.iter().any(|t| t.is_finite()));
    at
}

fn values(args: &mut Bound, theta: &[f64], m: usize) -> Vec<Vec<f64>> {
    args.eval(theta);
    let mut values = vec![vec![0.0; m]; args.n_outputs()];
    (values.iter_mut().enumerate()).for_each(|(k, v)| args.output_into(k, v));
    values
}

/// Orthonormal rows that span the columns of `a`.
fn basis(a: DMatrix<f64>) -> DMatrix<f64> {
    let qr = a.col_piv_qr();
    let r = qr.r();
    let rank = (0..r.nrows())
        .take_while(|&k| r[(k, k)].abs() > 1e-10 * r[(0, 0)].abs())
        .count();
    qr.q().columns(0, rank).transpose()
}

/// Least sum of squares of the last moving column over all others, from the products of the moving
/// columns with each other (lower half) and with the basis of the rest.
fn least_squares(gram: &DMatrix<f64>, cross: &DMatrix<f64>, left: &mut DMatrix<f64>) -> f64 {
    let last = gram.nrows() - 1;
    for a in 0..=last {
        for b in 0..=a {
            left[(a, b)] = gram[(a, b)] - cross.column(a).dot(&cross.column(b));
        }
    }
    for k in 0..last {
        // A column that the ones before it already cover adds nothing.
        if left[(k, k)] > 1e-12 * gram[(k, k)] {
            for a in k + 1..=last {
                let f = left[(a, k)] / left[(k, k)];
                for b in k + 1..=a {
                    left[(a, b)] -= f * left[(b, k)];
                }
            }
        }
    }
    left[(last, last)]
}

fn bounds(j: usize, opts: &Opts) -> (f64, f64) {
    let side = |b: &Option<Vec<f64>>, none| b.as_ref().map_or(none, |b| b[j]);
    (
        side(&opts.lower, f64::NEG_INFINITY),
        side(&opts.upper, f64::INFINITY),
    )
}

#[cfg(test)]
mod tests {
    use crate::driver::{compile, Data, FitOptions, FitResult};

    fn fit(expr: &str, y: impl Fn(f64) -> f64, p0: &[f64], options: FitOptions) -> FitResult {
        let x: Vec<f64> = (0..81).map(|i| f64::from(i) * 0.1).collect();
        let data = Data {
            y: x.iter().map(|&x| y(x)).collect(),
            x: vec![x],
            w: None,
            starts: Vec::new(),
            p0: Some(p0.to_vec()),
        };
        let options = FitOptions {
            budget_ms: 1000.0,
            ..options
        };
        let model = compile(expr, &["x".into()], None).unwrap();
        model.fit(data, &options).unwrap()
    }

    fn jump(x: f64, at: f64) -> f64 {
        f64::from(u8::from(x > at))
    }

    #[test]
    fn a_jump_is_found_from_a_wrong_start() {
        let free = FitOptions::default;
        for at in [0.53, 2.31, 4.84, 7.27] {
            for start in [1.04, 4.04, 7.66] {
                let one = |x| 2.0 * jump(x, at) + 0.5;
                let line = |x: f64| 0.3 * x + one(x);
                let curve = |x: f64| 3.0 * (-0.5 * x).exp() + one(x);
                let p0 = [1.0, start, 1.0, 1.0, 1.0];
                for fit in [
                    fit("a*step(x - c) + b", one, &p0[..3], free()),
                    fit("a*sign(x - c) + b", one, &p0[..3], free()),
                    fit("a*step(x - c) + b + d*x", line, &p0[..4], free()),
                    fit("a*step(x - c) + b + d*exp(-k*x)", curve, &p0, free()),
                ] {
                    assert!(fit.converged() && fit.loss < 1e-18, "{at} {start} {fit:?}");
                }
            }
        }
    }

    #[test]
    fn two_jumps_are_found() {
        let y = |x| 2.0 * jump(x, 2.31) - 2.0 * jump(x, 5.55) + 1.0;
        for (expr, p0) in [
            (
                "a*step(x - c) + b*step(x - d) + e",
                vec![1.0, 1.0, 1.0, 7.0, 1.0],
            ),
            (
                "a*(step(x - c) - step(x - d)) + e",
                vec![1.0, 1.0, 7.0, 1.0],
            ),
        ] {
            let fit = fit(expr, y, &p0, FitOptions::default());
            assert!(fit.converged() && fit.loss < 1e-18, "{fit:?}");
        }
    }

    #[test]
    fn a_found_jump_stays_inside_the_bounds() {
        let (low, high) = ([0.0, 0.0, 3.0], [1.5, 5.0, 8.0]);
        let options = FitOptions {
            lower: Some(low.to_vec()),
            upper: Some(high.to_vec()),
            ..Default::default()
        };
        let y = |x| 2.0 * jump(x, 2.31) + 0.5;
        let fit = fit("a*step(x - c) + b", y, &[1.0, 1.0, 7.0], options);
        for (j, &value) in fit.params.iter().enumerate() {
            assert!((low[j]..=high[j]).contains(&value), "{fit:?}");
        }
        assert!((fit.params[2] - 3.0).abs() < 0.2, "{fit:?}");
    }
}
