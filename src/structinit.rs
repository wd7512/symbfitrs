//! Structural starting values for single-peak models (feature `struct-init`).
//!
//! Detection walks the compiled expression graph from the output node and
//! recognises exactly three whole-model shapes, up to a bare parameter
//! baseline term and an overall sign on each term:
//!
//! * lorentzian: `±a / D ± d` (or `a * (1/D)`), where `D` is `k + α·(x−b)²/c²`
//!   with `k > 0`, or the unnormalised `(x−b)² + c²`;
//! * gaussian: `±a · exp(−α·(x−b)²/c²) ± d`;
//! * pseudo-voigt: a gaussian term plus a lorentzian term sharing the same
//!   centre `b`, width `c` and variable, plus an optional baseline.
//!
//! The squared term may be written `(x−b)²/c²`, `((x−b)/c)²`, or with a
//! constant multiplier (e.g. `exp(−0.693…·(x−b)²/c²)`); the difference may be
//! `x−b`, `b−x`, `x+(−b)` or a negation. Anything else — extra terms, a
//! second peak, a constant amplitude or baseline, a width that is not a bare
//! parameter squared, mismatched centres/widths between the two pseudo-voigt
//! terms, reused parameter indices — yields `None`. A wrong pattern must
//! never yield a wrong index, so every helper bails on the first surprise.
//!
//! Estimation (adapted from the `shapesprof`/`shapesfrontier` bench bins)
//! sorts the single data column, finds the peak on a lightly smoothed copy
//! (largest deviation from an end-median baseline, so dips work too),
//! refines the centre by a three-point parabola, reads the width off the
//! half-height crossing distance (converted through the detected shape
//! constants), then pattern-searches `(centre, width)` with the amplitudes
//! and baseline solved by linear least squares (variable projection) at
//! every trial. The Gram systems are at most 3×3 and solved by Gaussian
//! elimination on stack arrays — no SVDs, no per-trial allocation — and the
//! pattern search runs on at most 256 subsampled points with a capped
//! evaluation count, keeping the estimator in the ~0.1 ms class. The driver
//! applies the candidate only under a loss guard (see `driver::fit_one`).

use crate::expr::Graph;
use crate::tape::{Bin, Op, Un};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructKind {
    Lorentzian,
    Gaussian,
    PseudoVoigt,
}

/// The structural parameters of a recognised peak model, as indices into the
/// final parameter order. Amplitudes and the baseline carry the sign with
/// which their term enters the sum: the term contributes `sign · θ[idx] ·
/// basis`, so an effective least-squares coefficient `E` maps back to the
/// parameter as `θ[idx] = sign · E`.
#[derive(Clone, Debug, PartialEq)]
pub struct StructInit {
    pub kind: StructKind,
    pub var: u32,
    pub centre: usize,
    pub width: usize,
    pub gauss_amp: Option<(usize, f64)>,
    pub lorentz_amp: Option<(usize, f64)>,
    pub baseline: Option<(usize, f64)>,
    /// Gaussian basis is `exp(−gauss_alpha · u²)`, `u = (x−b)/c`.
    pub gauss_alpha: f64,
    /// Normalised lorentzian basis is `1/(lorentz_const + lorentz_alpha · u²)`;
    /// with `lorentz_unnorm` it is `1/((x−b)² + c²)` instead (alphas unused).
    pub lorentz_alpha: f64,
    pub lorentz_const: f64,
    pub lorentz_unnorm: bool,
}

type GNode = Op<u64>;

fn node(g: &Graph, id: u32) -> Option<GNode> {
    g.nodes.get(id as usize).copied()
}

fn konst(g: &Graph, id: u32) -> Option<f64> {
    match node(g, id) {
        Some(GNode::Const(b)) => Some(f64::from_bits(b)),
        _ => None,
    }
}

fn param(g: &Graph, id: u32) -> Option<usize> {
    match node(g, id) {
        Some(GNode::Param(p)) => Some(p as usize),
        _ => None,
    }
}

fn param_or_neg(g: &Graph, id: u32) -> Option<usize> {
    match node(g, id) {
        Some(GNode::Un(Un::Neg, p)) => param(g, p),
        _ => param(g, id),
    }
}

fn var(g: &Graph, id: u32) -> Option<u32> {
    match node(g, id) {
        Some(GNode::Var(v)) => Some(v),
        _ => None,
    }
}

/// `(variable, centre)` for a difference node equal to `±(x − b)`.
fn parse_diff(g: &Graph, id: u32) -> Option<(u32, usize)> {
    match node(g, id)? {
        GNode::Bin(Bin::Sub, a, b) => {
            if let (Some(v), Some(c)) = (var(g, a), param(g, b)) {
                Some((v, c))
            } else if let (Some(c), Some(v)) = (param(g, a), var(g, b)) {
                Some((v, c))
            } else {
                None
            }
        }
        GNode::Bin(Bin::Add, a, b) => {
            if let (Some(v), Some(c)) = (var(g, a), param_or_neg_only(g, b)) {
                Some((v, c))
            } else if let (Some(c), Some(v)) = (param_or_neg_only(g, a), var(g, b)) {
                Some((v, c))
            } else {
                None
            }
        }
        GNode::Un(Un::Neg, a) => parse_diff(g, a),
        _ => None,
    }
}

/// Centre from a syntactic `−b` node only (for `x + (−b)`).
fn param_or_neg_only(g: &Graph, id: u32) -> Option<usize> {
    match node(g, id) {
        Some(GNode::Un(Un::Neg, p)) => param(g, p),
        _ => None,
    }
}

/// `(variable, centre, signed α)` for `α·(x−b)²` with a constant α.
fn parse_powdiff_signed(g: &Graph, id: u32) -> Option<(u32, usize, f64)> {
    match node(g, id)? {
        GNode::PowI(inner, 2) => {
            let (v, c) = parse_diff(g, inner)?;
            Some((v, c, 1.0))
        }
        GNode::Un(Un::Neg, a) => {
            let (v, c, al) = parse_powdiff_signed(g, a)?;
            Some((v, c, -al))
        }
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                let (v, c, al) = parse_powdiff_signed(g, b)?;
                Some((v, c, k * al))
            } else if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                let (v, c, al) = parse_powdiff_signed(g, a)?;
                Some((v, c, k * al))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `(width parameter, factor)` for a denominator `c²` or `k·c²` (`k > 0`).
fn parse_width_sq_den(g: &Graph, id: u32) -> Option<(usize, f64)> {
    match node(g, id)? {
        GNode::PowI(p, 2) => Some((param_or_neg(g, p)?, 1.0)),
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k > 0.0) {
                if let GNode::PowI(p, 2) = node(g, b)? {
                    return Some((param_or_neg(g, p)?, k));
                }
            }
            if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k > 0.0) {
                if let GNode::PowI(p, 2) = node(g, a)? {
                    return Some((param_or_neg(g, p)?, k));
                }
            }
            None
        }
        _ => None,
    }
}

/// `(variable, centre, width)` for `(x−b)/c`.
fn parse_ratio(g: &Graph, id: u32) -> Option<(u32, usize, usize)> {
    match node(g, id)? {
        GNode::Bin(Bin::Div, a, b) => {
            let (v, c) = parse_diff(g, a)?;
            Some((v, c, param_or_neg(g, b)?))
        }
        _ => None,
    }
}

/// `(variable, centre, width, signed α)` for `α·(x−b)²/c²`. A negative α is
/// how a gaussian exponent presents; a lorentzian denominator needs α > 0.
fn parse_quad_signed(g: &Graph, id: u32) -> Option<(u32, usize, usize, f64)> {
    match node(g, id)? {
        GNode::PowI(inner, 2) => {
            let (v, c, w) = parse_ratio(g, inner)?;
            Some((v, c, w, 1.0))
        }
        GNode::Un(Un::Neg, a) => {
            let (v, c, w, al) = parse_quad_signed(g, a)?;
            Some((v, c, w, -al))
        }
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                let (v, c, w, al) = parse_quad_signed(g, b)?;
                Some((v, c, w, k * al))
            } else if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                let (v, c, w, al) = parse_quad_signed(g, a)?;
                Some((v, c, w, k * al))
            } else {
                None
            }
        }
        GNode::Bin(Bin::Div, a, b) => {
            let (v, c, al) = parse_powdiff_signed(g, a)?;
            let (w, factor) = parse_width_sq_den(g, b)?;
            Some((v, c, w, al / factor))
        }
        _ => None,
    }
}

/// `(variable, centre, width, α, const, unnormalised)` for a lorentzian
/// denominator: `const + α·(x−b)²/c²`, or `(x−b)² + c²` when unnormalised.
fn parse_lorentz_denom(g: &Graph, id: u32) -> Option<(u32, usize, usize, f64, f64, bool)> {
    if let GNode::Bin(Bin::Add, a, b) = node(g, id)? {
        for (k_side, q_side) in [(a, b), (b, a)] {
            if let Some(k) = konst(g, k_side).filter(|k| k.is_finite() && *k > 0.0) {
                if let Some((v, c, w, al)) = parse_quad_signed(g, q_side) {
                    if al.is_finite() && al > 0.0 {
                        return Some((v, c, w, al, k, false));
                    }
                }
            }
        }
        // Unnormalised: (x−b)² + c², in either operand order.
        for (d_side, w_side) in [(a, b), (b, a)] {
            if let (Some((v, c, al)), Some(w)) = (
                parse_powdiff_signed(g, d_side),
                parse_width_sq_den(g, w_side),
            ) {
                if al == 1.0 && w.1 == 1.0 {
                    return Some((v, c, w.0, 1.0, 1.0, true));
                }
            }
        }
    }
    None
}

struct ParsedTerm {
    var: u32,
    centre: usize,
    width: usize,
    gauss_amp: Option<(usize, f64)>,
    lorentz_amp: Option<(usize, f64)>,
    gauss_alpha: f64,
    lorentz_alpha: f64,
    lorentz_const: f64,
    lorentz_unnorm: bool,
}

fn gauss_term(g: &Graph, id: u32) -> Option<ParsedTerm> {
    // `exp(−α·(x−b)²/c²)` with α > 0.
    let arg = match node(g, id)? {
        GNode::Un(Un::Exp, a) => a,
        _ => return None,
    };
    let (v, c, w, al) = parse_quad_signed(g, arg)?;
    if !(al.is_finite() && al < 0.0) {
        return None;
    }
    Some(ParsedTerm {
        var: v,
        centre: c,
        width: w,
        gauss_amp: None,
        lorentz_amp: None,
        gauss_alpha: -al,
        lorentz_alpha: 1.0,
        lorentz_const: 1.0,
        lorentz_unnorm: false,
    })
}

fn lorentz_term(g: &Graph, id: u32) -> Option<ParsedTerm> {
    // `1 / D` with a positive constant denominator form.
    let (num, den) = match node(g, id)? {
        GNode::Bin(Bin::Div, a, b) => (a, b),
        _ => return None,
    };
    if konst(g, num) != Some(1.0) {
        return None;
    }
    let (v, c, w, al, k, unnorm) = parse_lorentz_denom(g, den)?;
    Some(ParsedTerm {
        var: v,
        centre: c,
        width: w,
        gauss_amp: None,
        lorentz_amp: None,
        gauss_alpha: 1.0,
        lorentz_alpha: al,
        lorentz_const: k,
        lorentz_unnorm: unnorm,
    })
}

fn parse_term(g: &Graph, id: u32, sign: f64) -> Option<ParsedTerm> {
    match node(g, id)? {
        GNode::Bin(Bin::Mul, a, b) => {
            for (p_side, basis_side) in [(a, b), (b, a)] {
                if let Some(amp) = param(g, p_side) {
                    if let Some(mut t) = gauss_term(g, basis_side) {
                        t.gauss_amp = Some((amp, sign));
                        return Some(t);
                    }
                    if let Some(mut t) = lorentz_term(g, basis_side) {
                        t.lorentz_amp = Some((amp, sign));
                        return Some(t);
                    }
                }
            }
            None
        }
        GNode::Bin(Bin::Div, a, b) => {
            // `amp / D` directly.
            let amp = param(g, a)?;
            let (v, c, w, al, k, unnorm) = parse_lorentz_denom(g, b)?;
            Some(ParsedTerm {
                var: v,
                centre: c,
                width: w,
                gauss_amp: None,
                lorentz_amp: Some((amp, sign)),
                gauss_alpha: 1.0,
                lorentz_alpha: al,
                lorentz_const: k,
                lorentz_unnorm: unnorm,
            })
        }
        _ => None,
    }
}

fn collect_terms(g: &Graph, id: u32, sign: f64, out: &mut Vec<(u32, f64)>) {
    match node(g, id) {
        Some(GNode::Bin(Bin::Add, a, b)) => {
            collect_terms(g, a, sign, out);
            collect_terms(g, b, sign, out);
        }
        Some(GNode::Bin(Bin::Sub, a, b)) => {
            collect_terms(g, a, sign, out);
            collect_terms(g, b, -sign, out);
        }
        Some(GNode::Un(Un::Neg, a)) => collect_terms(g, a, -sign, out),
        _ => out.push((id, sign)),
    }
}

/// Recognise a peak model at output node `f` of the compiled graph.
pub(crate) fn detect(g: &Graph, f: u32) -> Option<StructInit> {
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, f, 1.0, &mut terms);
    if terms.is_empty() || terms.len() > 3 {
        return None;
    }
    let mut gauss: Option<ParsedTerm> = None;
    let mut lorentz: Option<ParsedTerm> = None;
    let mut baseline: Option<(usize, f64)> = None;
    for (id, sign) in terms {
        if let Some(p) = param(g, id) {
            if baseline.is_some() {
                return None;
            }
            baseline = Some((p, sign));
            continue;
        }
        let t = parse_term(g, id, sign)?;
        match (t.gauss_amp, t.lorentz_amp) {
            (Some(_), None) => {
                if gauss.is_some() {
                    return None;
                }
                gauss = Some(t);
            }
            (None, Some(_)) => {
                if lorentz.is_some() {
                    return None;
                }
                lorentz = Some(t);
            }
            _ => return None,
        }
    }
    let (
        kind,
        var,
        centre,
        width,
        gauss_amp,
        lorentz_amp,
        gauss_alpha,
        lorentz_alpha,
        lorentz_const,
        lorentz_unnorm,
    ) = match (&gauss, &lorentz) {
        (Some(gt), Some(lt)) => {
            if gt.var != lt.var || gt.centre != lt.centre || gt.width != lt.width {
                return None;
            }
            (
                StructKind::PseudoVoigt,
                gt.var,
                gt.centre,
                gt.width,
                gt.gauss_amp,
                lt.lorentz_amp,
                gt.gauss_alpha,
                lt.lorentz_alpha,
                lt.lorentz_const,
                lt.lorentz_unnorm,
            )
        }
        (Some(gt), None) => (
            StructKind::Gaussian,
            gt.var,
            gt.centre,
            gt.width,
            gt.gauss_amp,
            None,
            gt.gauss_alpha,
            1.0,
            1.0,
            false,
        ),
        (None, Some(lt)) => (
            StructKind::Lorentzian,
            lt.var,
            lt.centre,
            lt.width,
            None,
            lt.lorentz_amp,
            1.0,
            lt.lorentz_alpha,
            lt.lorentz_const,
            lt.lorentz_unnorm,
        ),
        (None, None) => return None,
    };
    // Every recorded index must be distinct (centre/width sharing between
    // the two pseudo-voigt terms is already merged above).
    let mut idxs = vec![centre, width];
    if let Some((i, _)) = gauss_amp {
        idxs.push(i);
    }
    if let Some((i, _)) = lorentz_amp {
        idxs.push(i);
    }
    if let Some((i, _)) = baseline {
        idxs.push(i);
    }
    idxs.sort_unstable();
    idxs.dedup();
    if idxs.len()
        != 2 + usize::from(gauss_amp.is_some())
            + usize::from(lorentz_amp.is_some())
            + usize::from(baseline.is_some())
    {
        return None;
    }
    if !(gauss_alpha.is_finite()
        && gauss_alpha > 0.0
        && lorentz_alpha.is_finite()
        && lorentz_alpha > 0.0
        && lorentz_const.is_finite()
        && lorentz_const > 0.0)
    {
        return None;
    }
    Some(StructInit {
        kind,
        var,
        centre,
        width,
        gauss_amp,
        lorentz_amp,
        baseline,
        gauss_alpha,
        lorentz_alpha,
        lorentz_const,
        lorentz_unnorm,
    })
}

// --------------------------------------------------------------- estimation

fn solve_small(mut a: [[f64; 3]; 3], mut b: [f64; 3], k: usize) -> Option<[f64; 3]> {
    let scale = a
        .iter()
        .flat_map(|r| r.iter())
        .cloned()
        .fold(0.0f64, f64::max);
    if !(scale > 0.0 && scale.is_finite()) {
        return None;
    }
    for col in 0..k {
        let mut piv = col;
        for r in col + 1..k {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() <= scale * 1e-13 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        for r in col + 1..k {
            let f = a[r][col] / a[col][col];
            for c in col..k {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..k).rev() {
        let mut s = b[i];
        for c in i + 1..k {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    if x[..k].iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

fn basis_count(init: &StructInit) -> usize {
    usize::from(init.gauss_amp.is_some())
        + usize::from(init.lorentz_amp.is_some())
        + usize::from(init.baseline.is_some())
}

fn fill_basis(init: &StructInit, x: f64, b: f64, c: f64, out: &mut [f64; 3]) {
    let mut pos = 0;
    let u = (x - b) / c;
    if init.gauss_amp.is_some() {
        out[pos] = (-init.gauss_alpha * u * u).exp();
        pos += 1;
    }
    if init.lorentz_amp.is_some() {
        out[pos] = if init.lorentz_unnorm {
            let d = x - b;
            1.0 / (d * d + c * c)
        } else {
            1.0 / (init.lorentz_const + init.lorentz_alpha * u * u)
        };
        pos += 1;
    }
    if init.baseline.is_some() {
        out[pos] = 1.0;
    }
}

/// Weighted linear least squares for the amplitudes/baseline at a trial
/// `(b, c)`, plus the weighted SSE. `ws` holds squared weights (all ones for
/// unweighted data). Basis rows are staged in the caller-owned `buf`.
fn amps_sse(
    init: &StructInit,
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    buf: &mut Vec<[f64; 3]>,
    b: f64,
    c: f64,
) -> Option<([f64; 3], f64)> {
    let k = basis_count(init);
    if k == 0 || buf.len() < xs.len() {
        buf.resize(xs.len(), [0.0; 3]);
    }
    let mut gram = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    for i in 0..xs.len() {
        fill_basis(init, xs[i], b, c, &mut buf[i]);
        let w = ws[i];
        for r in 0..k {
            rhs[r] += w * buf[i][r] * ys[i];
            for s in 0..k {
                gram[r][s] += w * buf[i][r] * buf[i][s];
            }
        }
    }
    let sol = solve_small(gram, rhs, k)?;
    let mut sse = 0.0f64;
    for i in 0..xs.len() {
        let fit = (0..k).map(|r| sol[r] * buf[i][r]).sum::<f64>();
        let r = fit - ys[i];
        sse += ws[i] * r * r;
    }
    if sse.is_finite() {
        Some((sol, sse))
    } else {
        None
    }
}

fn median_of(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    })
}

/// Estimate the structural parameters from a single data column and return a
/// full candidate parameter vector (copied from `theta0` with the structural
/// indices replaced). `None` on any degenerate input; the caller still
/// applies the loss guard before using the candidate.
pub(crate) fn estimate(
    init: &StructInit,
    theta0: &[f64],
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
) -> Option<Vec<f64>> {
    if init.var != 0 || x.len() != y.len() || x.len() < 8 {
        return None;
    }
    if let Some(w) = w {
        if w.len() != x.len() {
            return None;
        }
    }
    if !x.iter().chain(y).all(|v| v.is_finite())
        || w.is_some_and(|w| !w.iter().all(|v| v.is_finite()))
    {
        return None;
    }
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap_or(std::cmp::Ordering::Equal));
    let xs: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = order.iter().map(|&i| y[i]).collect();
    let ws: Vec<f64> = order
        .iter()
        .map(|&i| w.map_or(1.0, |w| w[i] * w[i]))
        .collect();
    let m = xs.len();
    let range = xs[m - 1] - xs[0];
    if !(range > 0.0 && range.is_finite()) {
        return None;
    }
    let h = median_of(
        xs.windows(2)
            .map(|p| p[1] - p[0])
            .filter(|d| *d > 0.0)
            .collect(),
    )?;
    // Light smoothing for peak finding only; the searches below use raw y.
    let mut ys_s = ys.clone();
    for i in 1..m - 1 {
        ys_s[i] = 0.25 * (ys[i - 1] + 2.0 * ys[i] + ys[i + 1]);
    }
    let end_n = 3.min(m);
    let baseline0 = median_of(
        ys_s[..end_n]
            .iter()
            .chain(&ys_s[m - end_n..])
            .cloned()
            .collect(),
    )?;
    let ipk_pos = (0..m).max_by(|&i, &j| {
        ys_s[i]
            .partial_cmp(&ys_s[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    let ipk_neg = (0..m).min_by(|&i, &j| {
        ys_s[i]
            .partial_cmp(&ys_s[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    let ipk = if (ys_s[ipk_pos] - baseline0).abs() >= (baseline0 - ys_s[ipk_neg]).abs() {
        ipk_pos
    } else {
        ipk_neg
    };
    let peak_dev = ys_s[ipk] - baseline0;
    if !(peak_dev.abs() > 0.0 && peak_dev.is_finite()) {
        return None;
    }
    // Three-point parabola vertex through the peak neighbours.
    let mut b0 = xs[ipk];
    if ipk > 0 && ipk + 1 < m {
        let (x0, x1, x2) = (xs[ipk - 1], xs[ipk], xs[ipk + 1]);
        let (y0, y1, y2) = (ys_s[ipk - 1], ys_s[ipk], ys_s[ipk + 1]);
        if x1 > x0 && x2 > x1 {
            let f01 = (y1 - y0) / (x1 - x0);
            let f12 = (y2 - y1) / (x2 - x1);
            let f012 = (f12 - f01) / (x2 - x0);
            if f012 != 0.0 && f012.is_finite() && f01.is_finite() {
                let vertex = 0.5 * (x0 + x1) - f01 / (2.0 * f012);
                if vertex.is_finite() && vertex >= x0 && vertex <= x2 {
                    b0 = vertex;
                }
            }
        }
    }
    let half = baseline0 + 0.5 * peak_dev;
    let crossing = |dir: isize| -> Option<f64> {
        let mut i = ipk as isize;
        while i > 0 && i < m as isize - 1 {
            let j = (i + dir) as usize;
            let (i0, i1) = if dir < 0 {
                (j, i as usize)
            } else {
                (i as usize, j)
            };
            if ys_s[i0] != ys_s[i1] && (ys_s[i0] - half) * (ys_s[i1] - half) <= 0.0 {
                let t = (half - ys_s[i0]) / (ys_s[i1] - ys_s[i0]);
                if t.is_finite() && (0.0..=1.0).contains(&t) {
                    return Some(xs[i0] + t * (xs[i1] - xs[i0]));
                }
            }
            i += dir;
        }
        None
    };
    let mut dists: Vec<f64> = Vec::new();
    if let Some(xl) = crossing(-1) {
        dists.push((b0 - xl).abs());
    }
    if let Some(xr) = crossing(1) {
        dists.push((xr - b0).abs());
    }
    let dist = if dists.is_empty() {
        None
    } else {
        Some(dists.iter().sum::<f64>() / dists.len() as f64)
    };
    let mut c0 = match dist {
        Some(d) if d > 0.0 => {
            if init.lorentz_amp.is_some() && !init.lorentz_unnorm {
                d * (init.lorentz_alpha / init.lorentz_const).sqrt()
            } else if init.lorentz_amp.is_some() {
                d
            } else {
                d * (init.gauss_alpha / std::f64::consts::LN_2).sqrt()
            }
        }
        _ => 0.1 * range,
    };
    if !(c0 > 0.0 && c0.is_finite()) {
        c0 = 0.1 * range;
    }
    let c_min = range * 1e-6;
    c0 = c0.clamp(c_min.max(h * 0.1), 2.0 * range);
    // Pattern search on (b, c) with LS amplitudes, on a capped subsample.
    let stride = m.div_ceil(256);
    let sub: Vec<usize> = (0..m).step_by(stride).collect();
    let xs_sub: Vec<f64> = sub.iter().map(|&i| xs[i]).collect();
    let ys_sub: Vec<f64> = sub.iter().map(|&i| ys[i]).collect();
    let ws_sub: Vec<f64> = sub.iter().map(|&i| ws[i]).collect();
    let mut buf: Vec<[f64; 3]> = vec![[0.0; 3]; xs_sub.len()];
    let (_, mut best_sse) = amps_sse(init, &xs_sub, &ys_sub, &ws_sub, &mut buf, b0, c0)?;
    let (mut sb, mut sc) = (0.02 * range, 0.02 * range);
    let tol = range * 1e-6;
    // Exact (noise-free) data can drive the subsample SSE to ~0 long before
    // the step tolerance does; stop there — the start only has to land in
    // the basin, the LM polish does the rest.
    let y_ss: f64 = ys_sub.iter().zip(&ws_sub).map(|(y, w)| w * y * y).sum();
    let stop_sse = y_ss * 1e-20;
    let mut evals = 0usize;
    while (sb > tol || sc > tol) && evals < 260 && best_sse > stop_sse {
        let mut improved = false;
        for (db, dc) in [(sb, 0.0), (-sb, 0.0), (0.0, sc), (0.0, -sc)] {
            let (nb, nc) = (b0 + db, c0 + dc);
            if !(nc > c_min && nb.is_finite()) {
                continue;
            }
            evals += 1;
            if let Some((_, ns)) = amps_sse(init, &xs_sub, &ys_sub, &ws_sub, &mut buf, nb, nc) {
                if ns < best_sse {
                    b0 = nb;
                    c0 = nc;
                    best_sse = ns;
                    improved = true;
                }
            }
        }
        if !improved {
            sb *= 0.5;
            sc *= 0.5;
        }
    }
    // Final amplitudes on the full data at the searched (b, c).
    let (amps, _) = amps_sse(init, &xs, &ys, &ws, &mut buf, b0, c0)?;
    let mut cand = theta0.to_vec();
    if cand.len() != theta0.len() {
        return None;
    }
    let mut pos = 0;
    if let Some((idx, sign)) = init.gauss_amp {
        cand[idx] = sign * amps[pos];
        pos += 1;
    }
    if let Some((idx, sign)) = init.lorentz_amp {
        cand[idx] = sign * amps[pos];
        pos += 1;
    }
    if let Some((idx, sign)) = init.baseline {
        cand[idx] = sign * amps[pos];
    }
    cand[init.centre] = b0;
    cand[init.width] = c0;
    if cand.iter().all(|v| v.is_finite()) && c0 > 0.0 {
        Some(cand)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::compile;

    fn init_of(expr: &str) -> Option<StructInit> {
        let vars = vec!["x".to_string()];
        compile(expr, &vars, None).unwrap().struct_init
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn detects_gate_lorentzian() {
        let s = init_of("a/(1 + (-b + x)**2/c**2) + d").expect("lorentzian");
        assert_eq!(s.kind, StructKind::Lorentzian);
        assert_eq!((s.var, s.centre, s.width), (0, 1, 2));
        assert_eq!(s.lorentz_amp, Some((0, 1.0)));
        assert_eq!(s.gauss_amp, None);
        assert_eq!(s.baseline, Some((3, 1.0)));
        assert!(close(s.lorentz_alpha, 1.0) && close(s.lorentz_const, 1.0) && !s.lorentz_unnorm);
    }

    #[test]
    fn detects_textbook_lorentzian_forms() {
        let s = init_of("a/(1+((x-b)/c)**2)+d").expect("normalised");
        assert_eq!(s.kind, StructKind::Lorentzian);
        assert_eq!((s.centre, s.width), (1, 2));
        assert_eq!(s.lorentz_amp, Some((0, 1.0)));
        assert_eq!(s.baseline, Some((3, 1.0)));
        let u = init_of("a/((x-b)**2+c**2)+d").expect("unnormalised");
        assert_eq!(u.kind, StructKind::Lorentzian);
        assert!(u.lorentz_unnorm);
        assert_eq!((u.centre, u.width), (1, 2));
        assert_eq!(u.lorentz_amp, Some((0, 1.0)));
    }

    #[test]
    fn detects_gaussian_forms() {
        let s = init_of("a*exp(-((x-b)/c)**2)+d").expect("gaussian");
        assert_eq!(s.kind, StructKind::Gaussian);
        assert_eq!((s.centre, s.width), (1, 2));
        assert_eq!(s.gauss_amp, Some((0, 1.0)));
        assert_eq!(s.baseline, Some((3, 1.0)));
        assert!(close(s.gauss_alpha, 1.0));
        let s = init_of("a*exp(-0.5*((x-b)/c)**2)+d").expect("half gaussian");
        assert!(close(s.gauss_alpha, 0.5), "{}", s.gauss_alpha);
        let s = init_of("a*exp(-0.6931471805599453*(-b + x)**2/c**2) + d").expect("gate form");
        assert!(
            close(s.gauss_alpha, std::f64::consts::LN_2),
            "{}",
            s.gauss_alpha
        );
        assert_eq!((s.centre, s.width), (1, 2));
    }

    #[test]
    fn detects_gate_and_textbook_pseudo_voigt() {
        let s =
            init_of("a*exp(-0.6931471805599453*(-b + x)**2/c**2) + d/(1 + (-b + x)**2/c**2) + e")
                .expect("gate pseudo-voigt");
        assert_eq!(s.kind, StructKind::PseudoVoigt);
        assert_eq!((s.var, s.centre, s.width), (0, 1, 2));
        assert_eq!(s.gauss_amp, Some((0, 1.0)));
        assert_eq!(s.lorentz_amp, Some((3, 1.0)));
        assert_eq!(s.baseline, Some((4, 1.0)));
        assert!(close(s.gauss_alpha, std::f64::consts::LN_2));
        assert!(close(s.lorentz_alpha, 1.0) && close(s.lorentz_const, 1.0));
        let s = init_of("a*exp(-((x-b)/c)**2)+d/(1+((x-b)/c)**2)+e").expect("textbook pv");
        assert_eq!(s.kind, StructKind::PseudoVoigt);
        assert_eq!((s.centre, s.width), (1, 2));
        assert_eq!(s.gauss_amp, Some((0, 1.0)));
        assert_eq!(s.lorentz_amp, Some((3, 1.0)));
        assert_eq!(s.baseline, Some((4, 1.0)));
    }

    #[test]
    fn indices_follow_the_final_parameter_order() {
        let vars = vec!["x".to_string()];
        let params: Vec<String> = ["d", "c", "b", "a"].iter().map(|s| s.to_string()).collect();
        let c = compile("a/(1 + (-b + x)**2/c**2) + d", &vars, Some(&params)).unwrap();
        let s = c.struct_init.expect("lorentzian with permuted params");
        assert_eq!(s.centre, 2); // b
        assert_eq!(s.width, 1); // c
        assert_eq!(s.lorentz_amp, Some((3, 1.0))); // a
        assert_eq!(s.baseline, Some((0, 1.0))); // d
    }

    #[test]
    fn rejects_non_peak_models() {
        for expr in [
            "a*sin(b*x)+c",
            "a*x**b/(c**b+x**b)+d",
            "a*exp(-b*x)+c",
            "a*tanh(b*x+c)+d",
            "a/(1+b*x)+c",
            // width not squared: ambiguous, must bail
            "a/(1+((x-b)**2)/c)+d",
            // mismatched pseudo-voigt widths: bail
            "a*exp(-((x-b)/c)**2)+d/(1+((x-b)/e)**2)+f",
            // extra term: bail
            "a/(1+((x-b)/c)**2)+d*sin(e*x)",
        ] {
            assert!(init_of(expr).is_none(), "should reject {expr}");
        }
    }

    #[test]
    fn estimate_recovers_a_lorentzian_peak() {
        let init = init_of("a/(1 + (-b + x)**2/c**2) + d").unwrap();
        let truth = [2.0, 0.5, 0.08, 0.2];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] / (1.0 + ((xi - truth[1]) / truth[2]).powi(2)) + truth[3])
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_a_gaussian_peak() {
        let init = init_of("a*exp(-((x-b)/c)**2)+d").unwrap();
        let truth = [1.5, 0.4, 0.07, 0.1];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp() + truth[3])
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }
}
