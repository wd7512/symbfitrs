//! Structural starting values for peak and single-carrier models
//! (feature `struct-init`).
//!
//! Detection walks the compiled expression graph from the output node and
//! recognises exactly six whole-model shapes, up to a bare parameter
//! baseline term and an overall sign on each term:
//!
//! * lorentzian: `±a / D ± d` (or `a * (1/D)`), where `D` is `k + α·(x−b)²/c²`
//!   with `k > 0`, or the unnormalised `(x−b)² + c²`;
//! * gaussian: `±a · exp(−α·(x−b)²/c²) ± d`;
//! * pseudo-voigt: a gaussian term plus a lorentzian term sharing the same
//!   centre `b`, width `c` and variable, plus an optional baseline.
//! * multi-peak: a sum of 2-3 gaussian and/or lorentzian terms (any mix,
//!   terms in any order) sharing one variable, each with its own centre,
//!   width and amplitude parameter indices, plus an optional baseline;
//! * am_carrier: `a·(1 + b·cos(c·x))·sin(d·x)` (any product order, constant
//!   envelope term `K` in place of `1`, signed coefficients, an optional
//!   baseline), with `cos` and `sin` sharing the same variable;
//! * chirp: `a·sin(b·x + c·x² + d)` (terms in any order, signed/constant-
//!   scaled coefficients, an optional baseline): the sine argument is a
//!   quadratic polynomial in one variable with exactly one parameter per
//!   degree.
//!
//! The squared term may be written `(x−b)²/c²`, `((x−b)/c)²`, or with a
//! constant multiplier (e.g. `exp(−0.693…·(x−b)²/c²)`); the difference may be
//! `x−b`, `b−x`, `x+(−b)` or a negation. Anything else — extra terms (more
//! than three peaks), a constant amplitude or baseline, a width that is not a bare
//! parameter squared, mismatched centres/widths between the two pseudo-voigt
//! terms, mismatched carrier/modulator variables, a non-quadratic chirp
//! phase, reused parameter indices — yields `None`. A wrong pattern must
//! never yield a wrong index, so every helper bails on the first surprise.
//!
//! Estimation (adapted from the `shapesprof`/`shapesfrontier` bench bins)
//! sorts the single data column, finds the peak on a lightly smoothed copy
//! (largest deviation from an end-median baseline, so dips work too),
//! refines the centre by a three-point parabola, reads the width off the
//! half-height crossing distance (converted through the detected shape
//! constants), then pattern-searches `(centre, width)` with the amplitudes
//! and baseline solved by linear least squares (variable projection) at
//! every trial. The multi-peak estimator instead picks the strongest
//! local extrema under a width-based minimum separation (seeding extra
//! centres beside the strongest peak when humps merge), tries every
//! assignment of detected peaks to model terms, then jointly
//! pattern-searches all centres/widths with all amplitudes (plus the
//! baseline) solved jointly by linear least squares at every trial.
//! The Gram systems are at most 4x4 and solved by Gaussian
//! elimination on stack arrays — no SVDs, no per-trial allocation — and the
//! pattern search runs on at most 256 subsampled points with a capped
//! evaluation count, keeping the estimator in the ~0.1 ms class. The driver
//! applies the candidate only under a loss guard (see `driver::fit_one`).
//!
//! The am_carrier estimator reads the three spectral components
//! `{d−c, d, d+c}` off the spectrum of `y` with a covariance-subspace ESPRIT
//! step (the shapesprof Hankel-SVD construction, with the subspace taken
//! from a 32×32 lag-covariance eigendecomposition instead of a Hankel SVD
//! so the cost stays in budget; the shift-invariance equations and the
//! plausibility window are unchanged), unpacks carrier/sidebands from a
//! joint sine-amplitude solve, then pattern-searches `(c, d)` with the
//! linear coefficients `(P, Q, E)` of `P·sin(d·x) + Q·cos(c·x)·sin(d·x) + E`
//! solved by least squares at every trial. The chirp estimator unwraps the
//! phase (`atan2` of `y/a` against a derivative-signed cosine estimate,
//! two direction trials), fits the quadratic by linear least squares,
//! refits amplitude/baseline given the phase and iterates the unwrap with
//! the refitted amplitude; the returned parameters are canonicalised to
//! the orbit representative with `a ≥ 0` and increasing phase at
//! mid-range (negating `a, b, c, d` together, and/or mirroring the phase
//! coefficients), because the gate's parameter check for these shapes is
//! literal (no equivalent-truth orbits) and the shapes truths use
//! positive coefficients. Both estimators share the peak estimators'
//! sorted-column/weights handling and ~0.1 ms budget discipline.

use crate::expr::Graph;
use crate::tape::{Bin, Op, Un};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructKind {
    Lorentzian,
    Gaussian,
    PseudoVoigt,
    AmCarrier,
    Chirp,
    MultiPeak,
}

/// One term of a `MultiPeak` sum: its own centre/width/amplitude indices.
/// The fitted basis coefficient `E` maps back as `theta[amp.0] = amp.1 * E`
/// (the term contributes `amp.1 * theta[amp.0] * basis(x)`), where `basis`
/// is the gaussian or lorentzian shape named by `is_gauss`.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPeakTerm {
    pub centre: usize,
    pub width: usize,
    pub amp: (usize, f64),
    pub is_gauss: bool,
    pub gauss_alpha: f64,
    pub lorentz_alpha: f64,
    pub lorentz_const: f64,
    pub lorentz_unnorm: bool,
}

/// The structural parameters of a recognised peak/trig model, as indices
/// into the final parameter order. Amplitudes and the baseline carry the
/// sign with which their term enters the sum: the term contributes
/// `sign · θ[idx] · basis`, so an effective least-squares coefficient `E`
/// maps back to the parameter as `θ[idx] = sign · E`. For the trig kinds
/// `centre`/`width` and the peak alphas are unused (`usize::MAX` / `1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct StructInit {
    pub kind: StructKind,
    pub var: u32,
    /// Peak kinds only (`usize::MAX` for the trig kinds).
    pub centre: usize,
    /// Peak kinds only (`usize::MAX` for the trig kinds).
    pub width: usize,
    pub gauss_amp: Option<(usize, f64)>,
    pub lorentz_amp: Option<(usize, f64)>,
    pub baseline: Option<(usize, f64)>,
    /// `MultiPeak` only: the 2-3 peak terms in expression order (empty for
    /// every other kind, whose peaks live in the legacy fields above).
    pub peaks: Vec<MultiPeakTerm>,
    /// Gaussian basis is `exp(−gauss_alpha · u²)`, `u = (x−b)/c`.
    pub gauss_alpha: f64,
    /// Normalised lorentzian basis is `1/(lorentz_const + lorentz_alpha · u²)`;
    /// with `lorentz_unnorm` it is `1/((x−b)² + c²)` instead (alphas unused).
    pub lorentz_alpha: f64,
    pub lorentz_const: f64,
    pub lorentz_unnorm: bool,
    /// AmCarrier only: `(a index, coefficient)` with the carrier-sine
    /// least-squares coefficient `P = coefficient · θ[a]` for the basis
    /// `P·sin(D·x) + Q·cos(C·x)·sin(D·x)` at canonical `C, D > 0`.
    pub am_amp: Option<(usize, f64)>,
    /// AmCarrier only: modulator depth index `b`.
    pub am_depth: Option<usize>,
    /// AmCarrier only: `θ[b] = (Q/P) · am_depth_ratio`.
    pub am_depth_ratio: f64,
    /// AmCarrier only: modulator frequency index `c`, with canonical
    /// `C = am_mod_coef · θ[c]` (before the `θ[c] ≥ 0` canonical flip).
    pub am_mod_idx: Option<usize>,
    pub am_mod_coef: f64,
    /// AmCarrier only: carrier frequency index `d`, with canonical
    /// `D = am_carrier_coef · θ[d]` (before the `θ[a] ≥ 0` pair flip).
    pub am_carrier_idx: Option<usize>,
    pub am_carrier_coef: f64,
    /// Chirp only: `(a index, coefficient)` with the fitted amplitude
    /// `A = coefficient · θ[a]` multiplying `sin(B·x + C·x² + D)`.
    pub chirp_amp: Option<(usize, f64)>,
    /// Chirp only: `B = chirp_lin_coef · θ[lin]`, `C = chirp_quad_coef ·
    /// θ[quad]`, `phase const = chirp_phase_coef · θ[phase]`.
    pub chirp_lin: Option<usize>,
    pub chirp_lin_coef: f64,
    pub chirp_quad: Option<usize>,
    pub chirp_quad_coef: f64,
    pub chirp_phase: Option<usize>,
    pub chirp_phase_coef: f64,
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

// ------------------------------------------------- trig (am_carrier/chirp) parsing

fn flatten_mul(g: &Graph, id: u32, out: &mut Vec<u32>) {
    match node(g, id) {
        Some(GNode::Bin(Bin::Mul | Bin::MulZ, a, b)) => {
            flatten_mul(g, a, out);
            flatten_mul(g, b, out);
        }
        _ => out.push(id),
    }
}

/// `(parameter, coefficient)` for `coefficient · θ_p` with a finite nonzero
/// coefficient: a bare/negated parameter, constant multiples, or division
/// by a constant. Anything else (sums, powers, variables) is `None`.
fn parse_param_coeff(g: &Graph, id: u32) -> Option<(usize, f64)> {
    match node(g, id)? {
        GNode::Param(p) => Some((p as usize, 1.0)),
        GNode::Un(Un::Neg, a) => parse_param_coeff(g, a).map(|(p, k)| (p, -k)),
        GNode::Bin(Bin::Mul | Bin::MulZ, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                parse_param_coeff(g, b).map(|(p, c)| (p, k * c))
            } else if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                parse_param_coeff(g, a).map(|(p, c)| (p, k * c))
            } else {
                None
            }
        }
        GNode::Bin(Bin::Div, a, b) => {
            let k = konst(g, b).filter(|k| k.is_finite() && *k != 0.0)?;
            parse_param_coeff(g, a).map(|(p, c)| (p, c / k))
        }
        _ => None,
    }
}

/// `(variable, parameter, coefficient)` for `coefficient · θ_p · x_var`.
fn parse_param_var(g: &Graph, id: u32) -> Option<(u32, usize, f64)> {
    match node(g, id)? {
        GNode::Bin(Bin::Mul | Bin::MulZ, a, b) => {
            for (x_side, p_side) in [(a, b), (b, a)] {
                if let (Some(v), Some((p, k))) = (var(g, x_side), parse_param_coeff(g, p_side)) {
                    return Some((v, p, k));
                }
            }
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                return parse_param_var(g, b).map(|(v, p, c)| (v, p, k * c));
            }
            if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                return parse_param_var(g, a).map(|(v, p, c)| (v, p, k * c));
            }
            None
        }
        GNode::Un(Un::Neg, a) => parse_param_var(g, a).map(|(v, p, k)| (v, p, -k)),
        GNode::Bin(Bin::Div, a, b) => {
            let k = konst(g, b).filter(|k| k.is_finite() && *k != 0.0)?;
            parse_param_var(g, a).map(|(v, p, c)| (v, p, c / k))
        }
        _ => None,
    }
}

/// `(sign, argument)` for a node equal to `sign · trig(argument)`.
fn parse_trig(g: &Graph, id: u32, want: Un) -> Option<(f64, u32)> {
    match node(g, id)? {
        GNode::Un(op, a) if op == want => Some((1.0, a)),
        GNode::Un(Un::Neg, a) => match node(g, a)? {
            GNode::Un(op, arg) if op == want => Some((-1.0, arg)),
            _ => None,
        },
        _ => None,
    }
}

/// `(parameter, sign)` for a bare or negated parameter factor.
fn parse_amp_factor(g: &Graph, id: u32) -> Option<(usize, f64)> {
    match node(g, id)? {
        GNode::Param(p) => Some((p as usize, 1.0)),
        GNode::Un(Un::Neg, a) => param(g, a).map(|p| (p, -1.0)),
        _ => None,
    }
}

struct CosTerm {
    var: u32,
    mod_idx: usize,
    mod_coef: f64,
    depth_idx: usize,
    depth_coef: f64,
}

/// `depth_coef · θ_depth · cos(mod_coef · θ_mod · x_var)` as a product.
fn parse_cos_term(g: &Graph, id: u32) -> Option<CosTerm> {
    let mut factors: Vec<u32> = Vec::new();
    flatten_mul(g, id, &mut factors);
    let mut cos: Option<(f64, u32)> = None;
    let mut depth: Option<(usize, f64)> = None;
    let mut coef = 1.0f64;
    for f in factors {
        if let Some((s, arg)) = parse_trig(g, f, Un::Cos) {
            if cos.is_some() {
                return None;
            }
            cos = Some((s, arg));
        } else if let Some(k) = konst(g, f).filter(|k| k.is_finite() && *k != 0.0) {
            coef *= k;
        } else if let Some((p, k)) = parse_param_coeff(g, f) {
            if depth.is_some() {
                return None;
            }
            depth = Some((p, k));
        } else {
            return None;
        }
    }
    let (cos_sign, arg) = cos?;
    let (depth_idx, depth_k) = depth?;
    let (v, mod_idx, mod_coef) = parse_param_var(g, arg)?;
    Some(CosTerm {
        var: v,
        mod_idx,
        mod_coef,
        depth_idx,
        depth_coef: cos_sign * coef * depth_k,
    })
}

struct Envelope {
    var: u32,
    depth_idx: usize,
    depth_coef: f64,
    mod_idx: usize,
    mod_coef: f64,
    const_term: f64,
}

/// `const_term + depth_coef · θ_depth · cos(mod_coef · θ_mod · x_var)`.
fn parse_envelope(g: &Graph, id: u32) -> Option<Envelope> {
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, id, 1.0, &mut terms);
    if terms.len() != 2 {
        return None;
    }
    let mut const_term: Option<f64> = None;
    let mut cos_term: Option<CosTerm> = None;
    for (tid, sign) in terms {
        if let Some(k) = konst(g, tid) {
            if const_term.is_some() {
                return None;
            }
            const_term = Some(sign * k);
        } else if let Some(mut ct) = parse_cos_term(g, tid) {
            if cos_term.is_some() {
                return None;
            }
            ct.depth_coef *= sign;
            cos_term = Some(ct);
        } else {
            return None;
        }
    }
    let const_term = const_term?;
    if !(const_term.is_finite() && const_term != 0.0) {
        return None;
    }
    let ct = cos_term?;
    Some(Envelope {
        var: ct.var,
        depth_idx: ct.depth_idx,
        depth_coef: ct.depth_coef,
        mod_idx: ct.mod_idx,
        mod_coef: ct.mod_coef,
        const_term,
    })
}

struct ParsedAm {
    var: u32,
    amp_idx: usize,
    amp_coef: f64,
    depth_idx: usize,
    depth_ratio: f64,
    mod_idx: usize,
    mod_coef: f64,
    carrier_idx: usize,
    carrier_coef: f64,
}

/// `θ_amp · (K + κ_b·θ_depth·cos(κ_c·θ_mod·x)) · sin(κ_d·θ_carrier·x)`, with
/// the top-level `sign` and every factor sign folded into `amp_coef`:
/// the carrier-sine coefficient is `P = amp_coef · θ_amp` and
/// `θ_depth = (Q/P) · depth_ratio` for `Q` the `cos·sin` coefficient.
fn parse_am_term(g: &Graph, id: u32, top_sign: f64) -> Option<ParsedAm> {
    let mut factors: Vec<u32> = Vec::new();
    flatten_mul(g, id, &mut factors);
    if factors.len() != 3 {
        return None;
    }
    let mut amp: Option<(usize, f64)> = None;
    let mut sinf: Option<(f64, u32, usize, f64)> = None;
    let mut env: Option<Envelope> = None;
    for f in factors {
        if let Some((s, arg)) = parse_trig(g, f, Un::Sin) {
            if sinf.is_some() {
                return None;
            }
            let (v, p, k) = parse_param_var(g, arg)?;
            sinf = Some((s, v, p, k));
        } else if let Some(e) = parse_envelope(g, f) {
            if env.is_some() {
                return None;
            }
            env = Some(e);
        } else if let Some((p, s)) = parse_amp_factor(g, f) {
            if amp.is_some() {
                return None;
            }
            amp = Some((p, s));
        } else {
            return None;
        }
    }
    let (amp_idx, amp_sign) = amp?;
    let (sin_sign, svar, carrier_idx, carrier_coef) = sinf?;
    let env = env?;
    if svar != env.var {
        return None;
    }
    if !(env.depth_coef.is_finite()
        && env.depth_coef != 0.0
        && env.mod_coef.is_finite()
        && env.mod_coef != 0.0
        && carrier_coef.is_finite()
        && carrier_coef != 0.0)
    {
        return None;
    }
    Some(ParsedAm {
        var: svar,
        amp_idx,
        amp_coef: top_sign * amp_sign * sin_sign * env.const_term,
        depth_idx: env.depth_idx,
        depth_ratio: env.const_term / env.depth_coef,
        mod_idx: env.mod_idx,
        mod_coef: env.mod_coef,
        carrier_idx,
        carrier_coef,
    })
}

#[derive(Clone, Copy)]
struct PhaseTerm {
    degree: u8,
    var: Option<u32>,
    param: usize,
    coef: f64,
}

/// One signed phase term `sign · coef · θ_p · x_var^degree`, degree ≤ 2.
/// `x·x` (flattened to two variable factors) counts as the square.
fn parse_phase_term(g: &Graph, id: u32, sign: f64) -> Option<PhaseTerm> {
    if let Some(GNode::Bin(Bin::Div, a, b)) = node(g, id) {
        let k = konst(g, b).filter(|k| k.is_finite() && *k != 0.0)?;
        return parse_phase_term(g, a, sign / k);
    }
    let mut factors: Vec<u32> = Vec::new();
    flatten_mul(g, id, &mut factors);
    let mut coef = sign;
    let mut param_idx: Option<usize> = None;
    let mut var_id: Option<u32> = None;
    let mut degree: u8 = 0;
    for f in factors {
        match node(g, f)? {
            GNode::Const(b) => {
                let k = f64::from_bits(b);
                if !(k.is_finite() && k != 0.0) {
                    return None;
                }
                coef *= k;
            }
            GNode::Param(p) => {
                if param_idx.is_some() {
                    return None;
                }
                param_idx = Some(p as usize);
            }
            GNode::Un(Un::Neg, a) => {
                if let Some(p) = param(g, a) {
                    if param_idx.is_some() {
                        return None;
                    }
                    param_idx = Some(p);
                } else if let Some(v) = var(g, a) {
                    if var_id.is_some() && var_id != Some(v) {
                        return None;
                    }
                    var_id = Some(v);
                    degree += 1;
                } else {
                    return None;
                }
                coef = -coef;
            }
            GNode::Var(v) => {
                if var_id.is_some() && var_id != Some(v) {
                    return None;
                }
                var_id = Some(v);
                degree += 1;
            }
            GNode::PowI(a, 2) => {
                let v = var(g, a)?;
                if var_id.is_some() && var_id != Some(v) {
                    return None;
                }
                var_id = Some(v);
                degree += 2;
            }
            _ => return None,
        }
        if degree > 2 {
            return None;
        }
    }
    Some(PhaseTerm {
        degree,
        var: var_id,
        param: param_idx?,
        coef,
    })
}

struct ParsedChirp {
    var: u32,
    amp_idx: usize,
    amp_coef: f64,
    lin_idx: usize,
    lin_coef: f64,
    quad_idx: usize,
    quad_coef: f64,
    phase_idx: usize,
    phase_coef: f64,
}

/// `θ_amp · sin(κ_b·θ_lin·x + κ_c·θ_quad·x² + κ_d·θ_phase)` (all in one
/// variable), with signs folded into `amp_coef` and the per-degree
/// coefficients: the fitted amplitude is `A = amp_coef · θ_amp`.
fn parse_chirp_term(g: &Graph, id: u32, top_sign: f64) -> Option<ParsedChirp> {
    let mut factors: Vec<u32> = Vec::new();
    flatten_mul(g, id, &mut factors);
    if factors.len() != 2 {
        return None;
    }
    let mut amp: Option<(usize, f64)> = None;
    let mut sinf: Option<(f64, u32)> = None;
    for f in factors {
        if let Some((s, arg)) = parse_trig(g, f, Un::Sin) {
            if sinf.is_some() {
                return None;
            }
            sinf = Some((s, arg));
        } else if let Some((p, s)) = parse_amp_factor(g, f) {
            if amp.is_some() {
                return None;
            }
            amp = Some((p, s));
        } else {
            return None;
        }
    }
    let (amp_idx, amp_sign) = amp?;
    let (sin_sign, arg) = sinf?;
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, arg, 1.0, &mut terms);
    if terms.len() != 3 {
        return None;
    }
    let mut by_deg: [Option<PhaseTerm>; 3] = [None, None, None];
    let mut var_id: Option<u32> = None;
    for (tid, sign) in terms {
        let t = parse_phase_term(g, tid, sign)?;
        if let Some(tv) = t.var {
            if var_id.is_some() && var_id != Some(tv) {
                return None;
            }
            var_id = Some(tv);
        }
        let slot = &mut by_deg[t.degree as usize];
        if slot.is_some() {
            return None;
        }
        *slot = Some(t);
        if !(t.coef.is_finite() && t.coef != 0.0) {
            return None;
        }
    }
    let konst_t = by_deg[0]?;
    let lin = by_deg[1]?;
    let quad = by_deg[2]?;
    Some(ParsedChirp {
        var: var_id?,
        amp_idx,
        amp_coef: top_sign * amp_sign * sin_sign,
        lin_idx: lin.param,
        lin_coef: lin.coef,
        quad_idx: quad.param,
        quad_coef: quad.coef,
        phase_idx: konst_t.param,
        phase_coef: konst_t.coef,
    })
}

fn indices_distinct(mut idxs: Vec<usize>) -> bool {
    let n = idxs.len();
    idxs.sort_unstable();
    idxs.dedup();
    idxs.len() == n
}

/// Recognise an am_carrier/chirp model from the top-level sum terms:
/// exactly one product term plus an optional bare-parameter baseline.
fn detect_trig(g: &Graph, terms: &[(u32, f64)]) -> Option<StructInit> {
    if terms.is_empty() || terms.len() > 2 {
        return None;
    }
    let mut baseline: Option<(usize, f64)> = None;
    let mut main: Option<(u32, f64)> = None;
    for &(id, sign) in terms {
        if let Some(p) = param(g, id) {
            if baseline.is_some() {
                return None;
            }
            baseline = Some((p, sign));
        } else if main.is_none() {
            main = Some((id, sign));
        } else {
            return None;
        }
    }
    let (id, sign) = main?;
    let base_idxs: Vec<usize> = baseline.iter().map(|(i, _)| *i).collect();
    if let Some(p) = parse_am_term(g, id, sign) {
        let mut idxs = vec![p.amp_idx, p.depth_idx, p.mod_idx, p.carrier_idx];
        idxs.extend_from_slice(&base_idxs);
        if !indices_distinct(idxs) {
            return None;
        }
        return Some(StructInit {
            kind: StructKind::AmCarrier,
            var: p.var,
            centre: usize::MAX,
            width: usize::MAX,
            gauss_amp: None,
            lorentz_amp: None,
            baseline,
            peaks: Vec::new(),
            gauss_alpha: 1.0,
            lorentz_alpha: 1.0,
            lorentz_const: 1.0,
            lorentz_unnorm: false,
            am_amp: Some((p.amp_idx, p.amp_coef)),
            am_depth: Some(p.depth_idx),
            am_depth_ratio: p.depth_ratio,
            am_mod_idx: Some(p.mod_idx),
            am_mod_coef: p.mod_coef,
            am_carrier_idx: Some(p.carrier_idx),
            am_carrier_coef: p.carrier_coef,
            chirp_amp: None,
            chirp_lin: None,
            chirp_lin_coef: 1.0,
            chirp_quad: None,
            chirp_quad_coef: 1.0,
            chirp_phase: None,
            chirp_phase_coef: 1.0,
        });
    }
    if let Some(p) = parse_chirp_term(g, id, sign) {
        let mut idxs = vec![p.amp_idx, p.lin_idx, p.quad_idx, p.phase_idx];
        idxs.extend_from_slice(&base_idxs);
        if !indices_distinct(idxs) {
            return None;
        }
        return Some(StructInit {
            kind: StructKind::Chirp,
            var: p.var,
            centre: usize::MAX,
            width: usize::MAX,
            gauss_amp: None,
            lorentz_amp: None,
            baseline,
            peaks: Vec::new(),
            gauss_alpha: 1.0,
            lorentz_alpha: 1.0,
            lorentz_const: 1.0,
            lorentz_unnorm: false,
            am_amp: None,
            am_depth: None,
            am_depth_ratio: 1.0,
            am_mod_idx: None,
            am_mod_coef: 1.0,
            am_carrier_idx: None,
            am_carrier_coef: 1.0,
            chirp_amp: Some((p.amp_idx, p.amp_coef)),
            chirp_lin: Some(p.lin_idx),
            chirp_lin_coef: p.lin_coef,
            chirp_quad: Some(p.quad_idx),
            chirp_quad_coef: p.quad_coef,
            chirp_phase: Some(p.phase_idx),
            chirp_phase_coef: p.phase_coef,
        });
    }
    None
}

/// Recognise a peak model at output node `f` of the compiled graph.
pub(crate) fn detect(g: &Graph, f: u32) -> Option<StructInit> {
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, f, 1.0, &mut terms);
    if terms.is_empty() || terms.len() > 4 {
        return None;
    }
    if let Some(s) = detect_trig(g, &terms) {
        return Some(s);
    }
    let mut peak_terms: Vec<ParsedTerm> = Vec::new();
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
            (Some(_), None) | (None, Some(_)) => {}
            _ => return None,
        }
        if t.gauss_amp.is_some() && !(t.gauss_alpha.is_finite() && t.gauss_alpha > 0.0) {
            return None;
        }
        if t.lorentz_amp.is_some()
            && !(t.lorentz_alpha.is_finite()
                && t.lorentz_alpha > 0.0
                && t.lorentz_const.is_finite()
                && t.lorentz_const > 0.0)
        {
            return None;
        }
        peak_terms.push(t);
    }
    if peak_terms.is_empty() {
        return None;
    }
    // Pseudo-voigt stays the legacy shared-centre/width kind.
    let is_pseudo_voigt = peak_terms.len() == 2
        && peak_terms[0].var == peak_terms[1].var
        && peak_terms[0].centre == peak_terms[1].centre
        && peak_terms[0].width == peak_terms[1].width
        && ((peak_terms[0].gauss_amp.is_some() && peak_terms[1].lorentz_amp.is_some())
            || (peak_terms[0].lorentz_amp.is_some() && peak_terms[1].gauss_amp.is_some()));
    if peak_terms.len() >= 2 && !is_pseudo_voigt {
        // Multi-peak sum: 2-3 terms, one shared variable, every index
        // distinct (also bails on shared centres/widths, e.g. a
        // pseudo-voigt with mismatched widths reusing one centre).
        if peak_terms.len() > 3 {
            return None;
        }
        let var = peak_terms[0].var;
        if peak_terms.iter().any(|t| t.var != var) {
            return None;
        }
        let mut idxs: Vec<usize> = Vec::new();
        for t in &peak_terms {
            idxs.push(t.centre);
            idxs.push(t.width);
            idxs.push(match (t.gauss_amp, t.lorentz_amp) {
                (Some((idx, _)), None) => idx,
                (None, Some((idx, _))) => idx,
                _ => return None,
            });
        }
        if let Some((idx, _)) = baseline {
            idxs.push(idx);
        }
        if !indices_distinct(idxs) {
            return None;
        }
        let peaks: Vec<MultiPeakTerm> = peak_terms
            .iter()
            .map(|t| {
                let is_gauss = t.gauss_amp.is_some();
                MultiPeakTerm {
                    centre: t.centre,
                    width: t.width,
                    amp: if is_gauss {
                        t.gauss_amp.unwrap()
                    } else {
                        t.lorentz_amp.unwrap()
                    },
                    is_gauss,
                    gauss_alpha: t.gauss_alpha,
                    lorentz_alpha: t.lorentz_alpha,
                    lorentz_const: t.lorentz_const,
                    lorentz_unnorm: t.lorentz_unnorm,
                }
            })
            .collect();
        return Some(StructInit {
            kind: StructKind::MultiPeak,
            var,
            centre: usize::MAX,
            width: usize::MAX,
            gauss_amp: None,
            lorentz_amp: None,
            baseline,
            peaks,
            gauss_alpha: 1.0,
            lorentz_alpha: 1.0,
            lorentz_const: 1.0,
            lorentz_unnorm: false,
            am_amp: None,
            am_depth: None,
            am_depth_ratio: 1.0,
            am_mod_idx: None,
            am_mod_coef: 1.0,
            am_carrier_idx: None,
            am_carrier_coef: 1.0,
            chirp_amp: None,
            chirp_lin: None,
            chirp_lin_coef: 1.0,
            chirp_quad: None,
            chirp_quad_coef: 1.0,
            chirp_phase: None,
            chirp_phase_coef: 1.0,
        });
    }
    let mut gauss: Option<&ParsedTerm> = None;
    let mut lorentz: Option<&ParsedTerm> = None;
    for t in &peak_terms {
        if t.gauss_amp.is_some() {
            if gauss.is_some() {
                return None;
            }
            gauss = Some(t);
        } else if lorentz.is_some() {
            return None;
        } else {
            lorentz = Some(t);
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
    ) = match (gauss, lorentz) {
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
        peaks: Vec::new(),
        gauss_alpha,
        lorentz_alpha,
        lorentz_const,
        lorentz_unnorm,
        am_amp: None,
        am_depth: None,
        am_depth_ratio: 1.0,
        am_mod_idx: None,
        am_mod_coef: 1.0,
        am_carrier_idx: None,
        am_carrier_coef: 1.0,
        chirp_amp: None,
        chirp_lin: None,
        chirp_lin_coef: 1.0,
        chirp_quad: None,
        chirp_quad_coef: 1.0,
        chirp_phase: None,
        chirp_phase_coef: 1.0,
    })
}

// --------------------------------------------------------------- estimation

fn solve_lin<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N], k: usize) -> Option<[f64; N]> {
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
    let mut x = [0.0f64; N];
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

fn solve_small(a: [[f64; 3]; 3], b: [f64; 3], k: usize) -> Option<[f64; 3]> {
    solve_lin(a, b, k)
}

/// Weighted linear least squares for a basis of at most `N` functions of a
/// scalar `x`, evaluated by `basis` (which fills the first `k` slots), plus
/// the weighted SSE. The basis is recomputed for the SSE pass; callers keep
/// the point count capped, so this stays in the ~0.1 ms class.
fn ls_eval<const N: usize>(
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    k: usize,
    basis: impl Fn(f64, &mut [f64; N]),
) -> Option<([f64; N], f64)> {
    if k == 0 || k > N || xs.is_empty() || xs.len() != ys.len() || xs.len() != ws.len() {
        return None;
    }
    let mut gram = [[0.0f64; N]; N];
    let mut rhs = [0.0f64; N];
    let mut row = [0.0f64; N];
    for i in 0..xs.len() {
        if !(ws[i].is_finite() && ws[i] >= 0.0) {
            return None;
        }
        basis(xs[i], &mut row);
        for r in 0..k {
            rhs[r] += ws[i] * row[r] * ys[i];
            for c in 0..k {
                gram[r][c] += ws[i] * row[r] * row[c];
            }
        }
    }
    let sol = solve_lin(gram, rhs, k)?;
    let mut sse = 0.0f64;
    for i in 0..xs.len() {
        basis(xs[i], &mut row);
        let fit: f64 = (0..k).map(|r| sol[r] * row[r]).sum();
        let r = fit - ys[i];
        sse += ws[i] * r * r;
    }
    if sse.is_finite() {
        Some((sol, sse))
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
    return match init.kind {
        StructKind::AmCarrier => estimate_am(init, theta0, &xs, &ys, &ws),
        StructKind::Chirp => estimate_chirp(init, theta0, &xs, &ys, &ws),
        StructKind::MultiPeak => estimate_multi_peak(init, theta0, &xs, &ys, &ws, range, h),
        _ => estimate_peak(init, theta0, &xs, &ys, &ws, range, h),
    };
}

/// Spacing of a strictly increasing uniform grid, or `None` when the grid
/// is not uniform to ~1e-9 relative (ESPRIT precondition).
fn uniform_spacing(xs: &[f64]) -> Option<f64> {
    if xs.len() < 2 {
        return None;
    }
    let h = xs[1] - xs[0];
    if !(h > 0.0 && h.is_finite()) {
        return None;
    }
    for w in xs.windows(2) {
        let d = w[1] - w[0];
        let tol = 1e-9 * h + 1e-12 * (1.0 + w[0].abs() + w[1].abs());
        if !(d > 0.0) || (d - h).abs() > tol {
            return None;
        }
    }
    Some(h)
}

/// Covariance-subspace ESPRIT for the three components of an am_carrier
/// signal on a uniform grid: the signal subspace (top-6 eigenvectors of
/// the 32-lag sample covariance) replaces the shapesprof Hankel SVD, then
/// the usual shift-invariance solve `U1·Phi = U2` and eigenvalue angles
/// give the frequencies. Roots must sit near the unit circle with implied
/// frequency in the shapesprof plausibility window `[0.2, 90.5)`.
fn esprit3(ys: &[f64], h: f64) -> Option<Vec<f64>> {
    const ORD: usize = 6;
    let m = ys.len();
    if m < 24 || !(h > 0.0 && h.is_finite()) {
        return None;
    }
    let win = (m / 3).clamp(8, 32);
    let rows = m - win + 1;
    if rows < win {
        return None;
    }
    let mut cov = nalgebra::DMatrix::<f64>::zeros(win, win);
    for i in 0..win {
        for j in i..win {
            let mut s = 0.0f64;
            for t in 0..rows {
                s += ys[t + i] * ys[t + j];
            }
            cov[(i, j)] = s;
            cov[(j, i)] = s;
        }
    }
    let eig = cov.symmetric_eigen();
    let top_val = eig
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    if !(top_val > 0.0 && top_val.is_finite()) {
        return None;
    }
    let mut idx: Vec<usize> = (0..win).collect();
    idx.sort_by(|&a, &b| {
        eig.eigenvalues[b]
            .partial_cmp(&eig.eigenvalues[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(ORD);
    // Gram of the shift-invariance system U1·Phi = U2 from the subspace.
    let subv = |row: usize, r: usize| eig.eigenvectors[(row, idx[r])];
    let mut gram = [[0.0f64; ORD]; ORD];
    let mut cross = [[0.0f64; ORD]; ORD];
    for i in 0..win - 1 {
        for r in 0..ORD {
            let u1r = subv(i, r);
            for c in 0..ORD {
                gram[r][c] += u1r * subv(i, c);
                cross[r][c] += u1r * subv(i + 1, c);
            }
        }
    }
    let mut phi = nalgebra::DMatrix::<f64>::zeros(ORD, ORD);
    for col in 0..ORD {
        let mut rhs = [0.0f64; ORD];
        for r in 0..ORD {
            rhs[r] = cross[r][col];
        }
        let sol = solve_lin::<ORD>(gram, rhs, ORD)?;
        for r in 0..ORD {
            phi[(r, col)] = sol[r];
        }
    }
    let mut freqs: Vec<f64> = Vec::new();
    for z in &phi.complex_eigenvalues() {
        let ang = z.im.atan2(z.re);
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && f >= 0.2 && f < 90.5 {
            freqs.push(f);
        }
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if freqs.len() > 3 {
        freqs.truncate(3);
    }
    if freqs.len() != 3 {
        return None;
    }
    if freqs.windows(2).any(|w| w[1] - w[0] < 1e-7) {
        return None;
    }
    Some(freqs)
}

fn sin_amps_ls(
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    freqs: &[f64],
    with_const: bool,
) -> Option<Vec<f64>> {
    let k = freqs.len() + usize::from(with_const);
    let (sol, _) = ls_eval::<4>(xs, ys, ws, k, |x, out| {
        for (j, &f) in freqs.iter().enumerate() {
            out[j] = (f * x).sin();
        }
        if with_const {
            out[k - 1] = 1.0;
        }
    })?;
    Some(sol[..k].to_vec())
}

/// am_carrier estimate: ESPRIT carrier/sidebands, pattern-search polish on
/// `(modulation, carrier)` frequencies with linear `(P, Q, E)` solves, then
/// the coefficient map back to parameters with the `a ≥ 0`, `c ≥ 0`
/// canonical flips (model-preserving orbit moves).
fn estimate_am(
    init: &StructInit,
    theta0: &[f64],
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
) -> Option<Vec<f64>> {
    let (amp_idx, amp_coef) = init.am_amp?;
    let depth_idx = init.am_depth?;
    let mod_idx = init.am_mod_idx?;
    let carrier_idx = init.am_carrier_idx?;
    if !(amp_coef.is_finite()
        && amp_coef != 0.0
        && init.am_depth_ratio.is_finite()
        && init.am_depth_ratio != 0.0
        && init.am_mod_coef.is_finite()
        && init.am_mod_coef != 0.0
        && init.am_carrier_coef.is_finite()
        && init.am_carrier_coef != 0.0)
    {
        return None;
    }
    let m = xs.len();
    if m < 24 {
        return None;
    }
    let stride = m.div_ceil(256);
    let seq_x: Vec<f64> = xs.iter().step_by(stride).cloned().collect();
    let seq_y: Vec<f64> = ys.iter().step_by(stride).cloned().collect();
    let seq_w: Vec<f64> = ws.iter().step_by(stride).cloned().collect();
    if seq_x.len() < 24 {
        return None;
    }
    let h = uniform_spacing(&seq_x)?;
    let with_base = init.baseline.is_some();
    // A constant baseline poles the ESPRIT subspace at z = 1; first
    // differences delete it exactly and leave every oscillatory pole fixed.
    let diff_y: Vec<f64>;
    let esprit_y: &[f64] = if with_base {
        diff_y = seq_y.windows(2).map(|w| w[1] - w[0]).collect();
        &diff_y
    } else {
        &seq_y
    };
    let freqs = esprit3(esprit_y, h)?;
    let amps = sin_amps_ls(&seq_x, &seq_y, &seq_w, &freqs, with_base)?;
    if amps.len() < 3 {
        return None;
    }
    let ci = (0..3).max_by(|&i, &j| {
        amps[i]
            .abs()
            .partial_cmp(&amps[j].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    let p0 = amps[ci];
    if !(p0.is_finite() && p0 != 0.0) {
        return None;
    }
    let d0 = freqs[ci];
    let mut c0 = 0.0f64;
    let mut n_other = 0usize;
    for (j, &f) in freqs.iter().enumerate() {
        if j != ci {
            c0 += (f - d0).abs();
            n_other += 1;
        }
    }
    if n_other == 0 {
        return None;
    }
    c0 /= n_other as f64;
    if !(c0 > 0.0 && d0 > 0.0 && c0.is_finite() && d0.is_finite()) {
        return None;
    }
    let k = 2 + usize::from(with_base);
    let am_sse = |c: f64, d: f64, pxs: &[f64], pys: &[f64], pws: &[f64]| {
        ls_eval::<3>(pxs, pys, pws, k, |x, out| {
            let s = (d * x).sin();
            out[0] = s;
            out[1] = (c * x).cos() * s;
            if with_base {
                out[2] = 1.0;
            }
        })
    };
    let (_, mut best) = am_sse(c0, d0, &seq_x, &seq_y, &seq_w)?;
    let (mut c, mut d) = (c0, d0);
    let y_ss: f64 = seq_y.iter().zip(&seq_w).map(|(y, w)| w * y * y).sum();
    let stop_sse = y_ss * 1e-20;
    let (mut sc, mut sd) = (0.05 * c0.max(1.0), 0.05 * d0.max(1.0));
    let mut evals = 0usize;
    while evals < 160 && best > stop_sse && (sc > 1e-9 * c.max(1.0) || sd > 1e-9 * d.max(1.0)) {
        let mut improved = false;
        for (nc, nd) in [(c + sc, d), (c - sc, d), (c, d + sd), (c, d - sd)] {
            if !(nc > 0.0 && nd > 0.0 && nc.is_finite() && nd.is_finite()) {
                continue;
            }
            evals += 1;
            if let Some((_, ns)) = am_sse(nc, nd, &seq_x, &seq_y, &seq_w) {
                if ns < best {
                    c = nc;
                    d = nd;
                    best = ns;
                    improved = true;
                }
            }
        }
        if !improved {
            sc *= 0.5;
            sd *= 0.5;
        }
    }
    let (sol, _) = am_sse(c, d, xs, ys, ws)?;
    let (p, q) = (sol[0], sol[1]);
    if !(p.is_finite() && p != 0.0 && q.is_finite()) {
        return None;
    }
    let mut a_val = p / amp_coef;
    let b_val = (q / p) * init.am_depth_ratio;
    let mut c_val = c / init.am_mod_coef;
    let mut d_val = d / init.am_carrier_coef;
    if !(a_val.is_finite() && b_val.is_finite() && c_val.is_finite() && d_val.is_finite()) {
        return None;
    }
    // Canonical orbit: cos is even (c sign free); negating (a, d) together
    // preserves the model (sin is odd, compensated by a).
    if c_val < 0.0 {
        c_val = -c_val;
    }
    if a_val < 0.0 {
        a_val = -a_val;
        d_val = -d_val;
    }
    let mut cand = theta0.to_vec();
    cand[amp_idx] = a_val;
    cand[depth_idx] = b_val;
    cand[mod_idx] = c_val;
    cand[carrier_idx] = d_val;
    if let Some((eidx, esign)) = init.baseline {
        if !sol[2].is_finite() {
            return None;
        }
        cand[eidx] = esign * sol[2];
    }
    if cand.iter().all(|v| v.is_finite()) {
        Some(cand)
    } else {
        None
    }
}

/// Chirp estimate: phase unwrap (derivative-signed cosine, two direction
/// trials), quadratic least squares for the phase, amplitude/baseline
/// refit given the phase with the unwrap iterated at the refitted
/// amplitude, then canonicalisation to the `a ≥ 0`, increasing-phase
/// representative (negation and/or mirror orbit moves; the gate check
/// for chirp is literal and its truths have positive coefficients).
fn estimate_chirp(
    init: &StructInit,
    theta0: &[f64],
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
) -> Option<Vec<f64>> {
    let (amp_idx, amp_coef) = init.chirp_amp?;
    let lin_idx = init.chirp_lin?;
    let quad_idx = init.chirp_quad?;
    let phase_idx = init.chirp_phase?;
    if !(amp_coef.is_finite()
        && amp_coef != 0.0
        && init.chirp_lin_coef.is_finite()
        && init.chirp_lin_coef != 0.0
        && init.chirp_quad_coef.is_finite()
        && init.chirp_quad_coef != 0.0
        && init.chirp_phase_coef.is_finite()
        && init.chirp_phase_coef != 0.0)
    {
        return None;
    }
    let m = xs.len();
    if m < 12 {
        return None;
    }
    let with_base = init.baseline.is_some();
    let mut dsign = vec![0.0f64; m];
    for i in 0..m {
        let (hi, lo) = if i == 0 {
            (1, 0)
        } else if i + 1 == m {
            (m - 1, m - 2)
        } else {
            (i + 1, i - 1)
        };
        let dx = xs[hi] - xs[lo];
        let d = if dx != 0.0 {
            (ys[hi] - ys[lo]) / dx
        } else {
            0.0
        };
        dsign[i] = if d > 0.0 {
            1.0
        } else if d < 0.0 {
            -1.0
        } else {
            0.0
        };
    }
    let (mut a_cur, mut e_cur) = if with_base {
        let mx = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mn = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        (0.5 * (mx - mn), 0.5 * (mx + mn))
    } else {
        (ys.iter().cloned().fold(0.0f64, f64::max), 0.0)
    };
    if !(a_cur > 0.0 && a_cur.is_finite()) {
        a_cur = 1.0;
    }
    if !e_cur.is_finite() {
        e_cur = 0.0;
    }
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut best_coef: Option<[f64; 3]> = None;
    let mut amp_sol: Option<[f64; 2]> = None;
    for _ in 0..3 {
        let mut best: Option<(f64, [f64; 3])> = None;
        for s in [1.0f64, -1.0] {
            let mut theta = vec![0.0f64; m];
            let mut prev_raw = 0.0f64;
            let mut acc = 0.0f64;
            for i in 0..m {
                let u = ((ys[i] - e_cur) / a_cur).clamp(-1.0, 1.0);
                let cos_est = s * dsign[i] * (1.0 - u * u).max(0.0).sqrt();
                let raw = u.atan2(cos_est);
                if i == 0 {
                    acc = raw;
                } else {
                    let mut diff = raw - prev_raw;
                    while diff > std::f64::consts::PI {
                        diff -= two_pi;
                    }
                    while diff <= -std::f64::consts::PI {
                        diff += two_pi;
                    }
                    acc += diff;
                }
                prev_raw = raw;
                theta[i] = acc;
            }
            let (coef, sse) = match ls_eval::<3>(xs, &theta, ws, 3, |x, out| {
                out[0] = 1.0;
                out[1] = x;
                out[2] = x * x;
            }) {
                Some(v) => v,
                None => continue,
            };
            let replace = match &best {
                None => true,
                Some((bs, _)) => sse < *bs,
            };
            if replace {
                best = Some((sse, coef));
            }
        }
        let (_, coef) = best?;
        let kk = 1 + usize::from(with_base);
        let (sol, _) = ls_eval::<2>(xs, ys, ws, kk, |x, out| {
            let ph = coef[0] + coef[1] * x + coef[2] * x * x;
            out[0] = ph.sin();
            if with_base {
                out[1] = 1.0;
            }
        })?;
        let a_new = sol[0];
        let e_new = if with_base { sol[1] } else { 0.0 };
        if !(a_new.is_finite() && a_new != 0.0 && e_new.is_finite()) {
            return None;
        }
        let done = (a_new - a_cur).abs() <= 1e-12 * (1.0 + a_new.abs())
            && (e_new - e_cur).abs() <= 1e-12 * (1.0 + e_new.abs());
        best_coef = Some(coef);
        amp_sol = Some([a_new, e_new]);
        a_cur = a_new;
        e_cur = e_new;
        if done {
            break;
        }
    }
    let coef = best_coef?;
    let sol = amp_sol?;
    let mut d_can = coef[0];
    d_can -= two_pi * (d_can / two_pi).round();
    let mut a_val = sol[0] / amp_coef;
    let mut b_val = coef[1] / init.chirp_lin_coef;
    let mut c_val = coef[2] / init.chirp_quad_coef;
    let mut d_val = d_can / init.chirp_phase_coef;
    if !(a_val.is_finite() && b_val.is_finite() && c_val.is_finite() && d_val.is_finite()) {
        return None;
    }
    // Canonical representative (the shapes convention, matching the
    // literal gate truths): θa ≥ 0 and an increasing phase at mid-range.
    // The unwrap can land in the negation orbit (-a,-b,-c,-d) or the
    // mirror orbit (a,-b,-c,π-d) — both are the same signal — so, in
    // order: flip all four signs when θa < 0, then mirror
    // (negate the phase coefficients, phase const -> π/κ_d - θd) when the
    // instantaneous frequency B + 2C·x_mid is negative. Starting LM in
    // this representative keeps it in the literal-truth orbit.
    let (mut b_can, mut c_can) = (coef[1], coef[2]);
    if a_val < 0.0 {
        a_val = -a_val;
        b_val = -b_val;
        c_val = -c_val;
        d_val = -d_val;
        b_can = -b_can;
        c_can = -c_can;
    }
    let x_mid = 0.5 * (xs[0] + xs[m - 1]);
    if b_can + 2.0 * c_can * x_mid < 0.0 {
        b_val = -b_val;
        c_val = -c_val;
        d_val = std::f64::consts::PI / init.chirp_phase_coef - d_val;
    }
    let mut cand = theta0.to_vec();
    cand[amp_idx] = a_val;
    cand[lin_idx] = b_val;
    cand[quad_idx] = c_val;
    cand[phase_idx] = d_val;
    if let Some((eidx, esign)) = init.baseline {
        cand[eidx] = esign * sol[1];
    }
    if cand.iter().all(|v| v.is_finite()) {
        Some(cand)
    } else {
        None
    }
}

fn multi_term_value(term: &MultiPeakTerm, x: f64, b: f64, c: f64) -> f64 {
    let u = (x - b) / c;
    if term.is_gauss {
        (-term.gauss_alpha * u * u).exp()
    } else if term.lorentz_unnorm {
        let d = x - b;
        1.0 / (d * d + c * c)
    } else {
        1.0 / (term.lorentz_const + term.lorentz_alpha * u * u)
    }
}

fn multi_amps_sse(
    init: &StructInit,
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    buf: &mut Vec<[f64; 4]>,
    centres: &[f64],
    widths: &[f64],
) -> Option<([f64; 4], f64)> {
    let n = init.peaks.len();
    let k = n + usize::from(init.baseline.is_some());
    if !(2..=3).contains(&n) || k == 0 || k > 4 || centres.len() != n || widths.len() != n {
        return None;
    }
    if buf.len() < xs.len() {
        buf.resize(xs.len(), [0.0; 4]);
    }
    let mut gram = [[0.0f64; 4]; 4];
    let mut rhs = [0.0f64; 4];
    for i in 0..xs.len() {
        for j in 0..n {
            buf[i][j] = multi_term_value(&init.peaks[j], xs[i], centres[j], widths[j]);
        }
        if init.baseline.is_some() {
            buf[i][n] = 1.0;
        }
        let w = ws[i];
        for r in 0..k {
            rhs[r] += w * buf[i][r] * ys[i];
            for c in 0..k {
                gram[r][c] += w * buf[i][r] * buf[i][c];
            }
        }
    }
    let sol = solve_lin::<4>(gram, rhs, k)?;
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

/// Width parameter implied by a half-height crossing distance for `term`
/// (the inverse of the conversion in the single-peak estimator).
fn width_from_half_dist(term: &MultiPeakTerm, d: f64) -> f64 {
    if term.is_gauss {
        d * (term.gauss_alpha / std::f64::consts::LN_2).sqrt()
    } else if term.lorentz_unnorm {
        d
    } else {
        d * (term.lorentz_alpha / term.lorentz_const).sqrt()
    }
}

fn parabola_centre(xs: &[f64], ys_s: &[f64], ipk: usize) -> f64 {
    let m = xs.len();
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
    b0
}

/// Mean half-height crossing distance from `ipk`, stopping a side at a
/// valley (deviation rising again) so an overlapping neighbour's far
/// crossing is never mistaken for this peak's half-height point.
fn half_dist_multi(xs: &[f64], ys_s: &[f64], ipk: usize, baseline0: f64) -> Option<f64> {
    let m = xs.len();
    let peak_dev = ys_s[ipk] - baseline0;
    let peak_abs = peak_dev.abs();
    if !(peak_abs > 0.0 && peak_abs.is_finite()) {
        return None;
    }
    let half = baseline0 + 0.5 * peak_dev;
    let mut dists: Vec<f64> = Vec::new();
    for dir in [-1isize, 1isize] {
        let mut min_abs = peak_abs;
        let mut i = ipk as isize;
        loop {
            let j = i + dir;
            if j < 0 || j >= m as isize {
                break;
            }
            let ju = j as usize;
            let next_abs = (ys_s[ju] - baseline0).abs();
            if next_abs < min_abs {
                min_abs = next_abs;
            }
            if next_abs > min_abs + 0.08 * peak_abs {
                break;
            }
            let (i0, i1) = if dir < 0 {
                (ju, i as usize)
            } else {
                (i as usize, ju)
            };
            if ys_s[i0] != ys_s[i1] && (ys_s[i0] - half) * (ys_s[i1] - half) <= 0.0 {
                let t = (half - ys_s[i0]) / (ys_s[i1] - ys_s[i0]);
                if t.is_finite() && (0.0..=1.0).contains(&t) {
                    let cross = xs[i0] + t * (xs[i1] - xs[i0]);
                    dists.push((cross - xs[ipk]).abs());
                }
                break;
            }
            i = j;
        }
    }
    if dists.is_empty() {
        None
    } else {
        Some(dists.iter().sum::<f64>() / dists.len() as f64)
    }
}

/// Multi-peak estimate: strongest smoothed extrema under a width-based
/// minimum separation become the detected peaks (extra centres are seeded
/// beside the strongest peak when overlapping humps merge into one);
/// every assignment of detected peaks to model terms is scored by the
/// joint linear least squares SSE (this resolves which detected peak is
/// the gaussian and which the lorentzian), then all centres/widths are
/// pattern-searched jointly with amplitudes/baseline solved jointly at
/// every trial (capped evaluations, subsampled points).
fn estimate_multi_peak(
    init: &StructInit,
    theta0: &[f64],
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    range: f64,
    h: f64,
) -> Option<Vec<f64>> {
    let n = init.peaks.len();
    if !(2..=3).contains(&n) {
        return None;
    }
    for term in &init.peaks {
        let ok = if term.is_gauss {
            term.gauss_alpha.is_finite() && term.gauss_alpha > 0.0
        } else {
            term.lorentz_alpha.is_finite()
                && term.lorentz_alpha > 0.0
                && term.lorentz_const.is_finite()
                && term.lorentz_const > 0.0
        };
        if !ok {
            return None;
        }
    }
    let m = xs.len();
    let mut ys_s = ys.to_vec();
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
    let b_strong = parabola_centre(xs, &ys_s, ipk);
    let mut d_strong = half_dist_multi(xs, &ys_s, ipk, baseline0).unwrap_or(0.1 * range);
    if !(d_strong > 0.0 && d_strong.is_finite()) {
        d_strong = 0.1 * range;
    }
    let min_sep = (2.0 * h).max(0.5 * d_strong);
    let mut cand: Vec<usize> = Vec::new();
    for i in 1..m - 1 {
        let dev = ys_s[i] - baseline0;
        let is_max = dev > 0.0 && ys_s[i] >= ys_s[i - 1] && ys_s[i] >= ys_s[i + 1];
        let is_min = dev < 0.0 && ys_s[i] <= ys_s[i - 1] && ys_s[i] <= ys_s[i + 1];
        if is_max || is_min {
            cand.push(i);
        }
    }
    if !cand.contains(&ipk) {
        cand.push(ipk);
    }
    cand.sort_by(|&i, &j| {
        (ys_s[j] - baseline0)
            .abs()
            .partial_cmp(&(ys_s[i] - baseline0).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut data_peaks: Vec<(f64, f64)> = Vec::new();
    for &i in &cand {
        if data_peaks.len() >= n {
            break;
        }
        let c = parabola_centre(xs, &ys_s, i);
        if data_peaks.iter().any(|&(pc, _)| (pc - c).abs() < min_sep) {
            continue;
        }
        let d = half_dist_multi(xs, &ys_s, i, baseline0).unwrap_or(d_strong);
        data_peaks.push((c, d));
    }
    while data_peaks.len() < n {
        let mut best_seed: Option<(f64, f64)> = None;
        for mult in [0.9f64, -0.9, 1.8, -1.8, 2.7, -2.7, 3.6, -3.6] {
            let sx = b_strong + mult * d_strong;
            if sx < xs[0] || sx > xs[m - 1] {
                continue;
            }
            if data_peaks.iter().any(|&(pc, _)| (pc - sx).abs() < min_sep) {
                continue;
            }
            let mut nearest = 0usize;
            let mut nd = f64::INFINITY;
            for idx in 0..m {
                let dd = (xs[idx] - sx).abs();
                if dd < nd {
                    nd = dd;
                    nearest = idx;
                }
            }
            let score = (ys_s[nearest] - baseline0).abs();
            if best_seed.is_none_or(|(bs, _)| score > bs) {
                best_seed = Some((score, sx));
            }
        }
        let (_, sx) = best_seed?;
        data_peaks.push((sx, d_strong));
    }
    data_peaks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let stride = m.div_ceil(256);
    let xs_sub: Vec<f64> = xs.iter().step_by(stride).cloned().collect();
    let ys_sub: Vec<f64> = ys.iter().step_by(stride).cloned().collect();
    let ws_sub: Vec<f64> = ws.iter().step_by(stride).cloned().collect();
    let c_min = range * 1e-6;
    let w_lo = c_min.max(h * 0.1);
    let perms: Vec<Vec<usize>> = match n {
        2 => vec![vec![0, 1], vec![1, 0]],
        _ => vec![
            vec![0, 1, 2],
            vec![0, 2, 1],
            vec![1, 0, 2],
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![2, 1, 0],
        ],
    };
    let mut buf: Vec<[f64; 4]> = vec![[0.0; 4]; xs_sub.len()];
    let mut best: Option<(f64, [f64; 3], [f64; 3])> = None;
    for perm in &perms {
        let mut centres = [0.0f64; 3];
        let mut widths = [0.0f64; 3];
        for j in 0..n {
            let (bc, bd) = data_peaks[perm[j]];
            centres[j] = bc;
            widths[j] = width_from_half_dist(&init.peaks[j], bd).clamp(w_lo, 2.0 * range);
        }
        if let Some((_, sse)) = multi_amps_sse(
            init,
            &xs_sub,
            &ys_sub,
            &ws_sub,
            &mut buf,
            &centres[..n],
            &widths[..n],
        ) {
            // Tie-break toward the earliest (identity/sorted) assignment:
            // swapping two gaussian terms (possibly with different alphas,
            // absorbed by their widths) is an exact SSE tie, so a strict
            // `<` would let rounding noise pick the swapped labelling.
            if best.is_none_or(|(bs, _, _)| sse < bs * (1.0 - 1e-7)) {
                best = Some((sse, centres, widths));
            }
        }
    }
    let (mut best_sse, mut centres, mut widths) = best?;
    let y_ss: f64 = ys_sub.iter().zip(&ws_sub).map(|(y, w)| w * y * y).sum();
    let stop_sse = y_ss * 1e-20;
    let tol = range * 1e-6;
    let (mut steps_c, mut steps_w) = ([0.0f64; 3], [0.0f64; 3]);
    for j in 0..n {
        steps_c[j] = 0.02 * range;
        steps_w[j] = 0.02 * range;
    }
    let mut evals = 0usize;
    let max_evals = 520usize;
    'search: while evals < max_evals
        && best_sse > stop_sse
        && (steps_c[..n].iter().chain(&steps_w[..n]).any(|s| *s > tol))
    {
        let mut improved = false;
        for dim in 0..2 * n {
            for sgn in [1.0f64, -1.0] {
                if evals >= max_evals {
                    break 'search;
                }
                let (mut tc, mut tw) = (centres, widths);
                if dim < n {
                    tc[dim] += sgn * steps_c[dim];
                } else {
                    tw[dim - n] += sgn * steps_w[dim - n];
                    if !(tw[dim - n] > c_min) {
                        continue;
                    }
                }
                if !tc[..n].iter().chain(&tw[..n]).all(|v| v.is_finite()) {
                    continue;
                }
                evals += 1;
                if let Some((_, ns)) = multi_amps_sse(
                    init,
                    &xs_sub,
                    &ys_sub,
                    &ws_sub,
                    &mut buf,
                    &tc[..n],
                    &tw[..n],
                ) {
                    if ns < best_sse {
                        centres = tc;
                        widths = tw;
                        best_sse = ns;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if !improved {
            for j in 0..n {
                steps_c[j] *= 0.5;
                steps_w[j] *= 0.5;
            }
        }
    }
    let (sol, _) = multi_amps_sse(init, xs, ys, ws, &mut buf, &centres[..n], &widths[..n])?;
    let mut cand = theta0.to_vec();
    for (j, term) in init.peaks.iter().enumerate() {
        cand[term.centre] = centres[j];
        cand[term.width] = widths[j];
        cand[term.amp.0] = term.amp.1 * sol[j];
    }
    if let Some((idx, sign)) = init.baseline {
        cand[idx] = sign * sol[n];
    }
    if cand.iter().all(|v| v.is_finite()) && widths[..n].iter().all(|w| *w > 0.0) {
        Some(cand)
    } else {
        None
    }
}

fn estimate_peak(
    init: &StructInit,
    theta0: &[f64],
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    range: f64,
    h: f64,
) -> Option<Vec<f64>> {
    let m = xs.len();
    // Light smoothing for peak finding only; the searches below use raw y.
    let mut ys_s = ys.to_vec();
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
    fn detects_gate_am_carrier_both_orderings() {
        // shapes.py form and the gate symbolic_form ordering.
        for expr in ["a*(1+b*cos(c*x))*sin(d*x)", "a*(b*cos(c*x) + 1)*sin(d*x)"] {
            let s = init_of(expr).expect("am_carrier");
            assert_eq!(s.kind, StructKind::AmCarrier, "{expr}");
            assert_eq!((s.var, s.centre, s.width), (0, usize::MAX, usize::MAX));
            assert_eq!(s.am_amp, Some((0, 1.0)), "{expr}");
            assert_eq!(s.am_depth, Some(1), "{expr}");
            assert!(close(s.am_depth_ratio, 1.0), "{expr}");
            assert_eq!(s.am_mod_idx, Some(2), "{expr}");
            assert!(close(s.am_mod_coef, 1.0), "{expr}");
            assert_eq!(s.am_carrier_idx, Some(3), "{expr}");
            assert!(close(s.am_carrier_coef, 1.0), "{expr}");
            assert_eq!(s.baseline, None, "{expr}");
            assert_eq!(s.gauss_amp, None, "{expr}");
            assert_eq!(s.lorentz_amp, None, "{expr}");
        }
    }

    #[test]
    fn detects_am_carrier_product_order_and_baseline() {
        // Product order permuted: params appear as d, a, b, c.
        let s = init_of("sin(d*x)*a*(1+b*cos(c*x))").expect("permuted product");
        assert_eq!(s.kind, StructKind::AmCarrier);
        assert_eq!(s.am_carrier_idx, Some(0));
        assert_eq!(s.am_amp, Some((1, 1.0)));
        assert_eq!(s.am_depth, Some(2));
        assert_eq!(s.am_mod_idx, Some(3));
        // Optional bare-parameter baseline, either sign.
        let s = init_of("a*(1+b*cos(c*x))*sin(d*x)+e").expect("with baseline");
        assert_eq!(s.kind, StructKind::AmCarrier);
        assert_eq!(s.baseline, Some((4, 1.0)));
        let s = init_of("a*(1+b*cos(c*x))*sin(d*x)-e").expect("minus baseline");
        assert_eq!(s.baseline, Some((4, -1.0)));
    }

    #[test]
    fn detects_gate_chirp_and_reordered_phase() {
        let s = init_of("a*sin(b*x + c*x**2 + d)").expect("chirp");
        assert_eq!(s.kind, StructKind::Chirp);
        assert_eq!((s.var, s.centre, s.width), (0, usize::MAX, usize::MAX));
        assert_eq!(s.chirp_amp, Some((0, 1.0)));
        assert_eq!(s.chirp_lin, Some(1));
        assert_eq!(s.chirp_quad, Some(2));
        assert_eq!(s.chirp_phase, Some(3));
        assert!(
            close(s.chirp_lin_coef, 1.0)
                && close(s.chirp_quad_coef, 1.0)
                && close(s.chirp_phase_coef, 1.0)
        );
        assert_eq!(s.baseline, None);
        // Phase terms in another order: params appear as a, c, d, b.
        let s = init_of("a*sin(c*x**2 + d + b*x)").expect("reordered chirp");
        assert_eq!(s.kind, StructKind::Chirp);
        assert_eq!(s.chirp_amp, Some((0, 1.0)));
        assert_eq!(s.chirp_quad, Some(1));
        assert_eq!(s.chirp_phase, Some(2));
        assert_eq!(s.chirp_lin, Some(3));
        // Negated amplitude folds into the amp coefficient.
        let s = init_of("-a*sin(b*x + c*x**2 + d)").expect("negated chirp");
        assert_eq!(s.chirp_amp, Some((0, -1.0)));
        // Optional baseline.
        let s = init_of("a*sin(b*x + c*x**2 + d)+e").expect("chirp + baseline");
        assert_eq!(s.kind, StructKind::Chirp);
        assert_eq!(s.baseline, Some((4, 1.0)));
    }

    #[test]
    fn rejects_trig_nonmatches() {
        for expr in [
            // carrier cos instead of sin / no envelope constant
            "a*(1+b*cos(c*x))*cos(d*x)",
            "a*sin(d*x)*cos(c*x)",
            "a*(b*cos(c*x))*sin(d*x)",
            // modulator without the shared variable
            "a*(1+b*cos(c))*sin(d*x)",
            // phase inside the carrier
            "a*(1+b*cos(c*x))*sin(d*x+e)",
            // reused parameter index (amp == depth)
            "a*(1+a*cos(c*x))*sin(d*x)",
            // extra non-baseline term
            "a*(1+b*cos(c*x))*sin(d*x)+e*x",
            // chirp: cubic phase, missing degrees, duplicate degree,
            // two-parameter constant term, cos instead of sin, no amplitude
            "a*sin(b*x**3+c*x+d)",
            "a*sin(b*x+d)",
            "a*sin(b*x+c*x**2)",
            "a*sin(b*x+c*x**2+d+e*x)",
            "a*sin(b*x+c*x**2+d*f)",
            "a*cos(b*x+c*x**2+d)",
            "sin(b*x+c*x**2+d)",
            // plain sine is neither pattern
            "a*sin(b*x)+c",
        ] {
            assert!(init_of(expr).is_none(), "should reject {expr}");
        }
        // Mismatched shared variables (needs both columns declared).
        let xy = vec!["x".to_string(), "y".to_string()];
        let s = compile("a*(1+b*cos(c*x))*sin(d*y)", &xy, None)
            .unwrap()
            .struct_init;
        assert!(s.is_none(), "am with mismatched vars must reject");
        let s = compile("a*sin(b*x+c*y**2+d)", &xy, None)
            .unwrap()
            .struct_init;
        assert!(s.is_none(), "chirp with mismatched vars must reject");
    }

    #[test]
    fn estimate_recovers_an_am_carrier() {
        let init = init_of("a*(b*cos(c*x) + 1)*sin(d*x)").unwrap();
        let truth = [1.0, 0.4, 7.0, 41.0];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (1.0 + truth[1] * (truth[2] * xi).cos()) * (truth[3] * xi).sin())
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        assert!((cand[0] - truth[0]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - truth[1]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[2] - truth[2]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - truth[3]).abs() < 1e-2, "cand {cand:?}");
    }

    #[test]
    fn estimate_recovers_an_am_carrier_with_baseline() {
        let init = init_of("a*(1+b*cos(c*x))*sin(d*x)+e").unwrap();
        let truth = [1.1, 0.35, 6.5, 38.0, 0.25];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (1.0 + truth[1] * (truth[2] * xi).cos()) * (truth[3] * xi).sin()
                    + truth[4]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 5], &x, &y, None).expect("estimate");
        assert!((cand[0] - truth[0]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - truth[1]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[2] - truth[2]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - truth[3]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[4] - truth[4]).abs() < 1e-3, "cand {cand:?}");
    }

    #[test]
    fn estimate_recovers_a_chirp() {
        let init = init_of("a*sin(b*x + c*x**2 + d)").unwrap();
        let truth = [1.0, 8.0, 19.0, 0.3];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (truth[1] * xi + truth[2] * xi * xi + truth[3]).sin())
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        assert!((cand[0] - truth[0]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - truth[1]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[2] - truth[2]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - truth[3]).abs() < 1e-3, "cand {cand:?}");
    }

    #[test]
    fn estimate_chirp_canonicalises_the_negated_orbit() {
        // (-a,-b,-c,-d) is the same signal as (a,b,c,d); the estimator must
        // return the a ≥ 0 representative the gate's literal check expects.
        let init = init_of("a*sin(b*x + c*x**2 + d)").unwrap();
        let truth = [-1.0, -8.0, -19.0, -0.3];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (truth[1] * xi + truth[2] * xi * xi + truth[3]).sin())
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        assert!(cand[0] > 0.0, "canonical a must be positive: {cand:?}");
        assert!((cand[0] - 1.0).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - 8.0).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[2] - 19.0).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - 0.3).abs() < 1e-3, "cand {cand:?}");
        // The mirror orbit (a,-b,-c,π-d) is the same signal too; the
        // increasing-phase canonicalisation must return the same
        // representative from it.
        let mirror = [1.0, -8.0, -19.0, std::f64::consts::PI - 0.3];
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| mirror[0] * (mirror[1] * xi + mirror[2] * xi * xi + mirror[3]).sin())
            .collect();
        let cand = estimate(&init, &[0.0, 0.0, 0.0, 0.0], &x, &y, None).expect("estimate");
        assert!((cand[0] - 1.0).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - 8.0).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[2] - 19.0).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - 0.3).abs() < 1e-3, "cand {cand:?}");
    }

    #[test]
    fn estimate_recovers_a_chirp_with_baseline() {
        let init = init_of("a*sin(b*x + c*x**2 + d)+e").unwrap();
        let truth = [0.9, 7.5, 21.0, 0.25, 0.2];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (truth[1] * xi + truth[2] * xi * xi + truth[3]).sin() + truth[4])
            .collect();
        let cand = estimate(&init, &[0.0; 5], &x, &y, None).expect("estimate");
        assert!((cand[0] - truth[0]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[1] - truth[1]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[2] - truth[2]).abs() < 1e-2, "cand {cand:?}");
        assert!((cand[3] - truth[3]).abs() < 1e-3, "cand {cand:?}");
        assert!((cand[4] - truth[4]).abs() < 1e-3, "cand {cand:?}");
    }

    #[test]
    fn detects_two_peak_gauss_lorentz_mixture() {
        let s = init_of("a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g").expect("two-peak mixture");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.var, 0);
        assert_eq!(s.peaks.len(), 2);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (1, 2));
        assert_eq!(s.peaks[0].amp, (0, 1.0));
        assert!(s.peaks[0].is_gauss);
        assert!(close(s.peaks[0].gauss_alpha, 1.0));
        assert_eq!((s.peaks[1].centre, s.peaks[1].width), (4, 5));
        assert_eq!(s.peaks[1].amp, (3, 1.0));
        assert!(!s.peaks[1].is_gauss);
        assert!(
            close(s.peaks[1].lorentz_alpha, 1.0)
                && close(s.peaks[1].lorentz_const, 1.0)
                && !s.peaks[1].lorentz_unnorm
        );
        assert_eq!(s.baseline, Some((6, 1.0)));
        // Signed second term, no baseline.
        let s =
            init_of("a*exp(-((x-b)/c)**2) - d/(1+((x-e)/f)**2)").expect("signed two-peak mixture");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks[1].amp, (3, -1.0));
        assert_eq!(s.baseline, None);
    }

    #[test]
    fn detects_two_peak_mixture_with_permuted_terms() {
        // Terms swapped: params appear as d, e, f, a, b, c, g.
        let s = init_of("d/(1+((x-e)/f)**2) + a*exp(-((x-b)/c)**2) + g")
            .expect("permuted two-peak mixture");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 2);
        assert!(!s.peaks[0].is_gauss);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (1, 2));
        assert_eq!(s.peaks[0].amp, (0, 1.0));
        assert!(s.peaks[1].is_gauss);
        assert_eq!((s.peaks[1].centre, s.peaks[1].width), (4, 5));
        assert_eq!(s.peaks[1].amp, (3, 1.0));
        assert_eq!(s.baseline, Some((6, 1.0)));
    }

    #[test]
    fn detects_three_peak_mixture() {
        let s = init_of("a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g*exp(-0.5*((x-h)/i)**2) + j")
            .expect("three-peak mixture");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 3);
        let gauss_flags: Vec<bool> = s.peaks.iter().map(|t| t.is_gauss).collect();
        assert_eq!(gauss_flags, vec![true, false, true]);
        assert_eq!(s.baseline, Some((9, 1.0)));
        assert!(close(s.peaks[2].gauss_alpha, 0.5));
    }

    #[test]
    fn rejects_multi_peak_nonmatches() {
        for expr in [
            // Four peaks: over the 3-term cap.
            "a*exp(-((x-b)/c)**2)+d*exp(-((x-e)/f)**2)+g*exp(-((x-h)/i)**2)+k*exp(-((x-l)/m)**2)",
            "a*exp(-((x-b)/c)**2)+d*exp(-((x-e)/f)**2)+g*exp(-((x-h)/i)**2)+k*exp(-((x-l)/m)**2)+n",
            // Shared width parameter: indices must be distinct per term.
            "a*exp(-((x-b)/c)**2)+d*exp(-((x-e)/c)**2)+f",
            // Shared centre parameter with mismatched widths (pseudo-voigt
            // shape with different widths): reused index, bail.
            "a*exp(-((x-b)/c)**2)+d/(1+((x-b)/e)**2)+f",
            // A non-peak term in the sum.
            "a*exp(-((x-b)/c)**2)+d*exp(-((x-e)/f)**2)+g*sin(h*x)",
            // Two identical-shape terms sharing a centre: degenerate, bail.
            "a*exp(-((x-b)/c)**2)+d*exp(-((x-b)/e)**2)+f",
        ] {
            assert!(init_of(expr).is_none(), "should reject {expr}");
        }
        // Mismatched variables between peaks (needs both columns declared).
        let xy = vec!["x".to_string(), "y".to_string()];
        let s = compile("a*exp(-((x-b)/c)**2)+d*exp(-((y-e)/f)**2)+g", &xy, None)
            .unwrap()
            .struct_init;
        assert!(s.is_none(), "multi-peak with mismatched vars must reject");
    }

    #[test]
    fn estimate_recovers_a_two_peak_mixture() {
        let init = init_of("a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g").unwrap();
        let truth = [1.5, 0.30, 0.07, 1.2, 0.68, 0.08, 0.15];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                    + truth[6]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 7], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_a_two_peak_mixture_with_permuted_terms() {
        // Expression order is lorentzian-first, but the lorentzian sits at
        // the larger centre: the estimator must assign shapes by fit, not
        // by term order. Params appear as d, e, f, a, b, c, g.
        let init = init_of("d/(1+((x-e)/f)**2) + a*exp(-((x-b)/c)**2) + g").unwrap();
        let truth = [1.2, 0.68, 0.08, 1.5, 0.30, 0.07, 0.15];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] / (1.0 + ((xi - truth[1]) / truth[2]).powi(2))
                    + truth[3] * (-((xi - truth[4]) / truth[5]).powi(2)).exp()
                    + truth[6]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 7], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_a_three_peak_mixture() {
        let init =
            init_of("a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g*exp(-0.5*((x-h)/i)**2) + j")
                .unwrap();
        let truth = [1.4, 0.22, 0.06, 1.0, 0.50, 0.07, 0.8, 0.78, 0.08, 0.10];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                    + truth[6] * (-0.5 * ((xi - truth[7]) / truth[8]).powi(2)).exp()
                    + truth[9]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 10], &x, &y, None).expect("estimate");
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
