//! Structural starting values for peak and single-carrier models
//! (feature `struct-init`).
//!
//! Detection walks the compiled expression graph from the output node and
//! recognises exactly six whole-model shapes, up to a bare parameter
//! baseline term (or, for multi-peak models, an affine `b + slope·x`
//! background) and an overall sign on each term:
//!
//! * lorentzian: `±a / D ± d` (or `a * (1/D)`), where `D` is `k + α·(x−b)²/c²`
//!   with `k > 0`, or the unnormalised `(x−b)² + c²`;
//! * gaussian: `±a · exp(−α·(x−b)²/c²) ± d`;
//! * pseudo-voigt: a gaussian term plus a lorentzian term sharing the same
//!   centre `b`, width `c` and variable, plus an optional baseline.
//! * multi-peak: a sum of 1-8 gaussian and/or lorentzian terms (any mix,
//!   terms in any order) sharing one variable, plus an optional baseline
//!   (bare or affine). Terms may share a width parameter index, and a
//!   centre may be linked to another term's centre as `base + K` (constant
//!   `K`, e.g. `π`) or `base + θ` (offset parameter), with the difference
//!   optionally wrapped (`wrap(x−base−K)`, the Stringer double-gaussian
//!   form); a width may be a log-width (`(x−b)/exp(w)`, the XPS form) or
//!   carry its log-width as a multiplicative `exp(-2w)` factor on the
//!   squared difference (the SymPy-normalised XPS bench form, parsed
//!   identically with `width_log` set); a
//!   term may be a sum-type pseudo-Voigt `h·(r·L + (1−r)·G)` sharing centre
//!   and width between its two components (the XPS form). Every other
//!   index (amplitudes, mix/offset parameters, baseline, slope) must be
//!   distinct, and two terms may not have the identical centre expression
//!   (that is the legacy pseudo-Voigt case, which stays its own kind);
//! * am_carrier: `a·(1 + b·cos(c·x))·sin(d·x)` (any product order, constant
//!   envelope term `K` in place of `1`, signed coefficients, an optional
//!   baseline), with `cos` and `sin` sharing the same variable;
//! * chirp: `a·sin(b·x + c·x² + d)` (terms in any order, signed/constant-
//!   scaled coefficients, an optional baseline): the sine argument is a
//!   quadratic polynomial in one variable with exactly one parameter per
//!   degree;
//! * gompertz: `a·exp(−b·exp(−c·x)) + d` (the shapes form, signed/constant-
//!   scaled coefficients in any of the three positions) and the nested
//!   centre form `b + a·exp(−exp(−exp(s)·(x−c)))` (the ecoli_growth form,
//!   with a bare or `exp(·)` rate in the inner affine factor), plus a
//!   required bare-parameter baseline;
//! * logistic: `a/(1+exp(−b·(x−c))) + d` (the gate synthetic sigmoid form)
//!   and `b + a/(1+exp(−exp(s)·(x−c)))` (the ecoli_growth form), signed
//!   exponents/differences in any arrangement, plus a required
//!   bare-parameter baseline. The soil-retention variant
//!   `r + a/(1+exp(log(10)·exp(s)·(x−c)))` parses through the same signed
//!   affine-exponent path (its rate coefficient is positive, selecting the
//!   complementary parameterisation rep in the estimator).
//! * voigt (Debye relaxation sum, feature-gated multi-column entry): the
//!   stacked real/imag impedance form
//!   `r0·u + ell·v·x + Σ_j a_j·(u − v·x·exp(t_j))/(1 + x²·exp(2·t_j))`
//!   over three data columns (`x` frequency, `u`/`v` the real/imag
//!   selector columns), with `u`, `v`, `x` distinct variables. Detection
//!   is exact-shape only (the denominator is `1 + x²·exp(2·t)`, the
//!   numerator `u − v·x·exp(t)` sharing that `t`); the single-column
//!   [`estimate`] entry never fires for it — [`estimate_voigt`] takes
//!   all three columns and validates the selector columns are exact
//!   0/1 complements before searching the log-relaxation times.
//!
//! The squared term may be written `(x−b)²/c²`, `((x−b)/c)²`, or with a
//! constant multiplier (e.g. `exp(−0.693…·(x−b)²/c²)`); the difference may be
//! `x−b`, `b−x`, `x+(−b)` or a negation. Anything else — extra terms (more
//! than eight peaks (`MULTI_PEAK_MAX`)), a constant amplitude or baseline, a width that is not a bare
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
//! Alongside the parabola/half-height seeds, each detected (non-fill)
//! peak also contributes moment seeds: the first moment (centre) and
//! sqrt-second-central-moment of the smoothed deviation from a linear
//! endpoint background over a symmetric window (±half the distance to
//! the nearest neighbouring detected peak). The moment centre (with
//! the half-height width — definitionally the shared HWHM for every
//! shape here — and the moment width `σ·sqrt(2α)` only as fallback
//! when no half-height crossing was found; a gaussian moment width
//! was measured and dropped, see [`seeded_width`]) is scored by
//! the same joint linear least squares alongside the original seeds —
//! a moment seeding that beats the original seeds' subsample SSE by
//! more than 2% earns a second pattern-search start alongside the
//! original start, and the outcome with the lower full-data SSE
//! becomes the candidate, so a moment can never displace a sound
//! seed's outcome (measured on the XPS TSV: single-start moment
//! winners sometimes pattern-search to worse full-data minima).
//! For more than three terms the assignment of detected peaks to model
//! terms is no longer scored exhaustively (8! = 40320 joint solves):
//! permutation-symmetric term sets (structurally identical terms with
//! disjoint centre indices and widths either all distinct or all shared
//! — the XPS families, whose terms differ only in their parameter
//! indices) take the sorted-centre assignment, which is canonical there
//! because permuting whole terms only permutes least-squares columns
//! and leaves the SSE invariant, so sorted assignment attains the same
//! seeded SSE as the best permutation; every other many-term set takes
//! a greedy forward assignment (repeatedly commit the
//! (term, detected peak) pair whose partial joint least-squares model,
//! background included, gives the lowest SSE). The many-term pattern
//! search then sweeps centre and width chunks separately (each chunk's
//! steps halved on its own failures) plus one finer refinement round,
//! under a capped total evaluation count. With at most eight terms the
//! Gram systems are at most (2·8 + 2)x(2·8 + 2) and are solved by Gaussian
//! elimination on stack arrays — no SVDs, no per-trial allocation — and the
//! pattern search runs on at most 256 subsampled points with a capped
//! evaluation count, keeping the estimator in the ~0.1 ms class. The driver
//! applies the candidate only under a loss guard (see `driver::fit_one`).
//!
//! The growth estimators work in an oriented normalised scale: smoothed
//! end-medians give the data range and direction, `(lo, hi)` asymptote
//! candidates expanded past that range feed either
//! `ln(−ln f) = ln B − C·x` (gompertz) or `logit f = B·(x−C)` (logistic)
//! linear least squares in the oriented fraction `f ∈ (0, 1)`, then the
//! asymptotes are refitted by linear least squares on the shape basis
//! `exp(−B·exp(−C·x))` / `1/(1+exp(−B·(x−C)))` and the transform refit
//! (a few rounds per candidate, best SSE kept). The oriented fit maps
//! back through the detected signed coefficients; an `exp(·)` rate
//! selects whichever of the two complementary logistic reps its sign
//! admits, and a nested gompertz whose outer coefficient is not negative
//! (unattainable in the oriented rep) bails at detection.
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

/// Maximum number of peak terms in a recognised `MultiPeak` sum. Detection
/// beyond this (and the legacy single/pseudo-voigt paths) bails; the cap
/// bounds the joint linear solves (at most `2·MULTI_PEAK_MAX + 2` columns:
/// two per sum-type pseudo-Voigt term, plus baseline and slope) and the
/// many-term assignment cost in the estimator.
pub(crate) const MULTI_PEAK_MAX: usize = 8;

/// Largest joint linear system in the multi-peak estimator.
const MULTI_COL_MAX: usize = 2 * MULTI_PEAK_MAX + 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructKind {
    Lorentzian,
    Gaussian,
    PseudoVoigt,
    AmCarrier,
    Chirp,
    MultiPeak,
    Gompertz,
    Logistic,
    Voigt,
}

/// One Debye relaxation term of a `Voigt` sum: the term contributes
/// `amp.1 · θ[amp.0] · (u − v·x·exp(θ[tau])) / (1 + x²·exp(2·θ[tau]))`
/// (or the `(x·exp(θ[tau]))²` denominator spelling).
#[derive(Clone, Debug, PartialEq)]
pub struct VoigtTerm {
    pub amp: (usize, f64),
    pub tau: usize,
}

/// One term of a `MultiPeak` sum. The effective centre is
/// `theta[centre] + centre_offset + theta[centre_offset_param]` (the offset
/// terms are `0`/`None` unless this term's centre is linked to the base
/// parameter), optionally wrapped: a wrapped term's difference is
/// `wrap(x − effective centre)` instead of `x − effective centre`. The
/// width parameter may be shared with other terms; with `width_log` the
/// effective width is `exp(theta[width])`, else `theta[width]` itself. The
/// fitted basis coefficient `E` maps back as `theta[amp.0] = amp.1 * E`
/// (the term contributes `amp.1 * theta[amp.0] * basis(x)`), where `basis`
/// is the gaussian or lorentzian shape named by `is_gauss`. With
/// `pv_mix = Some(r)` the term is instead the sum-type pseudo-Voigt
/// `amp.1 * theta[amp.0] * (theta[r] * L + (1 − theta[r]) * G)`: the joint
/// solve returns separate gaussian/lorentzian coefficients `E_G`, `E_L`
/// and the estimator maps back `theta[amp.0] = amp.1 * (E_G + E_L)` and
/// `theta[r] = E_L / (E_G + E_L)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPeakTerm {
    pub centre: usize,
    pub centre_offset: f64,
    pub centre_offset_param: Option<usize>,
    pub centre_wrapped: bool,
    pub width: usize,
    pub width_log: bool,
    pub amp: (usize, f64),
    pub is_gauss: bool,
    pub pv_mix: Option<usize>,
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
    /// `MultiPeak` only: affine-background slope `(index, sign)` for a
    /// `slope·x` top-level term (the XPS `b + slope*x` form), on top of the
    /// optional bare-parameter `baseline` intercept.
    pub baseline_slope: Option<(usize, f64)>,
    /// `MultiPeak` only: the 1-8 peak terms in expression order (empty for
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
    /// Growth kinds only (`Gompertz`/`Logistic`): `(a index, coefficient)`
    /// with the model-canonical amplitude `A = coefficient · θ[a]` in
    /// `y = D + A·F` (`F` the gompertz/logistic shape below); `D` is the
    /// `baseline` field.
    pub growth_amp: Option<(usize, f64)>,
    /// Gompertz shapes form only (`a·exp(−b·exp(−c·x)) + d`): canonical
    /// `B = coefficient · θ[idx]` in `exp(−B·exp(−C·x))`.
    pub growth_b: Option<(usize, f64)>,
    /// Gompertz shapes form only: canonical `C = coefficient · θ[idx]`.
    pub growth_c: Option<(usize, f64)>,
    /// Logistic and nested-gompertz centre forms: the rate parameter
    /// index (`θ[rate]` bare, or the `s` in `exp(exp_coef·θ[s])` when
    /// `growth_rate_is_exp`), with the affine-exponent coefficient
    /// `K = growth_rate_coef · R`, `R = θ[rate]` or
    /// `exp(growth_exp_coef · θ[rate])`, in `K·(x − C0)`.
    pub growth_rate: Option<usize>,
    pub growth_rate_is_exp: bool,
    pub growth_rate_coef: f64,
    pub growth_exp_coef: f64,
    /// Logistic / nested gompertz: centre index with
    /// `C0 = growth_centre_coef · θ[idx]` (the `c` subtracted from `x`).
    pub growth_centre: Option<usize>,
    pub growth_centre_coef: f64,
    /// Nested gompertz only: the signed coefficient `o` of the outer
    /// exponential (`o·exp(K·(x−C0))`, negative in every accepted form);
    /// `1.0` otherwise.
    pub growth_outer_coef: f64,
    /// `Voigt` only: the Debye relaxation terms in expression order
    /// (empty for every other kind); `var` is the frequency column and
    /// `voigt_u`/`voigt_v` the real/imag selector columns.
    pub voigt_terms: Vec<VoigtTerm>,
    pub voigt_u: u32,
    pub voigt_v: u32,
    /// `Voigt` only: series-resistance `(index, sign)` for the `r0·u`
    /// term and `(index, sign)` for the inductive `ell·v·x` term; an
    /// effective least-squares coefficient `E` maps back as
    /// `θ[idx] = sign · E`.
    pub voigt_r0: Option<(usize, f64)>,
    pub voigt_ell: Option<(usize, f64)>,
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

/// A centre expression inside a peak difference: the effective centre is
/// `θ[base] + offset_const + θ[offset_param]`, the difference may be
/// wrapped (`wrap(x − centre)`), and the whole difference may be negated
/// (irrelevant once squared, as in every accepted use).
#[derive(Clone, Copy, Debug, PartialEq)]
struct CentreExpr {
    var: u32,
    base: usize,
    offset_const: f64,
    offset_param: Option<usize>,
    wrapped: bool,
}

/// `(base, offset_const, offset_param)` for a centre-sum node: a bare
/// parameter (`θ_b`), `θ_b + K` / `K + θ_b`, or `θ_b + θ_q` (either order),
/// all with coefficient exactly 1.
fn parse_centre_sum(g: &Graph, id: u32) -> Option<(usize, f64, Option<usize>)> {
    if let Some(p) = param(g, id) {
        return Some((p, 0.0, None));
    }
    if let GNode::Bin(Bin::Add, a, b) = node(g, id)? {
        for (x_side, y_side) in [(a, b), (b, a)] {
            if let (Some(p), Some(k)) =
                (param(g, x_side), konst(g, y_side).filter(|k| k.is_finite()))
            {
                return Some((p, k, None));
            }
            if let (Some(p), Some(q)) = (param(g, x_side), param(g, y_side)) {
                return Some((p, 0.0, Some(q)));
            }
        }
    }
    None
}

/// Centre sum under a syntactic negation (for `x + (−centre)`).
fn parse_centre_neg(g: &Graph, id: u32) -> Option<(usize, f64, Option<usize>)> {
    match node(g, id) {
        Some(GNode::Un(Un::Neg, p)) => parse_centre_sum(g, p),
        _ => None,
    }
}

/// `(base, offset_const, offset_param)`: [`parse_centre_sum`]'s result.
type CentreSum = (usize, f64, Option<usize>);

/// `±(x − centre)` over a `Sub`/`Add` node's operands, the centre side
/// parsed by `parse_centre` ([`parse_centre_sum`] or [`parse_centre_neg`]).
fn simple_diff_centre(
    g: &Graph,
    a: u32,
    b: u32,
    parse_centre: fn(&Graph, u32) -> Option<CentreSum>,
) -> Option<CentreExpr> {
    for (v_side, c_side) in [(a, b), (b, a)] {
        if let (Some(v), Some((base, off, offp))) = (var(g, v_side), parse_centre(g, c_side)) {
            return Some(CentreExpr {
                var: v,
                base,
                offset_const: off,
                offset_param: offp,
                wrapped: false,
            });
        }
    }
    None
}

/// [`CentreExpr`] for a difference node equal to `±(x − centre)` or
/// `±wrap(x − centre)`, where the centre is a [`parse_centre_sum`] possibly
/// extended by a constant/parameter subtraction chain (`x − θ_b − K`,
/// `x − θ_b − θ_q`). A subtraction applied *after* a `wrap(...)` (the
/// `wrap(x−m) − d` form) is a different basis and bails.
fn parse_diff_linked(g: &Graph, id: u32) -> Option<CentreExpr> {
    match node(g, id)? {
        GNode::Un(Un::Wrap, a) => {
            let mut ce = parse_diff_linked(g, a)?;
            if ce.wrapped {
                return None;
            }
            ce.wrapped = true;
            Some(ce)
        }
        GNode::Un(Un::Neg, a) => parse_diff_linked(g, a),
        GNode::Bin(Bin::Sub, a, b) => {
            if let Some(ce) = simple_diff_centre(g, a, b, parse_centre_sum) {
                return Some(ce);
            }
            // Chain: a difference minus a constant or parameter.
            let mut ce = parse_diff_linked(g, a)?;
            if ce.wrapped {
                return None;
            }
            if let Some(k) = konst(g, b).filter(|k| k.is_finite()) {
                ce.offset_const += k;
                return Some(ce);
            }
            if let Some(q) = param(g, b) {
                if ce.offset_param.is_none() {
                    ce.offset_param = Some(q);
                    return Some(ce);
                }
            }
            None
        }
        GNode::Bin(Bin::Add, a, b) => {
            if let Some(ce) = simple_diff_centre(g, a, b, parse_centre_neg) {
                return Some(ce);
            }
            // Chain: a difference plus a constant (centre shifts down).
            for (d_side, k_side) in [(a, b), (b, a)] {
                if let (Some(mut ce), Some(k)) = (
                    parse_diff_linked(g, d_side),
                    konst(g, k_side).filter(|k| k.is_finite()),
                ) {
                    if ce.wrapped {
                        return None;
                    }
                    ce.offset_const -= k;
                    return Some(ce);
                }
            }
            None
        }
        _ => None,
    }
}

/// `(centre, signed α)` for `α·(x−b)²` with a constant α.
fn parse_powdiff_signed(g: &Graph, id: u32) -> Option<(CentreExpr, f64)> {
    match node(g, id)? {
        GNode::PowI(inner, 2) => {
            let ce = parse_diff_linked(g, inner)?;
            Some((ce, 1.0))
        }
        GNode::Un(Un::Neg, a) => {
            let (ce, al) = parse_powdiff_signed(g, a)?;
            Some((ce, -al))
        }
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                let (ce, al) = parse_powdiff_signed(g, b)?;
                Some((ce, k * al))
            } else if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                let (ce, al) = parse_powdiff_signed(g, a)?;
                Some((ce, k * al))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `(width parameter, is_log_width)` for a bare/negated parameter or
/// `exp(θ)` (the XPS log-width form; a negated exponential bails).
fn parse_width_param(g: &Graph, id: u32) -> Option<(usize, bool)> {
    match node(g, id)? {
        GNode::Un(Un::Exp, p) => param_or_neg(g, p).map(|i| (i, true)),
        _ => param_or_neg(g, id).map(|i| (i, false)),
    }
}

/// `(width parameter, factor, is_log_width)` for a denominator `c²` or
/// `k·c²` (`k > 0`), with `c` a bare or `exp(·)` width parameter.
fn parse_width_sq_den(g: &Graph, id: u32) -> Option<(usize, f64, bool)> {
    match node(g, id)? {
        GNode::PowI(p, 2) => {
            let (w, log) = parse_width_param(g, p)?;
            Some((w, 1.0, log))
        }
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k > 0.0) {
                if let GNode::PowI(p, 2) = node(g, b)? {
                    let (w, log) = parse_width_param(g, p)?;
                    return Some((w, k, log));
                }
            }
            if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k > 0.0) {
                if let GNode::PowI(p, 2) = node(g, a)? {
                    let (w, log) = parse_width_param(g, p)?;
                    return Some((w, k, log));
                }
            }
            None
        }
        _ => None,
    }
}

/// `(centre, width parameter, is_log_width)` for `(x−b)/c`.
fn parse_ratio(g: &Graph, id: u32) -> Option<(CentreExpr, usize, bool)> {
    match node(g, id)? {
        GNode::Bin(Bin::Div, a, b) => {
            let ce = parse_diff_linked(g, a)?;
            let (w, log) = parse_width_param(g, b)?;
            Some((ce, w, log))
        }
        _ => None,
    }
}

/// Width parameter of an `exp(-2·θ)` factor (either product order, or
/// `exp(-(2·θ))`): the multiplicative spelling of `1/exp(θ)²` that
/// SymPy normalisation produces for the bench XPS forms
/// (`exp(-(x-c)²·exp(-2·w)·log(2))`, `1/((x-c)²·exp(-2·w) + 1)`).
/// Only the exact coefficient `-2` qualifies — it is the unique
/// exponent turning the factor into `((x-b)/exp(θ))²` with this θ.
fn parse_exp_width_factor(g: &Graph, id: u32) -> Option<usize> {
    let inner = match node(g, id)? {
        GNode::Un(Un::Exp, a) => a,
        _ => return None,
    };
    let mul = match node(g, inner) {
        Some(GNode::Bin(Bin::Mul, a, b)) => (a, b, -2.0),
        Some(GNode::Un(Un::Neg, m)) => match node(g, m) {
            Some(GNode::Bin(Bin::Mul, a, b)) => (a, b, 2.0),
            _ => return None,
        },
        _ => return None,
    };
    for (k_side, p_side) in [(mul.0, mul.1), (mul.1, mul.0)] {
        if konst(g, k_side) == Some(mul.2) {
            if let Some(p) = param(g, p_side) {
                return Some(p);
            }
        }
    }
    None
}

/// `(centre, width parameter, is_log_width, signed α)` for `α·(x−b)²/c²`.
/// A negative α is how a gaussian exponent presents; a lorentzian
/// denominator needs α > 0. The squared difference may also carry its
/// log-width as a multiplicative `exp(-2·θ)` factor
/// (`α·(x−b)²·exp(-2·θ)` — the SymPy-normalised spelling, parsed as
/// `α·((x−b)/exp(θ))²`).
fn parse_quad_signed(g: &Graph, id: u32) -> Option<(CentreExpr, usize, bool, f64)> {
    match node(g, id)? {
        GNode::PowI(inner, 2) => {
            let (ce, w, log) = parse_ratio(g, inner)?;
            Some((ce, w, log, 1.0))
        }
        GNode::Un(Un::Neg, a) => {
            let (ce, w, log, al) = parse_quad_signed(g, a)?;
            Some((ce, w, log, -al))
        }
        GNode::Bin(Bin::Mul, a, b) => {
            if let Some(k) = konst(g, a).filter(|k| k.is_finite() && *k != 0.0) {
                let (ce, w, log, al) = parse_quad_signed(g, b)?;
                Some((ce, w, log, k * al))
            } else if let Some(k) = konst(g, b).filter(|k| k.is_finite() && *k != 0.0) {
                let (ce, w, log, al) = parse_quad_signed(g, a)?;
                Some((ce, w, log, k * al))
            } else if let Some(w) = parse_exp_width_factor(g, a) {
                let (ce, al) = parse_powdiff_signed(g, b)?;
                Some((ce, w, true, al))
            } else if let Some(w) = parse_exp_width_factor(g, b) {
                let (ce, al) = parse_powdiff_signed(g, a)?;
                Some((ce, w, true, al))
            } else {
                None
            }
        }
        GNode::Bin(Bin::Div, a, b) => {
            let (ce, al) = parse_powdiff_signed(g, a)?;
            let (w, factor, log) = parse_width_sq_den(g, b)?;
            Some((ce, w, log, al / factor))
        }
        _ => None,
    }
}

/// `(centre, width, is_log_width, α, const, unnormalised)` for a lorentzian
/// denominator: `const + α·(x−b)²/c²`, or `(x−b)² + c²` when unnormalised.
fn parse_lorentz_denom(g: &Graph, id: u32) -> Option<(CentreExpr, usize, bool, f64, f64, bool)> {
    if let GNode::Bin(Bin::Add, a, b) = node(g, id)? {
        for (k_side, q_side) in [(a, b), (b, a)] {
            if let Some(k) = konst(g, k_side).filter(|k| k.is_finite() && *k > 0.0) {
                if let Some((ce, w, log, al)) = parse_quad_signed(g, q_side) {
                    if al.is_finite() && al > 0.0 {
                        return Some((ce, w, log, al, k, false));
                    }
                }
            }
        }
        // Unnormalised: (x−b)² + c², in either operand order.
        for (d_side, w_side) in [(a, b), (b, a)] {
            if let (Some((ce, al)), Some(w)) = (
                parse_powdiff_signed(g, d_side),
                parse_width_sq_den(g, w_side),
            ) {
                if al == 1.0 && w.1 == 1.0 {
                    return Some((ce, w.0, w.2, 1.0, 1.0, true));
                }
            }
        }
    }
    None
}

struct ParsedTerm {
    var: u32,
    centre: usize,
    centre_offset: f64,
    centre_offset_param: Option<usize>,
    centre_wrapped: bool,
    width: usize,
    width_log: bool,
    gauss_amp: Option<(usize, f64)>,
    lorentz_amp: Option<(usize, f64)>,
    pv_mix: Option<usize>,
    gauss_alpha: f64,
    lorentz_alpha: f64,
    lorentz_const: f64,
    lorentz_unnorm: bool,
}

// Shape fields forward verbatim into `ParsedTerm`; a bundle struct would be single-use.
#[allow(clippy::too_many_arguments)]
fn term_from_ce(
    ce: CentreExpr,
    width: usize,
    width_log: bool,
    gauss_alpha: f64,
    lorentz_alpha: f64,
    lorentz_const: f64,
    lorentz_unnorm: bool,
) -> ParsedTerm {
    ParsedTerm {
        var: ce.var,
        centre: ce.base,
        centre_offset: ce.offset_const,
        centre_offset_param: ce.offset_param,
        centre_wrapped: ce.wrapped,
        width,
        width_log,
        gauss_amp: None,
        lorentz_amp: None,
        pv_mix: None,
        gauss_alpha,
        lorentz_alpha,
        lorentz_const,
        lorentz_unnorm,
    }
}

/// Whether two parsed terms have the identical centre expression.
fn same_centre(a: &ParsedTerm, b: &ParsedTerm) -> bool {
    a.var == b.var
        && a.centre == b.centre
        && a.centre_offset == b.centre_offset
        && a.centre_offset_param == b.centre_offset_param
        && a.centre_wrapped == b.centre_wrapped
}

/// The plain legacy form: bare centre, bare width, single component.
fn term_is_bare(t: &ParsedTerm) -> bool {
    t.pv_mix.is_none()
        && !t.width_log
        && !t.centre_wrapped
        && t.centre_offset == 0.0
        && t.centre_offset_param.is_none()
}

fn gauss_term(g: &Graph, id: u32) -> Option<ParsedTerm> {
    // `exp(−α·(x−b)²/c²)` with α > 0.
    let arg = match node(g, id)? {
        GNode::Un(Un::Exp, a) => a,
        _ => return None,
    };
    let (ce, w, log, al) = parse_quad_signed(g, arg)?;
    if !(al.is_finite() && al < 0.0) {
        return None;
    }
    Some(term_from_ce(ce, w, log, -al, 1.0, 1.0, false))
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
    let (ce, w, log, al, k, unnorm) = parse_lorentz_denom(g, den)?;
    Some(term_from_ce(ce, w, log, 1.0, al, k, unnorm))
}

/// `θ_r` for a syntactic `1 − θ_r` node.
fn parse_one_minus_param(g: &Graph, id: u32) -> Option<usize> {
    match node(g, id)? {
        GNode::Bin(Bin::Sub, a, b) if konst(g, a) == Some(1.0) => param(g, b),
        _ => None,
    }
}

/// One addend of [`pv_sum_term`]: classify a `Mul`/`Div` term node into
/// the gauss/lorentz slots (a duplicate slot is `None`). Returns whether
/// the term matched either addend form.
fn pv_sum_addend(
    g: &Graph,
    tid: u32,
    gt: &mut Option<(usize, ParsedTerm)>,
    lt: &mut Option<(usize, ParsedTerm)>,
) -> Option<bool> {
    let mut matched = false;
    if let GNode::Bin(Bin::Mul, a, b) = node(g, tid)? {
        for (c_side, b_side) in [(a, b), (b, a)] {
            if let Some(r) = param(g, c_side) {
                if let Some(t) = lorentz_term(g, b_side) {
                    if lt.is_some() {
                        return None;
                    }
                    *lt = Some((r, t));
                    matched = true;
                }
            }
            if let Some(r) = parse_one_minus_param(g, c_side) {
                if let Some(t) = gauss_term(g, b_side) {
                    if gt.is_some() {
                        return None;
                    }
                    *gt = Some((r, t));
                    matched = true;
                }
            }
        }
    } else if let GNode::Bin(Bin::Div, a, b) = node(g, tid)? {
        // `θ_r / D` lorentzian addend.
        if let (Some(r), Some(den)) = (param(g, a), parse_lorentz_denom(g, b)) {
            let t = term_from_ce(den.0, den.1, den.2, 1.0, den.3, den.4, den.5);
            if lt.is_some() {
                return None;
            }
            *lt = Some((r, t));
            matched = true;
        }
    }
    Some(matched)
}

/// Sum-type pseudo-Voigt basis `r·L + (1−r)·G` under an amplitude
/// parameter: `θ_amp · (θ_r·L + (1−θ_r)·G)` (either addend order, both
/// entering with a `+` sign), with `L`/`G` sharing variable, centre
/// expression and width. Returns the merged term with `pv_mix = Some(r)`.
fn pv_sum_term(g: &Graph, id: u32, amp_idx: usize, sign: f64) -> Option<ParsedTerm> {
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, id, 1.0, &mut terms);
    if terms.len() != 2 {
        return None;
    }
    let mut gt: Option<(usize, ParsedTerm)> = None;
    let mut lt: Option<(usize, ParsedTerm)> = None;
    for (tid, tsign) in terms {
        if tsign != 1.0 {
            return None;
        }
        if !pv_sum_addend(g, tid, &mut gt, &mut lt)? {
            return None;
        }
    }
    let (r_l, lt) = lt?;
    let (r_g, gt) = gt?;
    if r_l != r_g || !same_centre(&lt, &gt) || lt.width != gt.width || lt.width_log != gt.width_log
    {
        return None;
    }
    let mut t = gt;
    t.lorentz_alpha = lt.lorentz_alpha;
    t.lorentz_const = lt.lorentz_const;
    t.lorentz_unnorm = lt.lorentz_unnorm;
    t.gauss_amp = Some((amp_idx, sign));
    t.lorentz_amp = Some((amp_idx, sign));
    t.pv_mix = Some(r_l);
    Some(t)
}

fn parse_term(g: &Graph, id: u32, sign: f64) -> Option<ParsedTerm> {
    match node(g, id)? {
        GNode::Bin(Bin::Mul, a, b) => {
            for (p_side, basis_side) in [(a, b), (b, a)] {
                if let Some(amp) = param(g, p_side) {
                    if let Some(t) = pv_sum_term(g, basis_side, amp, sign) {
                        return Some(t);
                    }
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
            let (ce, w, log, al, k, unnorm) = parse_lorentz_denom(g, b)?;
            let mut t = term_from_ce(ce, w, log, 1.0, al, k, unnorm);
            t.lorentz_amp = Some((amp, sign));
            Some(t)
        }
        _ => None,
    }
}

/// `(parameter, variable)` for a `θ·x_var` product (either order).
fn parse_param_times_var(g: &Graph, id: u32) -> Option<(usize, u32)> {
    match node(g, id)? {
        GNode::Bin(Bin::Mul | Bin::MulZ, a, b) => {
            if let (Some(p), Some(v)) = (param(g, a), var(g, b)) {
                Some((p, v))
            } else if let (Some(p), Some(v)) = (param(g, b), var(g, a)) {
                Some((p, v))
            } else {
                None
            }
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
        } else {
            let mut ct = parse_cos_term(g, tid)?;
            if cos_term.is_some() {
                return None;
            }
            ct.depth_coef *= sign;
            cos_term = Some(ct);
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

/// Record one variable occurrence of `inc` degree in a phase term:
/// `None` when a different variable was already recorded.
fn phase_add_var(var_id: &mut Option<u32>, degree: &mut u8, v: u32, inc: u8) -> Option<()> {
    if var_id.is_some() && *var_id != Some(v) {
        return None;
    }
    *var_id = Some(v);
    *degree += inc;
    Some(())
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
                } else {
                    let v = var(g, a)?;
                    phase_add_var(&mut var_id, &mut degree, v, 1)?;
                }
                coef = -coef;
            }
            GNode::Var(v) => {
                phase_add_var(&mut var_id, &mut degree, v, 1)?;
            }
            GNode::PowI(a, 2) => {
                let v = var(g, a)?;
                phase_add_var(&mut var_id, &mut degree, v, 2)?;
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

/// The chirp sine argument's terms by degree (constant, linear,
/// quadratic), with their shared variable: exactly one term per degree,
/// each with a finite nonzero coefficient.
fn chirp_phase_terms(g: &Graph, arg: u32) -> Option<(u32, [Option<PhaseTerm>; 3])> {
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
    Some((var_id?, by_deg))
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
    let (var_id, by_deg) = chirp_phase_terms(g, arg)?;
    let konst_t = by_deg[0]?;
    let lin = by_deg[1]?;
    let quad = by_deg[2]?;
    Some(ParsedChirp {
        var: var_id,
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

// ------------------------------------------------- growth (gompertz/logistic) parsing

/// Flatten a product into non-constant factors and a signed constant
/// product: negations, constant factors and division by a constant fold
/// into `coef`; `Mul`/`MulZ` recurse. Returns `false` on a zero/non-finite
/// constant (ambiguous scale).
fn flatten_mul_signed(g: &Graph, id: u32, out: &mut Vec<u32>, coef: &mut f64) -> bool {
    match node(g, id) {
        Some(GNode::Const(b)) => {
            let k = f64::from_bits(b);
            if !(k.is_finite() && k != 0.0) {
                return false;
            }
            *coef *= k;
            true
        }
        Some(GNode::Un(Un::Neg, a)) => {
            *coef = -*coef;
            flatten_mul_signed(g, a, out, coef)
        }
        Some(GNode::Bin(Bin::Mul | Bin::MulZ, a, b)) => {
            flatten_mul_signed(g, a, out, coef) && flatten_mul_signed(g, b, out, coef)
        }
        Some(GNode::Bin(Bin::Div, a, b)) => match konst(g, b) {
            Some(k) if k.is_finite() && k != 0.0 => {
                *coef /= k;
                flatten_mul_signed(g, a, out, coef)
            }
            _ => {
                out.push(id);
                true
            }
        },
        Some(_) => {
            out.push(id);
            true
        }
        None => false,
    }
}

/// `(variable, centre index, centre coefficient, scale)` for a difference
/// node equal to `scale · (x_var − centre_coef · θ_centre)`: `x − c`,
/// `c − x`, `x + (−c)`, `−x + c`, negations, and constant scalings
/// thereof, with `c` a signed/constant-scaled bare parameter
/// ([`parse_param_coeff`]). Centre sums/offsets bail.
fn parse_diff_centre(g: &Graph, id: u32) -> Option<(u32, usize, f64, f64)> {
    match node(g, id)? {
        GNode::Un(Un::Neg, a) => {
            let (v, idx, cc, sc) = parse_diff_centre(g, a)?;
            Some((v, idx, cc, -sc))
        }
        GNode::Bin(Bin::Mul | Bin::MulZ, a, b) => {
            for (k_side, d_side) in [(a, b), (b, a)] {
                if let Some(k) = konst(g, k_side).filter(|k| k.is_finite() && *k != 0.0) {
                    let (v, idx, cc, sc) = parse_diff_centre(g, d_side)?;
                    return Some((v, idx, cc, sc * k));
                }
            }
            None
        }
        GNode::Bin(Bin::Div, a, b) => {
            let k = konst(g, b).filter(|k| k.is_finite() && *k != 0.0)?;
            let (v, idx, cc, sc) = parse_diff_centre(g, a)?;
            Some((v, idx, cc, sc / k))
        }
        GNode::Bin(Bin::Sub, a, b) => {
            if let (Some(v), Some((idx, cc))) = (var(g, a), parse_param_coeff(g, b)) {
                return Some((v, idx, cc, 1.0));
            }
            if let (Some(v), Some((idx, cc))) = (var(g, b), parse_param_coeff(g, a)) {
                return Some((v, idx, cc, -1.0));
            }
            None
        }
        GNode::Bin(Bin::Add, a, b) => {
            for (v_side, p_side) in [(a, b), (b, a)] {
                if let Some((idx, cc)) = parse_param_coeff(g, p_side) {
                    if let Some(v) = var(g, v_side) {
                        return Some((v, idx, -cc, 1.0));
                    }
                    if let GNode::Un(Un::Neg, inner) = node(g, v_side)? {
                        if let Some(v) = var(g, inner) {
                            return Some((v, idx, cc, -1.0));
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// An affine exponent factor `rate_coef · R · (x − centre_coef · θ_centre)`
/// with `R` a bare rate parameter (`growth_rate_is_exp == false`) or
/// `exp(exp_coef · θ_rate)`.
struct AffineArg {
    var: u32,
    centre: usize,
    centre_coef: f64,
    rate: usize,
    rate_is_exp: bool,
    rate_coef: f64,
    exp_coef: f64,
}

/// Parse an exponent argument as a signed constant times exactly one rate
/// factor (bare parameter or `exp(scaled parameter)`) times exactly one
/// [`parse_diff_centre`] factor. Anything else (expanded
/// `-b*x + b*c` exponents, two centres, a constant rate) bails.
fn parse_affine_arg(g: &Graph, id: u32) -> Option<AffineArg> {
    let mut factors: Vec<u32> = Vec::new();
    let mut coef = 1.0f64;
    if !flatten_mul_signed(g, id, &mut factors, &mut coef) || factors.len() != 2 {
        return None;
    }
    let mut diff: Option<(u32, usize, f64, f64)> = None;
    let mut rate: Option<(usize, bool, f64)> = None;
    for f in factors {
        if diff.is_none() {
            if let Some(d) = parse_diff_centre(g, f) {
                diff = Some(d);
                continue;
            }
        }
        if rate.is_some() {
            return None;
        }
        if let GNode::Un(Un::Exp, a) = node(g, f)? {
            let (idx, ec) = parse_param_coeff(g, a)?;
            if !(ec.is_finite() && ec != 0.0) {
                return None;
            }
            rate = Some((idx, true, ec));
            continue;
        }
        if let Some(idx) = param(g, f) {
            rate = Some((idx, false, 1.0));
            continue;
        }
        return None;
    }
    let (var_id, centre, centre_coef, scale) = diff?;
    let (rate_idx, rate_is_exp, exp_coef) = rate?;
    let rate_coef = coef * scale;
    if !(rate_coef.is_finite() && rate_coef != 0.0 && centre_coef.is_finite() && centre_coef != 0.0)
    {
        return None;
    }
    Some(AffineArg {
        var: var_id,
        centre,
        centre_coef,
        rate: rate_idx,
        rate_is_exp,
        rate_coef,
        exp_coef,
    })
}

enum GrowthForm {
    /// `A·exp(−B·exp(−C·x))` with `B = b_coef·θ_b`, `C = c_coef·θ_c`.
    GompertzShapes {
        b_idx: usize,
        b_coef: f64,
        c_idx: usize,
        c_coef: f64,
    },
    /// `A·exp(o·exp(K·(x−C0)))` with `o < 0` and `K` from the affine arg.
    GompertzNested { affine: AffineArg, outer_coef: f64 },
    /// `A/(1+exp(K·(x−C0)))` with `K` from the affine arg.
    Logistic { affine: AffineArg },
}

struct ParsedGrowth {
    var: u32,
    amp_idx: usize,
    amp_coef: f64,
    form: GrowthForm,
}

/// `(param index, exp argument)` slots of a flattened product: a bare
/// parameter factor and an `exp` factor, each at most once.
fn param_exp_factors(g: &Graph, factors: &[u32]) -> Option<(Option<usize>, Option<u32>)> {
    let mut param_idx: Option<usize> = None;
    let mut exp_arg: Option<u32> = None;
    for &f in factors {
        if let Some(p) = param(g, f) {
            if param_idx.is_some() {
                return None;
            }
            param_idx = Some(p);
        } else if let GNode::Un(Un::Exp, a) = node(g, f)? {
            if exp_arg.is_some() {
                return None;
            }
            exp_arg = Some(a);
        } else {
            return None;
        }
    }
    Some((param_idx, exp_arg))
}

/// Shapes branch of [`parse_gompertz_main`]: outer `= o·θ_b·exp(c·θ_c·x)`
/// with canonical `B = −o·θ_b`, `C = −c·θ_c` (`b` is `(index, −o)`).
fn gompertz_shapes(
    g: &Graph,
    inner: u32,
    amp: (usize, f64),
    b: (usize, f64),
) -> Option<ParsedGrowth> {
    let (b_idx, b_coef) = b;
    if !(b_coef.is_finite() && b_coef != 0.0) {
        return None;
    }
    let (var_id, c_idx, c_arg_coef) = parse_param_var(g, inner)?;
    let c_coef = -c_arg_coef;
    if !(c_coef.is_finite() && c_coef != 0.0) {
        return None;
    }
    Some(ParsedGrowth {
        var: var_id,
        amp_idx: amp.0,
        amp_coef: amp.1,
        form: GrowthForm::GompertzShapes {
            b_idx,
            b_coef,
            c_idx,
            c_coef,
        },
    })
}

/// `(amp index, signed coefficient, exp argument)` for a gompertz main
/// term `amp · exp(outer)` under a top-level sign, then classify the
/// outer argument: a bare `b` factor times an inner exponential
/// (shapes), or a lone inner exponential under a negative constant
/// (nested centre form, whose inner argument must be affine).
fn parse_gompertz_main(g: &Graph, id: u32, top_sign: f64) -> Option<ParsedGrowth> {
    let mut factors: Vec<u32> = Vec::new();
    let mut coef = 1.0f64;
    if !flatten_mul_signed(g, id, &mut factors, &mut coef) || factors.len() != 2 {
        return None;
    }
    let (amp, outer) = param_exp_factors(g, &factors)?;
    let amp_idx = amp?;
    let amp_coef = top_sign * coef;
    if !(amp_coef.is_finite() && amp_coef != 0.0) {
        return None;
    }
    let outer = outer?;
    let mut ofactors: Vec<u32> = Vec::new();
    let mut ocoef = 1.0f64;
    if !flatten_mul_signed(g, outer, &mut ofactors, &mut ocoef) {
        return None;
    }
    let (b_idx, inner) = param_exp_factors(g, &ofactors)?;
    let inner = inner?;
    if let Some(b) = b_idx {
        // Shapes branch (see `gompertz_shapes`).
        return gompertz_shapes(g, inner, (amp_idx, amp_coef), (b, -ocoef));
    }
    // Nested: outer = o·exp(K·(x−C0)) must have o < 0 so the oriented
    // estimator rep (B, C > 0) is attainable (see module docs).
    if !(ocoef.is_finite() && ocoef < 0.0) {
        return None;
    }
    let affine = parse_affine_arg(g, inner)?;
    let var_id = affine.var;
    Some(ParsedGrowth {
        var: var_id,
        amp_idx,
        amp_coef,
        form: GrowthForm::GompertzNested {
            affine,
            outer_coef: ocoef,
        },
    })
}

/// `(amp index, signed coefficient, affine exponent)` for a logistic
/// main term: `amp/(1+exp(G))` directly, or `amp · basis` with basis
/// `1/(1+exp(G))` / `(1+exp(G))⁻¹`. The denominator constant must be
/// exactly `1`.
fn parse_logistic_main(g: &Graph, id: u32, top_sign: f64) -> Option<ParsedGrowth> {
    let (amp_idx, amp_coef, den) = if let GNode::Bin(Bin::Div, a, b) = node(g, id)? {
        let (idx, ac) = parse_param_coeff(g, a)?;
        (idx, top_sign * ac, b)
    } else {
        let mut factors: Vec<u32> = Vec::new();
        let mut coef = 1.0f64;
        if !flatten_mul_signed(g, id, &mut factors, &mut coef) || factors.len() != 2 {
            return None;
        }
        let mut amp: Option<usize> = None;
        let mut den: Option<u32> = None;
        for f in factors {
            if let Some(p) = param(g, f) {
                if amp.is_some() {
                    return None;
                }
                amp = Some(p);
                continue;
            }
            let d = match node(g, f)? {
                GNode::Bin(Bin::Div, n, d) if konst(g, n) == Some(1.0) => d,
                GNode::PowI(d, -1) => d,
                _ => return None,
            };
            if den.is_some() {
                return None;
            }
            den = Some(d);
        }
        let ac = top_sign * coef;
        (amp?, ac, den?)
    };
    if !(amp_coef.is_finite() && amp_coef != 0.0) {
        return None;
    }
    let exp_arg = match node(g, den)? {
        GNode::Bin(Bin::Add, a, b) => {
            let mut found: Option<u32> = None;
            for (k_side, e_side) in [(a, b), (b, a)] {
                if konst(g, k_side) == Some(1.0) {
                    if let GNode::Un(Un::Exp, arg) = node(g, e_side)? {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(arg);
                    }
                }
            }
            found?
        }
        _ => return None,
    };
    let affine = parse_affine_arg(g, exp_arg)?;
    let var_id = affine.var;
    Some(ParsedGrowth {
        var: var_id,
        amp_idx,
        amp_coef,
        form: GrowthForm::Logistic { affine },
    })
}

/// Recognise a gompertz/logistic model from the top-level sum terms:
/// exactly one main term plus a required bare-parameter baseline. All
/// recorded indices must be distinct and every coefficient finite and
/// nonzero; anything ambiguous bails.
// Exact-shape detector: the `StructInit` literal enumerates every field (defaults are spec).
#[allow(clippy::too_many_lines)]
fn detect_growth(g: &Graph, terms: &[(u32, f64)]) -> Option<StructInit> {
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
    let baseline = baseline?;
    let (id, sign) = main?;
    let parsed = match parse_gompertz_main(g, id, sign) {
        Some(p) => p,
        None => parse_logistic_main(g, id, sign)?,
    };
    let (
        kind,
        growth_b,
        growth_c,
        growth_rate,
        growth_rate_is_exp,
        growth_rate_coef,
        growth_exp_coef,
        growth_centre,
        growth_centre_coef,
        growth_outer_coef,
        idxs,
    ) = match &parsed.form {
        GrowthForm::GompertzShapes {
            b_idx,
            b_coef,
            c_idx,
            c_coef,
        } => (
            StructKind::Gompertz,
            Some((*b_idx, *b_coef)),
            Some((*c_idx, *c_coef)),
            None,
            false,
            1.0,
            1.0,
            None,
            1.0,
            1.0,
            vec![parsed.amp_idx, *b_idx, *c_idx, baseline.0],
        ),
        GrowthForm::GompertzNested { affine, outer_coef } => (
            StructKind::Gompertz,
            None,
            None,
            Some(affine.rate),
            affine.rate_is_exp,
            affine.rate_coef,
            affine.exp_coef,
            Some(affine.centre),
            affine.centre_coef,
            *outer_coef,
            vec![parsed.amp_idx, affine.rate, affine.centre, baseline.0],
        ),
        GrowthForm::Logistic { affine } => (
            StructKind::Logistic,
            None,
            None,
            Some(affine.rate),
            affine.rate_is_exp,
            affine.rate_coef,
            affine.exp_coef,
            Some(affine.centre),
            affine.centre_coef,
            1.0,
            vec![parsed.amp_idx, affine.rate, affine.centre, baseline.0],
        ),
    };
    if !indices_distinct(idxs) {
        return None;
    }
    Some(StructInit {
        kind,
        var: parsed.var,
        centre: usize::MAX,
        width: usize::MAX,
        gauss_amp: None,
        lorentz_amp: None,
        baseline: Some(baseline),
        baseline_slope: None,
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
        chirp_amp: None,
        chirp_lin: None,
        chirp_lin_coef: 1.0,
        chirp_quad: None,
        chirp_quad_coef: 1.0,
        chirp_phase: None,
        chirp_phase_coef: 1.0,
        growth_amp: Some((parsed.amp_idx, parsed.amp_coef)),
        growth_b,
        growth_c,
        growth_rate,
        growth_rate_is_exp,
        growth_rate_coef,
        growth_exp_coef,
        growth_centre,
        growth_centre_coef,
        growth_outer_coef,
        voigt_terms: Vec::new(),
        voigt_u: u32::MAX,
        voigt_v: u32::MAX,
        voigt_r0: None,
        voigt_ell: None,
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
// Exact-shape detector assembling `StructInit` records for both trig kinds.
#[allow(clippy::too_many_lines)]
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
            baseline_slope: None,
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
            growth_amp: None,
            growth_b: None,
            growth_c: None,
            growth_rate: None,
            growth_rate_is_exp: false,
            growth_rate_coef: 1.0,
            growth_exp_coef: 1.0,
            growth_centre: None,
            growth_centre_coef: 1.0,
            growth_outer_coef: 1.0,
            voigt_terms: Vec::new(),
            voigt_u: u32::MAX,
            voigt_v: u32::MAX,
            voigt_r0: None,
            voigt_ell: None,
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
            baseline_slope: None,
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
            growth_amp: None,
            growth_b: None,
            growth_c: None,
            growth_rate: None,
            growth_rate_is_exp: false,
            growth_rate_coef: 1.0,
            growth_exp_coef: 1.0,
            growth_centre: None,
            growth_centre_coef: 1.0,
            growth_outer_coef: 1.0,
            voigt_terms: Vec::new(),
            voigt_u: u32::MAX,
            voigt_v: u32::MAX,
            voigt_r0: None,
            voigt_ell: None,
        });
    }
    None
}

// ------------------------------------------------- voigt (Debye) parsing

/// Maximum number of Debye relaxation terms in a recognised `Voigt` sum
/// (the impedance suite's largest model order).
const VOIGT_MAX_TERMS: usize = 10;

/// `θ_t` for a syntactic `exp(θ_t)` node.
fn parse_exp_param(g: &Graph, id: u32) -> Option<usize> {
    match node(g, id)? {
        GNode::Un(Un::Exp, a) => param(g, a),
        _ => None,
    }
}

/// `θ_t` for a syntactic `exp(2·θ_t)` node (either factor order, the
/// constant exactly `2`).
fn parse_exp_two_param(g: &Graph, id: u32) -> Option<usize> {
    let arg = match node(g, id)? {
        GNode::Un(Un::Exp, a) => a,
        _ => return None,
    };
    match node(g, arg)? {
        GNode::Bin(Bin::Mul, a, b) => {
            if konst(g, a) == Some(2.0) {
                param(g, b)
            } else if konst(g, b) == Some(2.0) {
                param(g, a)
            } else {
                None
            }
        }
        _ => None,
    }
}

struct ParsedVoigtTerm {
    amp: (usize, f64),
    tau: usize,
    xvar: u32,
    uvar: u32,
    vvar: u32,
}

/// `(x variable, tau index)` for a denominator quadratic `x²·exp(2·t)` or
/// `(x·exp(t))²`.
fn parse_voigt_quad(g: &Graph, id: u32) -> Option<(u32, usize)> {
    match node(g, id)? {
        GNode::Bin(Bin::Mul, a, b) => {
            for (p_side, e_side) in [(a, b), (b, a)] {
                if let GNode::PowI(inner, 2) = node(g, p_side)? {
                    if let (Some(xv), Some(t)) = (var(g, inner), parse_exp_two_param(g, e_side)) {
                        return Some((xv, t));
                    }
                }
            }
            None
        }
        GNode::PowI(inner, 2) => {
            if let GNode::Bin(Bin::Mul, a, b) = node(g, inner)? {
                for (x_side, e_side) in [(a, b), (b, a)] {
                    if let (Some(xv), Some(t)) = (var(g, x_side), parse_exp_param(g, e_side)) {
                        return Some((xv, t));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// One relaxation term `amp·(u − v·x·exp(t))/(1 + x²·exp(2·t))` under a
/// top-level sign: the numerator's positive part must be the bare `u`
/// variable and its negative part the product `v·x·exp(t)` (three factors,
/// two distinct variables and the exponential), and the denominator must
/// be exactly `1 + quad` with the same `x` and `t`.
// One exact-shape term parse: numerator, denominator and shared-tau checks share parsed factors.
#[allow(clippy::too_many_lines)]
fn parse_voigt_relax(g: &Graph, id: u32, top_sign: f64) -> Option<ParsedVoigtTerm> {
    let (num, den) = match node(g, id)? {
        GNode::Bin(Bin::Div, a, b) => (a, b),
        _ => return None,
    };
    let mut amp: Option<(usize, f64)> = None;
    let mut sub: Option<u32> = None;
    if let GNode::Bin(Bin::Mul | Bin::MulZ, a, b) = node(g, num)? {
        for (p_side, s_side) in [(a, b), (b, a)] {
            if let Some((idx, asign)) = parse_amp_factor(g, p_side) {
                amp = Some((idx, top_sign * asign));
                sub = Some(s_side);
                break;
            }
        }
    }
    let amp = amp?;
    let sub = sub?;
    let mut nterms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, sub, 1.0, &mut nterms);
    if nterms.len() != 2 {
        return None;
    }
    let mut uvar: Option<u32> = None;
    let mut prod_vars: Vec<u32> = Vec::new();
    let mut tau: Option<usize> = None;
    for (tid, sign) in nterms {
        if sign > 0.0 {
            if uvar.is_some() {
                return None;
            }
            uvar = Some(var(g, tid)?);
        } else {
            let mut factors: Vec<u32> = Vec::new();
            flatten_mul(g, tid, &mut factors);
            if factors.len() != 3 {
                return None;
            }
            for f in factors {
                match node(g, f)? {
                    GNode::Var(v) => prod_vars.push(v),
                    GNode::Un(Un::Exp, _) => {
                        if tau.is_some() {
                            return None;
                        }
                        tau = Some(parse_exp_param(g, f)?);
                    }
                    _ => return None,
                }
            }
        }
    }
    let uvar = uvar?;
    let tau = tau?;
    if prod_vars.len() != 2 || prod_vars[0] == prod_vars[1] {
        return None;
    }
    // Denominator: exactly `1 + quad` in either operand order.
    let quad_id = match node(g, den)? {
        GNode::Bin(Bin::Add, a, b) => {
            if konst(g, a) == Some(1.0) {
                b
            } else if konst(g, b) == Some(1.0) {
                a
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let (xvar, dtau) = parse_voigt_quad(g, quad_id)?;
    if dtau != tau {
        return None;
    }
    let vvar = if prod_vars[0] == xvar {
        prod_vars[1]
    } else if prod_vars[1] == xvar {
        prod_vars[0]
    } else {
        return None;
    };
    if uvar == xvar || uvar == vvar {
        return None;
    }
    Some(ParsedVoigtTerm {
        amp,
        tau,
        xvar,
        uvar,
        vvar,
    })
}

/// Recognise a stacked Debye relaxation sum: exactly one `r0·u` term,
/// one `ell·v·x` term and 1-[`VOIGT_MAX_TERMS`] relaxation terms, all
/// over three distinct variables, with every parameter index distinct.
// Exact-shape detector classifying each top-level term into r0/ell/relaxation slots.
#[allow(clippy::too_many_lines)]
fn detect_voigt(g: &Graph, terms: &[(u32, f64)]) -> Option<StructInit> {
    if terms.len() < 3 || terms.len() > VOIGT_MAX_TERMS + 2 {
        return None;
    }
    let mut r0: Option<(usize, f64)> = None;
    let mut r0_var: Option<u32> = None;
    let mut ell: Option<(usize, f64)> = None;
    let mut ell_vars: Option<(u32, u32)> = None;
    let mut relax: Vec<ParsedVoigtTerm> = Vec::new();
    for &(id, sign) in terms {
        let mut factors: Vec<u32> = Vec::new();
        flatten_mul(g, id, &mut factors);
        if factors.len() == 2 {
            // `r0·u`: a bare parameter times the selector variable.
            let (p, v) = parse_param_times_var(g, id)?;
            if r0.is_some() {
                return None;
            }
            r0 = Some((p, sign));
            r0_var = Some(v);
            continue;
        }
        if factors.len() == 3 {
            // `ell·v·x`: one parameter factor and two distinct variables.
            let mut pidx: Option<usize> = None;
            let mut vs: Vec<u32> = Vec::new();
            let mut ok = true;
            for &f in &factors {
                if let Some(p) = param(g, f) {
                    if pidx.is_some() {
                        ok = false;
                    }
                    pidx = Some(p);
                } else if let Some(v) = var(g, f) {
                    vs.push(v);
                } else {
                    ok = false;
                }
            }
            if !ok || pidx.is_none() || vs.len() != 2 || vs[0] == vs[1] {
                return None;
            }
            if ell.is_some() {
                return None;
            }
            ell = Some((pidx?, sign));
            ell_vars = Some((vs[0], vs[1]));
            continue;
        }
        relax.push(parse_voigt_relax(g, id, sign)?);
    }
    let r0 = r0?;
    let uvar = r0_var?;
    let ell = ell?;
    let (ev0, ev1) = ell_vars?;
    if relax.is_empty() || relax.len() > VOIGT_MAX_TERMS {
        return None;
    }
    let xvar = relax[0].xvar;
    if relax.iter().any(|t| t.xvar != xvar || t.uvar != uvar) {
        return None;
    }
    let vvar = if ev0 == xvar && ev1 != xvar {
        ev1
    } else if ev1 == xvar && ev0 != xvar {
        ev0
    } else {
        return None;
    };
    if relax.iter().any(|t| t.vvar != vvar) {
        return None;
    }
    let mut idxs = vec![r0.0, ell.0];
    for t in &relax {
        idxs.push(t.amp.0);
        idxs.push(t.tau);
    }
    if !indices_distinct(idxs) {
        return None;
    }
    Some(StructInit {
        kind: StructKind::Voigt,
        var: xvar,
        centre: usize::MAX,
        width: usize::MAX,
        gauss_amp: None,
        lorentz_amp: None,
        baseline: None,
        baseline_slope: None,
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
        chirp_amp: None,
        chirp_lin: None,
        chirp_lin_coef: 1.0,
        chirp_quad: None,
        chirp_quad_coef: 1.0,
        chirp_phase: None,
        chirp_phase_coef: 1.0,
        growth_amp: None,
        growth_b: None,
        growth_c: None,
        growth_rate: None,
        growth_rate_is_exp: false,
        growth_rate_coef: 1.0,
        growth_exp_coef: 1.0,
        growth_centre: None,
        growth_centre_coef: 1.0,
        growth_outer_coef: 1.0,
        voigt_terms: relax
            .into_iter()
            .map(|t| VoigtTerm {
                amp: t.amp,
                tau: t.tau,
            })
            .collect(),
        voigt_u: uvar,
        voigt_v: vvar,
        voigt_r0: Some(r0),
        voigt_ell: Some(ell),
    })
}

/// Recognise a peak model at output node `f` of the compiled graph.
// Whole-model dispatch: term collection, kind routing, then peak-model assembly over shared term state.
#[allow(clippy::too_many_lines)]
// Dispatch keeps the kind-routing precedence (voigt, trig, growth, peaks) in one place.
#[allow(clippy::cognitive_complexity)]
pub(crate) fn detect(g: &Graph, f: u32) -> Option<StructInit> {
    let mut terms: Vec<(u32, f64)> = Vec::new();
    collect_terms(g, f, 1.0, &mut terms);
    // Voigt (Debye) sums run to VOIGT_MAX_TERMS + 2 top-level terms and
    // three variables; checked before the single-variable term cap.
    if let Some(s) = detect_voigt(g, &terms) {
        return Some(s);
    }
    // At most MULTI_PEAK_MAX peaks plus a bare baseline and an affine slope.
    if terms.is_empty() || terms.len() > MULTI_PEAK_MAX + 2 {
        return None;
    }
    if let Some(s) = detect_trig(g, &terms) {
        return Some(s);
    }
    if let Some(s) = detect_growth(g, &terms) {
        return Some(s);
    }
    let mut peak_terms: Vec<ParsedTerm> = Vec::new();
    let mut baseline: Option<(usize, f64)> = None;
    let mut slope: Option<(usize, f64, u32)> = None;
    for (id, sign) in terms {
        if let Some(p) = param(g, id) {
            if baseline.is_some() {
                return None;
            }
            baseline = Some((p, sign));
            continue;
        }
        if let Some((p, v)) = parse_param_times_var(g, id) {
            if slope.is_some() {
                return None;
            }
            slope = Some((p, sign, v));
            continue;
        }
        let t = parse_term(g, id, sign)?;
        match (t.gauss_amp, t.lorentz_amp) {
            (Some(_), None) | (None, Some(_)) => {}
            (Some(_), Some(_)) if t.pv_mix.is_some() => {}
            _ => return None,
        }
        if (t.gauss_amp.is_some() && t.pv_mix.is_none() || t.pv_mix.is_some())
            && !(t.gauss_alpha.is_finite() && t.gauss_alpha > 0.0)
        {
            return None;
        }
        if (t.lorentz_amp.is_some() && t.pv_mix.is_none() || t.pv_mix.is_some())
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
    // Pseudo-voigt stays the legacy shared-centre/width kind (bare forms
    // only, no affine background).
    let is_pseudo_voigt = peak_terms.len() == 2
        && slope.is_none()
        && peak_terms.iter().all(term_is_bare)
        && peak_terms[0].var == peak_terms[1].var
        && same_centre(&peak_terms[0], &peak_terms[1])
        && peak_terms[0].width == peak_terms[1].width
        && ((peak_terms[0].gauss_amp.is_some() && peak_terms[1].lorentz_amp.is_some())
            || (peak_terms[0].lorentz_amp.is_some() && peak_terms[1].gauss_amp.is_some()));
    let single_bare = peak_terms.len() == 1 && slope.is_none() && term_is_bare(&peak_terms[0]);
    if !is_pseudo_voigt && !single_bare {
        // Multi-peak sum: 1-MULTI_PEAK_MAX terms, one shared variable. Width indices
        // and centre base indices may be shared (linked centres differ by
        // their offset/wrapping); every other index — amplitudes, mix and
        // offset parameters, baseline, slope — must be distinct from all
        // the rest, and no two terms may share the identical centre
        // expression.
        if peak_terms.len() > MULTI_PEAK_MAX {
            return None;
        }
        let var = peak_terms[0].var;
        if peak_terms.iter().any(|t| t.var != var) {
            return None;
        }
        if let Some((_, _, sv)) = slope {
            if sv != var {
                return None;
            }
        }
        for i in 0..peak_terms.len() {
            for j in i + 1..peak_terms.len() {
                if same_centre(&peak_terms[i], &peak_terms[j]) {
                    return None;
                }
                if peak_terms[i].width == peak_terms[j].width
                    && peak_terms[i].width_log != peak_terms[j].width_log
                {
                    return None;
                }
            }
        }
        let mut amps: Vec<usize> = Vec::new();
        let mut widths: Vec<usize> = Vec::new();
        let mut bases: Vec<usize> = Vec::new();
        let mut extras: Vec<usize> = Vec::new();
        for t in &peak_terms {
            amps.push(match (t.gauss_amp, t.lorentz_amp) {
                (Some((idx, _)), _) => idx,
                (None, Some((idx, _))) => idx,
                _ => return None,
            });
            if !widths.contains(&t.width) {
                widths.push(t.width);
            }
            if !bases.contains(&t.centre) {
                bases.push(t.centre);
            }
            if let Some(r) = t.pv_mix {
                extras.push(r);
            }
            if let Some(q) = t.centre_offset_param {
                extras.push(q);
            }
        }
        // Each offset parameter may serve only one term.
        {
            let mut offs: Vec<usize> = peak_terms
                .iter()
                .filter_map(|t| t.centre_offset_param)
                .collect();
            let n_off = offs.len();
            offs.sort_unstable();
            offs.dedup();
            if offs.len() != n_off {
                return None;
            }
        }
        let mut pools: Vec<Vec<usize>> =
            vec![amps.clone(), widths.clone(), bases.clone(), extras.clone()];
        if let Some((idx, _)) = baseline {
            pools.push(vec![idx]);
        }
        if let Some((idx, _, _)) = slope {
            pools.push(vec![idx]);
        }
        // Pools must be pairwise disjoint and internally duplicate-free
        // (extras: mix params may not repeat either).
        let mut seen: Vec<usize> = Vec::new();
        for pool in &pools {
            for &idx in pool {
                if seen.contains(&idx) {
                    return None;
                }
                seen.push(idx);
            }
        }
        let baseline_slope = slope.map(|(idx, sign, _)| (idx, sign));
        let peaks: Vec<MultiPeakTerm> = peak_terms
            .iter()
            .map(|t| {
                let is_gauss = t.gauss_amp.is_some();
                MultiPeakTerm {
                    centre: t.centre,
                    centre_offset: t.centre_offset,
                    centre_offset_param: t.centre_offset_param,
                    centre_wrapped: t.centre_wrapped,
                    width: t.width,
                    width_log: t.width_log,
                    amp: if is_gauss {
                        t.gauss_amp.unwrap()
                    } else {
                        t.lorentz_amp.unwrap()
                    },
                    is_gauss,
                    pv_mix: t.pv_mix,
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
            baseline_slope,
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
            growth_amp: None,
            growth_b: None,
            growth_c: None,
            growth_rate: None,
            growth_rate_is_exp: false,
            growth_rate_coef: 1.0,
            growth_exp_coef: 1.0,
            growth_centre: None,
            growth_centre_coef: 1.0,
            growth_outer_coef: 1.0,
            voigt_terms: Vec::new(),
            voigt_u: u32::MAX,
            voigt_v: u32::MAX,
            voigt_r0: None,
            voigt_ell: None,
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
        baseline_slope: None,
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
        growth_amp: None,
        growth_b: None,
        growth_c: None,
        growth_rate: None,
        growth_rate_is_exp: false,
        growth_rate_coef: 1.0,
        growth_exp_coef: 1.0,
        growth_centre: None,
        growth_centre_coef: 1.0,
        growth_outer_coef: 1.0,
        voigt_terms: Vec::new(),
        voigt_u: u32::MAX,
        voigt_v: u32::MAX,
        voigt_r0: None,
        voigt_ell: None,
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
// Mirrors the sibling multi-column SSE helpers' (init, xs, ys, ws, buf) bundle plus trial (b, c).
#[allow(clippy::too_many_arguments)]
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
    match init.kind {
        StructKind::AmCarrier => estimate_am(init, theta0, &xs, &ys, &ws),
        StructKind::Chirp => estimate_chirp(init, theta0, &xs, &ys, &ws),
        StructKind::Gompertz | StructKind::Logistic => estimate_growth(init, theta0, &xs, &ys, &ws),
        StructKind::MultiPeak => estimate_multi_peak(init, theta0, &xs, &ys, &ws, range, h),
        // Voigt sums are multi-column: only `estimate_voigt` fires.
        StructKind::Voigt => None,
        _ => estimate_peak(init, theta0, &xs, &ys, &ws, range, h),
    }
}

/// [`estimate`] for a compiled model whose detected structural pattern is
/// a single-column kind; `None` for every other pattern (and when the
/// `struct-init` feature is off the detection never ran). This is the
/// entry bench bins use to time and score the estimator end-to-end (the
/// driver path itself only consumes the candidate under its loss guard).
pub fn estimate_compiled(
    c: &crate::expr::Compiled,
    theta0: &[f64],
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let si = c.struct_init.as_ref()?;
    estimate(si, theta0, x, y, w)
}

/// One stacked row for the Voigt estimator: selector side, frequency and
/// its log, target and squared weight.
struct VoigtRow {
    lnx: f64,
    x: f64,
    is_u: bool,
    y: f64,
    wsq: f64,
}

/// Debye parts at `s = ln(x) + t`: `(1/(1+e^{2s}), e^s/(1+e^{2s}))`,
/// both stably evaluated for either sign of `s`.
fn debye_parts(s: f64) -> (f64, f64) {
    if s >= 0.0 {
        let e = (-s).exp();
        let e2 = e * e;
        (e2 / (1.0 + e2), e / (1.0 + e2))
    } else {
        let e = s.exp();
        let e2 = e * e;
        (1.0 / (1.0 + e2), e / (1.0 + e2))
    }
}

/// Weighted linear least squares for the Voigt linear coefficients
/// `(r0, ell, a_0, …, a_{k-1})` at trial log-relaxation times `taus`,
/// plus the weighted SSE. Basis rows are staged in `buf`.
fn voigt_profile(
    rows: &[VoigtRow],
    taus: &[f64],
    buf: &mut Vec<[f64; MULTI_COL_MAX]>,
) -> Option<([f64; MULTI_COL_MAX], f64)> {
    let k = taus.len();
    let cols = k + 2;
    if k == 0 || k > VOIGT_MAX_TERMS || cols > MULTI_COL_MAX || rows.is_empty() {
        return None;
    }
    if buf.len() < rows.len() {
        buf.resize(rows.len(), [0.0; MULTI_COL_MAX]);
    }
    let mut gram = [[0.0f64; MULTI_COL_MAX]; MULTI_COL_MAX];
    let mut rhs = [0.0f64; MULTI_COL_MAX];
    for (i, row) in rows.iter().enumerate() {
        let out = &mut buf[i];
        out[0] = if row.is_u { 1.0 } else { 0.0 };
        out[1] = if row.is_u { 0.0 } else { row.x };
        for (j, &t) in taus.iter().enumerate() {
            let (re, im) = debye_parts(row.lnx + t);
            out[2 + j] = if row.is_u { re } else { -im };
        }
        let w = row.wsq;
        for r in 0..cols {
            rhs[r] += w * out[r] * row.y;
            for c in 0..cols {
                gram[r][c] += w * out[r] * out[c];
            }
        }
    }
    let sol = solve_lin::<MULTI_COL_MAX>(gram, rhs, cols)?;
    let mut sse = 0.0f64;
    for (i, row) in rows.iter().enumerate() {
        let fit: f64 = (0..cols).map(|r| sol[r] * buf[i][r]).sum();
        let r = fit - row.y;
        sse += row.wsq * r * r;
    }
    if sse.is_finite() {
        Some((sol, sse))
    } else {
        None
    }
}

/// Voigt (stacked Debye) estimate from all three data columns
/// (`cols[init.var]` frequencies, `cols[init.voigt_u]`/`cols[init.voigt_v]`
/// the exact 0/1 selector columns): seeds the log-relaxation times at
/// both the given start and a uniform grid over `ln(x)`, keeps the
/// better profiled SSE, then coordinate pattern-searches the times with
/// the linear coefficients `(r0, ell, a_j)` solved by weighted least
/// squares at every trial (capped evaluations, at most 512 rows). The
/// candidate therefore never scores worse, on these rows, than the
/// profiled start; the caller still applies its loss guard. `None` on
/// any non-selector column, non-positive frequency, non-finite datum,
/// or singular profile system.
// One profiled search: selector validation, tau profiling and pattern search share the row set.
#[allow(clippy::too_many_lines)]
pub fn estimate_voigt(
    init: &StructInit,
    theta0: &[f64],
    cols: &[Vec<f64>],
    y: &[f64],
    w: Option<&[f64]>,
) -> Option<Vec<f64>> {
    if init.kind != StructKind::Voigt {
        return None;
    }
    let k = init.voigt_terms.len();
    let (r0_idx, r0_sign) = init.voigt_r0?;
    let (ell_idx, ell_sign) = init.voigt_ell?;
    if !(1..=VOIGT_MAX_TERMS).contains(&k)
        || init.var == init.voigt_u
        || init.var == init.voigt_v
        || init.voigt_u == init.voigt_v
    {
        return None;
    }
    let (xi, ui, vi) = (
        init.var as usize,
        init.voigt_u as usize,
        init.voigt_v as usize,
    );
    if xi >= cols.len() || ui >= cols.len() || vi >= cols.len() {
        return None;
    }
    let m = y.len();
    if m < 16 || cols[xi].len() != m || cols[ui].len() != m || cols[vi].len() != m {
        return None;
    }
    if let Some(w) = w {
        if w.len() != m {
            return None;
        }
    }
    let idx_ok = |idx: usize| idx < theta0.len();
    if !idx_ok(r0_idx)
        || !idx_ok(ell_idx)
        || !init
            .voigt_terms
            .iter()
            .all(|t| idx_ok(t.amp.0) && idx_ok(t.tau) && theta0[t.tau].is_finite())
    {
        return None;
    }
    let stride = m.div_ceil(512).max(1);
    let mut rows: Vec<VoigtRow> = Vec::new();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in (0..m).step_by(stride) {
        let (x, u, v) = (cols[xi][i], cols[ui][i], cols[vi][i]);
        let is_u = match (u, v) {
            (1.0, 0.0) => true,
            (0.0, 1.0) => false,
            _ => return None,
        };
        if !(x > 0.0 && x.is_finite() && y[i].is_finite()) {
            return None;
        }
        let wsq = match w {
            Some(w) => {
                if !(w[i].is_finite() && w[i] >= 0.0) {
                    return None;
                }
                w[i] * w[i]
            }
            None => 1.0,
        };
        let lnx = x.ln();
        lo = lo.min(lnx);
        hi = hi.max(lnx);
        rows.push(VoigtRow {
            lnx,
            x,
            is_u,
            y: y[i],
            wsq,
        });
    }
    let span = hi - lo;
    if !(span > 0.0 && span.is_finite()) || rows.len() < 16 {
        return None;
    }
    let taus0: Vec<f64> = init.voigt_terms.iter().map(|t| theta0[t.tau]).collect();
    let grid: Vec<f64> = (0..k)
        .map(|j| -(lo + (j as f64 + 0.5) * span / k as f64))
        .collect();
    let mut buf: Vec<[f64; MULTI_COL_MAX]> = vec![[0.0; MULTI_COL_MAX]; rows.len()];
    let mut best: Option<(f64, Vec<f64>)> = None;
    for seed in [taus0, grid] {
        if let Some((_, sse)) = voigt_profile(&rows, &seed, &mut buf) {
            if best.as_ref().is_none_or(|(bs, _)| sse < *bs) {
                best = Some((sse, seed));
            }
        }
    }
    let (mut best_sse, mut taus) = best?;
    let y_ss: f64 = rows.iter().map(|r| r.wsq * r.y * r.y).sum();
    let stop_sse = y_ss * 1e-18;
    let mut step = (span / (2.0 * k as f64)).clamp(0.05, 1.0);
    let mut evals = 0usize;
    while evals < 600 && best_sse > stop_sse && step > 1e-5 {
        let mut improved = false;
        for j in 0..k {
            for sgn in [1.0f64, -1.0] {
                if evals >= 600 {
                    break;
                }
                let mut trial = taus.clone();
                trial[j] += sgn * step;
                if !trial[j].is_finite() {
                    continue;
                }
                evals += 1;
                if let Some((_, sse)) = voigt_profile(&rows, &trial, &mut buf) {
                    if sse < best_sse {
                        taus = trial;
                        best_sse = sse;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if !improved {
            step *= 0.5;
        }
    }
    let (sol, _) = voigt_profile(&rows, &taus, &mut buf)?;
    let mut cand = theta0.to_vec();
    cand[r0_idx] = r0_sign * sol[0];
    cand[ell_idx] = ell_sign * sol[1];
    for (j, t) in init.voigt_terms.iter().enumerate() {
        cand[t.amp.0] = t.amp.1 * sol[2 + j];
        cand[t.tau] = taus[j];
    }
    if cand.iter().all(|v| v.is_finite()) {
        Some(cand)
    } else {
        None
    }
}

/// [`estimate_voigt`] for a compiled model whose detected structural
/// pattern is a Voigt sum; `None` for every other pattern (and when the
/// `struct-init` feature is off the detection never ran). This is the
/// entry bench bins use to time the estimator end-to-end (the driver
/// path itself only consumes single-column patterns).
pub fn estimate_voigt_compiled(
    c: &crate::expr::Compiled,
    theta0: &[f64],
    cols: &[Vec<f64>],
    y: &[f64],
    w: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let si = c.struct_init.as_ref()?;
    if si.kind != StructKind::Voigt {
        return None;
    }
    estimate_voigt(si, theta0, cols, y, w)
}

/// Spacing of a strictly increasing uniform grid, or `None` when the grid
/// is not uniform to ~1e-9 relative (ESPRIT precondition).
// NaN-catching by design: `!(d > 0)` must reject NaN spacings.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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
// One covariance-ESPRIT pipeline (covariance, subspace, shift solve, root filter) sharing intermediates.
#[allow(clippy::too_many_lines)]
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
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (0.2..90.5).contains(&f) {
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

/// Weighted line `z ≈ slope·t + intercept` by normal equations; `None` on
/// a degenerate (zero-variance) design.
fn weighted_line(ts: &[f64], zs: &[f64], ws: &[f64]) -> Option<(f64, f64)> {
    if ts.len() != zs.len() || ts.len() != ws.len() || ts.is_empty() {
        return None;
    }
    let (mut sw, mut st, mut sz, mut stt, mut stz) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..ts.len() {
        if !(ws[i].is_finite() && ts[i].is_finite() && zs[i].is_finite()) {
            return None;
        }
        let w = ws[i];
        sw += w;
        st += w * ts[i];
        sz += w * zs[i];
        stt += w * ts[i] * ts[i];
        stz += w * ts[i] * zs[i];
    }
    let det = sw * stt - st * st;
    if !(det > 0.0 && det.is_finite() && sw > 0.0) {
        return None;
    }
    let slope = (sw * stz - st * sz) / det;
    let intercept = (sz - slope * st) / sw;
    if slope.is_finite() && intercept.is_finite() {
        Some((slope, intercept))
    } else {
        None
    }
}

/// Stable logistic shape `1/(1+exp(−b·(x−c)))` for `b > 0`.
fn logistic_shape(x: f64, b: f64, c: f64) -> f64 {
    let w = b * (x - c);
    if w >= 0.0 {
        1.0 / (1.0 + (-w).exp())
    } else {
        let e = w.exp();
        e / (1.0 + e)
    }
}

/// Gompertz shape `exp(−b·exp(−c·x))` for `b, c > 0` (inner exponential
/// overflow saturates the shape to 0).
fn gompertz_shape(x: f64, b: f64, c: f64) -> f64 {
    let t = -c * x;
    if t > 50.0 {
        0.0
    } else {
        (-b * t.exp()).exp()
    }
}

/// Growth estimate: oriented-normalised transform least squares. End
/// medians of the sorted data give the direction and an initial
/// `(lo, hi)` range; asymptote candidates expand that range by small
/// fractions, each refined by alternating the transform fit
/// (`ln(−ln f) = ln B − C·x` for gompertz, `logit f = B·(x−C)` for
/// logistic, oriented fraction `f`) with a linear refit of
/// `y ≈ alpha + beta·shape` (new asymptotes). The best-SSE oriented fit
/// `(alpha, beta, B, C)` maps back through the detected signed
/// coefficients; an `exp(·)` logistic rate with a positive stored
/// coefficient (soil form) selects the complementary rep
/// `(A, D, B) → (−A, D+A, −B)`, the only rep its sign admits.
// One oriented refit loop: asymptote candidates alternated between transform and linear refits.
#[allow(clippy::too_many_lines)]
// The refit loop's guards and stagnation breaks are the algorithm.
#[allow(clippy::cognitive_complexity)]
// NaN-catching by design: negated `>` guards must reject NaN fit values.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn estimate_growth(
    init: &StructInit,
    theta0: &[f64],
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
) -> Option<Vec<f64>> {
    let (amp_idx, amp_coef) = init.growth_amp?;
    let (base_idx, base_sign) = init.baseline?;
    let is_gompertz = init.kind == StructKind::Gompertz;
    if !(amp_coef.is_finite()
        && amp_coef != 0.0
        && base_sign.is_finite()
        && base_sign != 0.0
        && amp_idx < theta0.len()
        && base_idx < theta0.len())
    {
        return None;
    }
    if is_gompertz {
        // Shapes form carries both b and c; the nested form carries
        // rate+centre instead. Anything else is a detection bug: bail.
        let shapes = init.growth_b.is_some() && init.growth_c.is_some();
        let nested = init.growth_rate.is_some() && init.growth_centre.is_some();
        if shapes == nested {
            return None;
        }
        if let Some((bi, bc)) = init.growth_b {
            if !(bc.is_finite() && bc != 0.0 && bi < theta0.len()) {
                return None;
            }
        }
        if let Some((ci, cc)) = init.growth_c {
            if !(cc.is_finite() && cc != 0.0 && ci < theta0.len()) {
                return None;
            }
        }
    } else {
        let rate = init.growth_rate?;
        let centre = init.growth_centre?;
        if !(init.growth_rate_coef.is_finite()
            && init.growth_rate_coef != 0.0
            && init.growth_exp_coef.is_finite()
            && init.growth_exp_coef != 0.0
            && init.growth_centre_coef.is_finite()
            && init.growth_centre_coef != 0.0
            && rate < theta0.len()
            && centre < theta0.len())
        {
            return None;
        }
    }
    let m = xs.len();
    if m < 12 {
        return None;
    }
    // Cap the transform/refit passes at 256 points (the peak
    // estimators' subsample); scoring uses the same subsample (the
    // driver loss-guards on the full data).
    let stride = m.div_ceil(256);
    let sxs: Vec<f64> = xs.iter().step_by(stride).cloned().collect();
    let sys: Vec<f64> = ys.iter().step_by(stride).cloned().collect();
    let sws: Vec<f64> = ws.iter().step_by(stride).cloned().collect();
    let ms = sxs.len();
    let end_n = (ms / 20).clamp(3, 10).min(ms);
    let y_first = median_of(sys[..end_n].to_vec())?;
    let y_last = median_of(sys[ms - end_n..].to_vec())?;
    let (lo0, hi0) = if y_first <= y_last {
        (y_first, y_last)
    } else {
        (y_last, y_first)
    };
    let range0 = hi0 - lo0;
    if !(range0 > 0.0 && range0.is_finite()) {
        return None;
    }
    let dir: f64 = if y_last >= y_first { 1.0 } else { -1.0 };
    // (alpha, beta, B_or, C_or, sub SSE); alpha+beta·shape fits y.
    let mut best: Option<(f64, f64, f64, f64, f64)> = None;
    let expansions: [(f64, f64); 8] = [
        (0.0, 0.0),
        (0.05, 0.05),
        (0.15, 0.15),
        (0.30, 0.30),
        (0.0, 0.20),
        (0.20, 0.0),
        (0.10, 0.30),
        (0.30, 0.10),
    ];
    // Scratch buffers reused across candidates/rounds (no per-round
    // allocation on the estimator path).
    let mut tx: Vec<f64> = Vec::with_capacity(ms);
    let mut tz: Vec<f64> = Vec::with_capacity(ms);
    let mut tw: Vec<f64> = Vec::with_capacity(ms);
    let mut gs: Vec<f64> = Vec::with_capacity(ms);
    for &(elo, ehi) in &expansions {
        let (mut lo, mut hi) = (lo0 - elo * range0, hi0 + ehi * range0);
        for _round in 0..3 {
            if !(hi > lo && lo.is_finite() && hi.is_finite()) {
                break;
            }
            // Oriented fraction and its transform, filtered to points
            // strictly inside (0, 1) with margin (saturated/noisy ends
            // carry no transform information). Transform residuals are
            // weighted by (dy/dz)² so the z-space fit approximates the
            // y-space (basis-refit) objective instead of amplifying the
            // saturated ends; the unweighted iteration diverges in SSE
            // on truncated sigmoids (measured), this one improves it.
            tx.clear();
            tz.clear();
            tw.clear();
            for i in 0..ms {
                let u = (sys[i] - lo) / (hi - lo);
                let f = if dir > 0.0 { u } else { 1.0 - u };
                if !(f > 1e-5 && f < 1.0 - 1e-5) {
                    continue;
                }
                let (z, dydz) = if is_gompertz {
                    let lf = f.ln();
                    ((-lf).ln(), (hi - lo) * f * (-lf))
                } else {
                    ((f / (1.0 - f)).ln(), (hi - lo) * f * (1.0 - f))
                };
                if z.is_finite() && dydz.is_finite() {
                    tx.push(sxs[i]);
                    tz.push(z);
                    tw.push(sws[i] * dydz * dydz);
                }
            }
            if tx.len() < 8 {
                break;
            }
            let (slope, intercept) = match weighted_line(&tx, &tz, &tw) {
                Some(v) => v,
                None => break,
            };
            let (b_or, c_or) = if is_gompertz {
                // z = ln B − C·x: B = exp(intercept), C = −slope.
                (intercept.exp(), -slope)
            } else {
                // z = B·(x−C0): this C is the centre, not a rate.
                if slope == 0.0 {
                    break;
                }
                (slope, -intercept / slope)
            };
            if !(b_or > 0.0 && b_or.is_finite() && c_or.is_finite()) {
                break;
            }
            if is_gompertz && !(c_or > 0.0) {
                break;
            }
            gs.clear();
            for &sx in sxs.iter().take(ms) {
                let g = if is_gompertz {
                    gompertz_shape(sx, b_or, c_or)
                } else {
                    logistic_shape(sx, b_or, c_or)
                };
                if !g.is_finite() {
                    gs.clear();
                    break;
                }
                gs.push(g);
            }
            if gs.len() != ms {
                break;
            }
            // y ≈ alpha + beta·g (slope/intercept of the line in g).
            let (beta, alpha) = match weighted_line(&gs, &sys, &sws) {
                Some(v) => v,
                None => break,
            };
            if !(beta * dir > 0.0 && alpha.is_finite()) {
                break;
            }
            let sse: f64 = (0..ms)
                .map(|i| {
                    let r = alpha + beta * gs[i] - sys[i];
                    sws[i] * r * r
                })
                .sum();
            if !sse.is_finite() {
                break;
            }
            if best.is_none_or(|(_, _, _, _, bs)| sse < bs) {
                best = Some((alpha, beta, b_or, c_or, sse));
            }
            let nlo = alpha.min(alpha + beta);
            let nhi = alpha.max(alpha + beta);
            if !(nhi > nlo) {
                break;
            }
            lo = nlo;
            hi = nhi;
        }
    }
    let (alpha, beta, b_or, c_or, _) = best?;
    let mut cand = theta0.to_vec();
    cand[amp_idx] = beta / amp_coef;
    cand[base_idx] = alpha / base_sign;
    if is_gompertz {
        if let (Some((bi, bc)), Some((ci, cc))) = (init.growth_b, init.growth_c) {
            // Shapes form: oriented (B, C) are the canonical pair.
            cand[bi] = b_or / bc;
            cand[ci] = c_or / cc;
        } else {
            // Nested centre form: K = −C, exp(s-coef·θ_s) = K/rate_coef,
            // and B = −o·exp(−K·C0) gives C0 = −ln(−B/o)/K.
            let rate_idx = init.growth_rate?;
            let centre_idx = init.growth_centre?;
            if !(init.growth_rate_coef.is_finite()
                && init.growth_rate_coef != 0.0
                && init.growth_exp_coef.is_finite()
                && init.growth_exp_coef != 0.0
                && init.growth_centre_coef.is_finite()
                && init.growth_centre_coef != 0.0
                && init.growth_outer_coef.is_finite()
                && init.growth_outer_coef != 0.0
                && rate_idx < theta0.len()
                && centre_idx < theta0.len())
            {
                return None;
            }
            let k_signed = -c_or;
            let ratio = -b_or / init.growth_outer_coef;
            if !(ratio > 0.0 && ratio.is_finite()) {
                return None;
            }
            let c0 = -ratio.ln() / k_signed;
            cand[centre_idx] = c0 / init.growth_centre_coef;
            if init.growth_rate_is_exp {
                let v = k_signed / init.growth_rate_coef;
                if !(v > 0.0 && v.is_finite()) {
                    return None;
                }
                cand[rate_idx] = v.ln() / init.growth_exp_coef;
            } else {
                cand[rate_idx] = k_signed / init.growth_rate_coef;
            }
        }
    } else {
        let rate_idx = init.growth_rate?;
        let centre_idx = init.growth_centre?;
        // Complementary-rep selection: an exp rate needs
        // exp(·) = −B_m/rate_coef > 0, i.e. B_m of sign −rate_coef.
        // A positive rate_coef (soil form) therefore takes rep1
        // (A, D, B) = (−beta, alpha+beta, −B_or); every other form
        // takes rep0 (beta, alpha, B_or).
        let (a_m, d_m, b_m) = if init.growth_rate_is_exp && init.growth_rate_coef > 0.0 {
            (-beta, alpha + beta, -b_or)
        } else {
            (beta, alpha, b_or)
        };
        cand[amp_idx] = a_m / amp_coef;
        cand[base_idx] = d_m / base_sign;
        cand[centre_idx] = c_or / init.growth_centre_coef;
        if init.growth_rate_is_exp {
            let v = -b_m / init.growth_rate_coef;
            if !(v > 0.0 && v.is_finite()) {
                return None;
            }
            cand[rate_idx] = v.ln() / init.growth_exp_coef;
        } else {
            cand[rate_idx] = -b_m / init.growth_rate_coef;
        }
    }
    if cand.iter().all(|v| v.is_finite()) {
        Some(cand)
    } else {
        None
    }
}

/// am_carrier estimate: ESPRIT carrier/sidebands, pattern-search polish on
/// `(modulation, carrier)` frequencies with linear `(P, Q, E)` solves, then
/// the coefficient map back to parameters with the `a ≥ 0`, `c ≥ 0`
/// canonical flips (model-preserving orbit moves).
// One estimate pipeline: ESPRIT read-out, pattern-search polish and coefficient map share trial state.
#[allow(clippy::too_many_lines)]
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
// One unwrap/refit iteration: phase unwrap, quadratic fit and amplitude refit share trial state.
#[allow(clippy::too_many_lines)]
// The two-direction unwrap trials and canonicalisation branches are the algorithm.
#[allow(clippy::cognitive_complexity)]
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
    for (i, slot) in dsign.iter_mut().enumerate().take(m) {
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
        *slot = if d > 0.0 {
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

/// Basis values of one peak term at `x` for effective centre `b` and
/// effective width `c`: one value, or two (gaussian then lorentzian) for a
/// sum-type pseudo-Voigt term. Returns the count written into `out`.
fn term_bases(term: &MultiPeakTerm, x: f64, b: f64, c: f64, out: &mut [f64; 2]) -> usize {
    let d = if term.centre_wrapped {
        crate::special::wrap(x - b)
    } else {
        x - b
    };
    let u = d / c;
    let gauss = (-term.gauss_alpha * u * u).exp();
    let lorentz = if term.lorentz_unnorm {
        1.0 / (d * d + c * c)
    } else {
        1.0 / (term.lorentz_const + term.lorentz_alpha * u * u)
    };
    if term.pv_mix.is_some() {
        out[0] = gauss;
        out[1] = lorentz;
        2
    } else if term.is_gauss {
        out[0] = gauss;
        1
    } else {
        out[0] = lorentz;
        1
    }
}

/// Linear columns of a multi-peak model in solve order: per term its basis
/// value(s) (two for a pseudo-Voigt sum term), then the baseline constant
/// and the affine slope (`x`) when present.
fn multi_column_count(init: &StructInit) -> usize {
    init.peaks
        .iter()
        .map(|t| usize::from(t.pv_mix.is_some()) + 1)
        .sum::<usize>()
        + usize::from(init.baseline.is_some())
        + usize::from(init.baseline_slope.is_some())
}

// Mirrors the sibling SSE helpers' (init, xs, ys, ws, buf) bundle plus trial centres/widths.
#[allow(clippy::too_many_arguments)]
fn multi_amps_sse(
    init: &StructInit,
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    buf: &mut Vec<[f64; MULTI_COL_MAX]>,
    centres: &[f64],
    widths: &[f64],
) -> Option<([f64; MULTI_COL_MAX], f64)> {
    let n = init.peaks.len();
    let k = multi_column_count(init);
    if !(1..=MULTI_PEAK_MAX).contains(&n)
        || k == 0
        || k > MULTI_COL_MAX
        || centres.len() != n
        || widths.len() != n
    {
        return None;
    }
    if buf.len() < xs.len() {
        buf.resize(xs.len(), [0.0; MULTI_COL_MAX]);
    }
    let mut gram = [[0.0f64; MULTI_COL_MAX]; MULTI_COL_MAX];
    let mut rhs = [0.0f64; MULTI_COL_MAX];
    for i in 0..xs.len() {
        let mut pos = 0usize;
        let mut vals = [0.0f64; 2];
        for j in 0..n {
            let nb = term_bases(&init.peaks[j], xs[i], centres[j], widths[j], &mut vals);
            buf[i][pos..(nb + pos)].copy_from_slice(&vals[..nb]);
            pos += nb;
        }
        if init.baseline.is_some() {
            buf[i][pos] = 1.0;
            pos += 1;
        }
        if init.baseline_slope.is_some() {
            buf[i][pos] = xs[i];
        }
        let w = ws[i];
        for r in 0..k {
            rhs[r] += w * buf[i][r] * ys[i];
            for c in 0..k {
                gram[r][c] += w * buf[i][r] * buf[i][c];
            }
        }
    }
    let sol = solve_lin::<MULTI_COL_MAX>(gram, rhs, k)?;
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

/// Joint linear-LS SSE for a subset of the peak terms (`terms`, with
/// effective centres/widths aligned to it) plus the shared background
/// columns. Used only to score candidate assignments in the greedy matcher's
/// greedy matcher, where scoring partial models (assigned terms plus one
/// candidate) is what matters — term sharing/linkage is ignored at this
/// stage and resolved afterwards by the existing free-variable
/// projection. `None` on a singular/degenerate system.
#[allow(clippy::too_many_arguments)]
fn multi_subset_sse(
    init: &StructInit,
    xs: &[f64],
    ys: &[f64],
    ws: &[f64],
    buf: &mut Vec<[f64; MULTI_COL_MAX]>,
    terms: &[usize],
    centres: &[f64],
    widths: &[f64],
) -> Option<f64> {
    if terms.is_empty() || terms.len() != centres.len() || terms.len() != widths.len() {
        return None;
    }
    let k = terms
        .iter()
        .map(|&j| usize::from(init.peaks[j].pv_mix.is_some()) + 1)
        .sum::<usize>()
        + usize::from(init.baseline.is_some())
        + usize::from(init.baseline_slope.is_some());
    if k == 0 || k > MULTI_COL_MAX {
        return None;
    }
    if buf.len() < xs.len() {
        buf.resize(xs.len(), [0.0; MULTI_COL_MAX]);
    }
    let mut gram = [[0.0f64; MULTI_COL_MAX]; MULTI_COL_MAX];
    let mut rhs = [0.0f64; MULTI_COL_MAX];
    for i in 0..xs.len() {
        let mut pos = 0usize;
        let mut vals = [0.0f64; 2];
        for (t, &j) in terms.iter().enumerate() {
            let nb = term_bases(&init.peaks[j], xs[i], centres[t], widths[t], &mut vals);
            buf[i][pos..(nb + pos)].copy_from_slice(&vals[..nb]);
            pos += nb;
        }
        if init.baseline.is_some() {
            buf[i][pos] = 1.0;
            pos += 1;
        }
        if init.baseline_slope.is_some() {
            buf[i][pos] = xs[i];
        }
        let w = ws[i];
        for r in 0..k {
            rhs[r] += w * buf[i][r] * ys[i];
            for c in 0..k {
                gram[r][c] += w * buf[i][r] * buf[i][c];
            }
        }
    }
    let sol = solve_lin::<MULTI_COL_MAX>(gram, rhs, k)?;
    let mut sse = 0.0f64;
    for i in 0..xs.len() {
        let fit = (0..k).map(|r| sol[r] * buf[i][r]).sum::<f64>();
        let r = fit - ys[i];
        sse += ws[i] * r * r;
    }
    if sse.is_finite() {
        Some(sse)
    } else {
        None
    }
}

/// Width parameter implied by a half-height crossing distance for `term`
/// (the inverse of the conversion in the single-peak estimator).
fn width_from_half_dist(term: &MultiPeakTerm, d: f64) -> f64 {
    if term.is_gauss || term.pv_mix.is_some() {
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

/// One detected peak for seeding: the parabola centre and half-height
/// distance of the original estimator, the smoothed-sample index of a
/// genuinely detected extremum (`None` for fill/grid seeds, which carry
/// no moment), whether the half-height crossing was missing (the
/// distance is then the strongest-peak fallback), and the moment seed
/// `(centre, sigma)` when computed.
#[derive(Clone, Copy)]
struct DetectedPeak {
    centre: f64,
    half_dist: f64,
    index: Option<usize>,
    half_missing: bool,
    moment: Option<(f64, f64)>,
}

/// Which seeding of a detected peak a scoring trial uses: the original
/// parabola centre + half-height width, or the moment centre (with
/// the half-height width, or its moment fallback; see
/// [`seeded_width`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeedKind {
    Old,
    MomentCentre,
}

/// `(first moment, sqrt second central moment)` of the smoothed
/// deviation from a linear endpoint background over the symmetric
/// window `[centre-half_win, centre+half_win]`: endpoint medians of up
/// to three smoothed samples anchor the background line, weights are
/// the deviation in the peak's direction clipped at zero, times
/// trapezoid sample spacings. The symmetric window (half the distance
/// to the nearest neighbouring detected peak, set by the caller) makes
/// both moments truncation-symmetric for an isolated peak; `None` on
/// fewer than three window samples, a degenerate background span, or
/// no positive weight.
fn peak_moments(
    xs: &[f64],
    ys_s: &[f64],
    ipk: usize,
    centre: f64,
    half_win: f64,
) -> Option<(f64, f64)> {
    let m = xs.len();
    if m == 0 || ipk >= m || !(half_win > 0.0 && half_win.is_finite()) {
        return None;
    }
    let lo = xs.partition_point(|&x| x < centre - half_win);
    let hi = xs.partition_point(|&x| x <= centre + half_win);
    if hi.saturating_sub(lo) < 3 || hi == 0 {
        return None;
    }
    let hi = hi - 1;
    let span = xs[hi] - xs[lo];
    if !(span > 0.0 && span.is_finite()) {
        return None;
    }
    let ylo = median_of(ys_s[lo..(lo + 3).min(hi + 1)].to_vec())?;
    let yhi = median_of(ys_s[hi.saturating_sub(2)..=hi].to_vec())?;
    let bg = |x: f64| ylo + (yhi - ylo) * (x - xs[lo]) / span;
    let dev_pk = ys_s[ipk] - bg(xs[ipk]);
    if !(dev_pk.is_finite() && dev_pk != 0.0) {
        return None;
    }
    let sgn = dev_pk.signum();
    let weight = |i: usize| -> f64 {
        let dx = if i == lo {
            xs[i + 1] - xs[i]
        } else if i == hi {
            xs[i] - xs[i - 1]
        } else {
            0.5 * (xs[i + 1] - xs[i - 1])
        };
        let w = (sgn * (ys_s[i] - bg(xs[i]))).max(0.0) * dx;
        if w.is_finite() {
            w
        } else {
            0.0
        }
    };
    let (mut sw, mut sx) = (0.0f64, 0.0f64);
    for (k, &xv) in xs[lo..=hi].iter().enumerate() {
        let w = weight(lo + k);
        sw += w;
        sx += w * xv;
    }
    if !(sw > 0.0 && sw.is_finite()) {
        return None;
    }
    let c = sx / sw;
    let mut sv = 0.0f64;
    for (k, &xv) in xs[lo..=hi].iter().enumerate() {
        let d = xv - c;
        sv += weight(lo + k) * d * d;
    }
    let var = sv / sw;
    if c.is_finite() && var.is_finite() && var >= 0.0 {
        Some((c, var.sqrt()))
    } else {
        None
    }
}

/// Seeded width parameter for `term` from a detected peak: the
/// half-height conversion [`width_from_half_dist`]. The half-height
/// width is definitionally the shared HWHM for every shape here (both
/// pseudo-Voigt components share it by construction, and a
/// lorentzian's truncated second moment is window-dominated), so the
/// moment width `sigma·sqrt(2·gauss_alpha)` (the parameter whose basis
/// `exp(−α·((x−b)/c)²)` has variance `c²/(2α)`) serves only as the
/// fallback for the moment seeding when no half-height crossing was
/// found. (A gaussian moment width floored by the half-height width
/// was measured and dropped: synthetic width error worsened from
/// 0.16 to 0.27 in max |log ratio| with no fit-level gain.)
fn seeded_width(term: &MultiPeakTerm, peak: &DetectedPeak, use_moment: bool) -> f64 {
    let old = width_from_half_dist(term, peak.half_dist);
    if !use_moment || !peak.half_missing {
        return old;
    }
    match peak.moment {
        Some((_, sigma)) => sigma * (2.0 * term.gauss_alpha).sqrt(),
        None => old,
    }
}

/// Whether the peak terms are interchangeable: swapping whole terms
/// (centre/width/amplitude/mix parameter values together) leaves the
/// model unchanged. Requires structurally identical terms (same shapes
/// and shape constants, same log-width flag, same centre offset form,
/// no offset parameters, same wrapping), pairwise distinct centre
/// indices, and widths either all distinct or all shared. Amplitude
/// signs do not break symmetry (a sign is absorbed by its own free
/// amplitude). This is exactly the XPS family structure, where every
/// term is the same shape with its own h/c/w(/r) indices.
fn multi_terms_permutation_symmetric(peaks: &[MultiPeakTerm]) -> bool {
    let Some(first) = peaks.first() else {
        return false;
    };
    let widths_all_same = peaks.iter().all(|t| t.width == first.width);
    let widths_all_distinct = peaks
        .iter()
        .enumerate()
        .all(|(i, t)| peaks[..i].iter().all(|u| u.width != t.width));
    if !widths_all_same && !widths_all_distinct {
        return false;
    }
    peaks.iter().enumerate().all(|(i, t)| {
        t.is_gauss == first.is_gauss
            && t.pv_mix.is_some() == first.pv_mix.is_some()
            && t.gauss_alpha == first.gauss_alpha
            && t.lorentz_alpha == first.lorentz_alpha
            && t.lorentz_const == first.lorentz_const
            && t.lorentz_unnorm == first.lorentz_unnorm
            && t.width_log == first.width_log
            && t.centre_offset == first.centre_offset
            && t.centre_offset_param.is_none()
            && t.centre_wrapped == first.centre_wrapped
            && peaks[..i].iter().all(|u| u.centre != t.centre)
    })
}

/// Assignment of detected peaks to model terms for more than three terms,
/// as a permutation `perm` with `perm[j]` the detected-peak index for term
/// `j` (`data_peaks` is sorted by centre). Permutation-symmetric term sets
/// take the identity (sorted-centre) assignment: permuting whole terms
/// only permutes the joint least-squares columns, so every assignment has
/// the same seeded SSE (widths convert identically under identical shape
/// constants) and sorted assignment is an exact canonical representative —
/// no factorial scoring needed. All other sets take a greedy forward
/// match: repeatedly commit the (term, detected peak) pair minimising the
/// joint linear-LS SSE of the partial model (already-committed pairs plus
/// the candidate, background columns included), followed by up to three
/// pairwise-swap refinement rounds scored by the full joint seeded SSE
/// (a partial-model greedy step can strand two similar shapes on each
/// other's peaks; a swap round sees every peak explained at once).
/// Costs at most sum_{t}(n-t)^2 partial solves (204 for n=8) plus
/// 3·(n choose 2) full solves (84 for n=8), each on the subsample;
/// sharing/linkage is resolved afterwards by the usual projection, and a
/// wrong greedy choice can only waste the estimator (the driver loss-guards
/// the candidate).
// Assignment search (sorted/greedy plus swap refinement) over one shared scoring state.
#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
fn multi_assignment_many(
    init: &StructInit,
    xs_sub: &[f64],
    ys_sub: &[f64],
    ws_sub: &[f64],
    buf: &mut Vec<[f64; MULTI_COL_MAX]>,
    data_peaks: &[(f64, f64)],
    w_lo: f64,
    range: f64,
) -> Option<Vec<usize>> {
    let n = init.peaks.len();
    if data_peaks.len() != n {
        return None;
    }
    if multi_terms_permutation_symmetric(&init.peaks) {
        return Some((0..n).collect());
    }
    // Seeded width for every (term, detected peak) pairing.
    let seeded_w: Vec<Vec<f64>> = init
        .peaks
        .iter()
        .map(|term| {
            data_peaks
                .iter()
                .map(|&(_, bd)| width_from_half_dist(term, bd).clamp(w_lo, 2.0 * range))
                .collect()
        })
        .collect();
    let mut term_done = vec![false; n];
    let mut det_done = vec![false; n];
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n);
    for _stage in 0..n {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_sse = f64::INFINITY;
        for j in 0..n {
            if term_done[j] {
                continue;
            }
            for d in 0..n {
                if det_done[d] {
                    continue;
                }
                let mut terms: Vec<usize> = pairs.iter().map(|&(pt, _)| pt).collect();
                terms.push(j);
                let mut centres: Vec<f64> = pairs.iter().map(|&(_, pd)| data_peaks[pd].0).collect();
                centres.push(data_peaks[d].0);
                let mut widths: Vec<f64> = pairs.iter().map(|&(pt, pd)| seeded_w[pt][pd]).collect();
                widths.push(seeded_w[j][d]);
                if let Some(sse) =
                    multi_subset_sse(init, xs_sub, ys_sub, ws_sub, buf, &terms, &centres, &widths)
                {
                    if sse < best_sse {
                        best_sse = sse;
                        best_pair = Some((j, d));
                    }
                }
            }
        }
        let (j, d) = best_pair?;
        pairs.push((j, d));
        term_done[j] = true;
        det_done[d] = true;
    }
    let mut perm = vec![0usize; n];
    for (j, d) in pairs {
        perm[j] = d;
    }
    // Pairwise-swap refinement on the full seeded joint model: commit the
    // best improving swap of two terms' detected peaks, up to three
    // rounds. Scoring uses per-term seeded centres/widths (sharing and
    // linkage ignored, as in the greedy stages); the projection in the
    // caller resolves those afterwards.
    let seeded_sse = |perm: &[usize], buf: &mut Vec<[f64; MULTI_COL_MAX]>| -> Option<f64> {
        let centres: Vec<f64> = perm.iter().map(|&d| data_peaks[d].0).collect();
        let widths: Vec<f64> = perm
            .iter()
            .enumerate()
            .map(|(j, &d)| seeded_w[j][d])
            .collect();
        multi_amps_sse(init, xs_sub, ys_sub, ws_sub, buf, &centres, &widths).map(|(_, s)| s)
    };
    if let Some(mut cur_sse) = seeded_sse(&perm, buf) {
        for _round in 0..3 {
            let mut best_swap: Option<(usize, usize)> = None;
            let mut best_sse = cur_sse;
            for a in 0..n {
                for b in a + 1..n {
                    let mut trial = perm.clone();
                    trial.swap(a, b);
                    if trial == perm {
                        continue;
                    }
                    if let Some(s) = seeded_sse(&trial, buf) {
                        if s < best_sse * (1.0 - 1e-7) {
                            best_sse = s;
                            best_swap = Some((a, b));
                        }
                    }
                }
            }
            match best_swap {
                Some((a, b)) => {
                    perm.swap(a, b);
                    cur_sse = best_sse;
                }
                None => break,
            }
        }
    }
    Some(perm)
}

/// One scoring-trial/pattern-search seed: `(sse, base values, offset
/// values, width values)` in free-variable order.
type MultiPeakSeed = (
    f64,
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_PEAK_MAX],
);

/// Best seeded trial in [`estimate_multi_peak`] (see [`MultiPeakSeed`]).
type MultiPeakBest = Option<MultiPeakSeed>;

/// One pattern-search outcome kept for the candidate pick:
/// `(full-data SSE, base values, offset values, widths, centres,
/// linear coefficients)`.
type MultiPeakOutcome = (
    f64,
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_PEAK_MAX],
    [f64; MULTI_COL_MAX],
);

/// Multi-peak estimate: strongest smoothed extrema under a width-based
/// minimum separation become the detected peaks (extra centres are seeded
/// beside the strongest peak when overlapping humps merge into one; for
/// more than three terms detection instead floors the separation at
/// range/(3n), drops extrema under 5% of the strongest deviation, and
/// fills missing slots by maximin grid spread with broad widths);
/// every assignment of detected peaks to model terms is scored by the
/// joint linear least squares SSE for up to three terms (this resolves
/// which detected peak is the gaussian and which the lorentzian), while
/// larger term counts use [`multi_assignment_many`]; each assignment is
/// scored under the original seeds and, when any detected peak produced
/// one, the moment seeding of [`peak_moments`] (a moment seeding
/// beating the original subsample SSE by >2% earns a second
/// pattern-search start; the lower full-data SSE outcome wins); then all
/// centres/widths are pattern-searched jointly with amplitudes/baseline
/// solved jointly at every trial (capped evaluations, subsampled points).
// One estimator: peak seeding, assignment scoring and joint pattern search share detected-peak state.
#[allow(clippy::too_many_lines)]
// Seeding, assignment and search branches are sequential phases of the one estimator.
#[allow(clippy::cognitive_complexity)]
// Mirrors the sibling estimators' (init, theta0, xs, ys, ws) bundle plus range/spacing.
#[allow(clippy::too_many_arguments)]
// NaN-catching by design: `!(width > c_min)` must reject a NaN trial width.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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
    if !(1..=MULTI_PEAK_MAX).contains(&n) {
        return None;
    }
    for term in &init.peaks {
        let gok = term.gauss_alpha.is_finite() && term.gauss_alpha > 0.0;
        let lok = term.lorentz_alpha.is_finite()
            && term.lorentz_alpha > 0.0
            && term.lorentz_const.is_finite()
            && term.lorentz_const > 0.0;
        let ok = if term.pv_mix.is_some() {
            gok && lok
        } else if term.is_gauss {
            gok
        } else {
            lok
        };
        if !ok {
            return None;
        }
    }
    // Free centre bases, offset parameters and width groups (first
    // appearance order); shared indices are searched once.
    let mut bases: Vec<usize> = Vec::new();
    let mut off_params: Vec<usize> = Vec::new();
    let mut width_groups: Vec<usize> = Vec::new();
    for term in &init.peaks {
        if !bases.contains(&term.centre) {
            bases.push(term.centre);
        }
        if let Some(q) = term.centre_offset_param {
            if !off_params.contains(&q) {
                off_params.push(q);
            }
        }
        if !width_groups.contains(&term.width) {
            width_groups.push(term.width);
        }
    }
    // `theta0` must cover every index the candidate writes.
    let idx_ok = |idx: usize| idx < theta0.len();
    if !init.peaks.iter().all(|t| {
        idx_ok(t.centre)
            && idx_ok(t.width)
            && idx_ok(t.amp.0)
            && t.centre_offset_param.is_none_or(idx_ok)
            && t.pv_mix.is_none_or(idx_ok)
    }) || !init.baseline.is_none_or(|(i, _)| idx_ok(i))
        || !init.baseline_slope.is_none_or(|(i, _)| idx_ok(i))
    {
        return None;
    }
    // Effective per-term centres/widths from free-variable state.
    let expand = |base_vals: &[f64],
                  off_vals: &[f64],
                  width_vals: &[f64],
                  centres: &mut [f64; MULTI_PEAK_MAX],
                  widths: &mut [f64; MULTI_PEAK_MAX]| {
        for (j, term) in init.peaks.iter().enumerate() {
            let mut c = base_vals[bases.iter().position(|&b| b == term.centre).unwrap()]
                + term.centre_offset;
            if let Some(q) = term.centre_offset_param {
                c += off_vals[off_params.iter().position(|&p| p == q).unwrap()];
            }
            centres[j] = c;
            widths[j] = width_vals[width_groups.iter().position(|&w| w == term.width).unwrap()];
        }
    };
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
    // For more than three terms the separation floor also spreads
    // detections across the range (range/(3n)): with redundant terms the
    // strongest humps otherwise absorb every slot as clustered shoulder
    // extrema, and near-collinear centres make the downstream fit crawl.
    let min_sep = if n <= 3 {
        (2.0 * h).max(0.5 * d_strong)
    } else {
        (2.0 * h).max(0.5 * d_strong).max(range / (3.0 * n as f64))
    };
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
    let mut data_peaks: Vec<DetectedPeak> = Vec::new();
    // Many-term detection ignores extrema under 5% of the strongest
    // deviation (noise wiggles on a flat background); missing slots are
    // grid-filled below instead. Unchanged for up to three terms.
    let dev_floor = if n > 3 { 0.05 * peak_dev.abs() } else { 0.0 };
    for &i in &cand {
        if data_peaks.len() >= n {
            break;
        }
        if (ys_s[i] - baseline0).abs() < dev_floor {
            continue;
        }
        let c = parabola_centre(xs, &ys_s, i);
        if data_peaks.iter().any(|p| (p.centre - c).abs() < min_sep) {
            continue;
        }
        let hd = half_dist_multi(xs, &ys_s, i, baseline0);
        data_peaks.push(DetectedPeak {
            centre: c,
            half_dist: hd.unwrap_or(d_strong),
            index: Some(i),
            half_missing: hd.is_none(),
            moment: None,
        });
    }
    // Fallback seeds beside the strongest peak (merged humps). The
    // three-term search keeps its original multiplier set; larger term
    // counts extend the ladder so up to seven extra centres can seed.
    let seed_mults: Vec<f64> = if n <= 3 {
        vec![0.9, -0.9, 1.8, -1.8, 2.7, -2.7, 3.6, -3.6]
    } else {
        (1..=12)
            .flat_map(|i| [0.9 * i as f64, -0.9 * i as f64])
            .collect()
    };
    while data_peaks.len() < n {
        if n > 3 {
            // Maximin grid fill over the range (the suite's own fill for
            // redundant peaks): repeatedly place the next centre at the
            // grid point farthest from every centre chosen so far, with a
            // broad half-distance so the filled basis functions overlap
            // the data instead of forming narrow spike columns.
            let mut fill: Option<(f64, f64)> = None;
            for gi in 0..=60usize {
                let gx = xs[0] + range * (0.05 + 0.9 * gi as f64 / 60.0);
                let md = data_peaks
                    .iter()
                    .map(|p| (p.centre - gx).abs())
                    .fold(f64::INFINITY, f64::min);
                if fill.is_none_or(|(bm, _)| md > bm) {
                    fill = Some((md, gx));
                }
            }
            let (_, gx) = fill?;
            let fill_d = d_strong.max(range / (2.0 * n as f64));
            data_peaks.push(DetectedPeak {
                centre: gx,
                half_dist: fill_d,
                index: None,
                half_missing: false,
                moment: None,
            });
            continue;
        }
        let mut best_seed: Option<(f64, f64)> = None;
        for &mult in &seed_mults {
            let sx = b_strong + mult * d_strong;
            if sx < xs[0] || sx > xs[m - 1] {
                continue;
            }
            if data_peaks.iter().any(|p| (p.centre - sx).abs() < min_sep) {
                continue;
            }
            let mut nearest = 0usize;
            let mut nd = f64::INFINITY;
            for (idx, &xv) in xs.iter().enumerate().take(m) {
                let dd = (xv - sx).abs();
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
        data_peaks.push(DetectedPeak {
            centre: sx,
            half_dist: d_strong,
            index: None,
            half_missing: false,
            moment: None,
        });
    }
    data_peaks.sort_by(|a, b| {
        a.centre
            .partial_cmp(&b.centre)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // Moment seeds for genuinely detected peaks only (fill/grid seeds
    // carry no extremum to integrate around): symmetric window of
    // ±half the distance to the nearest neighbouring detected centre.
    for pos in 0..data_peaks.len() {
        let Some(ipk) = data_peaks[pos].index else {
            continue;
        };
        let c = data_peaks[pos].centre;
        let wl = if pos > 0 {
            c - data_peaks[pos - 1].centre
        } else {
            c - xs[0]
        };
        let wr = if pos + 1 < data_peaks.len() {
            data_peaks[pos + 1].centre - c
        } else {
            xs[m - 1] - c
        };
        let half_win = 0.5 * wl.min(wr);
        if half_win > 0.0 {
            data_peaks[pos].moment = peak_moments(xs, &ys_s, ipk, c, half_win);
        }
    }
    // Subsample: at most 256 points as before for up to three terms; for
    // larger term counts shrink the target so a joint solve's Gram cost
    // (points x columns^2) stays in the same class.
    let sub_target = if n <= 3 {
        256
    } else {
        (256 * 8 / multi_column_count(init).max(8)).clamp(128, 256)
    };
    let stride = m.div_ceil(sub_target);
    let xs_sub: Vec<f64> = xs.iter().step_by(stride).cloned().collect();
    let ys_sub: Vec<f64> = ys.iter().step_by(stride).cloned().collect();
    let ws_sub: Vec<f64> = ws.iter().step_by(stride).cloned().collect();
    let c_min = range * 1e-6;
    let w_lo = c_min.max(h * 0.1);
    let mut buf: Vec<[f64; MULTI_COL_MAX]> = vec![[0.0; MULTI_COL_MAX]; xs_sub.len()];
    // Assignments to score through the shared projection below: every
    // permutation for up to three terms; for more terms, the single
    // sorted/greedy assignment from `multi_assignment_many` (factorial
    // permutation scoring is infeasible there).
    let perms: Vec<Vec<usize>> = if n <= 3 {
        match n {
            1 => vec![vec![0]],
            2 => vec![vec![0, 1], vec![1, 0]],
            _ => vec![
                vec![0, 1, 2],
                vec![0, 2, 1],
                vec![1, 0, 2],
                vec![1, 2, 0],
                vec![2, 0, 1],
                vec![2, 1, 0],
            ],
        }
    } else {
        // Assignment scoring keeps the original (centre, half-distance)
        // seeds; moment seedings are scored afterwards under the chosen
        // assignment (see the trial loop below).
        let old_pairs: Vec<(f64, f64)> =
            data_peaks.iter().map(|p| (p.centre, p.half_dist)).collect();
        vec![multi_assignment_many(
            init, &xs_sub, &ys_sub, &ws_sub, &mut buf, &old_pairs, w_lo, range,
        )?]
    };
    // Offset parameters have no data-peak seed: start from the given start.
    let off_seed: Vec<f64> = off_params
        .iter()
        .map(|&q| {
            let v = theta0[q];
            if v.is_finite() {
                v
            } else {
                0.0
            }
        })
        .collect();
    // Best (sse, bases, offsets, widths) per seeding family; the moment
    // family must clear the margin below to displace the original seeds.
    let mut best_old: MultiPeakBest = None;
    let mut best_mom: MultiPeakBest = None;
    // Seeding trials: the original seeds first (they win ties below),
    // then the moment seeding when any detected peak produced a
    // moment. Each trial runs the same assignment/projection scoring,
    // so the pattern search starts from the best-scoring seeding found.
    let any_moment = data_peaks.iter().any(|p| p.moment.is_some());
    let seed_kinds = [SeedKind::Old, SeedKind::MomentCentre];
    let n_kinds = if any_moment { seed_kinds.len() } else { 1 };
    let trials: Vec<(SeedKind, &Vec<usize>)> = seed_kinds[..n_kinds]
        .iter()
        .flat_map(|kind| perms.iter().map(move |perm| (*kind, perm)))
        .collect();
    for (kind, perm) in &trials {
        let mut seeded_c = [0.0f64; MULTI_PEAK_MAX];
        let mut seeded_w = [0.0f64; MULTI_PEAK_MAX];
        for j in 0..n {
            let peak = &data_peaks[perm[j]];
            seeded_c[j] = if *kind == SeedKind::Old {
                peak.centre
            } else {
                peak.moment.map_or(peak.centre, |(c, _)| c)
            };
            seeded_w[j] = seeded_width(&init.peaks[j], peak, *kind == SeedKind::MomentCentre)
                .clamp(w_lo, 2.0 * range);
        }
        // Project the seeded centres onto the free base variables. Linked
        // terms each vote for their group base (wrapped candidates first
        // brought within one turn of the group's first candidate); every
        // combination of per-group votes is scored, since averaging votes
        // from a bogus fallback seed can poison an otherwise exact seed.
        let mut group_cands: Vec<Vec<f64>> = Vec::new();
        for &bidx in &bases {
            let mut cands: Vec<f64> = Vec::new();
            for (j, term) in init.peaks.iter().enumerate() {
                if term.centre != bidx {
                    continue;
                }
                let mut cand = seeded_c[j] - term.centre_offset;
                if let Some(q) = term.centre_offset_param {
                    cand -= off_seed[off_params.iter().position(|&p| p == q).unwrap()];
                }
                if term.centre_wrapped {
                    if let Some(&first) = cands.first() {
                        cand = first + crate::special::wrap(cand - first);
                    }
                }
                cands.push(cand);
            }
            group_cands.push(cands);
        }
        let mut width_vals = [0.0f64; MULTI_PEAK_MAX];
        for (wi, &widx) in width_groups.iter().enumerate() {
            let mut cands: Vec<f64> = Vec::new();
            for (j, term) in init.peaks.iter().enumerate() {
                if term.width == widx {
                    cands.push(seeded_w[j]);
                }
            }
            width_vals[wi] = cands.iter().sum::<f64>() / cands.len() as f64;
        }
        let off_vals: [f64; MULTI_PEAK_MAX] =
            core::array::from_fn(|i| off_seed.get(i).copied().unwrap_or(0.0));
        // Odometer over the per-group candidate combinations (the product
        // of group sizes: at most 3^3 for three terms and at most 18 for
        // eight terms, since group sizes sum to the term count; singleton
        // groups have one candidate).
        let mut choice = vec![0usize; group_cands.len()];
        loop {
            let mut base_vals = [0.0f64; MULTI_PEAK_MAX];
            for (bi, cands) in group_cands.iter().enumerate() {
                base_vals[bi] = cands[choice[bi]];
            }
            let (mut centres, mut widths) = ([0.0f64; MULTI_PEAK_MAX], [0.0f64; MULTI_PEAK_MAX]);
            expand(
                &base_vals,
                &off_vals,
                &width_vals,
                &mut centres,
                &mut widths,
            );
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
                let slot = if *kind == SeedKind::Old {
                    &mut best_old
                } else {
                    &mut best_mom
                };
                if slot.is_none_or(|(bs, _, _, _)| sse < bs * (1.0 - 1e-7)) {
                    *slot = Some((sse, base_vals, off_vals, width_vals));
                }
            }
            let mut k = choice.len();
            loop {
                if k == 0 {
                    break;
                }
                k -= 1;
                choice[k] += 1;
                if choice[k] < group_cands[k].len() {
                    break;
                }
                choice[k] = 0;
                if k == 0 {
                    k = usize::MAX;
                    break;
                }
            }
            if k == usize::MAX {
                break;
            }
        }
    }
    // Pattern-search starts: a moment seeding earns a second start
    // only on a clear subsample-SSE win (2% — marginal wins do not
    // survive the pattern search's path dependence reliably, measured
    // on the XPS TSV). Both starts then run the identical capped
    // pattern search below and the outcome with the lower FULL-data
    // SSE (one joint solve each) becomes the candidate, so the
    // returned candidate is never worse on the full data than the
    // original estimator's candidate (which is exactly the
    // original-family start's outcome). When no moment seeding clears
    // the margin there is a single start and the estimator is
    // bit-identical to the pre-moment version.
    let mut starts: Vec<MultiPeakSeed> = Vec::new();
    match (best_old, best_mom) {
        (Some(old), Some(mom)) => {
            if mom.0 < 0.98 * old.0 {
                starts.push(mom);
                starts.push(old);
            } else {
                starts.push(old);
            }
        }
        (old, mom) => {
            if let Some(s) = old.or(mom) {
                starts.push(s);
            }
        }
    }
    if starts.is_empty() {
        return None;
    }
    let mut chosen: Option<MultiPeakOutcome> = None;
    for (mut best_sse, mut base_vals, mut off_vals, mut width_vals) in starts {
        let y_ss: f64 = ys_sub.iter().zip(&ws_sub).map(|(y, w)| w * y * y).sum();
        let stop_sse = y_ss * 1e-20;
        let tol = range * 1e-6;
        let (nb, no, nw) = (bases.len(), off_params.len(), width_groups.len());
        let (mut steps_b, mut steps_o, mut steps_w) = (
            [0.0f64; MULTI_PEAK_MAX],
            [0.0f64; MULTI_PEAK_MAX],
            [0.0f64; MULTI_PEAK_MAX],
        );
        for s in steps_b[..nb].iter_mut() {
            *s = 0.02 * range;
        }
        for s in steps_o[..no].iter_mut() {
            *s = 0.02 * range;
        }
        for s in steps_w[..nw].iter_mut() {
            *s = 0.02 * range;
        }
        let mut evals = 0usize;
        // Up to three terms keep the original unified sweep and 520-evaluation
        // cap bit-for-bit. More terms sweep the centre dimensions and the
        // width dimensions as separate chunks (a chunk's steps halve only on
        // that chunk's failures, so widths can settle while centres still
        // move), capped at 320 pattern evaluations (800 measured ~5 ms of
        // estimator time on the XPS k>=4 bench — a fifth of a 25 ms fit
        // budget — for no loss gain a 320 cap does not reach), plus one
        // refinement round
        // restarted at 1/8 of the initial step when it ended on the step
        // tolerance with evaluations to spare. Assignment scoring above is
        // separately bounded (204 partial solves worst case, zero for
        // permutation-symmetric sets).
        let chunked = n > 3;
        let max_evals = if chunked { 320usize } else { 520usize };
        let dim_ranges: [(usize, usize); 2] = if chunked {
            [(0, nb + no), (nb + no, nb + no + nw)]
        } else {
            [(0, nb + no + nw), (0, 0)]
        };
        let n_ranges = if chunked { 2 } else { 1 };
        let mut round = 0usize;
        loop {
            while evals < max_evals
                && best_sse > stop_sse
                && (steps_b[..nb]
                    .iter()
                    .chain(&steps_o[..no])
                    .chain(&steps_w[..nw])
                    .any(|s| *s > tol))
            {
                for &(d0, d1) in &dim_ranges[..n_ranges] {
                    if evals >= max_evals || best_sse <= stop_sse || d0 >= d1 {
                        continue;
                    }
                    let is_width_chunk = d0 >= nb + no;
                    if chunked {
                        let active = if is_width_chunk {
                            steps_w[..nw].iter().any(|s| *s > tol)
                        } else {
                            steps_b[..nb].iter().chain(&steps_o[..no]).any(|s| *s > tol)
                        };
                        if !active {
                            continue;
                        }
                    }
                    let mut improved = false;
                    for dim in d0..d1 {
                        for sgn in [1.0f64, -1.0] {
                            if evals >= max_evals {
                                break;
                            }
                            let (mut tb, mut to, mut tw) = (base_vals, off_vals, width_vals);
                            if dim < nb {
                                tb[dim] += sgn * steps_b[dim];
                            } else if dim < nb + no {
                                to[dim - nb] += sgn * steps_o[dim - nb];
                            } else {
                                tw[dim - nb - no] += sgn * steps_w[dim - nb - no];
                                if !(tw[dim - nb - no] > c_min) {
                                    continue;
                                }
                            }
                            let (mut tc, mut twd) =
                                ([0.0f64; MULTI_PEAK_MAX], [0.0f64; MULTI_PEAK_MAX]);
                            expand(&tb, &to, &tw, &mut tc, &mut twd);
                            if !tc[..n].iter().chain(&twd[..n]).all(|v| v.is_finite()) {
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
                                &twd[..n],
                            ) {
                                if ns < best_sse {
                                    base_vals = tb;
                                    off_vals = to;
                                    width_vals = tw;
                                    best_sse = ns;
                                    improved = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !improved {
                        if chunked && !is_width_chunk {
                            for s in steps_b[..nb].iter_mut() {
                                *s *= 0.5;
                            }
                            for s in steps_o[..no].iter_mut() {
                                *s *= 0.5;
                            }
                        } else if chunked {
                            for s in steps_w[..nw].iter_mut() {
                                *s *= 0.5;
                            }
                        } else {
                            for s in steps_b.iter_mut() {
                                *s *= 0.5;
                            }
                            for s in steps_o.iter_mut() {
                                *s *= 0.5;
                            }
                            for s in steps_w.iter_mut() {
                                *s *= 0.5;
                            }
                        }
                    }
                }
            }
            round += 1;
            if !chunked || round >= 2 || evals >= max_evals || best_sse <= stop_sse {
                break;
            }
            // One refinement round at finer steps.
            for s in steps_b[..nb].iter_mut() {
                *s = 0.0025 * range;
            }
            for s in steps_o[..no].iter_mut() {
                *s = 0.0025 * range;
            }
            for s in steps_w[..nw].iter_mut() {
                *s = 0.0025 * range;
            }
        }
        let (mut centres, mut widths) = ([0.0f64; MULTI_PEAK_MAX], [0.0f64; MULTI_PEAK_MAX]);
        expand(
            &base_vals,
            &off_vals,
            &width_vals,
            &mut centres,
            &mut widths,
        );
        if let Some((sol, full_sse)) =
            multi_amps_sse(init, xs, ys, ws, &mut buf, &centres[..n], &widths[..n])
        {
            if chosen.is_none_or(|(fs, ..)| full_sse < fs) {
                chosen = Some((full_sse, base_vals, off_vals, widths, centres, sol));
            }
        }
    }
    let (_, base_vals, off_vals, widths, _centres, sol) = chosen?;
    let mut cand = theta0.to_vec();
    let mut pos = 0usize;
    for (j, term) in init.peaks.iter().enumerate() {
        if let Some(mix) = term.pv_mix {
            let (eg, el) = (sol[pos], sol[pos + 1]);
            let denom = eg + el;
            if !(denom.is_finite() && denom != 0.0) {
                return None;
            }
            cand[term.amp.0] = term.amp.1 * denom;
            cand[mix] = el / denom;
            pos += 2;
        } else {
            cand[term.amp.0] = term.amp.1 * sol[pos];
            pos += 1;
        }
        cand[term.centre] = base_vals[bases.iter().position(|&b| b == term.centre).unwrap()];
        if let Some(q) = term.centre_offset_param {
            cand[q] = off_vals[off_params.iter().position(|&p| p == q).unwrap()];
        }
        cand[term.width] = if term.width_log {
            widths[j].ln()
        } else {
            widths[j]
        };
    }
    if let Some((idx, sign)) = init.baseline {
        cand[idx] = sign * sol[pos];
        pos += 1;
    }
    if let Some((idx, sign)) = init.baseline_slope {
        cand[idx] = sign * sol[pos];
    }
    // Width guard: a fitted width beyond a quarter of the data range
    // makes the term nearly collinear with the background and sends
    // the downstream LM into a flat-valley crawl (measured on panel-v4
    // XPS timed cases: every case lost to this effect — better SSE yet
    // deadline status — had a candidate width above 0.25*range, and no
    // frontier candidate did). Rejecting the candidate keeps the
    // caller's start, which the driver's loss guard would otherwise
    // replace on initial-loss evidence alone.
    if cand.iter().all(|v| v.is_finite())
        && widths[..n].iter().all(|w| *w > 0.0 && *w <= 0.25 * range)
    {
        Some(cand)
    } else {
        None
    }
}

// One single-peak search: smoothing, seeding and centre/width pattern search share trial state.
#[allow(clippy::too_many_lines)]
// Seed cases and step-halving branches are the search algorithm.
#[allow(clippy::cognitive_complexity)]
// Mirrors the sibling estimators' (init, theta0, xs, ys, ws) bundle plus range/spacing.
#[allow(clippy::too_many_arguments)]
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
    let (amps, _) = amps_sse(init, xs, ys, ws, &mut buf, b0, c0)?;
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
            // Nine peaks: over the MULTI_PEAK_MAX (8) cap.
            "a0*exp(-((x-b0)/c0)**2)+a1*exp(-((x-b1)/c1)**2)+a2*exp(-((x-b2)/c2)**2)+a3*exp(-((x-b3)/c3)**2)+a4*exp(-((x-b4)/c4)**2)+a5*exp(-((x-b5)/c5)**2)+a6*exp(-((x-b6)/c6)**2)+a7*exp(-((x-b7)/c7)**2)+a8*exp(-((x-b8)/c8)**2)",
            // Identical centre expression with mismatched widths
            // (pseudo-voigt shape with different widths): bail — only the
            // legacy same-width pseudo-voigt may share a centre.
            "a*exp(-((x-b)/c)**2)+d/(1+((x-b)/e)**2)+f",
            // Offset applied after wrap(): a different basis, bail.
            "a*exp(-0.5*((wrap(x-b)-e)/c)**2)+d*exp(-0.5*((x-b)/c)**2)+f",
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

    #[test]
    fn detects_shared_width_and_linked_const_centre() {
        // Second centre is the first plus a constant; widths share one
        // parameter. Params appear as a, m, s, d, b.
        let s = init_of("a*exp(-0.5*((x-m)/s)**2)+d*exp(-0.5*((x-m-3.141592653589793)/s)**2)+b")
            .expect("shared width, linked centre");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 2);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (1, 2));
        assert_eq!(s.peaks[0].centre_offset, 0.0);
        assert_eq!(s.peaks[0].centre_offset_param, None);
        assert!(!s.peaks[0].centre_wrapped && !s.peaks[0].width_log);
        assert_eq!((s.peaks[1].centre, s.peaks[1].width), (1, 2));
        assert!(close(s.peaks[1].centre_offset, std::f64::consts::PI));
        assert_eq!(s.peaks[1].centre_offset_param, None);
        assert_eq!(s.baseline, Some((4, 1.0)));
        assert_eq!(s.baseline_slope, None);
    }

    #[test]
    fn estimate_recovers_shared_width_linked_centre() {
        let init = init_of("a*exp(-0.5*((x-m)/s)**2)+d*exp(-0.5*((x-m-3.141592653589793)/s)**2)+b")
            .unwrap();
        // a, m, s, d, b
        let truth = [1.5, 0.30, 0.28, 1.1, 0.15];
        let x: Vec<f64> = (0..256)
            .map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * i as f64 / 255.0)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-0.5 * ((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3]
                        * (-0.5 * ((xi - truth[1] - std::f64::consts::PI) / truth[2]).powi(2)).exp()
                    + truth[4]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 5], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_and_recovers_wrapped_stringer_double_gaussian() {
        // The exact Stringer form: shared width s, antipodal centre m+pi,
        // both differences wrapped. Params appear (first-use order in the
        // string, no explicit list) as b, a1, m, s, a2.
        let pi = std::f64::consts::PI;
        let expr =
            format!("b + a1*exp(-0.5*(wrap(x-m)/s)^2) + a2*exp(-0.5*(wrap(x-m-{pi:.17e})/s)^2)");
        let s = init_of(&expr).expect("wrapped double gaussian");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 2);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (2, 3));
        assert_eq!((s.peaks[1].centre, s.peaks[1].width), (2, 3));
        assert!(s.peaks[0].centre_wrapped && s.peaks[1].centre_wrapped);
        assert!(close(s.peaks[1].centre_offset, pi));
        assert_eq!(s.baseline, Some((0, 1.0)));
        // b, a1, m, s, a2
        let truth = [0.2, 2.0, 1.0, 0.4, 1.1];
        let x: Vec<f64> = (0..256).map(|i| 2.0 * pi * i as f64 / 255.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0]
                    + truth[1]
                        * (-0.5 * (crate::special::wrap(xi - truth[2]) / truth[3]).powi(2)).exp()
                    + truth[4]
                        * (-0.5 * (crate::special::wrap(xi - truth[2] - pi) / truth[3]).powi(2))
                            .exp()
            })
            .collect();
        let cand = estimate(&s, &[0.0; 5], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_and_recovers_param_linked_centre() {
        // centre2 = centre1 + θ_e (parenthesised centre-sum form).
        // Params appear as a, m, s, d, e, b.
        let s = init_of("a*exp(-0.5*((x-m)/s)**2)+d*exp(-0.5*((x-(m+e))/s)**2)+b")
            .expect("param-linked centre");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks[1].centre, 1);
        assert_eq!(s.peaks[1].centre_offset_param, Some(4));
        assert_eq!((s.peaks[0].width, s.peaks[1].width), (2, 2));
        // a, m, s, d, e, b
        let truth = [1.5, 0.30, 0.075, 1.2, 0.38, 0.15];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-0.5 * ((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3] * (-0.5 * ((xi - truth[1] - truth[4]) / truth[2]).powi(2)).exp()
                    + truth[5]
            })
            .collect();
        let theta0 = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0];
        let cand = estimate(&s, &theta0, &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_and_recovers_xps_gaussian_affine_logwidth() {
        // bench/suites/xps_spectra.py equation() gaussian form: affine
        // background, log-widths. Params appear as b, slope, h0, c0, w0,
        // h1, c1, w1.
        let s = init_of(
            "b + slope*x + h0*exp(-log(2)*((x-c0)/exp(w0))**2) + h1*exp(-log(2)*((x-c1)/exp(w1))**2)",
        )
        .expect("xps gaussian");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.baseline, Some((0, 1.0)));
        assert_eq!(s.baseline_slope, Some((1, 1.0)));
        assert_eq!(s.peaks.len(), 2);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (3, 4));
        assert_eq!((s.peaks[1].centre, s.peaks[1].width), (6, 7));
        assert!(s.peaks[0].width_log && s.peaks[1].width_log);
        assert!(close(s.peaks[0].gauss_alpha, std::f64::consts::LN_2));
        // b, slope, h0, c0, w0, h1, c1, w1
        let truth = [0.1, 0.05, 1.5, -0.4, 0.12f64.ln(), 1.2, 0.45, 0.15f64.ln()];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0]
                    + truth[1] * xi
                    + truth[2]
                        * (-std::f64::consts::LN_2 * ((xi - truth[3]) / truth[4].exp()).powi(2))
                            .exp()
                    + truth[5]
                        * (-std::f64::consts::LN_2 * ((xi - truth[6]) / truth[7].exp()).powi(2))
                            .exp()
            })
            .collect();
        let cand = estimate(&s, &[0.0; 8], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn peak_moments_recovers_gaussian_centre_and_sigma() {
        // Symmetric-window moments of a lone gaussian over a sloped
        // background: centre at the true centre, sigma at
        // HWHM/sqrt(2 ln 2) up to truncation (window at ~6 sigma here).
        let x: Vec<f64> = (0..401).map(|i| -1.0 + 2.0 * i as f64 / 400.0).collect();
        let (b, hwhm) = (0.13f64, 0.09f64);
        let ys: Vec<f64> = x
            .iter()
            .map(|&xi| {
                2.0 + 0.7 * xi + 3.0 * (-std::f64::consts::LN_2 * ((xi - b) / hwhm).powi(2)).exp()
            })
            .collect();
        let mut ys_s = ys.clone();
        for i in 1..ys.len() - 1 {
            ys_s[i] = 0.25 * (ys[i - 1] + 2.0 * ys[i] + ys[i + 1]);
        }
        let ipk = (0..x.len())
            .max_by(|&i, &j| ys_s[i].partial_cmp(&ys_s[j]).unwrap())
            .unwrap();
        let (c, sigma) = peak_moments(&x, &ys_s, ipk, x[ipk], 0.45).expect("moments");
        assert!((c - b).abs() < 0.01, "centre {c} vs {b}");
        let want = hwhm / (2.0 * std::f64::consts::LN_2).sqrt();
        assert!(
            (sigma - want).abs() < 0.15 * want,
            "sigma {sigma} vs {want}"
        );
        // Degenerate windows bail instead of seeding nonsense.
        assert!(peak_moments(&x, &ys_s, ipk, x[ipk], 0.0).is_none());
        assert!(peak_moments(&x, &ys_s, ipk, x[ipk], 1e-9).is_none());
    }

    #[test]
    fn estimate_recovers_noisy_overlapping_xps_gaussians() {
        // Deterministic wiggle noise (2% of height) on an overlapping
        // pair: the moment-seeded trials must not displace recovery.
        let s = init_of(
            "b + slope*x + h0*exp(-log(2)*((x-c0)/exp(w0))**2) + h1*exp(-log(2)*((x-c1)/exp(w1))**2)",
        )
        .expect("xps gaussian");
        // b, slope, h0, c0, w0, h1, c1, w1
        let truth = [
            0.1,
            0.05,
            1.5,
            -0.30,
            0.10f64.ln(),
            1.2,
            -0.05,
            0.13f64.ln(),
        ];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                truth[0]
                    + truth[1] * xi
                    + truth[2]
                        * (-std::f64::consts::LN_2 * ((xi - truth[3]) / truth[4].exp()).powi(2))
                            .exp()
                    + truth[5]
                        * (-std::f64::consts::LN_2 * ((xi - truth[6]) / truth[7].exp()).powi(2))
                            .exp()
                    + 0.03 * (12.9898 * (i as f64 + 1.0)).sin()
            })
            .collect();
        let cand = estimate(&s, &[0.0; 8], &x, &y, None).expect("estimate");
        for (idx, tol) in [(3usize, 0.03f64), (6, 0.03)] {
            assert!(
                (cand[idx] - truth[idx]).abs() < tol,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
        for idx in [4usize, 7] {
            assert!(
                (cand[idx] - truth[idx]).abs() < 0.3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_xps_sympy_normalised_forms_and_recovers() {
        // The gate workload's SymPy-normalised XPS spellings: width as a
        // multiplicative exp(-2*w) factor, centre diff as (-c + x).
        let g = init_of("b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + slope*x")
            .expect("sympy gaussian");
        assert_eq!(g.kind, StructKind::MultiPeak);
        assert_eq!(g.peaks.len(), 1);
        assert_eq!((g.peaks[0].centre, g.peaks[0].width), (2, 3));
        assert!(g.peaks[0].width_log && g.peaks[0].is_gauss);
        assert!(close(g.peaks[0].gauss_alpha, std::f64::consts::LN_2));

        let l =
            init_of("b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + slope*x").expect("sympy lorentzian");
        assert_eq!(l.kind, StructKind::MultiPeak);
        assert!(l.peaks[0].width_log && !l.peaks[0].is_gauss);
        assert!(close(l.peaks[0].lorentz_alpha, 1.0) && close(l.peaks[0].lorentz_const, 1.0));

        let pv = init_of(
            "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + slope*x",
        )
        .expect("sympy pseudo-voigt");
        assert_eq!(pv.kind, StructKind::MultiPeak);
        assert_eq!(pv.peaks.len(), 1);
        assert_eq!(pv.peaks[0].pv_mix, Some(2));
        assert!(pv.peaks[0].width_log);

        // Recovery through the estimator on the sympy gaussian form.
        // b, h0, c0, w0, slope (appearance order in the sympy string)
        let truth = [0.1, 1.4, -0.2, 0.12f64.ln(), 0.04];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0]
                    + truth[4] * xi
                    + truth[1]
                        * (-std::f64::consts::LN_2 * ((xi - truth[2]) / truth[3].exp()).powi(2))
                            .exp()
            })
            .collect();
        let cand = estimate(&g, &[0.0; 5], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
        // The exp(-3*w) factor is not the log-width spelling: no match.
        assert!(init_of("b + h0*exp(-(-c0 + x)**2*exp(-3*w0)*log(2)) + slope*x").is_none());
    }

    #[test]
    fn detects_and_recovers_xps_lorentzian_affine_logwidth() {
        // equation() lorentzian form at k=1. Params appear as b, slope,
        // h0, c0, w0.
        let s = init_of("b + slope*x + h0*1/(1+((x-c0)/exp(w0))**2)").expect("xps lorentzian");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 1);
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (3, 4));
        assert!(s.peaks[0].width_log && !s.peaks[0].is_gauss);
        assert_eq!(s.baseline_slope, Some((1, 1.0)));
        // b, slope, h0, c0, w0
        let truth = [0.1, 0.04, 1.4, 0.2, 0.13f64.ln()];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let z = (xi - truth[3]) / truth[4].exp();
                truth[0] + truth[1] * xi + truth[2] / (1.0 + z * z)
            })
            .collect();
        let cand = estimate(&s, &[0.0; 5], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_and_recovers_xps_pseudo_voigt_sum_single_peak() {
        // equation() pseudo_voigt form at k=1: h*(r*L + (1-r)*G) sharing
        // centre/width. Params appear as b, slope, h0, r0, c0, w0.
        let s = init_of(
            "b + slope*x + h0*(r0*(1/(1+((x-c0)/exp(w0))**2))+(1-r0)*exp(-log(2)*((x-c0)/exp(w0))**2))",
        )
        .expect("xps pseudo-voigt");
        assert_eq!(s.kind, StructKind::MultiPeak);
        assert_eq!(s.peaks.len(), 1);
        assert_eq!(s.peaks[0].amp, (2, 1.0));
        assert_eq!(s.peaks[0].pv_mix, Some(3));
        assert_eq!((s.peaks[0].centre, s.peaks[0].width), (4, 5));
        assert!(s.peaks[0].width_log);
        assert!(close(s.peaks[0].gauss_alpha, std::f64::consts::LN_2));
        assert!(close(s.peaks[0].lorentz_alpha, 1.0) && close(s.peaks[0].lorentz_const, 1.0));
        // b, slope, h0, r0, c0, w0
        let truth = [0.1, 0.05, 1.5, 0.35, -0.1, 0.14f64.ln()];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let z = (xi - truth[4]) / truth[5].exp();
                truth[0]
                    + truth[1] * xi
                    + truth[2]
                        * (truth[3] / (1.0 + z * z)
                            + (1.0 - truth[3]) * (-std::f64::consts::LN_2 * z * z).exp())
            })
            .collect();
        let cand = estimate(&s, &[0.0; 6], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_xps_four_six_eight_peak_forms() {
        // bench/suites/xps_spectra.py equation() at k in {4,6,8}: gaussian
        // and sum-type pseudo-voigt, both permutation-symmetric families.
        for k in [4usize, 6, 8] {
            let mut expr = "b + slope*x".to_string();
            for j in 0..k {
                expr.push_str(&format!(" + h{j}*exp(-log(2)*((x-c{j})/exp(w{j}))**2)"));
            }
            let s = init_of(&expr).expect("xps gaussian k>=4");
            assert_eq!(s.kind, StructKind::MultiPeak, "{expr}");
            assert_eq!(s.peaks.len(), k, "{expr}");
            assert_eq!(s.baseline, Some((0, 1.0)));
            assert_eq!(s.baseline_slope, Some((1, 1.0)));
            for (j, t) in s.peaks.iter().enumerate() {
                assert_eq!(
                    (t.amp.0, t.centre, t.width),
                    (2 + 3 * j, 3 + 3 * j, 4 + 3 * j)
                );
                assert!(t.is_gauss && t.width_log && t.pv_mix.is_none());
                assert_eq!(t.centre_offset_param, None);
            }
            assert!(multi_terms_permutation_symmetric(&s.peaks), "{expr}");

            let mut expr = "b + slope*x".to_string();
            for j in 0..k {
                let z = format!("((x-c{j})/exp(w{j}))");
                expr.push_str(&format!(
                    " + h{j}*(r{j}*(1/(1+{z}**2))+(1-r{j})*exp(-log(2)*{z}**2))"
                ));
            }
            let s = init_of(&expr).expect("xps pseudo-voigt k>=4");
            assert_eq!(s.kind, StructKind::MultiPeak, "{expr}");
            assert_eq!(s.peaks.len(), k, "{expr}");
            for (j, t) in s.peaks.iter().enumerate() {
                assert_eq!(t.amp.0, 2 + 4 * j);
                assert_eq!(t.pv_mix, Some(3 + 4 * j));
                assert_eq!((t.centre, t.width), (4 + 4 * j, 5 + 4 * j));
                assert!(t.width_log);
            }
            assert!(multi_terms_permutation_symmetric(&s.peaks), "{expr}");
        }
    }

    #[test]
    fn estimate_recovers_xps_gaussian_k4() {
        // Permutation-symmetric sorted assignment path (k=4).
        let k = 4usize;
        let mut expr = "b + slope*x".to_string();
        for j in 0..k {
            expr.push_str(&format!(" + h{j}*exp(-log(2)*((x-c{j})/exp(w{j}))**2)"));
        }
        let s = init_of(&expr).expect("xps gaussian k=4");
        // b, slope, then (h, c, w) per peak.
        let centres: [f64; 4] = [-0.60, -0.20, 0.15, 0.55];
        let heights: [f64; 4] = [1.5, 1.1, 1.4, 0.9];
        let hwhms: [f64; 4] = [0.09, 0.07, 0.10, 0.06];
        let mut truth = vec![0.10, 0.05];
        for j in 0..k {
            truth.extend([heights[j], centres[j], hwhms[j].ln()]);
        }
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mut v = truth[0] + truth[1] * xi;
                for j in 0..k {
                    let z = (xi - centres[j]) / hwhms[j];
                    v += heights[j] * (-std::f64::consts::LN_2 * z * z).exp();
                }
                v
            })
            .collect();
        let cand = estimate(&s, &vec![0.0; truth.len()], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(&truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_xps_gaussian_k8() {
        // Eight-term symmetric path: array sizes and chunked search.
        let k = 8usize;
        let mut expr = "b + slope*x".to_string();
        for j in 0..k {
            expr.push_str(&format!(" + h{j}*exp(-log(2)*((x-c{j})/exp(w{j}))**2)"));
        }
        let s = init_of(&expr).expect("xps gaussian k=8");
        let mut truth = vec![0.08, -0.04];
        let mut centres = Vec::new();
        let mut heights = Vec::new();
        let mut hwhms = Vec::new();
        for j in 0..k {
            let c = -0.84 + 0.24 * j as f64;
            let hh = 0.9 + 0.08 * (j % 3) as f64;
            let hw: f64 = if j % 2 == 0 { 0.06 } else { 0.08 };
            centres.push(c);
            heights.push(hh);
            hwhms.push(hw);
            truth.extend([hh, c, hw.ln()]);
        }
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mut v = truth[0] + truth[1] * xi;
                for j in 0..k {
                    let z = (xi - centres[j]) / hwhms[j];
                    v += heights[j] * (-std::f64::consts::LN_2 * z * z).exp();
                }
                v
            })
            .collect();
        let cand = estimate(&s, &vec![0.0; truth.len()], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(&truth) {
            assert!(
                (got - want).abs() < 1e-2,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_a_mixed_four_peak_greedy_assignment() {
        // Non-symmetric four-term set (mixed shapes/alphas, one
        // unnormalised lorentzian): greedy forward assignment must put
        // each shape on its own peak. Params: a,b,c, d,e,f, g,h,i,
        // j,k,l, m.
        let init = init_of(
            "a*exp(-((x-b)/c)**2) + d/(1+((x-e)/f)**2) + g*exp(-0.5*((x-h)/i)**2) + j/((x-k)**2+l**2) + m",
        )
        .unwrap();
        assert_eq!(init.kind, StructKind::MultiPeak);
        assert_eq!(init.peaks.len(), 4);
        assert!(!multi_terms_permutation_symmetric(&init.peaks));
        let truth = [
            1.4, -0.55, 0.07, // gauss a,b,c
            1.2, 0.55, 0.08, // lorentz norm d,e,f
            1.0, -0.15, 0.09, // gauss a=0.5 g,h,i
            0.0064, 0.20, 0.08, // lorentz unnorm j,k,l (height 1 at centre)
            0.12, // baseline m
        ];
        let x: Vec<f64> = (0..201).map(|i| -1.0 + 2.0 * i as f64 / 200.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0] * (-((xi - truth[1]) / truth[2]).powi(2)).exp()
                    + truth[3] / (1.0 + ((xi - truth[4]) / truth[5]).powi(2))
                    + truth[6] * (-0.5 * ((xi - truth[7]) / truth[8]).powi(2)).exp()
                    + truth[9] / ((xi - truth[10]).powi(2) + truth[11].powi(2))
                    + truth[12]
            })
            .collect();
        let cand = estimate(&init, &[0.0; 13], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 5e-3,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn detects_gate_gompertz_shapes_form() {
        // bench/suites/shapes.py gompertz form.
        let s = init_of("a*exp(-b*exp(-c*x))+d").expect("gompertz");
        assert_eq!(s.kind, StructKind::Gompertz);
        assert_eq!(s.var, 0);
        assert_eq!(s.growth_amp, Some((0, 1.0)));
        assert_eq!(s.growth_b, Some((1, 1.0)));
        assert_eq!(s.growth_c, Some((2, 1.0)));
        assert_eq!(s.baseline, Some((3, 1.0)));
        assert_eq!(s.growth_rate, None);
        assert_eq!(s.growth_centre, None);
    }

    #[test]
    fn detects_ecoli_growth_forms() {
        // bench/suites/ecoli_growth.py EQUATIONS. Params appear (first-use
        // order) as b, a, s, c.
        let s = init_of("b + a*exp(-exp(-exp(s)*(x-c)))").expect("ecoli gompertz");
        assert_eq!(s.kind, StructKind::Gompertz);
        assert_eq!(s.baseline, Some((0, 1.0)));
        assert_eq!(s.growth_amp, Some((1, 1.0)));
        assert_eq!(s.growth_rate, Some(2));
        assert!(s.growth_rate_is_exp);
        assert!(close(s.growth_rate_coef, -1.0));
        assert!(close(s.growth_exp_coef, 1.0));
        assert_eq!(s.growth_centre, Some(3));
        assert!(close(s.growth_centre_coef, 1.0));
        assert!(close(s.growth_outer_coef, -1.0));
        assert_eq!(s.growth_b, None);

        let s = init_of("b + a/(1 + exp(-exp(s)*(x-c)))").expect("ecoli logistic");
        assert_eq!(s.kind, StructKind::Logistic);
        assert_eq!(s.baseline, Some((0, 1.0)));
        assert_eq!(s.growth_amp, Some((1, 1.0)));
        assert_eq!(s.growth_rate, Some(2));
        assert!(s.growth_rate_is_exp);
        assert!(close(s.growth_rate_coef, -1.0));
        assert_eq!(s.growth_centre, Some(3));
        assert!(close(s.growth_centre_coef, 1.0));
    }

    #[test]
    fn detects_gate_sigmoid_logistic_form() {
        // bench/gate/workload.py synthetic sigmoid form.
        let s = init_of("a/(1+exp(-b*(x-c))) + d").expect("logistic");
        assert_eq!(s.kind, StructKind::Logistic);
        assert_eq!(s.growth_amp, Some((0, 1.0)));
        assert_eq!(s.growth_rate, Some(1));
        assert!(!s.growth_rate_is_exp);
        assert!(close(s.growth_rate_coef, -1.0));
        assert_eq!(s.growth_centre, Some(2));
        assert!(close(s.growth_centre_coef, 1.0));
        assert_eq!(s.baseline, Some((3, 1.0)));
    }

    #[test]
    fn detects_growth_param_sign_variants() {
        // Every sign flipped: -a*exp(b*exp(c*x))-d. Canonical
        // coefficients absorb the flips (B = -b*theta_b, C = -c*theta_c).
        let s = init_of("-a*exp(b*exp(c*x))-d").expect("sign-flipped gompertz");
        assert_eq!(s.kind, StructKind::Gompertz);
        assert_eq!(s.growth_amp, Some((0, -1.0)));
        assert_eq!(s.growth_b, Some((1, -1.0)));
        assert_eq!(s.growth_c, Some((2, -1.0)));
        assert_eq!(s.baseline, Some((3, -1.0)));
        // Logistic exponent b*(c-x) is the same affine factor as -b*(x-c).
        let s = init_of("a/(1+exp(b*(c-x)))+d").expect("flipped logistic");
        assert_eq!(s.kind, StructKind::Logistic);
        assert!(close(s.growth_rate_coef, -1.0), "{}", s.growth_rate_coef);
        assert_eq!(s.growth_centre, Some(2));
        // Soil-retention logistic: positive exp-rate coefficient.
        // Params appear as r, a, s, c.
        let s = init_of("r + a/(1 + exp(log(10)*exp(s)*(x-c)))").expect("soil logistic");
        assert_eq!(s.kind, StructKind::Logistic);
        assert_eq!(s.baseline, Some((0, 1.0)));
        assert_eq!(s.growth_amp, Some((1, 1.0)));
        assert_eq!(s.growth_rate, Some(2));
        assert!(s.growth_rate_is_exp);
        assert!(
            close(s.growth_rate_coef, std::f64::consts::LN_10),
            "{}",
            s.growth_rate_coef
        );
        assert_eq!(s.growth_centre, Some(3));
        // Nested gompertz with a bare (non-exp) inner rate.
        let s = init_of("b + a*exp(-exp(-k*(x-c)))").expect("nested bare-rate gompertz");
        assert_eq!(s.kind, StructKind::Gompertz);
        assert_eq!(s.growth_rate, Some(2));
        assert!(!s.growth_rate_is_exp);
        assert!(close(s.growth_rate_coef, -1.0));
        assert_eq!(s.growth_centre, Some(3));
    }

    #[test]
    fn rejects_growth_nonmatches() {
        for expr in [
            // No baseline: the asymptote pair is underdetermined here, bail.
            "a*exp(-b*exp(-c*x))",
            "a/(1+exp(-b*(x-c)))",
            // Extra top-level terms.
            "a*exp(-b*exp(-c*x))+d+e",
            "a*exp(-b*exp(-c*x))+d*x",
            // Reused amplitude/rate index.
            "a*exp(-a*exp(-c*x))+d",
            "a/(1+exp(-a*(x-c)))+d",
            // Denominator constant is not exactly 1.
            "a/(2+exp(-b*(x-c)))+d",
            // Expanded exponent (not a factored affine form): bail.
            "a/(1+exp(-b*x+c))+d",
            // Nested gompertz with a positive outer coefficient: the
            // oriented rep is unattainable, bail.
            "b + a*exp(exp(-exp(s)*(x-c)))",
            // Inner gompertz argument is not a bare rate times x.
            "a*exp(-b*exp(-c*x-d))+e",
        ] {
            assert!(init_of(expr).is_none(), "should reject {expr}");
        }
    }

    #[test]
    fn estimate_recovers_a_gompertz() {
        // shapes.py gompertz centre (2, 5, 4, 0.1).
        let init = init_of("a*exp(-b*exp(-c*x))+d").unwrap();
        let truth = [2.0, 5.0, 4.0, 0.1];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (-truth[1] * (-truth[2] * xi).exp()).exp() + truth[3])
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        // Start accuracy: the shapes window truncates the sigmoid at
        // ~91% of its range, so the extrapolated asymptotes carry the
        // error (the driver test below polishes to the exact truth).
        for ((got, want), tol) in cand.iter().zip(truth).zip([0.15, 0.75, 0.55, 0.02]) {
            assert!((got - want).abs() < tol, "cand {cand:?} vs truth {truth:?}");
        }
    }

    #[test]
    fn estimate_recovers_a_decreasing_gompertz() {
        let init = init_of("a*exp(-b*exp(-c*x))+d").unwrap();
        let truth = [-2.0, 5.0, 4.0, 2.1];
        let x: Vec<f64> = (0..128).map(|i| 0.01 + 0.99 * i as f64 / 127.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] * (-truth[1] * (-truth[2] * xi).exp()).exp() + truth[3])
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        for ((got, want), tol) in cand.iter().zip(truth).zip([0.15, 0.75, 0.55, 0.02]) {
            assert!((got - want).abs() < tol, "cand {cand:?} vs truth {truth:?}");
        }
    }

    #[test]
    fn estimate_recovers_ecoli_gompertz() {
        // Params appear as b, a, s, c; s = ln(k).
        let init = init_of("b + a*exp(-exp(-exp(s)*(x-c)))").unwrap();
        let truth = [0.08, 0.85, 0.55f64.ln(), 4.2];
        let x: Vec<f64> = (0..161).map(|i| 12.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] + truth[1] * (-((-truth[2].exp()) * (xi - truth[3])).exp()).exp())
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 2e-2,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_a_logistic() {
        let init = init_of("a/(1+exp(-b*(x-c))) + d").unwrap();
        let truth = [1.6, 1.3, 0.9, 0.15];
        let x: Vec<f64> = (0..161).map(|i| 2.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] / (1.0 + (-truth[1] * (xi - truth[2])).exp()) + truth[3])
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        // Truncated window (24%-80% of the range): start accuracy only.
        for ((got, want), tol) in cand.iter().zip(truth).zip([0.25, 0.25, 0.1, 0.15]) {
            assert!((got - want).abs() < tol, "cand {cand:?} vs truth {truth:?}");
        }
    }

    #[test]
    fn estimate_recovers_ecoli_logistic() {
        // Params appear as b, a, s, c; s = ln(k).
        let init = init_of("b + a/(1 + exp(-exp(s)*(x-c)))").unwrap();
        let truth = [0.06, 0.9, 0.8f64.ln(), 5.0];
        let x: Vec<f64> = (0..161).map(|i| 12.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| truth[0] + truth[1] / (1.0 + (-truth[2].exp() * (xi - truth[3])).exp()))
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 3e-2,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    #[test]
    fn estimate_recovers_soil_logistic_decreasing() {
        // Positive exp-rate coefficient: the estimator must select the
        // complementary rep and still land on the original parameters.
        // Params appear as r, a, s, c; s = ln(k).
        let init = init_of("r + a/(1 + exp(log(10)*exp(s)*(x-c)))").unwrap();
        let truth = [0.2, 1.0, 0.5f64.ln(), 0.5];
        let x: Vec<f64> = (0..161).map(|i| -1.0 + 3.0 * i as f64 / 160.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                truth[0]
                    + truth[1]
                        / (1.0 + (std::f64::consts::LN_10 * truth[2].exp() * (xi - truth[3])).exp())
            })
            .collect();
        let cand = estimate(&init, &[0.0; 4], &x, &y, None).expect("estimate");
        for (got, want) in cand.iter().zip(truth) {
            assert!(
                (got - want).abs() < 0.12,
                "cand {cand:?} vs truth {truth:?}"
            );
        }
    }

    fn init_of3(expr: &str) -> Option<StructInit> {
        let vars = vec!["x".to_string(), "u".to_string(), "v".to_string()];
        compile(expr, &vars, None).unwrap().struct_init
    }

    #[test]
    fn detects_voigt_exported_forms() {
        // bench/fitter/export.py printed form of impedance.py's free model
        // at k=1. Params in first-use order: a0, t0, ell, r0.
        let s = init_of3("a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + ell*v*x + r0*u")
            .expect("voigt k=1");
        assert_eq!(s.kind, StructKind::Voigt);
        assert_eq!((s.var, s.voigt_u, s.voigt_v), (0, 1, 2));
        assert_eq!(s.voigt_r0, Some((3, 1.0)));
        assert_eq!(s.voigt_ell, Some((2, 1.0)));
        assert_eq!(s.voigt_terms.len(), 1);
        assert_eq!(s.voigt_terms[0].amp, (0, 1.0));
        assert_eq!(s.voigt_terms[0].tau, 1);
        // k=2 with terms in the suite's parameter order.
        let params: Vec<String> = ["r0", "ell", "a0", "a1", "t0", "t1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let vars = vec!["x".to_string(), "u".to_string(), "v".to_string()];
        let c = compile(
            "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + a1*(u - v*x*exp(t1))/(x**2*exp(2*t1) + 1) + ell*v*x + r0*u",
            &vars,
            Some(&params),
        )
        .unwrap();
        let s = c.struct_init.expect("voigt k=2");
        assert_eq!(s.kind, StructKind::Voigt);
        assert_eq!(s.voigt_terms.len(), 2);
        assert_eq!((s.voigt_terms[0].amp.0, s.voigt_terms[0].tau), (2, 4));
        assert_eq!((s.voigt_terms[1].amp.0, s.voigt_terms[1].tau), (3, 5));
        assert_eq!(s.voigt_r0, Some((0, 1.0)));
        assert_eq!(s.voigt_ell, Some((1, 1.0)));
        // (x*exp(t))**2 denominator spelling.
        let s = init_of3("a0*(u - v*x*exp(t0))/(1+(x*exp(t0))**2) + ell*v*x + r0*u")
            .expect("voigt squared spelling");
        assert_eq!(s.kind, StructKind::Voigt);
    }

    #[test]
    fn rejects_voigt_nonmatches() {
        for expr in [
            // Fixed-time form: constant relaxation rates, no tau parameter.
            "a0*(u - 707.1067811865473*v*x)/(499999.99999999965*x**2 + 1) + ell*v*x + r0*u",
            // Numerator sign flipped: (u + v*q) is a different basis.
            "a0*(u + v*x*exp(t0))/(x**2*exp(2*t0) + 1) + ell*v*x + r0*u",
            // Denominator constant is not exactly 1.
            "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 2) + ell*v*x + r0*u",
            // Denominator exponent not 2*t.
            "a0*(u - v*x*exp(t0))/(x**2*exp(t0) + 1) + ell*v*x + r0*u",
            // Missing inductive term.
            "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + r0*u",
            // Amplitude reuses the tau index.
            "t0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + ell*v*x + r0*u",
            // Parallel-RLC circuit form (single expanded fraction).
            "(u*exp(r) + v*(x*(-x**2*exp(c + l) + 1)*exp(l) - x*exp(r)*exp(c + r)))/(x**2*exp(2*c + 2*r) + (-x**2*exp(c + l) + 1)**2)",
        ] {
            assert!(init_of3(expr).is_none(), "should reject {expr}");
        }
    }

    #[test]
    fn estimate_recovers_a_voigt_sum() {
        // Stacked Debye data: 72 log-spaced frequencies in (e^-13, 1],
        // real block then imaginary block (the suite's layout).
        // Params (suite order): r0, ell, a0, a1, t0, t1.
        let init = {
            let params: Vec<String> = ["r0", "ell", "a0", "a1", "t0", "t1"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let vars = vec!["x".to_string(), "u".to_string(), "v".to_string()];
            compile(
                "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + a1*(u - v*x*exp(t1))/(x**2*exp(2*t1) + 1) + ell*v*x + r0*u",
                &vars,
                Some(&params),
            )
            .unwrap()
            .struct_init
            .expect("voigt")
        };
        let truth = [0.04, 0.03, 0.010, 0.006, 4.0, 9.0];
        let n = 72usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| (-13.0 + 13.0 * i as f64 / (n - 1) as f64).exp())
            .collect();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(), Vec::new(), Vec::new()];
        let mut y: Vec<f64> = Vec::new();
        for (side, ui, vi) in [(0usize, 1.0, 0.0), (1usize, 0.0, 1.0)] {
            for &x in &xs {
                let mut v = if side == 0 { truth[0] } else { truth[1] * x };
                for j in 0..2 {
                    let q = x * truth[4 + j].exp();
                    v += truth[2 + j] * (ui - vi * q) / (1.0 + q * q);
                }
                cols[0].push(x);
                cols[1].push(ui);
                cols[2].push(vi);
                y.push(v);
            }
        }
        // Zero start: the grid seed must carry the estimate.
        let cand = estimate_voigt(&init, &[0.0; 6], &cols, &y, None).expect("voigt estimate");
        let (mut got_taus, mut want_taus) = (vec![cand[4], cand[5]], vec![truth[4], truth[5]]);
        got_taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        want_taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (got, want) in got_taus.iter().zip(&want_taus) {
            assert!(
                (got - want).abs() < 0.25,
                "taus {cand:?} vs truth {truth:?}"
            );
        }
        assert!((cand[0] - truth[0]).abs() < 5e-3, "cand {cand:?}");
        assert!((cand[1] - truth[1]).abs() < 5e-3, "cand {cand:?}");
    }

    #[test]
    fn estimate_voigt_rejects_non_selector_columns() {
        let init = init_of3("a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + ell*v*x + r0*u").unwrap();
        let m = 32usize;
        let xs: Vec<f64> = (0..m)
            .map(|i| (-6.0 + 6.0 * i as f64 / (m - 1) as f64).exp())
            .collect();
        let cols = vec![xs.clone(), vec![0.5; m], vec![0.5; m]];
        let y = vec![0.1; m];
        assert!(estimate_voigt(&init, &[0.0; 4], &cols, &y, None).is_none());
    }
}
