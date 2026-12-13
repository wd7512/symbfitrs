//! Diagnostic: which panel-v4 exported expressions does `structinit::detect`
//! recognise? Cases are the exact strings `bench/fitter/export.py` prints from
//! the v4 suites (SymPy spelling), compiled with the suite parameter order.
//! Build: `cargo run --release --features structinit --bin v4detect`
//! (fitbench feature `structinit` forwards to `symbfitrs/struct-init`; add
//! `extended` as well to also auto-apply extended kinds in fits).

struct Case {
    suite: &'static str,
    name: &'static str,
    expr: &'static str,
    vars: &'static [&'static str],
    params: &'static [&'static str],
}
const CASES: &[Case] = &[
    Case { suite: "xps", name: "gaussian_1", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0"] },
    Case { suite: "xps", name: "lorentzian_1", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0"] },
    Case { suite: "xps", name: "pseudo_voigt_1", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0"] },
    Case { suite: "xps", name: "gaussian_2", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + h1*exp(-(-c1 + x)**2*exp(-2*w1)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1"] },
    Case { suite: "xps", name: "lorentzian_2", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + h1/((-c1 + x)**2*exp(-2*w1) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1"] },
    Case { suite: "xps", name: "pseudo_voigt_2", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + h1*(r1/((-c1 + x)**2*exp(-2*w1) + 1) + (1 - r1)*exp(-(-c1 + x)**2*exp(-2*w1)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0", "h1", "c1", "w1", "r1"] },
    Case { suite: "xps", name: "gaussian_3", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + h1*exp(-(-c1 + x)**2*exp(-2*w1)*log(2)) + h2*exp(-(-c2 + x)**2*exp(-2*w2)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2"] },
    Case { suite: "xps", name: "lorentzian_3", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + h1/((-c1 + x)**2*exp(-2*w1) + 1) + h2/((-c2 + x)**2*exp(-2*w2) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2"] },
    Case { suite: "xps", name: "pseudo_voigt_3", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + h1*(r1/((-c1 + x)**2*exp(-2*w1) + 1) + (1 - r1)*exp(-(-c1 + x)**2*exp(-2*w1)*log(2))) + h2*(r2/((-c2 + x)**2*exp(-2*w2) + 1) + (1 - r2)*exp(-(-c2 + x)**2*exp(-2*w2)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0", "h1", "c1", "w1", "r1", "h2", "c2", "w2", "r2"] },
    Case { suite: "xps", name: "gaussian_4", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + h1*exp(-(-c1 + x)**2*exp(-2*w1)*log(2)) + h2*exp(-(-c2 + x)**2*exp(-2*w2)*log(2)) + h3*exp(-(-c3 + x)**2*exp(-2*w3)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3"] },
    Case { suite: "xps", name: "lorentzian_4", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + h1/((-c1 + x)**2*exp(-2*w1) + 1) + h2/((-c2 + x)**2*exp(-2*w2) + 1) + h3/((-c3 + x)**2*exp(-2*w3) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3"] },
    Case { suite: "xps", name: "pseudo_voigt_4", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + h1*(r1/((-c1 + x)**2*exp(-2*w1) + 1) + (1 - r1)*exp(-(-c1 + x)**2*exp(-2*w1)*log(2))) + h2*(r2/((-c2 + x)**2*exp(-2*w2) + 1) + (1 - r2)*exp(-(-c2 + x)**2*exp(-2*w2)*log(2))) + h3*(r3/((-c3 + x)**2*exp(-2*w3) + 1) + (1 - r3)*exp(-(-c3 + x)**2*exp(-2*w3)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0", "h1", "c1", "w1", "r1", "h2", "c2", "w2", "r2", "h3", "c3", "w3", "r3"] },
    Case { suite: "xps", name: "gaussian_6", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + h1*exp(-(-c1 + x)**2*exp(-2*w1)*log(2)) + h2*exp(-(-c2 + x)**2*exp(-2*w2)*log(2)) + h3*exp(-(-c3 + x)**2*exp(-2*w3)*log(2)) + h4*exp(-(-c4 + x)**2*exp(-2*w4)*log(2)) + h5*exp(-(-c5 + x)**2*exp(-2*w5)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3", "h4", "c4", "w4", "h5", "c5", "w5"] },
    Case { suite: "xps", name: "lorentzian_6", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + h1/((-c1 + x)**2*exp(-2*w1) + 1) + h2/((-c2 + x)**2*exp(-2*w2) + 1) + h3/((-c3 + x)**2*exp(-2*w3) + 1) + h4/((-c4 + x)**2*exp(-2*w4) + 1) + h5/((-c5 + x)**2*exp(-2*w5) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3", "h4", "c4", "w4", "h5", "c5", "w5"] },
    Case { suite: "xps", name: "pseudo_voigt_6", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + h1*(r1/((-c1 + x)**2*exp(-2*w1) + 1) + (1 - r1)*exp(-(-c1 + x)**2*exp(-2*w1)*log(2))) + h2*(r2/((-c2 + x)**2*exp(-2*w2) + 1) + (1 - r2)*exp(-(-c2 + x)**2*exp(-2*w2)*log(2))) + h3*(r3/((-c3 + x)**2*exp(-2*w3) + 1) + (1 - r3)*exp(-(-c3 + x)**2*exp(-2*w3)*log(2))) + h4*(r4/((-c4 + x)**2*exp(-2*w4) + 1) + (1 - r4)*exp(-(-c4 + x)**2*exp(-2*w4)*log(2))) + h5*(r5/((-c5 + x)**2*exp(-2*w5) + 1) + (1 - r5)*exp(-(-c5 + x)**2*exp(-2*w5)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0", "h1", "c1", "w1", "r1", "h2", "c2", "w2", "r2", "h3", "c3", "w3", "r3", "h4", "c4", "w4", "r4", "h5", "c5", "w5", "r5"] },
    Case { suite: "xps", name: "gaussian_8", expr: "b + h0*exp(-(-c0 + x)**2*exp(-2*w0)*log(2)) + h1*exp(-(-c1 + x)**2*exp(-2*w1)*log(2)) + h2*exp(-(-c2 + x)**2*exp(-2*w2)*log(2)) + h3*exp(-(-c3 + x)**2*exp(-2*w3)*log(2)) + h4*exp(-(-c4 + x)**2*exp(-2*w4)*log(2)) + h5*exp(-(-c5 + x)**2*exp(-2*w5)*log(2)) + h6*exp(-(-c6 + x)**2*exp(-2*w6)*log(2)) + h7*exp(-(-c7 + x)**2*exp(-2*w7)*log(2)) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3", "h4", "c4", "w4", "h5", "c5", "w5", "h6", "c6", "w6", "h7", "c7", "w7"] },
    Case { suite: "xps", name: "lorentzian_8", expr: "b + h0/((-c0 + x)**2*exp(-2*w0) + 1) + h1/((-c1 + x)**2*exp(-2*w1) + 1) + h2/((-c2 + x)**2*exp(-2*w2) + 1) + h3/((-c3 + x)**2*exp(-2*w3) + 1) + h4/((-c4 + x)**2*exp(-2*w4) + 1) + h5/((-c5 + x)**2*exp(-2*w5) + 1) + h6/((-c6 + x)**2*exp(-2*w6) + 1) + h7/((-c7 + x)**2*exp(-2*w7) + 1) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "h1", "c1", "w1", "h2", "c2", "w2", "h3", "c3", "w3", "h4", "c4", "w4", "h5", "c5", "w5", "h6", "c6", "w6", "h7", "c7", "w7"] },
    Case { suite: "xps", name: "pseudo_voigt_8", expr: "b + h0*(r0/((-c0 + x)**2*exp(-2*w0) + 1) + (1 - r0)*exp(-(-c0 + x)**2*exp(-2*w0)*log(2))) + h1*(r1/((-c1 + x)**2*exp(-2*w1) + 1) + (1 - r1)*exp(-(-c1 + x)**2*exp(-2*w1)*log(2))) + h2*(r2/((-c2 + x)**2*exp(-2*w2) + 1) + (1 - r2)*exp(-(-c2 + x)**2*exp(-2*w2)*log(2))) + h3*(r3/((-c3 + x)**2*exp(-2*w3) + 1) + (1 - r3)*exp(-(-c3 + x)**2*exp(-2*w3)*log(2))) + h4*(r4/((-c4 + x)**2*exp(-2*w4) + 1) + (1 - r4)*exp(-(-c4 + x)**2*exp(-2*w4)*log(2))) + h5*(r5/((-c5 + x)**2*exp(-2*w5) + 1) + (1 - r5)*exp(-(-c5 + x)**2*exp(-2*w5)*log(2))) + h6*(r6/((-c6 + x)**2*exp(-2*w6) + 1) + (1 - r6)*exp(-(-c6 + x)**2*exp(-2*w6)*log(2))) + h7*(r7/((-c7 + x)**2*exp(-2*w7) + 1) + (1 - r7)*exp(-(-c7 + x)**2*exp(-2*w7)*log(2))) + slope*x", vars: &["x"], params: &["b", "slope", "h0", "c0", "w0", "r0", "h1", "c1", "w1", "r1", "h2", "c2", "w2", "r2", "h3", "c3", "w3", "r3", "h4", "c4", "w4", "r4", "h5", "c5", "w5", "r5", "h6", "c6", "w6", "r6", "h7", "c7", "w7", "r7"] },
    Case { suite: "shapes", name: "lorentzian", expr: "a/(1 + (-b + x)**2/c**2) + d", vars: &["x"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "pseudo_voigt", expr: "a*exp(-0.6931471805599453*(-b + x)**2/c**2) + d/(1 + (-b + x)**2/c**2) + e", vars: &["x"], params: &["a", "b", "c", "d", "e"] },
    Case { suite: "shapes", name: "hill", expr: "a*x**b/(c**b + x**b) + d", vars: &["x"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "gompertz", expr: "a*exp(-b*exp(-c*x)) + d", vars: &["x"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "substrate_inhibition", expr: "a*x/(b + x + x**2/c)", vars: &["x"], params: &["a", "b", "c"] },
    Case { suite: "shapes", name: "chirp", expr: "a*sin(b*x + c*x**2 + d)", vars: &["x"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "am_carrier", expr: "a*(b*cos(c*x) + 1)*sin(d*x)", vars: &["x"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "power_product", expr: "a*x**b*y**c*z**d", vars: &["x", "y", "z"], params: &["a", "b", "c", "d"] },
    Case { suite: "shapes", name: "ridge", expr: "a*tanh(b*x + c*y - d*z + e) + f", vars: &["x", "y", "z"], params: &["a", "b", "c", "d", "e", "f"] },
    Case { suite: "shapes", name: "interaction", expr: "a*exp(-b*x*y) + c*sin(d*y*z)", vars: &["x", "y", "z"], params: &["a", "b", "c", "d"] },
    Case { suite: "ecoli", name: "logistic", expr: "a/(1 + exp(-(-c + x)*exp(s))) + b", vars: &["x"], params: &["b", "a", "c", "s"] },
    Case { suite: "ecoli", name: "gompertz", expr: "a*exp(-exp(-(-c + x)*exp(s))) + b", vars: &["x"], params: &["b", "a", "c", "s"] },
    Case { suite: "soil", name: "van_genuchten", expr: "a/(exp((-c + x)*(exp(s) + 1)*log(10)) + 1)**(exp(s)/(exp(s) + 1)) + r", vars: &["x"], params: &["r", "a", "c", "s"] },
    Case { suite: "soil", name: "logistic", expr: "a/(exp((-c + x)*exp(s)*log(10)) + 1) + r", vars: &["x"], params: &["r", "a", "c", "s"] },
    Case { suite: "stringer", name: "idea_148", expr: "a1*(-r1*(0.5*kp + 0.5)*tanh(q1 - wrap(-m + theta)/s) + 1)*exp(-0.5*wrap(-m + theta)**2/s**2) + a2*(-r2*(0.5*ko + 0.5)*tanh(q2 - wrap(-m + theta - pi)/s) + 1)*exp(-0.5*wrap(-m + theta - pi)**2/s**2) + b", vars: &["theta"], params: &["b", "a1", "a2", "m", "s", "r1", "q1", "kp", "r2", "q2", "ko"] },
    Case { suite: "stringer", name: "idea_125", expr: "a1*(g1*sin(2*wrap(-m + theta)/s) + r1*sin(wrap(-m + theta)/s) + 1)*exp(-0.5*wrap(-m + theta)**2/s**2) + a2*(g2*sin(2*wrap(-m + theta - pi)/s) + r2*sin(wrap(-m + theta - pi)/s) + 1)*exp(-0.5*wrap(-m + theta - pi)**2/s**2) + b", vars: &["theta"], params: &["b", "a1", "a2", "m", "s", "r1", "g1", "r2", "g2"] },
    Case { suite: "stringer", name: "paper", expr: "a1*exp(-0.5*(abs(wrap(-m + theta))/(w1l + (-w1l + w1r)*step(wrap(-m + theta))))**p1) + a2*exp(-0.5*(abs(wrap(-dlt - m + theta - pi))/(w2l + (-w2l + w2r)*step(wrap(-dlt - m + theta - pi))))**p2) + b", vars: &["theta"], params: &["b", "a1", "a2", "m", "w1l", "w1r", "w2l", "w2r", "p1", "p2", "dlt"] },
    Case { suite: "stringer", name: "idea_88", expr: "a1*exp(-0.5*wrap(-mu1 + theta)**2/(c*tanh(wrap(-mu1 + theta)/q) + s)**2) + a2*exp(-0.5*wrap(-mu2 + theta)**2/(c*tanh(wrap(-mu2 + theta)/q) + s)**2) + b + h*cos(phi - theta)", vars: &["theta"], params: &["b", "a1", "a2", "mu1", "mu2", "s", "c", "q", "h", "phi"] },
    Case { suite: "stringer", name: "double_gaussian", expr: "a1*exp(-0.5*wrap(-m + theta)**2/s**2) + a2*exp(-0.5*wrap(-m + theta - pi)**2/s**2) + b", vars: &["theta"], params: &["b", "a1", "a2", "m", "s"] },
    Case { suite: "stringer", name: "idea_35", expr: "a1*(r*tanh(wrap(-m + theta)/s) + 1)*exp(k*(cos(wrap(-m + theta)) - 1)) + a2*(-r*tanh(wrap(-m + theta - pi)/s) + 1)*exp(k*(cos(wrap(-m + theta - pi)) - 1)) + b + h*cos(phi - theta)", vars: &["theta"], params: &["b", "a1", "a2", "m", "k", "r", "s", "h", "phi"] },
    Case { suite: "stringer", name: "idea_132", expr: "4*A1/(exp(wrap(-d1 - m + theta)/w1) + exp(-wrap(-d1 - m + theta)/w1))**2 + 4*A2/(exp(wrap(-d2 - m + theta - pi)/w2) + exp(-wrap(-d2 - m + theta - pi)/w2))**2 + b + c*cos(h - 2*theta)", vars: &["theta"], params: &["b", "c", "h", "A1", "A2", "m", "d1", "d2", "w1", "w2"] },
    Case { suite: "stringer", name: "idea_138", expr: "a1*exp(-0.5*exp(-2*k*sin(wrap(-mu1 + theta)))*wrap(-mu1 + theta)**2/s**2) + a2*exp(-0.5*exp(2*k*sin(wrap(-mu2 + theta)))*wrap(-mu2 + theta)**2/s**2) + b + h*cos(phi - theta)", vars: &["theta"], params: &["b", "a1", "a2", "mu1", "mu2", "s", "k", "h", "phi"] },
    Case { suite: "stringer", name: "idea_60", expr: "a1*exp(-0.5*wrap(-m + theta)**2/s1**2) + a2*exp(-0.5*wrap(-m + theta - pi)**2/s2**2) + ar*exp(-0.5*(-dr + wrap(-mr + theta))**2/sr**2) + b", vars: &["theta"], params: &["b", "a1", "a2", "m", "s1", "s2", "ar", "mr", "dr", "sr"] },
    Case { suite: "stringer", name: "idea_37", expr: "a1*(r*tanh(sin(wrap(-m + theta))/w) + 1)/((2*sin(abs(wrap(-m + theta))/2)/s)**p + 1) + a2*(-r*tanh(sin(wrap(-m + theta - pi))/w) + 1)/((2*sin(abs(wrap(-m + theta - pi))/2)/s)**p + 1) + b + h*cos(phi - theta)", vars: &["theta"], params: &["b", "a1", "a2", "m", "s", "p", "r", "w", "h", "phi"] },
    Case { suite: "impedance", name: "free_rc1", expr: "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "t0"] },
    Case { suite: "impedance", name: "fixed_rc1", expr: "a0*(u - 148.4131591025766*v*x)/(22026.465794806714*x**2 + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0"] },
    Case { suite: "impedance", name: "free_rc2", expr: "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + a1*(u - v*x*exp(t1))/(x**2*exp(2*t1) + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1", "t0", "t1"] },
    Case { suite: "impedance", name: "fixed_rc2", expr: "a0*(u - 12.182493960703473*v*x)/(148.4131591025766*x**2 + 1) + a1*(u - 1808.0424144560632*v*x)/(3269017.3724721107*x**2 + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1"] },
    Case { suite: "impedance", name: "free_rc4", expr: "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + a1*(u - v*x*exp(t1))/(x**2*exp(2*t1) + 1) + a2*(u - v*x*exp(t2))/(x**2*exp(2*t2) + 1) + a3*(u - v*x*exp(t3))/(x**2*exp(2*t3) + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3"] },
    Case { suite: "impedance", name: "fixed_rc4", expr: "a0*(u - 3.4903429574618414*v*x)/(12.182493960703473*x**2 + 1) + a1*(u - 42.521082000062776*v*x)/(1808.042414456063*x**2 + 1) + a2*(u - 518.012824668342*v*x)/(268337.2865208744*x**2 + 1) + a3*(u - 6310.688108089024*v*x)/(39824784.39757623*x**2 + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1", "a2", "a3"] },
    Case { suite: "impedance", name: "free_rc6", expr: "a0*(u - v*x*exp(t0))/(x**2*exp(2*t0) + 1) + a1*(u - v*x*exp(t1))/(x**2*exp(2*t1) + 1) + a2*(u - v*x*exp(t2))/(x**2*exp(2*t2) + 1) + a3*(u - v*x*exp(t3))/(x**2*exp(2*t3) + 1) + a4*(u - v*x*exp(t4))/(x**2*exp(2*t4) + 1) + a5*(u - v*x*exp(t5))/(x**2*exp(2*t5) + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1", "a2", "a3", "a4", "a5", "t0", "t1", "t2", "t3", "t4", "t5"] },
    Case { suite: "impedance", name: "fixed_rc6", expr: "a0*(u - 2.300975890892825*v*x)/(5.29449005047003*x**2 + 1) + a1*(u - 12.182493960703473*v*x)/(148.4131591025766*x**2 + 1) + a2*(u - 64.50009306485578*v*x)/(4160.262005375057*x**2 + 1) + a3*(u - 341.4951009862697*v*x)/(116618.90399762255*x**2 + 1) + a4*(u - 1808.0424144560632*v*x)/(3269017.3724721107*x**2 + 1) + a5*(u - 9572.66257416543*v*x)/(91635868.75882751*x**2 + 1) + ell*v*x + r0*u", vars: &["x", "u", "v"], params: &["r0", "ell", "a0", "a1", "a2", "a3", "a4", "a5"] },
    Case { suite: "impedance", name: "parallel_rlc", expr: "(u*exp(r) + v*(x*(-x**2*exp(c + l) + 1)*exp(l) - x*exp(r)*exp(c + r)))/(x**2*exp(2*c + 2*r) + (-x**2*exp(c + l) + 1)**2)", vars: &["x", "u", "v"], params: &["r", "l", "c"] },
];

fn main() -> Result<(), String> {
    let (mut hit, mut miss, mut err) = (0usize, 0usize, 0usize);
    for case in CASES {
        let vars: Vec<String> = case.vars.iter().map(|s| s.to_string()).collect();
        let params: Vec<String> = case.params.iter().map(|s| s.to_string()).collect();
        match symbfitrs::compile(case.expr, &vars, Some(&params)) {
            Ok(model) => {
                #[cfg(feature = "structinit")]
                let kind = model.struct_init_kind();
                #[cfg(not(feature = "structinit"))]
                let kind: Option<&str> = None;
                match kind {
                    Some(k) => {
                        hit += 1;
                        println!("{}/{} DETECT {:?}", case.suite, case.name, k);
                    }
                    None => {
                        miss += 1;
                        println!("{}/{} miss", case.suite, case.name);
                    }
                }
            }
            Err(e) => {
                err += 1;
                println!("{}/{} ERROR {e}", case.suite, case.name);
            }
        }
    }
    println!("summary: {hit} detect, {miss} miss, {err} compile errors, {} cases; structinit feature: {}", CASES.len(), cfg!(feature = "structinit"));
    #[cfg(feature = "extended")]
    println!("extended auto-apply feature: on");
    #[cfg(not(feature = "extended"))]
    println!("extended auto-apply feature: off");
    Ok(())
}
