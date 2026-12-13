//! Algebraic-rewriting exploration: op counts, accuracy probes, fit A/B.
//! Usage:
//!   --bin algsimpbench -- count [extra.tsv via ALGSIMP_EXTRA_TSV]
//!   --bin algsimpbench -- probe
//!   --bin algsimpbench -- fit
//! Build once without and once with `--features algsimp`; compare TSVs.

use std::time::Instant;

use symbfitrs::tape::Bound;
use symbfitrs::expr::Compiled as CompiledModel;
use symbfitrs::{compile, Data, FitOptions};

#[derive(Clone)]
struct ExprCase {
    suite: &'static str,
    name: String,
    vars: Vec<String>,
    params: Option<Vec<String>>, // Some = fixed order (MGH residuals: no data vars)
    expr: String,
}

fn case(suite: &'static str, name: &str, vars: &[&str], expr: &str) -> ExprCase {
    ExprCase {
        suite,
        name: name.to_string(),
        vars: vars.iter().map(|s| s.to_string()).collect(),
        params: None,
        expr: expr.to_string(),
    }
}

fn vs(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// Every expression string defined in bench/suites/*.py, plus generated
/// equivalents for the dynamically built suites (synthetic mixtures, XPS
/// peak models, PSTR contrast template) in the same form the Rust fitter
/// receives. Excluded (not defined as strings in this repo): SAGE-Fit
/// candidate Python code (external JSON bank / fetched checkout) and
/// FitBenchmarking UserFunction formulas (external problem files); for
/// FitBenchmarking the COMPONENTS templates below are included single.
fn suite_expressions() -> Vec<ExprCase> {
    let mut out = Vec::new();
    let x = ["x"];
    // ---- nist.py MODELS (27) ----
    let lanczos = "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)";
    let gauss = "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)";
    let rational3 = "(b1 + b2*x + b3*x**2 + b4*x**3) / (1 + b5*x + b6*x**2 + b7*x**3)";
    let p = "2*pi*x";
    let nist: Vec<(&str, String, Vec<String>)> = vec![
        ("Misra1a", "b1*(1 - exp(-b2*x))".into(), vs2(&x)),
        ("Chwirut2", "exp(-b1*x) / (b2 + b3*x)".into(), vs2(&x)),
        ("Chwirut1", "exp(-b1*x) / (b2 + b3*x)".into(), vs2(&x)),
        ("Lanczos3", lanczos.into(), vs2(&x)),
        ("Gauss1", gauss.into(), vs2(&x)),
        ("Gauss2", gauss.into(), vs2(&x)),
        ("DanWood", "b1*x**b2".into(), vs2(&x)),
        ("Misra1b", "b1*(1 - (1 + b2*x/2)**(-2))".into(), vs2(&x)),
        ("Kirby2", "(b1 + b2*x + b3*x**2) / (1 + b4*x + b5*x**2)".into(), vs2(&x)),
        ("Hahn1", rational3.into(), vs2(&x)),
        ("Nelson", "b1 - b2*x1*exp(-b3*x2)".into(), vs(&["x", "x1", "x2"])),
        ("MGH17", "b1 + b2*exp(-x*b4) + b3*exp(-x*b5)".into(), vs2(&x)),
        ("Lanczos1", lanczos.into(), vs2(&x)),
        ("Lanczos2", lanczos.into(), vs2(&x)),
        ("Gauss3", gauss.into(), vs2(&x)),
        ("Misra1c", "b1*(1 - (1 + 2*b2*x)**(-1/2))".into(), vs2(&x)),
        ("Misra1d", "b1*b2*x / (1 + b2*x)".into(), vs2(&x)),
        ("Roszman1", "b1 - b2*x - atan2(b3, x - b4)/pi".into(), vs2(&x)),
        (
            "ENSO",
            format!(
                "b1 + b2*cos({p}/12) + b3*sin({p}/12) + b5*cos({p}/b4) + b6*sin({p}/b4) + b8*cos({p}/b7) + b9*sin({p}/b7)"
            ),
            vs2(&x),
        ),
        ("MGH09", "b1*(x**2 + x*b2) / (x**2 + x*b3 + b4)".into(), vs2(&x)),
        ("Thurber", rational3.into(), vs2(&x)),
        ("BoxBOD", "b1*(1 - exp(-b2*x))".into(), vs2(&x)),
        ("Rat42", "b1 / (1 + exp(b2 - b3*x))".into(), vs2(&x)),
        ("MGH10", "b1*exp(b2/(x + b3))".into(), vs2(&x)),
        ("Eckerle4", "(b1/b2) * exp(-(x - b3)**2 / (2*b2**2))".into(), vs2(&x)),
        ("Rat43", "b1 / (1 + exp(b2 - b3*x))**(1/b4)".into(), vs2(&x)),
        ("Bennett5", "b1*(b2 + x)**(-1/b3)".into(), vs2(&x)),
    ];
    for (name, expr, vars) in nist {
        out.push(ExprCase {
            suite: "nist",
            name: name.to_string(),
            vars,
            params: None,
            expr,
        });
    }

    // ---- ecoli_growth.py / soil_retention.py ----
    for (suite, name, expr) in [
        ("ecoli", "logistic", "b + a/(1 + exp(-exp(s)*(x-c)))"),
        ("ecoli", "gompertz", "b + a*exp(-exp(-exp(s)*(x-c)))"),
        (
            "soil",
            "van_genuchten",
            "r + a*(1 + exp(log(10)*(1+exp(s))*(x-c)))**(-exp(s)/(1+exp(s)))",
        ),
        ("soil", "logistic", "r + a/(1 + exp(log(10)*exp(s)*(x-c)))"),
    ] {
        out.push(case(suite, name, &x, expr));
    }

    // ---- shapes.py SHAPES ----
    for (name, expr) in [
        ("lorentzian", "a/(1+((x-b)/c)**2)+d"),
        (
            "pseudo_voigt",
            "a*exp(-0.6931471805599453*((x-b)/c)**2)+d/(1+((x-b)/c)**2)+e",
        ),
        ("hill", "a*x**b/(c**b+x**b)+d"),
        ("gompertz", "a*exp(-b*exp(-c*x))+d"),
        ("substrate_inhibition", "a*x/(b+x+x**2/c)"),
        ("chirp", "a*sin(b*x+c*x**2+d)"),
        ("am_carrier", "a*(1+b*cos(c*x))*sin(d*x)"),
        ("power_product", "a*x**b*y**c*z**d"),
        ("ridge", "a*tanh(b*x+c*y-d*z+e)+f"),
        ("interaction", "a*exp(-b*x*y)+c*sin(d*y*z)"),
    ] {
        out.push(case("shapes", name, &["x", "y", "z"], expr));
    }

    // ---- stringer2019.py EQUATIONS (pi inlined) ----
    let th = ["theta"];
    for (name, expr) in [
        ("idea_148", "b + a1*exp(-0.5*(wrap(theta-m)/s)**2)*(1 + r1*tanh(wrap(theta-m)/s - q1)*(0.5 + 0.5*kp)) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)*(1 + r2*tanh(wrap(theta-m-pi)/s - q2)*(0.5 + 0.5*ko))"),
        ("idea_125", "b + a1*exp(-0.5*(wrap(theta-m)/s)**2)*(1 + r1*sin(wrap(theta-m)/s) + g1*sin(2*wrap(theta-m)/s)) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)*(1 + r2*sin(wrap(theta-m-pi)/s) + g2*sin(2*wrap(theta-m-pi)/s))"),
        ("paper", "b + a1*exp(-0.5*(abs(wrap(theta-m))/(w1l + (w1r-w1l)*step(wrap(theta-m))))**p1) + a2*exp(-0.5*(abs(wrap(theta-m-pi-dlt))/(w2l + (w2r-w2l)*step(wrap(theta-m-pi-dlt))))**p2)"),
        ("idea_88", "b + a1*exp(-0.5*(wrap(theta-mu1)/(s + c*tanh(wrap(theta-mu1)/q)))**2) + a2*exp(-0.5*(wrap(theta-mu2)/(s + c*tanh(wrap(theta-mu2)/q)))**2) + h*cos(theta-phi)"),
        ("double_gaussian", "b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)"),
        ("idea_35", "b + a1*exp(k*(cos(wrap(theta-m))-1))*(1 + r*tanh(wrap(theta-m)/s)) + a2*exp(k*(cos(wrap(theta-m-pi))-1))*(1 - r*tanh(wrap(theta-m-pi)/s)) + h*cos(theta-phi)"),
        ("idea_132", "b + c*cos(2*theta - h) + 4*A1/(exp(wrap(theta-m-d1)/w1) + exp(-wrap(theta-m-d1)/w1))**2 + 4*A2/(exp(wrap(theta-m-pi-d2)/w2) + exp(-wrap(theta-m-pi-d2)/w2))**2"),
        ("idea_138", "b + a1*exp(-0.5*(wrap(theta-mu1)/(s*exp(k*sin(wrap(theta-mu1)))))**2) + a2*exp(-0.5*(wrap(theta-mu2)/(s*exp(-k*sin(wrap(theta-mu2)))))**2) + h*cos(theta-phi)"),
        ("idea_60", "b + a1*exp(-0.5*(wrap(theta-m)/s1)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s2)**2) + ar*exp(-0.5*((wrap(theta-mr)-dr)/sr)**2)"),
        ("idea_37", "b + a1/(1 + (2*sin(abs(wrap(theta-m))/2)/s)**p)*(1 + r*tanh(sin(wrap(theta-m))/w)) + a2/(1 + (2*sin(abs(wrap(theta-m-pi))/2)/s)**p)*(1 - r*tanh(sin(wrap(theta-m-pi))/w)) + h*cos(theta-phi)"),
    ] {
        out.push(case("stringer2019", name, &th, expr));
    }

    // ---- synthetic.py: exp/sin mixtures (fitbench generator form) ----
    // p union of bench/config.py PARAM_COUNTS and configs/synthetic_scale.toml.
    for p in [2usize, 8, 32, 64, 96, 99] {
        let k = p / 2;
        let odd = p % 2 == 1;
        for fam in ["exp_mixture", "sin_mixture"] {
            let term = |i: usize| {
                if fam == "exp_mixture" {
                    format!("a{i}*exp(-b{i}*x)")
                } else {
                    format!("a{i}*sin(b{i}*x)")
                }
            };
            let mut expr: Vec<String> = (0..k).map(&term).collect();
            if odd {
                expr.push("c".to_string());
            }
            out.push(case("synthetic", &format!("{fam}_p{p}"), &x, &expr.join("+")));
        }
        // coupled_tanh: tanh((sum_i t_i cos(i pi x))/sqrt(p)) as in families.py
        let terms: Vec<String> = (0..p)
            .map(|i| format!("t{i}*cos({i}*pi*x)"))
            .collect();
        out.push(case(
            "synthetic",
            &format!("coupled_tanh_p{p}"),
            &x,
            &format!("tanh(({}) / {:.17})", terms.join("+"), (p as f64).sqrt()),
        ));
    }

    // ---- xps_spectra.py equation(k, family), peak_counts default ----
    for k in [1usize, 2, 3, 4, 6, 8] {
        for fam in ["gaussian", "lorentzian", "pseudo_voigt"] {
            let mut names = vs(&["b", "slope"]);
            let mut terms = vec!["b".to_string(), "slope*x".to_string()];
            for j in 0..k {
                let (h, c, w) = (format!("h{j}"), format!("c{j}"), format!("w{j}"));
                let z = format!("((x-{c})/exp({w}))");
                let gauss = format!("exp(-log(2)*{z}**2)");
                let lorentz = format!("1/(1+{z}**2)");
                match fam {
                    "gaussian" => terms.push(format!("{h}*{gauss}")),
                    "lorentzian" => terms.push(format!("{h}*{lorentz}")),
                    _ => {
                        let r = format!("r{j}");
                        terms.push(format!("{h}*({r}*{lorentz}+(1-{r})*{gauss})"));
                        names.push(r);
                    }
                }
                names.extend([h, c, w]);
            }
            let mut ec = case("xps", &format!("{fam}_{k}"), &x, &terms.join(" + "));
            ec.params = Some(names);
            out.push(ec);
        }
    }

    // ---- fitbenchmarking.py COMPONENTS, single component at prefix f0_ ----
    for (name, expr) in [
        ("LinearBackground", "f0_A0 + f0_A1*x"),
        ("FlatBackground", "f0_A0"),
        (
            "Gaussian",
            "f0_Height*exp(-((x-f0_PeakCentre)**2)/(2*f0_Sigma**2))",
        ),
        ("GausDecay", "f0_A*exp(-((f0_Sigma*x)**2))"),
        (
            "ExpDecayOsc",
            "f0_A*exp(-f0_Lambda*x)*cos(2*pi*f0_Frequency*x+f0_Phi)",
        ),
        (
            "GausOsc",
            "f0_A*exp(-((f0_Sigma*x)**2)/2)*cos(2*pi*f0_Frequency*x+f0_Phi)",
        ),
        ("StretchExpMuon", "f0_A*exp(-((f0_Lambda*x)**f0_Beta))"),
        (
            "BackToBackExponential",
            "f0_I*f0_A*f0_B/(2*(f0_A+f0_B))*(expwerfc(f0_A/2*(f0_A*f0_S**2+2*(x-f0_X0)),(f0_A*f0_S**2+(x-f0_X0))/(sqrt(2)*f0_S)) + expwerfc(f0_B/2*(f0_B*f0_S**2-2*(x-f0_X0)),(f0_B*f0_S**2-(x-f0_X0))/(sqrt(2)*f0_S)))",
        ),
    ] {
        out.push(case("fitbenchmarking", name, &x, expr));
    }

    // ---- pstr_investment.py contrast_model: 16 cols, t=14, cols=[13,14,15] ----
    {
        let vars_lin: Vec<String> = (0..16).map(|j| format!("x{j}")).collect();
        let terms_lin: Vec<String> = (0..16).map(|j| format!("b{j}*x{j}")).collect();
        out.push(ExprCase {
            suite: "pstr",
            name: "fixed_effects".into(),
            vars: vars_lin,
            params: None,
            expr: terms_lin.join(" + "),
        });
        let mut vars: Vec<String> = (0..16).map(|j| format!("x{j}")).collect();
        vars.extend((0..14).map(|i| format!("q{i}")));
        for j in 0..3 {
            vars.extend((0..14).map(|i| format!("z{j}_{i}")));
        }
        let mut terms: Vec<String> = (0..16).map(|j| format!("b{j}*x{j}")).collect();
        for j in 0..3 {
            let gate: Vec<String> = (0..14)
                .map(|i| format!("z{j}_{i}*(1+tanh(exp(s)*(q{i}-c)/2))/2"))
                .collect();
            terms.push(format!("d{j}*({})", gate.join(" + ")));
        }
        out.push(ExprCase {
            suite: "pstr",
            name: "pstr".into(),
            vars,
            params: None,
            expr: terms.join(" + "),
        });
    }

    // ---- targeted probes: one (or more) per rule + association control ----
    for (name, expr) in [
        ("probe_exp_mul", "a*(exp(-b*x)*exp(-c*x**2))*sin(d*x)+e"),
        ("probe_exp_mul3", "(exp(-a*x)*exp(-b*x))*exp(-c*x)+d"),
        (
            "probe_exp_div",
            "a*(exp(-((x-b)**2)/c)/exp(-d*x))*sin(e*x)+f",
        ),
        ("probe_exp_mul_leftassoc_control", "a*exp(-b*x)*exp(-c*x)*sin(d*x)+e"),
        ("probe_log_add", "log(a*x)+log(b+x)+c*sin(d*x)+e"),
        ("probe_log_sub", "a*(log(b*x)-log(c*x))+d*x+e"),
        ("probe_pow_mul_int", "a*(x**2*x**3)*sin(b*x)+c*x+d"),
        ("probe_pow_mul_frac", "a*(pow(x,1.5)*pow(x,0.5))*exp(-b*x)+c"),
        (
            "probe_pow_mul_int_dynbase",
            "sin(c*x)*((x+b)**2*(x+b)**3)+d",
        ),
        (
            "probe_pow_mul_frac_dynbase",
            "exp(-c*x)*((x+b)**1.5*(x+b)**0.5)+d",
        ),
        ("probe_exp_log", "a*exp(log(b+x))*sin(c*x)+d"),
        ("probe_log_exp", "a*log(exp(b*x))+c*sin(d*x)+e"),
        (
            "probe_sin_cos",
            "a*(sin(b*x)**2+cos(b*x)**2)*exp(-c*x)+d*x+e",
        ),
        (
            "probe_cascade",
            "(exp(log(a*x))*exp(log(b*x)))+c*sin(d*x)+e",
        ),
    ] {
        out.push(case("probe", name, &x, expr));
    }

    // Optional extra TSV (generated MGH residuals; see report):
    // suite<TAB>name<TAB>vars_csv<TAB>params_csv<TAB>expr
    if let Ok(path) = std::env::var("ALGSIMP_EXTRA_TSV") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() < 5 {
                    continue;
                }
                let vars: Vec<String> = if f[2].is_empty() {
                    vec![]
                } else {
                    f[2].split(',').map(str::to_string).collect()
                };
                let params = if f[3].is_empty() {
                    None
                } else {
                    Some(f[3].split(',').map(str::to_string).collect())
                };
                out.push(ExprCase {
                    suite: "mgh_extra",
                    name: f[1].to_string(),
                    vars,
                    params,
                    expr: f[4..].join("\t"),
                });
            }
        }
    }
    out
}

fn vs2(a: &[&str]) -> Vec<String> {
    vs(a)
}

fn dyn_ops(c: &CompiledModel, prog: &std::sync::Arc<symbfitrs::tape::Program>) -> usize {
    let cols: Vec<Vec<f64>> = vec![vec![0.37; 4]; c.variables.len()];
    match Bound::new(prog.clone(), &cols, 4, c.params.len()) {
        Ok(b) => b.n_dynamic_ops(),
        Err(_) => usize::MAX,
    }
}

fn mode_count() {
    println!(
        "suite\tname\tf_ops\tfj_ops\tsep_ops\tf_dyn\tfj_dyn\texp-mul\texp-div\tlog-add\tlog-sub\tpow-mul\texp-log\tlog-exp\tsin-cos"
    );
    for ec in suite_expressions() {
        #[cfg(feature = "algsimp")]
        symbfitrs::expr::algsimp_counts_reset();
        match compile(&ec.expr, &ec.vars, ec.params.as_deref()) {
            Ok(c) => {
                #[cfg(feature = "algsimp")]
                let counts = symbfitrs::expr::algsimp_counts();
                #[cfg(not(feature = "algsimp"))]
                let counts = [0u64; 8];
                let sep = c.sep.as_ref().map_or(-1i64, |p| p.ops.len() as i64);
                let fd = dyn_ops(&c, &c.f);
                let fjd = dyn_ops(&c, &c.fj);
                println!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    ec.suite,
                    ec.name,
                    c.f.ops.len(),
                    c.fj.ops.len(),
                    sep,
                    fd,
                    fjd,
                    counts[0],
                    counts[1],
                    counts[2],
                    counts[3],
                    counts[4],
                    counts[5],
                    counts[6],
                    counts[7]
                );
            }
            Err(e) => println!(
                "{}\t{}\tERR\t{}\t\t\t\t\t\t\t\t\t\t\t",
                ec.suite, ec.name, e.replace('\t', " ")
            ),
        }
    }
}

struct Probe {
    rule: &'static str,
    expr: &'static str,
    points: Vec<(f64, Vec<f64>)>,
}

fn mode_probe() {
    let inf = f64::INFINITY;
    let probes = vec![
        Probe {
            rule: "exp-mul",
            expr: "exp(a*x)*exp(b*x)+c",
            points: vec![
                (1.0, vec![0.8, -0.3, 0.25]),
                (2.0, vec![0.8, -0.3, 0.25]),
                (1.0, vec![10.0, -9.0, 0.0]),
                (1.0, vec![100.0, -99.0, 0.0]),
                (1.0, vec![400.0, -400.0, 0.0]),
                (1.0, vec![800.0, -800.0, 0.0]),
                (1.0, vec![-800.0, -800.0, 0.0]),
                (1.0, vec![800.0, 800.0, 0.0]),
                (0.0, vec![800.0, -800.0, 1.0]),
                (2.0, vec![350.0, 350.0, 0.0]),
                (1.0, vec![709.0, 0.0, 0.0]),
            ],
        },
        Probe {
            rule: "exp-div",
            expr: "exp(a*x)/exp(b*x)+c",
            points: vec![
                (1.0, vec![0.8, -0.3, 0.25]),
                (1.0, vec![800.0, 800.0, 0.0]),
                (1.0, vec![-800.0, -800.0, 0.0]),
                (1.0, vec![800.0, -800.0, 0.0]),
                (1.0, vec![-800.0, 800.0, 0.0]),
                (1.0, vec![100.0, 99.0, 0.0]),
            ],
        },
        Probe {
            rule: "log-add",
            expr: "log(a*x)+log(b*x)+c",
            points: vec![
                (1.0, vec![1.3, 0.7, 0.25]),
                (2.0, vec![1.3, 0.7, 0.25]),
                (1.0, vec![-2.0, -3.0, 0.0]),
                (1.0, vec![-2.0, 3.0, 0.0]),
                (0.0, vec![1.0, 2.0, 0.0]),
                (1.0, vec![0.0, 5.0, 0.0]),
                (1.0, vec![1e300, 1e300, 0.0]),
                (1.0, vec![1e-300, 1e-300, 0.0]),
            ],
        },
        Probe {
            rule: "log-sub",
            expr: "log(a*x)-log(b*x)+c",
            points: vec![
                (1.0, vec![1.3, 0.7, 0.25]),
                (1.0, vec![-2.0, -3.0, 0.0]),
                (1.0, vec![2.0, -3.0, 0.0]),
                (1.0, vec![1e300, 1e-300, 0.0]),
            ],
        },
        Probe {
            rule: "pow-mul",
            expr: "a*(x**2*x**3)+c",
            points: vec![
                (0.3, vec![0.9, 0.4]),
                (1.7, vec![0.9, 0.4]),
                (-1.2, vec![0.9, 0.4]),
                (0.0, vec![0.9, 0.4]),
                (10.0, vec![0.9, 0.4]),
            ],
        },
        Probe {
            rule: "pow-mul-frac",
            expr: "a*(pow(x,1.5)*pow(x,0.5))+c",
            points: vec![
                (0.25, vec![0.9, 0.4]),
                (2.0, vec![0.9, 0.4]),
                (-8.0, vec![0.9, 0.4]),
                (0.0, vec![0.9, 0.4]),
            ],
        },
        Probe {
            rule: "exp-log",
            expr: "exp(log(a*x))+c",
            points: vec![
                (1.0, vec![2.0, 0.5]),
                (2.0, vec![2.0, 0.5]),
                (1.0, vec![-2.0, 0.5]),
                (0.0, vec![2.0, 0.5]),
                (1.0, vec![1e300, 0.0]),
            ],
        },
        Probe {
            rule: "log-exp",
            expr: "log(exp(a*x))+c",
            points: vec![
                (1.0, vec![0.8, 0.25]),
                (1.0, vec![100.0, 0.0]),
                (1.0, vec![800.0, 0.0]),
                (1.0, vec![-800.0, 0.0]),
                (1.0, vec![709.0, 0.0]),
                (1.0, vec![-745.0, 0.0]),
            ],
        },
        Probe {
            rule: "sin-cos",
            expr: "a*(sin(b*x)**2+cos(b*x)**2)+c",
            points: vec![
                (0.3, vec![1.7, 2.3, 0.4]),
                (1.9, vec![1.7, 2.3, 0.4]),
                (100.0, vec![1.7, 2.3, 0.4]),
                (inf, vec![1.7, 2.3, 0.4]),
                (f64::NAN, vec![1.7, 2.3, 0.4]),
            ],
        },
    ];
    println!("rule\texpr\tidx\tx\ttheta\tvalue");
    let fmt = |v: f64| {
        if v.is_nan() {
            "NaN".to_string()
        } else if v == f64::INFINITY {
            "inf".to_string()
        } else if v == f64::NEG_INFINITY {
            "-inf".to_string()
        } else {
            format!("{v:.17e}")
        }
    };
    for pr in &probes {
        let c = compile(pr.expr, &vs(&["x"]), None).unwrap();
        for (i, (xi, th)) in pr.points.iter().enumerate() {
            let mut b = Bound::new(c.f.clone(), &[vec![*xi]], 1, th.len()).unwrap();
            b.eval(th);
            let mut o = vec![0.0];
            b.output_into(0, &mut o);
            let theta: Vec<String> = th.iter().map(|v| fmt(*v)).collect();
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}",
                pr.rule,
                pr.expr,
                i,
                fmt(*xi),
                theta.join(","),
                fmt(o[0])
            );
        }
    }
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct FitCase {
    name: &'static str,
    expr: &'static str,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    theta_true: Vec<f64>,
}

fn fit_case(
    name: &'static str,
    expr: &'static str,
    x: Vec<f64>,
    tt: Vec<f64>,
    p0: Vec<f64>,
    f: impl Fn(f64, &[f64]) -> f64,
) -> FitCase {
    let y = x.iter().map(|&xi| f(xi, &tt)).collect();
    FitCase {
        name,
        expr,
        x,
        y,
        p0,
        theta_true: tt,
    }
}

fn mode_fit() {
    let mode = if cfg!(feature = "algsimp") {
        "algsimp"
    } else {
        "exact"
    };
    println!("== algsimpbench fit mode: {mode} ==");
    let cases = vec![
        fit_case(
            "exp_mul",
            "a*(exp(-b*x)*exp(-c*x**2))*sin(d*x)+e",
            linspace(5000, 0.0, 5.0),
            vec![1.2, 0.7, 0.15, 2.0, 0.3],
            vec![1.0, 0.5, 0.1, 1.7, 0.0],
            |x, t| t[0] * (-t[1] * x).exp() * (-t[2] * x * x).exp() * (t[3] * x).sin() + t[4],
        ),
        fit_case(
            "exp_div",
            "a*(exp(-((x-b)**2)/c)/exp(-d*x))*sin(e*x)+f",
            linspace(5000, 0.0, 5.0),
            vec![1.5, 1.0, 0.8, 0.2, 2.5, 0.2],
            vec![1.2, 0.8, 1.0, 0.1, 2.2, 0.0],
            |x, t| {
                t[0] * ((-((x - t[1]).powi(2)) / t[2]).exp() / (-t[3] * x).exp())
                    * (t[4] * x).sin()
                    + t[5]
            },
        ),
        fit_case(
            "log_add",
            "log(a+x)+log(b+x)+c*sin(d*x)+e",
            linspace(2000, 0.05, 5.0),
            vec![0.7, 1.3, 0.6, 2.0, 0.1],
            vec![0.6, 1.2, 0.55, 1.9, 0.05],
            |x, t| (t[0] + x).ln() + (t[1] + x).ln() + t[2] * (t[3] * x).sin() + t[4],
        ),
        fit_case(
            "pow_mul_frac",
            "exp(-c*x)*((x+b)**1.5*(x+b)**0.5)+d",
            linspace(2000, 0.01, 5.0),
            vec![0.4, 0.3, 0.2],
            vec![0.3, 0.2, 0.1],
            |x, t| (-t[0] * x).exp() * ((x + t[1]).powf(1.5) * (x + t[1]).powf(0.5)) + t[2],
        ),
        fit_case(
            "sin_cos",
            "a*(sin(b*x)**2+cos(b*x)**2)*exp(-c*x)+d*x+e",
            linspace(5000, 0.0, 5.0),
            vec![1.4, 2.0, 0.5, 0.2, 0.1],
            vec![1.0, 1.5, 0.4, 0.0, 0.0],
            |x, t| {
                t[0] * ((t[1] * x).sin().powi(2) + (t[1] * x).cos().powi(2))
                    * (-t[2] * x).exp()
                    + t[3] * x
                    + t[4]
            },
        ),
        fit_case(
            "log_exp",
            "a*log(exp(b*x))+c*sin(d*x)+e",
            linspace(2000, 0.0, 3.0),
            vec![0.9, 0.7, 1.1, 2.2, 0.2],
            vec![0.92, 0.68, 1.05, 2.1, 0.18],
            |x, t| t[0] * (t[1] * x).exp().ln() + t[2] * (t[3] * x).sin() + t[4],
        ),
        fit_case(
            "exp_log",
            "a*exp(log(b+x))*sin(c*x)+d",
            linspace(2000, 0.0, 4.0),
            vec![0.6, 1.2, 2.0, 0.1],
            vec![0.5, 1.0, 1.7, 0.0],
            |x, t| t[0] * (t[1] + x).ln().exp() * (t[2] * x).sin() + t[3],
        ),
        fit_case(
            "pow_mul_int",
            "sin(c*x)*((x+b)**2*(x+b)**3)+d",
            linspace(2000, 0.01, 1.5),
            vec![3.0, 0.4, 0.1],
            vec![2.5, 0.3, 0.0],
            |x, t| (t[0] * x).sin() * ((x + t[1]).powi(2) * (x + t[1]).powi(3)) + t[2],
        ),
        fit_case(
            "exp_mul3",
            "(exp(-a*x)*exp(-b*x))*exp(-c*x)+d",
            linspace(5000, 0.0, 5.0),
            vec![0.5, 0.3, 0.2, 0.2],
            vec![0.4, 0.25, 0.15, 0.0],
            |x, t| (-t[0] * x).exp() * (-t[1] * x).exp() * (-t[2] * x).exp() + t[3],
        ),
        fit_case(
            "cascade",
            "(exp(log(a*x))*exp(log(b*x)))+c*sin(d*x)+e",
            linspace(2000, 0.05, 3.0),
            vec![1.3, 0.7, 0.6, 2.0, 0.1],
            vec![1.15, 0.65, 0.55, 1.9, 0.05],
            |x, t| (t[0] * x).ln().exp() * (t[1] * x).ln().exp() + t[2] * (t[3] * x).sin() + t[4],
        ),
    ];
    let opts = FitOptions {
        budget_ms: 30_000.0,
        ..Default::default()
    };
    for c in &cases {
        let model = compile(c.expr, &vs(&["x"]), None).unwrap();
        let data = || Data {
            x: vec![c.x.clone()],
            y: c.y.clone(),
            w: None,
            p0: Some(c.p0.clone()),
        };
        let probe = model.fit(data(), &opts).unwrap();
        let reps = if probe.time_ms > 100.0 { 7 } else { 31 };
        let mut times = Vec::new();
        let mut last = probe.clone();
        for _ in 0..reps {
            let t0 = Instant::now();
            last = model.fit(data(), &opts).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let med = median(times);
        let theta_err = last
            .params
            .iter()
            .zip(&c.theta_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let gate = last.status == "converged" && last.loss < 1e-20;
        println!(
            "{:<14} med {:9.3} ms  {:<10} loss {:12.5e} steps {:>4} nfev {:>5} max|dtheta| {:.2e} gate {} f_ops {} fj_ops {}",
            c.name,
            med,
            last.status,
            last.loss,
            last.steps,
            last.nfev,
            theta_err,
            gate,
            model.f.ops.len(),
            model.fj.ops.len()
        );
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("count") => mode_count(),
        Some("probe") => mode_probe(),
        _ => mode_fit(),
    }
}
