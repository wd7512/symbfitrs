"""Small noise-free equations with independent near and far starts."""

import numpy as np

from ..models import SymbolicModel
from ..problem import Problem

# Expression, variable names, parameter centre (a, b, ...). Positive multiplicative
# perturbations keep widths, rates and fractional-power arguments in domain at startup.
SHAPES = {
    "lorentzian": ("a/(1+((x-b)/c)**2)+d", "x", (2, 0.5, 0.08, 0.2)),
    "pseudo_voigt": (
        "a*exp(-0.6931471805599453*((x-b)/c)**2)+d/(1+((x-b)/c)**2)+e",
        "x",
        (1, 0.5, 0.1, 0.7, 0.1),
    ),
    "hill": ("a*x**b/(c**b+x**b)+d", "x", (2, 3, 0.4, 0.1)),
    "gompertz": ("a*exp(-b*exp(-c*x))+d", "x", (2, 5, 4, 0.1)),
    "substrate_inhibition": ("a*x/(b+x+x**2/c)", "x", (3, 0.2, 0.5)),
    "chirp": ("a*sin(b*x+c*x**2+d)", "x", (1, 8, 19, 0.3)),
    "am_carrier": ("a*(1+b*cos(c*x))*sin(d*x)", "x", (1, 0.4, 7, 41)),
    "power_product": ("a*x**b*y**c*z**d", "xyz", (2, 0.5, 1.3, 0.8)),
    "ridge": ("a*tanh(b*x+c*y-d*z+e)+f", "xyz", (2, 1.3, 2, 3, 0.2, 0.1)),
    "interaction": ("a*exp(-b*x*y)+c*sin(d*y*z)", "xyz", (2, 2, 1, 4)),
}


def build(spec, rng):
    problems = []
    for family, (expr, variables, centre) in SHAPES.items():
        p = len(centre)
        names = list("abcdef"[:p])
        for i in range(spec.n_curves):
            x = (
                np.linspace(0.01, 1, 128)
                if variables == "x"
                else rng.uniform(0.01, 1, (128, len(variables)))
            )
            model = SymbolicModel(family, expr, names, list(variables), x)
            truth = np.array(centre) * rng.uniform(0.8, 1.2, p)
            starts = {
                "near": truth * rng.uniform(0.95, 1.05, p),
                "far": truth * rng.uniform(0.4, 1.6, p),
            }
            curve = f"{family}/{i}"
            problems.append(
                Problem(
                    pid=f"shapes/{curve}",
                    dataset="shapes",
                    model_name=family,
                    curve=curve,
                    model=model,
                    y=model.predict(truth),
                    starts=starts,
                    generating_params=truth,
                    ref_loss=0.0,
                    objective="recovery",
                    source="Seeded Shapes generator",
                    param_scale=np.abs(centre),
                    symmetry={
                        "lorentzian": "width",
                        "pseudo_voigt": "width",
                        "chirp": "chirp",
                        "hill": "hill",
                        "am_carrier": "carrier",
                        "ridge": "ridge",
                        "interaction": "interaction",
                    }.get(family, "identity"),
                    tags={"family": family},
                )
            )
    return problems
