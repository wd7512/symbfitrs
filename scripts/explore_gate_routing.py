"""Explore static equation routing with family-held-out predictions on the dev gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2, vq

from nlfit_mde.rust_bridge.gate import MAIN_MS, score_gate

BASE = "rs_auto"
FEATURES = ("feat_sep_frac", "feat_p", "feat_m", "feat_work_f", "feat_jac_cost_ratio")
PROBE_FEATURES = (
    "probe_log10_cond",
    "probe_gn_pred_frac",
    "probe_gn_ratio",
    "probe_gn_gain",
    "probe_rank_deficiency",
)
MIN_FAMILIES = 3
OP_CLASSES = {
    "exp_log": {"exp", "log"},
    "trig": {"sin", "cos", "tan", "asin", "acos", "atan", "wrap"},
    "piecewise": {"abs", "sign", "step", "min", "max"},
    "noninteger_power": {"powf", "sqrt"},
}


def cluster(x, train, k):
    """Fit scaling and centroids using training families only."""
    loc, scale = x[train].mean(axis=0), x[train].std(axis=0)
    z = (x - loc) / np.where(scale > 0, scale, 1)
    centers, _ = kmeans2(z[train], k, minit="++", iter=50, seed=42, missing="raise")
    return vq(z, centers)[0]


def choose(ok, families, subset):
    # Weight families equally so one heavily sampled equation can't pick the solver.
    grouped = ok[subset].groupby(families[subset]).mean()
    if len(grouped) < MIN_FAMILIES:
        return BASE
    scores = grouped.mean()
    return BASE if scores[BASE] >= scores.max() else scores.idxmax()


def summarize(suites, ok, ttt, routed):
    rows = np.arange(len(ok))
    j = ok.columns.get_indexer(routed)
    hit = ok.to_numpy()[rows, j]
    time = ttt.to_numpy()[rows, j]
    return hit, time, pd.Series(hit).groupby(suites.to_numpy()).mean()


def guarded_threshold(x, ok, family, train):
    """Learn a single switch; require wins on two families and no net losing family."""
    outcomes = ok.to_numpy(dtype=int)
    delta = outcomes - outcomes[:, [ok.columns.get_loc(BASE)]]
    best, rule = 0.0, None
    for col in range(x.shape[1]):
        v = x[:, col]
        finite = np.isfinite(v)
        values = np.unique(v[train & finite])
        for cut in (values[:-1] + values[1:]) / 2:
            for lower in (True, False):
                route = finite & (v <= cut if lower else v > cut)
                subset = train & route
                if np.unique(family[subset]).size < MIN_FAMILIES:
                    continue
                net = np.zeros((int(family.max()) + 1, delta.shape[1]), dtype=int)
                np.add.at(net, family[subset], delta[subset])
                valid = ((net > 0).sum(axis=0) >= 2) & (net >= 0).all(axis=0)
                # Weight each training family equally; the switch can abstain entirely.
                counts = np.bincount(family[train], minlength=len(net))
                scores = (net / counts.clip(min=1)[:, None]).sum(axis=0)
                scores[~valid] = 0
                j = scores.argmax()
                if scores[j] > best:
                    best, rule = scores[j], (route, ok.columns[j])
    return rule


def report(suites, ok, ttt, picked, baseline):
    base_hit, base_t, base_suite = baseline
    hit, time, by_suite = summarize(suites, ok, ttt, picked)
    both = hit & base_hit & (time > 0) & (base_t > 0)
    ratio = np.exp(np.mean(np.log(time[both] / base_t[both]))) if both.any() else np.nan
    print(
        f"  Leave-one-family-out: {by_suite.mean():.2%} "
        f"({100 * (by_suite - base_suite).mean():+.2f} pp); "
        f"{(hit & ~base_hit).sum()} rescues, {(base_hit & ~hit).sum()} losses; "
        f"paired time ratio on {both.sum()} shared hits: {ratio:.3f}x"
    )
    print("  Routes:", pd.Series(picked).value_counts().to_dict())
    print("  Per-suite delta (pp):", (100 * (by_suite - base_suite)).round(2).to_dict())


def threshold_cv(x, ok, families):
    family, labels = pd.factorize(families)
    picked = np.full(len(ok), BASE, dtype=object)
    for held_out in range(len(labels)):
        test = family == held_out
        rule = guarded_threshold(x, ok, family, ~test)
        if rule is not None:
            route, solver = rule
            picked[test & route] = solver
    return picked


def equation_features(path):
    """Operator presence on the residual expression, not on its Jacobian."""
    data = json.loads(path.read_text())
    features = {}
    for problem in data["problems"]:
        ops = data["programs"][problem["prog_f"]]["ops"]
        names = {op[0] for op in ops}
        flags = {name: bool(names & members) for name, members in OP_CLASSES.items()}
        flags["division"] = "div" in names or any(op[0] == "powi" and op[2] < 0 for op in ops)
        features[problem["pid"]] = flags
    return pd.DataFrame.from_dict(features, orient="index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records", type=Path, help="saved dev gate records including auto and challengers"
    )
    parser.add_argument(
        "--equations", type=Path, help="also test residual operator flags from the frozen dev gate"
    )
    parser.add_argument(
        "--probe", action="store_true", help="also test a standalone, time-charged probe"
    )
    args = parser.parse_args()
    if not args.records.name.startswith("dev_"):
        parser.error("use dev gate results only")
    df = score_gate(args.records)
    keys = ["problem", "start"]
    cases = df[df.solver == BASE].set_index(keys).sort_index()
    ok = df.pivot(index=keys, columns="solver", values=f"ok_{MAIN_MS:g}").reindex(cases.index)
    ttt = df.pivot(index=keys, columns="solver", values="ttt").reindex(cases.index)
    if ok.isna().any().any():
        parser.error("each solver must have results for every case")
    # varpro_lm is an alias of auto, not a distinct algorithm.
    ok = ok.drop(columns="rs_varpro_lm", errors="ignore").astype(bool)
    ttt = ttt[ok.columns]
    families = cases.gate_group
    suites = cases.suite
    sizes = families.value_counts()
    # Fit clustering on distinct structures within each family, not repeated starts.
    unique = ~cases.reset_index().duplicated(["gate_group", *FEATURES]).to_numpy()
    x = cases[list(FEATURES)].to_numpy(float)
    x[:, 1:] = np.log1p(x[:, 1:])
    print(f"{len(cases)} cases, {len(sizes)} families, {unique.sum()} family/feature combinations")
    print("Static features:", ", ".join(FEATURES))
    baseline = summarize(suites, ok, ttt, [BASE] * len(ok))
    print(
        f"Always auto: {baseline[2].mean():.2%}; per-case oracle ceiling: "
        f"{ok.any(axis=1).groupby(suites).mean().mean():.2%}"
    )
    for k in (3, 5):
        labels = cluster(x, unique, k)
        print(f"\n{k} clusters, fitted on all dev (descriptive only)")
        for c in range(k):
            mask = labels == c
            best = choose(ok, families, mask)
            rates = ok[mask].mean()
            names = ", ".join(f"{s}: {n}" for s, n in suites[mask].value_counts().items())
            print(
                f"  c{c}: {mask.sum()} cases/{families[mask].nunique()} families; "
                f"{best}: {rates[best]:.1%} vs auto {rates[BASE]:.1%} ({names})"
            )
        picked = np.full(len(cases), BASE, dtype=object)
        for group in sizes.index:
            test = families.to_numpy() == group
            labels = cluster(x, unique & ~test, k)
            for c in np.unique(labels[test]):
                picked[test & (labels == c)] = choose(ok, families, ~test & (labels == c))
        report(suites, ok, ttt, picked, baseline)

    print("\nGuarded static threshold")
    report(suites, ok, ttt, threshold_cv(x, ok, families), baseline)

    if args.equations is not None:
        ops = equation_features(args.equations).reindex(cases.index.get_level_values("problem"))
        if ops.isna().any().any():
            parser.error("the equation file does not cover the benchmark cases")
        print("\nGuarded static threshold with residual operator flags")
        print("  Flags:", ops.sum().to_dict())
        report(suites, ok, ttt, threshold_cv(np.column_stack((x, ops)), ok, families), baseline)

    if args.probe:
        if not np.isfinite(cases.probe_ms).all():
            parser.error("cannot charge probe time: some cases have no measured probe duration")
        probe_x = cases[list(PROBE_FEATURES)].to_numpy(float)
        charged_ttt = ttt.add(cases.probe_ms, axis=0)
        charged_ok = ok & charged_ttt.le(MAIN_MS)
        print(
            f"\nGuarded probe threshold, charging probe on all cases (median {cases.probe_ms.median():.3f} ms)"
        )
        print(
            f"  Always probe then auto: {charged_ok[BASE].groupby(suites).mean().mean():.2%}; "
            f"charged oracle ceiling: {charged_ok.any(axis=1).groupby(suites).mean().mean():.2%}"
        )
        report(
            suites, charged_ok, charged_ttt, threshold_cv(probe_x, charged_ok, families), baseline
        )


if __name__ == "__main__":
    main()
