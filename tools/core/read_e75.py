"""Read E75 against its registered predictions (experiments/registry/E75.json).

    python tools/core/read_e75.py            # gates, verdicts P1-P6, descriptive D1-D4

Inputs: outputs/E75/{bundles,oracle,learned}.csv (laptop parts) and outputs/hpc_E75_timing/timing.csv (the citable
exclusive-node timing; P5 is PENDING without it, and a laptop outputs/E75/timing.csv is shown as descriptive only).
Every error is the relative score error against the 2401-point reference; seed means over seeds 0-3. A missing or
failed row counts AGAINST every prediction it enters (a seed mean needs every seed).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3)
TWELVE = (0.05, 0.0725, 0.1053, 0.1527, 0.2216, 0.3215, 0.4665, 0.6769, 0.9821, 1.425, 2.0676, 3.0)
G1_MAX = 1e-4
G1_EXEMPT = ("uniform",)


def load(root=ROOT):
    d = root / "outputs" / "E75"
    oracle, bundles = pd.read_csv(d / "oracle.csv"), pd.read_csv(d / "bundles.csv")
    learned = pd.read_csv(d / "learned.csv") if (d / "learned.csv").exists() else None
    for name, df, key in (("oracle", oracle, ["part", "kernel", "seed", "n_grid", "half_width", "t"]),
                          ("learned", learned, ["kernel", "seed", "n_grid", "t"])):
        if df is not None:
            dup = df.duplicated(key)
            assert not dup.any(), f"G2: duplicate {name} rows: {df[dup].head()}"
    g1 = bundles.dropna(subset=["g1_rel"]).set_index("kernel").g1_rel
    bad = {k: v for k, v in g1.items() if k not in G1_EXEMPT and not v <= G1_MAX}
    assert not bad, f"G1: reference not converged: {bad}"
    timing = root / "outputs" / "hpc_E75_timing" / "timing.csv"
    return {"oracle": oracle, "learned": learned, "g1": g1,
            "timing": pd.read_csv(timing) if timing.exists() else None,
            "timing_laptop": pd.read_csv(d / "timing.csv") if (d / "timing.csv").exists() else None}


# ------------------------------------------------------------------ arithmetic

def oracle_mean(o, kernel, n, t, part="oracle"):
    x = o[(o.part == part) & (o.kernel == kernel) & (o.n_grid == n) & np.isclose(o.t, t)].set_index("seed").risk_level
    x = x.reindex(SEEDS).to_numpy(float)
    return float(x.mean()) if np.isfinite(x).all() else np.nan


def n_star(o, kernel, t, thr=1e-3):
    for n in sorted(o[(o.part == "oracle")].n_grid.unique()):
        v = oracle_mean(o, kernel, n, t)
        if np.isfinite(v) and v <= thr:
            return int(n)
    return np.inf


def pooled_halfwidth(o, kernel, hw):
    """Seed mean of the per-seed error pooled over the twelve levels, on the half-width ladder."""
    vals = []
    for s in SEEDS:
        d = o[(o.part == "halfwidth") & (o.kernel == kernel) & np.isclose(o.half_width, hw) & (o.seed == s)
              & o.t.isin(TWELVE)]
        vals.append(np.sqrt(d.sq_err.sum() / d.sq_ref.sum()) if len(d) == len(TWELVE) else np.nan)
    vals = np.array(vals)
    return float(vals.mean()) if np.isfinite(vals).all() else np.nan


def learned_mean(lr, kernel, n):
    if lr is None:
        return np.nan
    x = lr[(lr.kernel == kernel) & (lr.n_grid == n)].drop_duplicates("seed").set_index("seed").test_pooled_twelve
    x = x.reindex(SEEDS).to_numpy(float)
    return float(x.mean()) if np.isfinite(x).all() else np.nan


def verdicts(data):
    o, lr, tm = data["oracle"], data["learned"], data["timing"]
    v = {}
    ns = {k: n_star(o, k, 0.05) for k in ("gauss", "bimodal", "laplace", "uniform", "spiky")}
    ok = ns["gauss"] <= ns["bimodal"] <= ns["laplace"] <= ns["uniform"] and ns["spiky"] >= 201
    v["P1"] = (ok, f"n* at t = 0.05 (1e-3): {ns}")
    smooth = {k: max(oracle_mean(o, k, 101, t) for t in TWELVE) for k in ("gauss", "bimodal")}
    rough = {k: oracle_mean(o, k, 101, 0.05) for k in ("laplace", "uniform")}
    ok = all(np.isfinite(x) and x <= 1e-6 for x in smooth.values()) and all(np.isfinite(x) and x >= 1e-4 for x in rough.values())
    v["P2"] = (ok, f"N_g = 101: worst smooth error {smooth}; rough error at t = 0.05 {rough}")
    bad, detail = [], {}
    for k in sorted(o.kernel.unique()):
        a, b = n_star(o, k, 0.005), n_star(o, k, 0.05)
        detail[k] = (a, b)
        if not (np.isfinite(b) and a >= 2 * b):
            bad.append(k)
    v["P3"] = (not bad, f"n*(0.005), n*(0.05): {detail}" + ("" if not bad else f"; FAILS for {bad}"))
    ratio = {k: learned_mean(lr, k, 101) / learned_mean(lr, k, 401) for k in ("gauss", "bimodal", "student", "laplace", "spiky")}
    ok = all(np.isfinite(ratio[k]) and ratio[k] <= 1.15 for k in ("gauss", "bimodal", "student", "laplace")) \
        and np.isfinite(ratio["spiky"]) and ratio["spiky"] > 1.15
    v["P4"] = (ok, "learned error ratio N_g 101 / 401: " + ", ".join(f"{k} {r:.3f}" for k, r in ratio.items()))
    if tm is None:
        v["P5"] = (None, "PENDING: no exclusive-node timing (outputs/hpc_E75_timing/timing.csv)")
    else:
        t = tm.set_index("n_grid").ms_per_sequence_all_levels
        v["P5"] = (bool(4 * t[101] <= t[401]), f"ms per sequence (12 levels): N_g 101 {t[101]:.3f}, 401 {t[401]:.3f}, "
                   f"ratio {t[401] / t[101]:.2f}")
    st, ga = pooled_halfwidth(o, "student", 4.0), pooled_halfwidth(o, "gauss", 4.0)
    v["P6"] = (bool(np.isfinite(st) and np.isfinite(ga) and st >= 10 * ga),
               f"half-width 4 (spacing 0.04), pooled: student {st:.2e}, gauss {ga:.2e}")
    return v


def descriptive(data):
    o, lr = data["oracle"], data["learned"]
    d = {}
    kernels = list(dict.fromkeys(o.kernel))
    ladder = sorted(o[o.part == "oracle"].n_grid.unique())
    for t in (0.005, 0.05, 1.0):
        tab = pd.DataFrame({n: {k: oracle_mean(o, k, n, min(o.t.unique(), key=lambda x: abs(x - t))) for k in kernels}
                            for n in ladder})
        d[f"D1 oracle error, t ~ {t}"] = "\n" + tab.to_string(float_format=lambda x: f"{x:.1e}")
    rows = {k: {f"n*({t},{thr:g})": n_star(o, k, t, thr) for t in (0.005, 0.05) for thr in (1e-3, 1e-4)} for k in kernels}
    d["D2 n*"] = "\n" + pd.DataFrame(rows).T.to_string()
    hws = sorted(o[o.part == "halfwidth"].half_width.unique())
    d["D3 half-width, pooled"] = "\n" + pd.DataFrame({hw: {k: pooled_halfwidth(o, k, hw) for k in kernels}
                                                       for hw in hws}).to_string(float_format=lambda x: f"{x:.1e}")
    if lr is not None:
        grids = sorted(lr.n_grid.unique())
        d["D4 learned, pooled over the twelve"] = "\n" + pd.DataFrame(
            {n: {k: learned_mean(lr, k, n) for k in kernels} for n in grids}).to_string(float_format=lambda x: f"{x:.4f}")
    tl = data["timing"] if data["timing"] is not None else data["timing_laptop"]
    if tl is not None:
        d["timing" + ("" if data["timing"] is not None else " (laptop, descriptive)")] = \
            "\n" + tl[["n_grid", "ms_per_sequence_all_levels"]].to_string(index=False)
    d["G1"] = dict(data["g1"].round(10))
    return d


def main(argv) -> int:
    data = load()
    for key, (ok, detail) in verdicts(data).items():
        print(f"{key}: {'PENDING' if ok is None else 'CONFIRMED' if ok else 'FALSIFIED'} -- {detail}")
    for key, text in descriptive(data).items():
        print(f"{key}: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
