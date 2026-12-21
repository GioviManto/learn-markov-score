#!/usr/bin/env python
"""E135: the predeclared read (experiments/registry/E135.json): gates G1-G3, predictions P1-P4, D1-D3.

The neural kernel fitted three ways on fGn near H = 1/2: maximum likelihood on clean windows (direct), EM through BP
at instrument noise sigma^2 = 0.1 and 0.3 (instrument_0.1, instrument_0.3), EM with diffusion noise (diffusion, E129's
frozen rows). H 0.4-0.6, n 2048, seeds 0-7, E83's test risk.

Written on 21 Dec 2026 BEFORE any E135 output was fetched (job 846878 pending; nothing of it had been seen).

Inputs (frozen): outputs/hpc_E135/{exact.csv, e135.csv}; outputs/hpc_E129/e129.csv (diffusion rows; gate G1).

Conventions fixed here, before the data:
  * A fit's risk is its test_risk (E83's pooled relative risk); medians are over seeds 0-7 and need all eight (a
    missing or FAILED seed makes the median NaN, and a NaN comparison counts AGAINST the prediction).
  * G1: |E135 direct - E129 direct| / E129 direct <= 1e-9 in all 40 (H, seed) cells; a missing cell fails.
  * G2: 120 E135 rows (3 fits x 5 H x 8 seeds) with failed = 0, and 40 E129 diffusion fit rows.
  * G3: exact.csv at H = 0.5: |rho| < 1e-6 for all four targets and every floor < 1e-8.
  * P1: at H 0.4 and 0.6, max / min of the four seed medians <= 1.03 (both H must hold).
  * P2: at H 0.5, strict order of seed medians direct < instrument_0.1 < instrument_0.3 < diffusion.
  * P3: at H 0.45 and 0.55, median(diffusion) >= 1.03 median(direct) (both H).
  * P4: at H 0.4 and 0.6, each fit's median <= 1.05 x its own floor (floor_<fit> in exact.csv); all eight must hold.
  * D2's estimation error per fit: e = sqrt(max(median^2 - floor^2, 0)).
  * D3's fitted lag-1 correlation: E135's c1_fit; for diffusion it is recomputed from E129's theta with E135's
    chain_correlations (prints 'not computed' if that fails).
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e135.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

OUT = ROOT / "outputs" / "hpc_E135"
E129 = ROOT / "outputs" / "hpc_E129" / "e129.csv"
HS = (0.4, 0.45, 0.5, 0.55, 0.6)
SEEDS = tuple(range(8))
FITS = ("direct", "instrument_0.1", "instrument_0.3", "diffusion")


def full_median(v) -> float:
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) == len(SEEDS) and np.isfinite(v).all() else float("nan")


def strictly_increasing(v) -> bool:
    v = np.asarray(v, float)
    return bool(np.isfinite(v).all() and np.all(np.diff(v) > 0))


def spread_ok(v, tol=1.03) -> bool:
    v = np.asarray(v, float)
    return bool(np.isfinite(v).all() and v.max() / v.min() <= tol)


def load():
    for p in (OUT / "exact.csv", OUT / "e135.csv", E129):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    ex = pd.read_csv(OUT / "exact.csv")
    d = pd.read_csv(OUT / "e135.csv", low_memory=False)
    d["failed"] = d["failed"].fillna(0).astype(int) if "failed" in d else 0
    old = pd.read_csv(E129, low_memory=False)
    old = old[(old.family == "fgn") & (old.kind == "fit")]
    ok = d[d.failed == 0][["hurst", "seed", "fit", "test_risk", "checkpoint", "at_cap", "fit_wall", "c1_fit"]]
    diff = old[old.fit == "diffusion"][["hurst", "seed", "fit", "test_risk", "checkpoint", "at_cap", "fit_wall", "theta"]]
    t = pd.concat([ok, diff], ignore_index=True)
    t["hurst"] = t.hurst.astype(float).round(2)
    ex["hurst"] = ex.hurst.astype(float).round(2)
    return ex, d, old, t


def risks(t, H, fit) -> np.ndarray:
    x = t[(t.hurst == round(H, 2)) & (t.fit == fit)].drop_duplicates(["seed"], keep="last").set_index("seed").test_risk
    return np.array([float(x.get(s, np.nan)) for s in SEEDS])


def med(t, H, fit) -> float:
    return full_median(risks(t, H, fit))


def exact(ex, H, col) -> float:
    x = ex[ex.hurst == round(H, 2)]
    return float(x[col].iloc[0]) if len(x) and col in x else float("nan")


# ============================================================================================ gates

def gate_g1(d, old):
    new = d[(d.fit == "direct") & (d.failed == 0)]
    o = old[old.fit == "direct"]
    worst, bad = 0.0, 0
    for H in HS:
        for s in SEEDS:
            a = new[(new.hurst.round(2) == round(H, 2)) & (new.seed == s)].test_risk
            b = o[(o.hurst.round(2) == round(H, 2)) & (o.seed == s)].test_risk
            r = abs(float(a.iloc[0]) - float(b.iloc[0])) / float(b.iloc[0]) if len(a) and len(b) else np.inf
            worst, bad = max(worst, r), bad + int(not r <= 1e-9)
    return bad == 0, f"{40 - bad}/40 cells within 1e-9, largest {worst:.1e}"


def gate_g2(d, old):
    n_new = len(d[d.failed == 0].drop_duplicates(["hurst", "seed", "fit"]))
    n_fail = int((d.failed == 1).sum())
    n_diff = len(old[old.fit == "diffusion"].drop_duplicates(["hurst", "seed"]))
    return n_new == 120 and n_diff == 40 and n_fail == 0, f"E135 rows {n_new}/120 (FAILED {n_fail}), E129 diffusion {n_diff}/40"


def gate_g3(ex):
    x = ex[ex.hurst == 0.5]
    if not len(x):
        return False, "no H = 0.5 row"
    rho = max(abs(float(x[f"rho_{f}"].iloc[0])) for f in FITS)
    fl = max(float(x[f"floor_{f}"].iloc[0]) for f in FITS)
    return rho < 1e-6 and fl < 1e-8, f"max |rho| {rho:.1e}, max floor {fl:.1e}"


# ============================================================================================ predictions

def p1(t):
    print("\nP1  H 0.4 and 0.6: the four fits' seed-median risks within 3% (max/min <= 1.03)")
    oks = []
    for H in (0.4, 0.6):
        m = [med(t, H, f) for f in FITS]
        oks.append(spread_ok(m))
        print(f"   H {H}: " + "  ".join(f"{f} {v:.5f}" for f, v in zip(FITS, m)) + f"  max/min {max(m) / min(m):.4f}")
    return verdict("P1", all(oks), f"{sum(oks)}/2")


def p2(t):
    m = [med(t, 0.5, f) for f in FITS]
    print("\nP2  H 0.5: direct < instrument_0.1 < instrument_0.3 < diffusion (seed medians)")
    print("   " + "  ".join(f"{f} {v:.5f}" for f, v in zip(FITS, m)))
    return verdict("P2", strictly_increasing(m), "order " + " < ".join(FITS[i] for i in np.argsort(m)))


def p3(t):
    print("\nP3  H 0.45 and 0.55: median(diffusion) >= 1.03 x median(direct)")
    oks = []
    for H in (0.45, 0.55):
        r = med(t, H, "diffusion") / med(t, H, "direct")
        oks.append(bool(np.isfinite(r) and r >= 1.03))
        print(f"   H {H}: ratio {r:.4f}")
    return verdict("P3", all(oks), f"{sum(oks)}/2")


def p4(t, ex):
    print("\nP4  H 0.4 and 0.6: each fit's seed-median risk <= 1.05 x its exact floor")
    oks = []
    for H in (0.4, 0.6):
        line = []
        for f in FITS:
            r = med(t, H, f) / exact(ex, H, f"floor_{f}")
            oks.append(bool(np.isfinite(r) and r <= 1.05))
            line.append(f"{f} {r:.4f}")
        print(f"   H {H}: " + "  ".join(line))
    return verdict("P4", all(oks), f"{sum(oks)}/8")


# ============================================================================================ descriptives

def d1(ex):
    print("\nD1  exact targets (rho) and floors per fit")
    for H in HS:
        print(f"   H {H:4.2f}  " + "  ".join(f"{f}: rho {exact(ex, H, f'rho_{f}'):+.4f} floor {exact(ex, H, f'floor_{f}'):.4f}"
                                     for f in FITS))


def d2(t, ex):
    print("\nD2  test risk: seed median [min, max], and e = sqrt(median^2 - floor^2)")
    for H in HS:
        parts = []
        for f in FITS:
            v = risks(t, H, f)
            m, fl = full_median(v), exact(ex, H, f"floor_{f}")
            e = np.sqrt(max(m * m - fl * fl, 0.0)) if np.isfinite(m) else np.nan
            fin = v[np.isfinite(v)]
            rng_txt = f"[{fin.min():.4f},{fin.max():.4f}]" if len(fin) else "[missing]"
            parts.append(f"{f} {m:.4f} {rng_txt} e {e:.4f}")
        print(f"   H {H:4.2f}  " + "  ".join(parts))


def d3(t, ex):
    print("\nD3  fitted lag-1 correlation (seed median) against the target rho; checkpoints, at cap, wall")
    c1_diff = {}
    try:
        sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
        import e129_marc_benchmarks as e129
        import e135_three_fits as e135
        from markov_score.bp_grid import make_grid
        from markov_score.energy_kernel import NeuralEnergyKernel
        cfg = e129.SETTINGS
        grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
        for _, r in t[t.fit == "diffusion"].iterrows():
            k = NeuralEnergyKernel.from_theta([float(x) for x in str(r.theta).split(";")], int(cfg["energy_hidden"]),
                                              float(cfg["e_half_width"]))
            c1_diff[(round(float(r.hurst), 2), int(r.seed))] = e135.chain_correlations(k, grid, w)[0]
    except Exception as exc:  # noqa: BLE001 - a descriptive must not stop the read
        print(f"   diffusion C(1): not computed ({type(exc).__name__}: {exc})")
    for H in HS:
        parts = []
        for f in FITS:
            x = t[(t.hurst == round(H, 2)) & (t.fit == f)]
            if f == "diffusion":
                c1 = np.array([c1_diff.get((round(H, 2), s), np.nan) for s in SEEDS])
            else:
                c1 = x.set_index("seed").c1_fit.reindex(SEEDS).to_numpy(float) if "c1_fit" in x else np.full(8, np.nan)
            parts.append(f"{f} C1 {np.nanmedian(c1) if np.isfinite(c1).any() else np.nan:+.4f} "
                         f"(target {exact(ex, H, f'rho_{f}'):+.4f}) ck {x.checkpoint.median():.0f} "
                         f"cap {int(x.at_cap.sum())}/{len(x)} wall {x.fit_wall.median() / 60:.0f}m")
        print(f"   H {H:4.2f}  " + "  ".join(parts))


def main() -> int:
    ex, d, old, t = load()
    g1, m1 = gate_g1(d, old)
    g2, m2 = gate_g2(d, old)
    g3, m3 = gate_g3(ex)
    print(f"G1 direct refit = E129: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 coverage: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 exact at H 0.5: {m3} -> {'PASS' if g3 else 'FAIL'}")
    ok = g1 and g2 and g3
    p1(t)
    p2(t)
    p3(t)
    p4(t, ex)
    d1(ex)
    d2(t, ex)
    d3(t, ex)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
