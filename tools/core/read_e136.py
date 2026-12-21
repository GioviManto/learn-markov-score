#!/usr/bin/env python
"""E136: the predeclared read (experiments/registry/E136.json): gates G1-G3, predictions P1-P4, D1-D3.

The best linear global correction of E129's first-order kernels on fGn near H = 1/2, fitted in closed form: a filter
shared by every site (63 taps per level) and a full 32 x 32 matrix per level. Arms kernel, filter, matrix; fits direct
and diffusion; H 0.4-0.6, n 2048, seeds 0-7; E83's test risk; generation with E129's diffusion sampler (32 sites).

Written on 21 Dec 2026 BEFORE any E136 output was fetched (job 846877 queued; nothing of it had been seen).

Inputs (frozen): outputs/hpc_E136/{exact.csv, e136.csv, mats/}; outputs/hpc_E129/e129.csv (gate G1). D3 also reads
the frozen E132 (panel B BiGRU), E127 (H 0.4, 0.45, 0.55) and E83 (H 0.5, 0.6) rows at n = 2048.

Conventions fixed here, before the data:
  * A row's risk is test_risk (E83's pooled relative risk). Comparisons are paired by seed; a missing or FAILED cell
    is NaN and counts AGAINST the prediction.
  * G1: kernel arm vs E129's frozen test_risk of the same (H, seed, fit): relative difference <= 1e-6, all 80 cells.
  * G2: 240 rows (80 cells x 3 arms), failed = 0, each with a non-empty gen_acf.
  * G3: exact.csv: every floor < 1e-8 at H = 0.5, and floor_matrix < 1e-8 at every H.
  * P1 (filter) and P2 (matrix): at H 0.4 and 0.6, for both fits, risk <= 0.5 x the kernel's in 8/8 seeds (four
    (H, fit) pairs must all hold).
  * P3: at H 0.5, for both fits and both corrections, risk <= 1.10 x the kernel's in >= 7/8 seeds (four must hold).
  * P4: at H 0.4 and 0.6, for both fits: the filter's seed-median generated C(2), C(4), C(8) within 0.015 of fGn's
    exact C(r) = (|r+1|^2H - 2 r^2H + |r-1|^2H) / 2, and the kernel's seed-median C(2) off by more than 0.03.
  * D1: the exact correction of each fit's Gaussian target chain (rho, s from exact.csv; first site N(0, 1)),
    D_t = sqrt(Delta) (Q_t^-1 - P_t^-1), bulk row 16, against the learned filter w_j (j = -15 ... 15): correlation and
    norm ratio |w| / |D row|, seed medians, at the levels t = 0.05, 0.3215 and 3.0.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e136.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

OUT = ROOT / "outputs" / "hpc_E136"
E129 = ROOT / "outputs" / "hpc_E129" / "e129.csv"
HS = (0.4, 0.45, 0.5, 0.55, 0.6)
SEEDS = tuple(range(8))
FITS = ("direct", "diffusion")
ARMS = ("kernel", "filter", "matrix")
T_SCHEDULE = (0.05, 0.0725, 0.1053, 0.1527, 0.2216, 0.3215, 0.4665, 0.6769, 0.9821, 1.425, 2.0676, 3.0)
D1_LEVELS = (0, 5, 11)
RADIUS, BULK, JMAX = 31, 16, 15


def exact_acf(H: float, rmax: int) -> np.ndarray:
    r = np.arange(rmax + 1, dtype=float)
    c = 0.5 * (np.abs(r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))
    c[0] = 1.0
    return c


def parse(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) and s else np.array([])


def wins_half(corr, kern, factor) -> int:
    """Seeds with corr <= factor x kern (NaN counts against)."""
    c, k = np.asarray(corr, float), np.asarray(kern, float)
    return int(np.sum(np.isfinite(c) & np.isfinite(k) & (c <= factor * k)))


def full_median(v) -> float:
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) == len(SEEDS) and np.isfinite(v).all() else float("nan")


def load():
    for p in (OUT / "exact.csv", OUT / "e136.csv", E129):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    ex = pd.read_csv(OUT / "exact.csv")
    ex["hurst"] = ex.hurst.astype(float).round(2)
    d = pd.read_csv(OUT / "e136.csv", low_memory=False)
    d["failed"] = d["failed"].fillna(0).astype(int) if "failed" in d else 0
    d["hurst"] = d.hurst.astype(float).round(2)
    old = pd.read_csv(E129, low_memory=False)
    old = old[(old.family == "fgn") & (old.kind == "fit")].copy()
    old["hurst"] = old.hurst.astype(float).round(2)
    return ex, d, old


def col(d, H, fit, arm, name="test_risk") -> np.ndarray:
    x = d[(d.hurst == round(H, 2)) & (d.fit == fit) & (d.arm == arm) & (d.failed == 0)]
    x = x.drop_duplicates(["seed"], keep="last").set_index("seed")
    return np.array([float(x[name].get(s, np.nan)) if name in x else np.nan for s in SEEDS])


def gen_acf(d, H, fit, arm) -> np.ndarray:
    """Seed-median generated C(r), r = 0 ... 16 (NaN where any seed is missing)."""
    x = d[(d.hurst == round(H, 2)) & (d.fit == fit) & (d.arm == arm) & (d.failed == 0)].drop_duplicates(["seed"])
    A = [parse(v) for v in x.sort_values("seed").gen_acf]
    if len(A) != len(SEEDS) or any(len(a) != len(A[0]) or len(a) == 0 for a in A):
        return np.full(17, np.nan)
    return np.median(np.array(A), axis=0)


# ============================================================================================ gates

def gate_g1(d, old):
    worst, bad = 0.0, 0
    for H in HS:
        for f in FITS:
            new = col(d, H, f, "kernel")
            o = old[(old.hurst == round(H, 2)) & (old.fit == f)].set_index("seed").test_risk
            for s, v in zip(SEEDS, new):
                b = float(o.get(s, np.nan))
                r = abs(v - b) / b if np.isfinite(v) and np.isfinite(b) else np.inf
                worst, bad = max(worst, r), bad + int(not r <= 1e-6)
    return bad == 0, f"{80 - bad}/80 cells within 1e-6, largest {worst:.1e}"


def gate_g2(d):
    ok = d[(d.failed == 0) & d.gen_acf.astype(str).str.len().gt(3)] if "gen_acf" in d else d.iloc[:0]
    n = len(ok.drop_duplicates(["hurst", "seed", "fit", "arm"]))
    n_fail = len(d[d.failed == 1].drop_duplicates(["hurst", "seed", "fit"]))
    return n == 240 and n_fail == 0, f"{n}/240 rows with generations, FAILED cells {n_fail}"


def gate_g3(ex):
    h5 = ex[ex.hurst == 0.5]
    a = float(h5[["floor_kernel", "floor_filter", "floor_matrix"]].to_numpy().max()) if len(h5) else np.inf
    b = float(ex.floor_matrix.max()) if len(ex) else np.inf
    return a < 1e-8 and b < 1e-8, f"max floor at H 0.5 {a:.1e}, max matrix floor {b:.1e}"


# ============================================================================================ predictions

def p_half(d, arm, name):
    print(f"\n{name}  H 0.4 and 0.6: {arm} risk <= 0.5 x the kernel's in 8/8 seeds, both fits")
    oks = []
    for H in (0.4, 0.6):
        for f in FITS:
            k, c = col(d, H, f, "kernel"), col(d, H, f, arm)
            n = wins_half(c, k, 0.5)
            oks.append(n == 8)
            print(f"   H {H} {f:9s}: {n}/8 seeds; seed-median ratio {np.nanmedian(c / k):.3f}")
    return verdict(name, all(oks), f"{sum(oks)}/4")


def p3(d):
    print("\nP3  H 0.5: each correction's risk <= 1.10 x the kernel's in >= 7/8 seeds, both fits")
    oks = []
    for f in FITS:
        k = col(d, 0.5, f, "kernel")
        for arm in ("filter", "matrix"):
            n = wins_half(col(d, 0.5, f, arm), k, 1.10)
            oks.append(n >= 7)
            print(f"   {f:9s} {arm:6s}: {n}/8 seeds; seed-median ratio {np.nanmedian(col(d, 0.5, f, arm) / k):.3f}")
    return verdict("P3", all(oks), f"{sum(oks)}/4")


def p4(d):
    print("\nP4  H 0.4 and 0.6: filter's generated C(2), C(4), C(8) within 0.015 of exact; kernel's C(2) off by > 0.03")
    oks = []
    for H in (0.4, 0.6):
        ex = exact_acf(H, 16)
        for f in FITS:
            cf, ck = gen_acf(d, H, f, "filter"), gen_acf(d, H, f, "kernel")
            dev = [abs(cf[r] - ex[r]) for r in (2, 4, 8)]
            kd = abs(ck[2] - ex[2])
            ok = all(np.isfinite(x) and x <= 0.015 for x in dev) and bool(np.isfinite(kd) and kd > 0.03)
            oks.append(ok)
            print(f"   H {H} {f:9s}: filter |dC| r=2,4,8: " + " ".join(f"{x:.4f}" for x in dev)
                  + f"; kernel |dC(2)| {kd:.4f}" + ("  ok" if ok else ""))
    return verdict("P4", all(oks), f"{sum(oks)}/4")


# ============================================================================================ descriptives

def d1(d, ex):
    print("\nD1  learned filter vs the exact correction's bulk row (j = -15..15): seed-median correlation, |w|/|D|")
    try:
        sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
        import e83_fgn as e83
        import e133_fit_targets as e133
    except Exception as exc:  # noqa: BLE001
        print(f"   not computed ({type(exc).__name__}: {exc})")
        return
    for H in HS:
        S = e83.fgn_cov(H)
        for f in FITS:
            x = ex[(ex.hurst == round(H, 2)) & (ex.fit == f)]
            if not len(x):
                print(f"   H {H} {f}: no exact row")
                continue
            P = e133.chain_cov(float(x.rho.iloc[0]), float(x.s.iloc[0]))
            parts = []
            for li in D1_LEVELS:
                t = T_SCHEDULE[li]
                de = 1.0 - np.exp(-2.0 * t)
                D = np.sqrt(de) * (np.linalg.inv(e133.noised(S, t)) - np.linalg.inv(e133.noised(P, t)))
                drow = D[BULK, BULK - JMAX:BULK + JMAX + 1]
                cs, ns = [], []
                for s in SEEDS:
                    p = OUT / "mats" / f"H{H:.2f}_s{s}_{f}.npz"
                    if not p.exists():
                        continue
                    wv = np.load(p)["filter"][li, RADIUS - JMAX:RADIUS + JMAX + 1]
                    cs.append(np.corrcoef(wv, drow)[0, 1] if np.std(drow) > 0 else np.nan)
                    ns.append(np.linalg.norm(wv) / np.linalg.norm(drow) if np.linalg.norm(drow) > 0 else np.nan)
                parts.append(f"t {t}: corr {np.nanmedian(cs) if cs else np.nan:+.2f} |w|/|D| "
                             f"{np.nanmedian(ns) if ns else np.nan:.2f} ({len(cs)} seeds)")
            print(f"   H {H:4.2f} {f:9s} " + "  ".join(parts))


def d2(d, ex):
    print("\nD2  test risk, seed medians, against the exact floors (kernel | filter | matrix)")
    for H in HS:
        for f in FITS:
            x = ex[(ex.hurst == round(H, 2)) & (ex.fit == f)]
            fl = [float(x[f"floor_{a}"].iloc[0]) if len(x) else np.nan for a in ARMS]
            m = [full_median(col(d, H, f, a)) for a in ARMS]
            print(f"   H {H:4.2f} {f:9s} risk " + " | ".join(f"{v:.4f}" for v in m)
                  + "   floors " + " | ".join(f"{v:.4f}" for v in fl))
    print("  per-level risk (seed medians), H 0.4 and 0.6, direct kernel:")
    for H in (0.4, 0.6):
        for a in ARMS:
            x = d[(d.hurst == H) & (d.fit == "direct") & (d.arm == a) & (d.failed == 0)]
            L = np.array([parse(v) for v in x.risk_levels if isinstance(v, str)])
            if len(L):
                print(f"   H {H} {a:6s} " + " ".join(f"{v:.3f}" for v in np.median(L, axis=0)))


def d3(d):
    print("\nD3  generated C(r), seed medians (r = 1, 2, 4, 8, 16), and other arms' test risk at n 2048")
    for H in HS:
        ex = exact_acf(H, 16)
        print(f"   H {H:4.2f} exact         " + " ".join(f"{ex[r]:+.3f}" for r in (1, 2, 4, 8, 16)))
        for f in FITS:
            for a in ARMS:
                c = gen_acf(d, H, f, a)
                print(f"        {f:9s} {a:6s} " + " ".join(f"{c[r]:+.3f}" for r in (1, 2, 4, 8, 16)))
    try:
        e132 = pd.read_csv(ROOT / "outputs" / "hpc_E132" / "e132.csv", low_memory=False)
        b = e132[(e132.panel == "B") & (e132.arm == "hybrid_bigru")]
        print("  E132 BiGRU hybrid on the direct kernel (seed median test risk): "
              + "  ".join(f"H {H}: {b[b.key.round(2) == round(H, 2)].test.median():.4f}" for H in HS))
    except Exception as exc:  # noqa: BLE001
        print(f"  E132: not available ({type(exc).__name__})")
    rows = []
    for folder in ("hpc_E127_h040", "hpc_E127_h045", "hpc_E127_h055", "hpc_E83_h1", "hpc_E83_h2"):
        p = ROOT / "outputs" / folder / "arms.csv"
        if p.exists():
            x = pd.read_csv(p, low_memory=False)
            rows.append(x[(x.n_chains == 2048) & (x.failed.fillna(0) == 0)])
    if rows:
        x = pd.concat(rows).drop_duplicates(["hurst", "seed", "arm"])
        x["hurst"] = x.hurst.astype(float).round(2)
        for H in HS:
            y = x[x.hurst == round(H, 2)].groupby("arm").risk_pooled.median()
            print(f"  E127/E83 H {H}: " + "  ".join(f"{a} {v:.4f}" for a, v in y.items()))


def main() -> int:
    ex, d, old = load()
    g1, m1 = gate_g1(d, old)
    g2, m2 = gate_g2(d)
    g3, m3 = gate_g3(ex)
    print(f"G1 rebuilt kernels = E129: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 coverage: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 exact floors: {m3} -> {'PASS' if g3 else 'FAIL'}")
    ok = g1 and g2 and g3
    p_half(d, "filter", "P1")
    p_half(d, "matrix", "P2")
    p3(d)
    p4(d)
    d1(d, ex)
    d2(d, ex)
    d3(d)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
