#!/usr/bin/env python
"""E137: the predeclared read (experiments/registry/E137.json): gates G1-G4, predictions P1-P6, D1-D5.

Other closed-form global corrections of E129's first-order kernels on fGn near H = 1/2, on E136's windows, noise and
streams: free filters of radius 2, 4, 8, 16 and 31 ('filter', E136's), a power-law tail and a Gaussian tail (four
numbers per level each), and the free filter plus 50 products of 2 and 3 neighbouring values ('poly'). Fits direct and
diffusion; H 0.4-0.6, n 2048, seeds 0-7; E83's test risk; generation for power, gauss and poly.

Written on 21 Dec 2026 BEFORE any E137 output was fetched (job 846958 queued; nothing of it had been seen).

Inputs (frozen): outputs/hpc_E137/{exact.csv, e137.csv}; outputs/hpc_E129/e129.csv (G1); outputs/hpc_E136/{e136.csv,
exact.csv} (G2, G4, D4, D5); D4 also reads E132's panel-B BiGRU rows.

Conventions fixed here, before the data:
  * A row's risk is test_risk (E83's pooled relative risk). Comparisons are paired by seed; a missing or FAILED cell
    is NaN and counts AGAINST the prediction.
  * G1: kernel arm vs E129's frozen test_risk of the same (H, seed, fit): relative difference <= 1e-6, all 80 cells.
  * G2: filter arm vs E136's frozen filter test_risk: relative difference <= 1e-6, all 80 cells.
  * G3: 720 rows (80 cells x 9 arms) with failed = 0; the 240 power, gauss and poly rows have a non-empty gen_acf;
    no FAILED cell.
  * G4: exact.csv: every floor < 1e-8 at H = 0.5; at every (H, fit) kernel >= r2 >= r4 >= r8 >= r16 >= filter (1e-12
    slack); floor_filter = E136's exact floor_filter within 1e-9; power and gauss >= floor_filter - 1e-12.
  * P1: power < filter in >= 7/8 seeds at each of the 10 (H, fit) pairs.
  * P2: at H 0.4 and 0.6: power <= 0.3 x kernel in 8/8 seeds, four (H, fit) pairs.
  * P3: at H 0.4 and 0.6: gauss > power in >= 7/8 seeds, four pairs.
  * P4: poly >= 0.98 x filter in >= 7/8 seeds at each of the 10 (H, fit) pairs.
  * P5: at H 0.4 and 0.6: seed-median r2 >= 1.5 x seed-median r16 (both over all 8 seeds), four pairs.
  * P6: at H 0.4 and 0.6: power's seed-median generated C(2), C(4), C(8) within 0.015 of fGn's exact C(r), four pairs.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e137.py            (an output folder may be given for a dry run only)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

OUT = ROOT / "outputs" / "hpc_E137"
E129 = ROOT / "outputs" / "hpc_E129" / "e129.csv"
E136 = ROOT / "outputs" / "hpc_E136"
HS = (0.4, 0.45, 0.5, 0.55, 0.6)
SEEDS = tuple(range(8))
FITS = ("direct", "diffusion")
RADII = ("r2", "r4", "r8", "r16", "filter")
ARMS = ("kernel", "filter", "r2", "r4", "r8", "r16", "power", "gauss", "poly")
GEN_ARMS = ("power", "gauss", "poly")
warnings.filterwarnings("ignore", message="All-NaN slice")   # missing cells print nan
T_SCHEDULE = (0.05, 0.0725, 0.1053, 0.1527, 0.2216, 0.3215, 0.4665, 0.6769, 0.9821, 1.425, 2.0676, 3.0)


def exact_acf(H: float, rmax: int) -> np.ndarray:
    r = np.arange(rmax + 1, dtype=float)
    c = 0.5 * (np.abs(r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))
    c[0] = 1.0
    return c


def parse(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) and s else np.array([])


def count(a, b, rel) -> int:
    """Seeds where rel(a, b) holds (NaN in either counts against)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(np.sum(np.isfinite(a) & np.isfinite(b) & rel(a, b)))


def full_median(v) -> float:
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) == len(SEEDS) and np.isfinite(v).all() else float("nan")


def load(out: Path):
    for p in (out / "exact.csv", out / "e137.csv", E129, E136 / "e136.csv", E136 / "exact.csv"):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    ex = pd.read_csv(out / "exact.csv")
    ex["hurst"] = ex.hurst.astype(float).round(2)
    d = pd.read_csv(out / "e137.csv", low_memory=False)
    d["failed"] = d["failed"].fillna(0).astype(int) if "failed" in d else 0
    d["hurst"] = d.hurst.astype(float).round(2)
    old = pd.read_csv(E129, low_memory=False)
    old = old[(old.family == "fgn") & (old.kind == "fit")].copy()
    old["hurst"] = old.hurst.astype(float).round(2)
    e136 = pd.read_csv(E136 / "e136.csv", low_memory=False)
    e136["failed"] = e136["failed"].fillna(0).astype(int)
    e136["hurst"] = e136.hurst.astype(float).round(2)
    ex136 = pd.read_csv(E136 / "exact.csv")
    ex136["hurst"] = ex136.hurst.astype(float).round(2)
    return ex, d, old, e136, ex136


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


def per_level(d, H, fit, arm, name) -> np.ndarray:
    """Seed medians of a per-level ';' column (NaN if any seed is missing)."""
    x = d[(d.hurst == round(H, 2)) & (d.fit == fit) & (d.arm == arm) & (d.failed == 0)].drop_duplicates(["seed"])
    A = [parse(v) for v in x[name]] if name in x else []
    if len(A) != len(SEEDS) or any(len(a) != len(T_SCHEDULE) for a in A):
        return np.full(len(T_SCHEDULE), np.nan)
    return np.median(np.array(A), axis=0)


# ============================================================================================ gates

def _match(new, ref, H, f, tol):
    o = ref[(ref.hurst == round(H, 2)) & (ref.fit == f)].drop_duplicates(["seed"], keep="last").set_index("seed")
    worst, bad = 0.0, 0
    for s, v in zip(SEEDS, new):
        b = float(o.test_risk.get(s, np.nan)) if len(o) else np.nan
        r = abs(v - b) / b if np.isfinite(v) and np.isfinite(b) else np.inf
        worst, bad = max(worst, r), bad + int(not r <= tol)
    return worst, bad


def gate_match(d, ref, arm):
    worst, bad = 0.0, 0
    for H in HS:
        for f in FITS:
            w, b = _match(col(d, H, f, arm), ref, H, f, 1e-6)
            worst, bad = max(worst, w), bad + b
    return bad == 0, f"{80 - bad}/80 cells within 1e-6, largest {worst:.1e}"


def gate_g3(d):
    ok = d[d.failed == 0].drop_duplicates(["hurst", "seed", "fit", "arm"])
    n = int(ok.arm.isin(ARMS).sum())
    g = ok[ok.arm.isin(GEN_ARMS)]
    n_gen = int(g.gen_acf.astype(str).str.len().gt(3).sum()) if "gen_acf" in g else 0
    n_fail = len(d[d.failed == 1].drop_duplicates(["hurst", "seed", "fit"]))
    return n == 720 and n_gen == 240 and n_fail == 0, f"{n}/720 rows, {n_gen}/240 generations, FAILED cells {n_fail}"


def gate_g4(ex, ex136):
    msgs, ok = [], True
    h5 = ex[ex.hurst == 0.5]
    fl = [c for c in ex.columns if c.startswith("floor_")]
    a = float(h5[fl].to_numpy().max()) if len(h5) else np.inf
    ok &= a < 1e-8
    msgs.append(f"max floor at H 0.5 {a:.1e}")
    mono = shape = 0
    worst136 = 0.0
    for H in HS:
        for f in FITS:
            x = ex[(ex.hurst == round(H, 2)) & (ex.fit == f)]
            y = ex136[(ex136.hurst == round(H, 2)) & (ex136.fit == f)]
            if not len(x) or not len(y):
                ok = False
                msgs.append(f"no exact row H {H} {f}")
                continue
            seq = [float(x[f"floor_{c}"].iloc[0]) for c in ("kernel",) + RADII]
            mono += int(all(p >= q - 1e-12 for p, q in zip(seq, seq[1:])))
            ff = float(x.floor_filter.iloc[0])
            shape += int(all(float(x[f"floor_{c}"].iloc[0]) >= ff - 1e-12 for c in ("power", "gauss")))
            worst136 = max(worst136, abs(ff - float(y.floor_filter.iloc[0])))
    ok &= mono == 10 and shape == 10 and worst136 <= 1e-9
    msgs.append(f"monotone in radius {mono}/10, tails >= filter {shape}/10, |filter - E136| {worst136:.1e}")
    return ok, "; ".join(msgs)


# ============================================================================================ predictions

def p1(d):
    print("\nP1  every H: power < filter in >= 7/8 seeds, both fits")
    oks = []
    for H in HS:
        for f in FITS:
            p, w = col(d, H, f, "power"), col(d, H, f, "filter")
            n = count(p, w, lambda a, b: a < b)
            oks.append(n >= 7)
            print(f"   H {H:4.2f} {f:9s}: {n}/8 seeds; seed-median power/filter {np.nanmedian(p / w):.3f}")
    return verdict("P1", all(oks), f"{sum(oks)}/10")


def p2(d):
    print("\nP2  H 0.4 and 0.6: power <= 0.3 x kernel in 8/8 seeds, both fits")
    oks = []
    for H in (0.4, 0.6):
        for f in FITS:
            p, k = col(d, H, f, "power"), col(d, H, f, "kernel")
            n = count(p, k, lambda a, b: a <= 0.3 * b)
            oks.append(n == 8)
            print(f"   H {H} {f:9s}: {n}/8 seeds; seed-median power/kernel {np.nanmedian(p / k):.3f}")
    return verdict("P2", all(oks), f"{sum(oks)}/4")


def p3(d):
    print("\nP3  H 0.4 and 0.6: gauss > power in >= 7/8 seeds, both fits")
    oks = []
    for H in (0.4, 0.6):
        for f in FITS:
            g, p = col(d, H, f, "gauss"), col(d, H, f, "power")
            n = count(g, p, lambda a, b: a > b)
            oks.append(n >= 7)
            print(f"   H {H} {f:9s}: {n}/8 seeds; seed-median gauss/power {np.nanmedian(g / p):.3f}")
    return verdict("P3", all(oks), f"{sum(oks)}/4")


def p4(d):
    print("\nP4  every H: poly >= 0.98 x filter in >= 7/8 seeds, both fits (products do not help)")
    oks = []
    for H in HS:
        for f in FITS:
            q, w = col(d, H, f, "poly"), col(d, H, f, "filter")
            n = count(q, w, lambda a, b: a >= 0.98 * b)
            oks.append(n >= 7)
            print(f"   H {H:4.2f} {f:9s}: {n}/8 seeds; seed-median poly/filter {np.nanmedian(q / w):.3f}")
    return verdict("P4", all(oks), f"{sum(oks)}/10")


def p5(d):
    print("\nP5  H 0.4 and 0.6: seed-median r2 >= 1.5 x seed-median r16, both fits")
    oks = []
    for H in (0.4, 0.6):
        for f in FITS:
            a, b = full_median(col(d, H, f, "r2")), full_median(col(d, H, f, "r16"))
            ok = bool(np.isfinite(a) and np.isfinite(b) and a >= 1.5 * b)
            oks.append(ok)
            print(f"   H {H} {f:9s}: r2 {a:.4f}  r16 {b:.4f}  ratio {a / b:.2f}" + ("  ok" if ok else ""))
    return verdict("P5", all(oks), f"{sum(oks)}/4")


def p6(d):
    print("\nP6  H 0.4 and 0.6: power's generated C(2), C(4), C(8) within 0.015 of exact, both fits")
    oks = []
    for H in (0.4, 0.6):
        ex = exact_acf(H, 16)
        for f in FITS:
            c = gen_acf(d, H, f, "power")
            dev = [abs(c[r] - ex[r]) for r in (2, 4, 8)]
            ok = all(np.isfinite(x) and x <= 0.015 for x in dev)
            oks.append(ok)
            print(f"   H {H} {f:9s}: |dC| r=2,4,8: " + " ".join(f"{x:.4f}" for x in dev) + ("  ok" if ok else ""))
    return verdict("P6", all(oks), f"{sum(oks)}/4")


# ============================================================================================ descriptives

def d1(d):
    print("\nD1  chosen exponent beta(t) (power) and width ell(t) (gauss), seed medians, levels t = 0.05 ... 3")
    for H in HS:
        print(f"   H {H:4.2f} (2 - 2H = {2 - 2 * H:.2f})")
        for f in FITS:
            b, e = per_level(d, H, f, "power", "shape_param"), per_level(d, H, f, "gauss", "shape_param")
            print(f"     {f:9s} beta " + " ".join(f"{v:.1f}" for v in b) + "   ell " + " ".join(f"{v:g}" for v in e))


def d2(d, ex):
    print("\nD2  test risk (seed medians) against the radius, with the exact floors in brackets")
    print("    " + " " * 15 + "  ".join(f"{a:>15s}" for a in ("kernel",) + RADII + ("power", "gauss", "poly")))
    for H in HS:
        for f in FITS:
            x = ex[(ex.hurst == round(H, 2)) & (ex.fit == f)]
            cells = []
            for a in ("kernel",) + RADII + ("power", "gauss", "poly"):
                m = full_median(col(d, H, f, a))
                fl = float(x[f"floor_{a}"].iloc[0]) if len(x) and f"floor_{a}" in x else np.nan
                cells.append(f"{m:.4f} ({fl:.4f})" if np.isfinite(fl) else f"{m:.4f}         ")
            print(f"    H {H:4.2f} {f:9s} " + "  ".join(cells))
    print("  per-level risk (seed medians), H 0.4 and 0.6, direct kernel:")
    for H in (0.4, 0.6):
        for a in ARMS:
            v = per_level(d, H, "direct", a, "risk_levels")
            print(f"   H {H} {a:6s} " + " ".join(f"{x:.3f}" for x in v))


def d3(d):
    print("\nD3  poly: |product coefficients| / |linear taps| per level (seed medians, direct and diffusion)")
    for H in HS:
        for f in FITS:
            p, lin = per_level(d, H, f, "poly", "prod_norm"), per_level(d, H, f, "poly", "lin_norm")
            print(f"   H {H:4.2f} {f:9s} " + " ".join(f"{a / b:.2f}" if b > 0 else "nan" for a, b in zip(p, lin)))


def d4(d, e136):
    print("\nD4  seed-median test risk: E137 arms, E136's matrix, E132's BiGRU hybrid (direct kernel only)")
    try:
        e132 = pd.read_csv(ROOT / "outputs" / "hpc_E132" / "e132.csv", low_memory=False)
        bg = e132[(e132.panel == "B") & (e132.arm == "hybrid_bigru")]
    except Exception as exc:  # noqa: BLE001
        print(f"  E132: not available ({type(exc).__name__})")
        bg = None
    for H in HS:
        for f in FITS:
            parts = [f"{a} {full_median(col(d, H, f, a)):.4f}" for a in ("kernel", "filter", "r16", "power", "poly")]
            parts.append(f"E136 matrix {full_median(col(e136, H, f, 'matrix')):.4f}")
            if bg is not None and f == "direct":
                parts.append(f"E132 BiGRU {bg[bg.key.round(2) == round(H, 2)].test.median():.4f}")
            print(f"   H {H:4.2f} {f:9s} " + "  ".join(parts))


def d5(d, e136):
    print("\nD5  generated C(r), seed medians (r = 1, 2, 4, 8, 16); kernel and filter from E136 (same stream)")
    for H in HS:
        ex = exact_acf(H, 16)
        print(f"   H {H:4.2f} exact              " + " ".join(f"{ex[r]:+.3f}" for r in (1, 2, 4, 8, 16)))
        for f in FITS:
            for src, a in ((e136, "kernel"), (e136, "filter"), (d, "power"), (d, "gauss"), (d, "poly")):
                c = gen_acf(src, H, f, a)
                print(f"        {f:9s} {a:7s} " + " ".join(f"{c[r]:+.3f}" for r in (1, 2, 4, 8, 16)))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else OUT
    ex, d, old, e136, ex136 = load(out)
    g1, m1 = gate_match(d, old, "kernel")
    g2, m2 = gate_match(d, e136[(e136.arm == "filter") & (e136.failed == 0)], "filter")
    g3, m3 = gate_g3(d)
    g4, m4 = gate_g4(ex, ex136)
    print(f"G1 kernel arm = E129: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 filter arm = E136: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")
    print(f"G4 exact floors: {m4} -> {'PASS' if g4 else 'FAIL'}")
    ok = g1 and g2 and g3 and g4
    for p in (p1, p2, p3, p4, p5, p6):
        p(d)
    d1(d)
    d2(d, ex)
    d3(d)
    d4(d, e136)
    d5(d, e136)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
