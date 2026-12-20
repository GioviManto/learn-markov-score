#!/usr/bin/env python
"""E133 — the predeclared read (experiments/registry/E133.json): gates G1-G3, predictions P1-P4, rule R1, D1-D3.

Direct (maximum likelihood on clean windows) against diffusion (EM on windows noised at the twelve levels) fit of
E129's energy kernel on fGn near H = 1/2: the exact Gaussian targets and floors (part exact), and both fits' test risk
at n = 256, 1024, 8192 (part sweep) with n = 2048 from E129's frozen rows.

Written on 20 Dec 2026 BEFORE any E133 output existed (the job had not started).

Inputs (frozen): outputs/hpc_E133/{exact.csv, e133.csv}; outputs/hpc_E129/e129.csv (n = 2048, seeds 0-3, and gate G1).

Conventions fixed here, before the data:
  * risk = the row's test_risk (E83's pooled relative risk on E83's test bundle).
  * floor(fit, H) = part exact's floor_direct / floor_diffusion at that H (each fit against its own target).
  * excess per seed = sqrt(max(risk^2 - floor^2, 0)); e(fit, H, n) = the median over seeds 0-3 of the per-seed excess.
  * Comparisons between fits are paired by seed. A missing or FAILED cell counts AGAINST every prediction it enters.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e133.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

HURST = (0.45, 0.5, 0.55)
SIZES = (256, 1024, 2048, 8192)
NEW_SIZES = (256, 1024, 8192)
SEEDS = (0, 1, 2, 3)
FITS = ("direct", "diffusion")
OUT = ROOT / "outputs" / "hpc_E133"
E129 = ROOT / "outputs" / "hpc_E129" / "e129.csv"


def load():
    for p in (OUT / "exact.csv", OUT / "e133.csv", E129):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    ex = pd.read_csv(OUT / "exact.csv")
    sw = pd.read_csv(OUT / "e133.csv")
    old = pd.read_csv(E129, low_memory=False)
    old = old[(old.family == "fgn") & (old.kind == "fit") & (old.n == 2048)]
    return ex, sw, old


def risk_table(sw, old) -> dict:
    """(H, n, fit, seed) -> test risk (NaN if missing or failed); n = 2048 from E129, the rest from E133."""
    out = {}
    ok = sw[sw.get("failed", 0) == 0] if "failed" in sw else sw
    for H in HURST:
        for fit in FITS:
            for s in SEEDS:
                for n in NEW_SIZES:
                    r = ok[np.isclose(ok.hurst, H) & (ok.n == n) & (ok.fit == fit) & (ok.seed == s)]
                    out[(H, n, fit, s)] = float(r.test_risk.iloc[0]) if len(r) == 1 else np.nan
                r = old[np.isclose(old.hurst, H) & (old.fit == fit) & (old.seed == s) & (old.failed == 0)]
                out[(H, 2048, fit, s)] = float(r.test_risk.iloc[0]) if len(r) == 1 else np.nan
    return out


def floors(ex) -> dict:
    out = {}
    for H in HURST:
        r = ex[np.isclose(ex.hurst, H)]
        out[(H, "direct")] = float(r.floor_direct.iloc[0]) if len(r) else np.nan
        out[(H, "diffusion")] = float(r.floor_diffusion.iloc[0]) if len(r) else np.nan
    return out


def excess(R, F, H, n, fit) -> float:
    v = [R[(H, n, fit, s)] for s in SEEDS]
    if any(not np.isfinite(x) for x in v):
        return np.nan
    f = F[(H, fit)]
    return float(np.median([np.sqrt(max(x * x - f * f, 0.0)) for x in v]))


# ============================================================================================ gates

def gate_g1(sw, old):
    msgs, ok = [], True
    for H in HURST:
        a = sw[np.isclose(sw.hurst, H) & (sw.n == 2048) & (sw.seed == 0) & (sw.fit == "direct")]
        b = old[np.isclose(old.hurst, H) & (old.seed == 0) & (old.fit == "direct")]
        if len(a) != 1 or len(b) != 1 or not np.isfinite(a.test_risk.iloc[0]):
            ok = False
            msgs.append(f"H {H}: missing")
            continue
        rel = abs(float(a.test_risk.iloc[0]) / float(b.test_risk.iloc[0]) - 1.0)
        ok &= rel <= 1e-9
        msgs.append(f"H {H}: rel {rel:.1e}")
    return ok, "; ".join(msgs)


def gate_g2(sw):
    need = [(H, n, s, f) for H in HURST for n in NEW_SIZES for s in SEEDS for f in FITS]
    have = sw[sw.failed == 0] if "failed" in sw else sw
    keys = {(round(float(h), 4), int(n), int(s), f) for h, n, s, f in zip(have.hurst, have.n, have.seed, have.fit)}
    miss = [k for k in need if (round(k[0], 4), k[1], k[2], k[3]) not in keys]
    failed = int((sw.failed != 0).sum()) if "failed" in sw else 0
    return not miss and failed == 0, f"{len(need) - len(miss)}/{len(need)} cells, {failed} failed"


def gate_g3(ex):
    r = ex[np.isclose(ex.hurst, 0.5)]
    if len(r) != 1:
        return False, "H 0.5 row missing"
    r = r.iloc[0]
    ok = (abs(r.rho_direct) < 1e-4 and abs(r.rho_diffusion) < 1e-4 and abs(r.s_direct - 1) < 1e-4
          and abs(r.s_diffusion - 1) < 1e-4 and r.floor_direct < 1e-8 and r.floor_diffusion < 1e-8)
    return bool(ok), (f"rho {r.rho_direct:+.1e}/{r.rho_diffusion:+.1e}, s {r.s_direct:.6f}/{r.s_diffusion:.6f}, "
                      f"floors {r.floor_direct:.1e}/{r.floor_diffusion:.1e}")


# ============================================================================================ predictions

def p1(R):
    bad = []
    for H in HURST:
        for n in SIZES:
            c = sum(1 for s in SEEDS if np.isfinite(R[(H, n, "diffusion", s)]) and np.isfinite(R[(H, n, "direct", s)])
                    and R[(H, n, "diffusion", s)] >= R[(H, n, "direct", s)])
            if c < 3:
                bad.append(f"H {H} n {n}: {c}/4")
    return verdict("P1 diffusion fit's risk >= direct in >= 3 of 4 seeds at every H, n", not bad,
                   "all hold" if not bad else "; ".join(bad))


def p2(R, F):
    bad, rows = [], []
    for H in HURST:
        for fit in FITS:
            e = [excess(R, F, H, n, fit) for n in SIZES]
            rows.append(f"H {H} {fit}: " + " ".join(f"{x:.4f}" for x in e))
            if not all(np.isfinite(e)) or not all(a > b for a, b in zip(e[:-1], e[1:])):
                bad.append(f"H {H} {fit}")
    ok = verdict("P2 excess decreases with n for both fits at every H", not bad,
                 "all decrease" if not bad else "not decreasing: " + ", ".join(bad))
    print("     e(n) for n = " + ", ".join(map(str, SIZES)) + ":\n       " + "\n       ".join(rows))
    return ok


def ratios(R, F) -> dict:
    out = {}
    for H in HURST:
        for n in SIZES:
            a, b = excess(R, F, H, n, "diffusion"), excess(R, F, H, n, "direct")
            out[(H, n)] = a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
    return out


def p3(R, F):
    q = ratios(R, F)
    bad = [f"H {H} n {n}: {v:.2f}" for (H, n), v in q.items() if not (np.isfinite(v) and 1.2 <= v <= 2.5)]
    ok = verdict("P3 e_diffusion / e_direct in [1.2, 2.5] at every H, n", not bad,
                 "all inside" if not bad else "outside: " + "; ".join(bad))
    for H in HURST:
        print(f"     H {H}: " + " ".join(f"n{n} {q[(H, n)]:.2f}" for n in SIZES))
    return ok, q


def p4(R):
    bad, msg = [], []
    for H in HURST:
        a = [R[(H, 8192, "diffusion", s)] for s in SEEDS]
        b = [R[(H, 8192, "direct", s)] for s in SEEDS]
        if not all(np.isfinite(a + b)):
            bad.append(f"H {H}: missing")
            continue
        d = abs(np.median(a) - np.median(b))
        msg.append(f"H {H}: {d:.4f}")
        if d >= 0.004:
            bad.append(f"H {H}: {d:.4f}")
    return verdict("P4 at n 8192 the fits' seed-median risks differ by < 0.004 at every H", not bad, "; ".join(msg))


def r1(ok1, ok2, ok3, q):
    if ok1 and ok2 and ok3:
        print("R1: 'the same target, a larger estimation noise' (P1-P3 hold)")
        return
    trend = []
    for H in HURST:
        v = [q[(H, n)] for n in SIZES]
        if all(np.isfinite(v)):
            if all(a < b for a, b in zip(v[:-1], v[1:])):
                trend.append(f"H {H} grows")
            elif all(a > b for a, b in zip(v[:-1], v[1:])):
                trend.append(f"H {H} shrinks")
    if not ok3 and trend:
        print("R1: the ratio moves steadily with n (" + ", ".join(trend) + "): the fits converge at different rates; "
              "the target difference is not negligible")
    else:
        print("R1: not read as 'same target, larger noise' (P1-P3 do not all hold); no steady trend in the ratio")


# ============================================================================================ descriptive

def d1(ex):
    print("\nD1 exact targets (Gaussian first-order chains):")
    print("   H     rho_dir  rho_dif  s_dir   s_dif   floor_dir floor_dif  C(8) exact  dir      dif")
    for _, r in ex.sort_values("hurst").iterrows():
        print(f"   {r.hurst:.2f}  {r.rho_direct:+.4f}  {r.rho_diffusion:+.4f}  {r.s_direct:.4f}  {r.s_diffusion:.4f}  "
              f"{r.floor_direct:.4f}    {r.floor_diffusion:.4f}     {r.c_lag_exact:+.4f}  {r.c_lag_direct:+.5f} "
              f"{r.c_lag_diffusion:+.5f}")


def d2(R, F):
    print("\nD2 test risk against n (seed median [min, max]); floor from part exact:")
    for H in HURST:
        for fit in FITS:
            cells = []
            for n in SIZES:
                v = np.array([R[(H, n, fit, s)] for s in SEEDS])
                cells.append(f"n{n} {np.nanmedian(v):.4f} [{np.nanmin(v):.4f}, {np.nanmax(v):.4f}]"
                             if np.isfinite(v).any() else f"n{n} -")
            print(f"   H {H} {fit:9s} floor {F[(H, fit)]:.4f}: " + "  ".join(cells))


def d3(sw):
    print("\nD3 selected checkpoints, at-cap counts, wall time (E133 cells):")
    ok = sw[sw.failed == 0] if "failed" in sw else sw
    for fit in FITS:
        for n in NEW_SIZES:
            r = ok[(ok.fit == fit) & (ok.n == n)]
            if len(r):
                print(f"   {fit:9s} n {n:5d}: checkpoint median {r.checkpoint.median():.0f}, at cap {int(r.at_cap.sum())}"
                      f"/{len(r)}, wall median {r.fit_wall.median() / 60:.1f} min")


def main() -> int:
    ex, sw, old = load()
    R, F = risk_table(sw, old), floors(ex)
    g1, m1 = gate_g1(sw, old)
    g2, m2 = gate_g2(sw)
    g3, m3 = gate_g3(ex)
    print(f"G1 direct refit at n 2048 = E129: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 coverage: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 exact at H 0.5: {m3} -> {'PASS' if g3 else 'FAIL'}")
    ok1 = p1(R)
    ok2 = p2(R, F)
    ok3, q = p3(R, F)
    p4(R)
    r1(ok1, ok2, ok3, q)
    d1(ex)
    d2(R, F)
    d3(sw)
    ok = g1 and g2 and g3
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
