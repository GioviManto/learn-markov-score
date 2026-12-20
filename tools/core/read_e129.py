#!/usr/bin/env python
"""E129 — the predeclared read (experiments/registry/E129.json): gates G1-G3, predictions P1-P5, rule R1, D1-D3.

Marc's question (D = fit through diffusion + diffusion sampler, against A = direct fit + chain) on Jerome's two
benchmarks: fGn at H = 0.4 ... 0.6 and real calcium. P = direct fit + diffusion sampler, X = fit through diffusion +
chain.

Written on 20 Dec 2026 BEFORE any E129 row was opened. The outputs had been fetched and frozen at 09:38 UTC that
morning, before this reader existed (a slip against the plan, recorded in the E125-E129 status file); nothing of them
had been seen except the last three lines of the job log.

Inputs (frozen): outputs/hpc_E129/e129.csv; E83's outputs/hpc_E83_h2/arms.csv (H = 0.6 bundles, gate G1).

Conventions fixed here, before the data:
  * C(r) is a gen row's 'acf' column (pooled over its 64 sequences, normalised by the pooled variance,
    experiments/dwell_stats.acf). fGn's reference is the exact C(r) = (|r+1|^2H - 2 r^2H + |r-1|^2H) / 2; calcium's is
    the 'ref' row of the same (dataset, seed) (all 512-site windows of that split's test neurons).
  * dist(arm; lags) = mean over the lags of |C_arm(r) - C_ref(r)|.
  * fGn comparisons are per seed (0-7). Calcium comparisons use seed means (seeds 0-3) of the per-seed quantity, then
    compare per dataset (1-10).
  * A missing or FAILED cell makes every comparison it enters count AGAINST the prediction (for 'D is not closer'
    predictions it counts as D closer). R1 is evaluated on present cells only (a missing cell never makes a finding).
  * Exit status 1 if a gate fails or the input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e129.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

HURST = (0.4, 0.45, 0.5, 0.55, 0.6)
H_NOT_HALF = (0.4, 0.45, 0.55, 0.6)
SEEDS_FGN = tuple(range(8))
DATASETS = tuple(range(1, 11))
SEEDS_CAL = (0, 1, 2, 3)
ARMS = ("A", "X", "P", "D")
N_SEQ = 64
LAGS_SHOW = (1, 2, 4, 8, 16, 32, 64)
Z99 = 2.3263478740408408                      # N(0, 1) 99% quantile: fGn's exact tails


def exact_acf(H: float, rmax: int) -> np.ndarray:
    r = np.arange(rmax + 1, dtype=float)
    c = 0.5 * (np.abs(r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))
    c[0] = 1.0
    return c


def parse_acf(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) and s else np.full(1, np.nan)


def dist(c: np.ndarray, ref: np.ndarray, lags) -> float:
    lags = np.asarray(list(lags))
    if len(c) <= lags.max() or len(ref) <= lags.max():
        return np.nan
    return float(np.mean(np.abs(c[lags] - ref[lags])))


def load() -> pd.DataFrame:
    p = ROOT / "outputs" / "hpc_E129" / "e129.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    d = pd.read_csv(p)
    d["failed"] = d["failed"].fillna(0).astype(int) if "failed" in d else 0
    d["hurst"] = d["hurst"].astype(float).round(4)
    return d


def gen_acf(d: pd.DataFrame) -> dict:
    """(family, key, seed, arm) -> C(r), for gen rows with the full 64 sequences; key = H (fGn) or dataset (calcium)."""
    out = {}
    for r in d[(d.kind == "gen") & (d.failed == 0)].itertuples():
        if int(r.n_seq) != N_SEQ:
            continue
        key = float(r.hurst) if r.family == "fgn" else int(r.k)
        out[(r.family, key, int(r.seed), r.arm)] = parse_acf(r.acf)
    return out


def cal_ref(d: pd.DataFrame) -> dict:
    out = {}
    for r in d[(d.kind == "ref") & (d.failed == 0)].itertuples():
        if int(r.n_seq) > 0:
            out[(int(r.k), int(r.seed))] = parse_acf(r.acf)
    return out


# ============================================================================================ gates

def gate_g1(d: pd.DataFrame) -> tuple[bool, str]:
    e83 = pd.read_csv(ROOT / "outputs" / "hpc_E83_h2" / "arms.csv")
    e83 = e83[np.isclose(e83.hurst, 0.6) & (e83.n_chains == 2048)].drop_duplicates("seed").set_index("seed")
    f = d[(d.family == "fgn") & (d.kind == "fit")]
    same, msgs = 0, []
    for s in SEEDS_FGN:
        rows = f[np.isclose(f.hurst, 0.6) & (f.seed == s)]
        ok = (len(rows) == 2 and s in e83.index and (rows.val_bundle == e83.val_bundle[s]).all()
              and (rows.test_bundle == e83.test_bundle[s]).all())
        same += int(ok)
    msgs.append(f"H = 0.6: {same}/8 seeds with E83's bundles for both fits")
    present = 0
    for H in HURST:
        for s in SEEDS_FGN:
            rows = f[np.isclose(f.hurst, H) & (f.seed == s)]
            present += int(len(rows) == 2 and rows.val_bundle.notna().all() and rows.test_bundle.notna().all()
                           and rows.val_bundle.nunique() == 1 and rows.test_bundle.nunique() == 1)
    msgs.append(f"bundle hashes recorded and shared by both fits in {present}/40 (H, seed)")
    return same == 8 and present == 40, "; ".join(msgs)


def gate_g2(d: pd.DataFrame) -> tuple[bool, str]:
    f = d[(d.family == "calcium") & (d.kind == "fit") & (d.fit == "direct") & (d.failed == 0)]
    rel = (np.abs(f.test_dsm - f.frozen_dsm) / np.abs(f.frozen_dsm)).to_numpy(float)
    ok = len(f) == len(DATASETS) * len(SEEDS_CAL) and np.all(rel <= 1e-6)
    return ok, f"{len(f)}/40 direct calcium cells, worst relative difference {np.nanmax(rel) if len(rel) else np.inf:.1e}"


def gate_g3(d: pd.DataFrame) -> tuple[bool, str, list]:
    missing = []
    G = gen_acf(d)
    R = cal_ref(d)
    fits = d[(d.kind == "fit") & (d.failed == 0)]
    for fam, keys, seeds in (("fgn", HURST, SEEDS_FGN), ("calcium", DATASETS, SEEDS_CAL)):
        for key in keys:
            for s in seeds:
                for fit, arms in (("direct", ("A", "P")), ("diffusion", ("X", "D"))):
                    if fam == "fgn":
                        has_fit = len(fits[(fits.family == fam) & np.isclose(fits.hurst, key) & (fits.seed == s)
                                           & (fits.fit == fit)]) == 1
                    else:
                        has_fit = len(fits[(fits.family == fam) & (fits.k == key) & (fits.seed == s)
                                           & (fits.fit == fit)]) == 1
                    if not has_fit or not all((fam, key, s, a) in G for a in arms):
                        missing.append(f"{fam} {key} s{s} {fit}")
                if fam == "calcium" and (key, s) not in R:
                    missing.append(f"calcium {key} s{s} ref")
    n_failed = int(d.failed.sum())
    ok = not missing and n_failed == 0
    return ok, f"{len(missing)} missing or failed cells, {n_failed} FAILED rows {missing[:6]}", missing


# ============================================================================================ predictions

def fgn_dist(G, H, s, arm, lags):
    c = G.get(("fgn", H, s, arm))
    return dist(c, exact_acf(H, 64), lags) if c is not None else np.nan


def cal_dist(G, R, k, arm, lags):
    """Seed mean over seeds 0-3 of dist(arm) against that seed's test windows; NaN if any seed is missing."""
    v = [dist(G[("calcium", k, s, arm)], R[(k, s)], lags) if ("calcium", k, s, arm) in G and (k, s) in R else np.nan
         for s in SEEDS_CAL]
    return float(np.mean(v)) if np.all(np.isfinite(v)) else np.nan


def d_closer_fgn(G, H, lags=range(2, 17), missing_counts_as_closer=True) -> int:
    """Seeds where D is closer to the exact correlation than A (P2's rule)."""
    n = 0
    for s in SEEDS_FGN:
        a, b = fgn_dist(G, H, s, "D", lags), fgn_dist(G, H, s, "A", lags)
        if np.isfinite(a) and np.isfinite(b):
            n += int(a < b)
        else:
            n += int(missing_counts_as_closer)
    return n


def d_closer_cal(G, R, lags=range(1, 65), missing_counts_as_closer=True) -> int:
    n = 0
    for k in DATASETS:
        a, b = cal_dist(G, R, k, "D", lags), cal_dist(G, R, k, "A", lags)
        if np.isfinite(a) and np.isfinite(b):
            n += int(a < b)
        else:
            n += int(missing_counts_as_closer)
    return n


def p1(G, R) -> bool:
    per_h = {}
    for H in HURST:
        ok = 0
        for s in SEEDS_FGN:
            cp, ca = G.get(("fgn", H, s, "P")), G.get(("fgn", H, s, "A"))
            ok += int(cp is not None and ca is not None and dist(cp, ca, range(1, 65)) < 0.01)
        per_h[H] = ok
    cal = 0
    for k in DATASETS:
        v = [dist(G[("calcium", k, s, "P")], G[("calcium", k, s, "A")], range(1, 65))
             if ("calcium", k, s, "P") in G and ("calcium", k, s, "A") in G else np.nan for s in SEEDS_CAL]
        cal += int(np.all(np.isfinite(v)) and np.mean(v) < 0.02)
    ok = all(v >= 7 for v in per_h.values()) and cal >= 9
    return verdict("P1 sampler, mean |C_P - C_A| over r = 1-64 (direct kernel)", ok,
                   f"fGn seeds below 0.01 per H {per_h} (need >= 7 each); calcium datasets below 0.02: {cal}/10 (need >= 9)")


def p2(G) -> bool:
    closer = {H: d_closer_fgn(G, H) for H in HURST}
    half = {}
    for arm in ARMS:
        v = [dist(G[("fgn", 0.5, s, arm)], np.zeros(65), range(1, 17)) if ("fgn", 0.5, s, arm) in G else np.nan
             for s in SEEDS_FGN]
        half[arm] = float(np.median(v)) if np.all(np.isfinite(v)) else np.nan
    ok = all(v < 7 for v in closer.values()) and all(np.isfinite(v) and v < 0.01 for v in half.values())
    return verdict("P2 fGn: D not closer than A (r = 2-16)", ok,
                   f"seeds D closer per H {closer} (falsified at >= 7); H = 0.5 seed-median mean |C(r)|, r = 1-16: "
                   + ", ".join(f"{a} {v:.4f}" for a, v in half.items()) + " (need < 0.01)")


def p3(G) -> bool:
    med = {}
    for H in (0.55, 0.6):
        v = [G[("fgn", H, s, "X")][1] - G[("fgn", H, s, "A")][1]
             if ("fgn", H, s, "X") in G and ("fgn", H, s, "A") in G else np.nan for s in SEEDS_FGN]
        med[H] = float(np.median(v)) if np.all(np.isfinite(v)) else np.nan
    ok = all(np.isfinite(v) and v > 0 for v in med.values())
    return verdict("P3 fits differ: seed median C_X(1) - C_A(1) > 0", ok,
                   ", ".join(f"H = {H}: {v:+.4f}" for H, v in med.items()))


def p4(G, R) -> bool:
    n = d_closer_cal(G, R)
    return verdict("P4 calcium: D closer to the test windows than A (r = 1-64, seed means)", n <= 6,
                   f"in {n}/10 datasets (need <= 6)")


def p5(G) -> bool:
    ex = exact_acf(0.6, 64)[8]
    med = {}
    for arm in ("A", "D"):
        v = [G[("fgn", 0.6, s, arm)][8] if ("fgn", 0.6, s, arm) in G else np.nan for s in SEEDS_FGN]
        med[arm] = float(np.median(v)) if np.all(np.isfinite(v)) else np.nan
    ok = all(np.isfinite(v) and v < 0.012 for v in med.values())
    return verdict("P5 H = 0.6: seed medians of C(8) below 0.012", ok,
                   f"A {med['A']:.4f}, D {med['D']:.4f}; exact C(8) = {ex:.4f}")


def r1(G, R) -> None:
    fg = {H: d_closer_fgn(G, H, missing_counts_as_closer=False) for H in HURST}
    cal = d_closer_cal(G, R, missing_counts_as_closer=False)
    found_any = any(fg[H] >= 7 for H in H_NOT_HALF) or cal >= 8
    control = fg[0.5] >= 7
    found = found_any and not control
    print(f"R1 (with E125's R1): Marc's effect {'FOUND' if found else 'not found'} -- seeds D closer (P2's rule) "
          f"{fg}; calcium datasets D closer {cal}/10 (found at >= 8); control H = 0.5 D closer >= 7: {control}")


# ============================================================================================ descriptive

def q(v, p):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return float(np.quantile(v, p)) if len(v) else np.nan


def d1(G, R) -> None:
    print("\nD1 C(r) at r = " + ", ".join(map(str, LAGS_SHOW)) + ": seed median [10%, 90%]")
    for H in HURST:
        ex = exact_acf(H, 64)
        print(f"  fGn H = {H}: exact " + " ".join(f"{ex[r]:+.4f}" for r in LAGS_SHOW))
        for arm in ARMS:
            cs = [G[("fgn", H, s, arm)] for s in SEEDS_FGN if ("fgn", H, s, arm) in G]
            print(f"    {arm}  " + "  ".join(f"{q([c[r] for c in cs], .5):+.4f} [{q([c[r] for c in cs], .1):+.3f},"
                                           f"{q([c[r] for c in cs], .9):+.3f}]" for r in LAGS_SHOW))
    print("  calcium: per dataset, seed means of mean |C - C_test| over r = 1-64 (A X P D) and C(1), C(8) seed medians"
          " (test / A / D)")
    for k in DATASETS:
        dd = " ".join(f"{cal_dist(G, R, k, a, range(1, 65)):.4f}" for a in ARMS)
        tst = [R[(k, s)] for s in SEEDS_CAL if (k, s) in R]
        ca = [G[("calcium", k, s, "A")] for s in SEEDS_CAL if ("calcium", k, s, "A") in G]
        cd = [G[("calcium", k, s, "D")] for s in SEEDS_CAL if ("calcium", k, s, "D") in G]
        print(f"    k = {k:2d}: dist {dd} | C(1) {q([c[1] for c in tst], .5):.3f} / {q([c[1] for c in ca], .5):.3f} / "
              f"{q([c[1] for c in cd], .5):.3f} | C(8) {q([c[8] for c in tst], .5):.3f} / {q([c[8] for c in ca], .5):.3f}"
              f" / {q([c[8] for c in cd], .5):.3f}")


def d2(d: pd.DataFrame) -> None:
    f = d[(d.kind == "fit") & (d.failed == 0)]
    print("\nD2 the two fits: test metric seed median, selected checkpoint median, at-cap count")
    for H in HURST:
        parts = []
        for fit in ("direct", "diffusion"):
            x = f[(f.family == "fgn") & np.isclose(f.hurst, H) & (f.fit == fit)]
            parts.append(f"{fit} risk {x.test_risk.median():.4e} ck {x.checkpoint.median():.0f} cap {int(x.at_cap.sum())}/{len(x)}")
        print(f"  fGn H = {H}: " + " | ".join(parts))
    for k in DATASETS:
        parts = []
        for fit in ("direct", "diffusion"):
            x = f[(f.family == "calcium") & (f.k == k) & (f.fit == fit)]
            parts.append(f"{fit} DSM {x.test_dsm.mean():.5f} ck {x.checkpoint.median():.0f} cap {int(x.at_cap.sum())}/{len(x)}")
        print(f"  calcium k = {k:2d}: " + " | ".join(parts))


def d3(d: pd.DataFrame) -> None:
    g = d[(d.kind == "gen") & (d.failed == 0)]
    print("\nD3 variance, skewness, 1% and 99% quantiles: seed medians (fGn reference 1, 0, -/+2.326)")
    for H in HURST:
        x = g[(g.family == "fgn") & np.isclose(g.hurst, H)]
        print(f"  fGn H = {H}: " + " | ".join(
            f"{a} {x[x.arm == a]['var'].median():.3f} {x[x.arm == a]['skew'].median():+.3f} {x[x.arm == a].q01.median():+.2f}"
            f" {x[x.arm == a].q99.median():+.2f}" for a in ARMS))
    ref = d[(d.kind == "ref") & (d.failed == 0)]
    x = g[g.family == "calcium"]
    agg = lambda t: f"{t['var'].median():.3f} {t['skew'].median():+.2f} {t.q01.median():+.2f} {t.q99.median():+.2f}"
    print("  calcium, medians over datasets and seeds: test " + agg(ref) + " | "
          + " | ".join(f"{a} " + agg(x[x.arm == a]) for a in ARMS))


def main() -> int:
    d = load()
    G, R = gen_acf(d), cal_ref(d)
    assert abs(exact_acf(0.6, 8)[8] - 0.023) < 5e-4, "exact fGn correlation formula"     # the registry's number
    g1, m1 = gate_g1(d)
    g2, m2 = gate_g2(d)
    g3, m3, _ = gate_g3(d)
    print(f"G1 fGn bundles: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 calcium direct kernels = E96's frozen fits: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")
    p1(G, R)
    p2(G)
    p3(G)
    p4(G, R)
    p5(G)
    r1(G, R)
    d1(G, R)
    d2(d)
    d3(d)
    ok = g1 and g2 and g3
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
