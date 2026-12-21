#!/usr/bin/env python
"""E128: the predeclared read (experiments/registry/E128.json): gates G1-G3, predictions P1-P4, D1-D3.

The DNA hairpin (20R55/4T) at all 16 forces, through E98's loader and E98's arms: the neural energy kernel inside BP
(energy, 337 parameters), the networks mlp, window and transformer, and lmmse; n in (32, 128, 934), seeds 0-7. Each
kernel at n = 934 is also run as a chain, and its dwell times are set against the force's held-out test block.

Written on 20 Dec 2026 BEFORE any E128 output was opened. Both folders had been fetched and frozen that morning,
unread; only their file names and the registry's hashes had been seen.

Inputs (frozen): outputs/hpc_E128/e128.csv, outputs/hpc_E128_check/check.csv; outputs/hpc_E98_kern/kernels.csv and
outputs/hpc_E98_nets/nets.csv (gate G2). D3 also reads the hairpin file (MSD_HAIRPIN_DIR, E98's default folder).

Conventions fixed here, before the data:
  * A fit's test DSM is its pooled row (metric 'dsm', level -1); n is n_req; forces are compared rounded to 0.01 pN.
    Comparisons are paired by seed. A missing or FAILED cell is NaN, and a comparison with a NaN side counts AGAINST
    the prediction (G3).
  * G1: check.csv has all 16 forces with ok = 1 (sha256 is E98's, 12,500 points, finite sigma).
  * G2: at 13.24 pN, energy/mlp/window/transformer at n 32 and 128, seeds 0-7: |E128 - E98| / |E98| <= 1e-9 for the
    kernel and <= 1e-4 for the networks; a missing cell fails. The largest relative difference is printed. If G2
    fails and every difference is below 1e-5, the reader says so: that is round-off from different hardware (E128's
    cells ran on long_gpunew), not a code difference. The gate still FAILS as registered.
  * G3: every (force, arm, n, seed) cell present and not FAILED: 16 x 8 x 3 x 4 fits plus 16 x 8 lmmse rows.
  * P1: at a force, energy below each of window, mlp, transformer at n = 32 in >= 6/8 seeds (all three must hold);
    the prediction holds at >= 12 of the 16 forces.
  * P2: at a force, energy below transformer at n = 934 in >= 6/8 seeds; holds at >= 8 of the 16 forces.
  * P3: the kernel chain's mean dwell per state is the cell's low_mean / high_mean column (pooled over its 32 chains).
    A chain with no complete dwell in a state (NaN) counts as an infinite mean dwell: it stayed longer than the run.
    The seed median is over seeds 0-7; a missing or FAILED seed makes the force fail. The force passes iff the median
    lies inside [test_{state}_band_lo, test_{state}_band_hi] in both states; a NaN band (no test dwell) fails.
  * P4: seed medians over seeds 0-7 at n = 934 (a missing seed makes the force fail). Two-state forces: (lmmse -
    energy) / lmmse >= 0.05 at all eight. Noise-dominated forces: |energy / lmmse - 1| <= 0.03 at all five. Both parts
    must hold.
  * D2: the low state (below the training block's 30% quantile) is folded, the high state is unfolded, so 1/low_mean
    is the unfolding rate and 1/high_mean the folding rate. One step is 0.4 ms (the 0.1 ms file at step 4). The slope
    of ln k against force is a least-squares fit over the eight two-state forces (P4's list), and k_B T = 4.11 pN nm
    (298 K) turns it into Bell's distance to the transition state, x = k_B T d ln k / dF.
  * D3: the kernel's stationary law is the top eigenvector of K W on E98's grid (half width 8, 401 points), with the
    force's sigma added as Gaussian noise, binned on [-7.5, 7.5] in 60 bins, against the test block's histogram on
    the same bins; total variation distance, seed medians at n = 934. Its floor is the train-vs-test histogram TV.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e128.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

E128 = ROOT / "outputs" / "hpc_E128" / "e128.csv"
CHECK = ROOT / "outputs" / "hpc_E128_check" / "check.csv"
E98K = ROOT / "outputs" / "hpc_E98_kern" / "kernels.csv"
E98N = ROOT / "outputs" / "hpc_E98_nets" / "nets.csv"

FORCES = (12.35, 12.55, 12.59, 12.77, 12.81, 13.02, 13.03, 13.20, 13.24, 13.25, 13.43, 13.44, 13.69, 13.94, 14.19, 14.41)
TWO_STATE = (12.81, 13.02, 13.03, 13.20, 13.24, 13.25, 13.43, 13.44)
NOISE_DOM = (12.35, 12.59, 13.94, 14.19, 14.41)
SEEDS, SIZES = tuple(range(8)), (32, 128, 934)
NETS = ("window", "mlp", "transformer")
ARMS = ("energy",) + NETS
G2_FORCE, G2_SIZES = 13.24, (32, 128)
STEP_S, KT = 4e-4, 4.11               # seconds per step; k_B T in pN nm at 298 K
BIN_EDGES = np.linspace(-7.5, 7.5, 61)


# ============================================================================================ pure pieces (tested)

def wins(a, b) -> int:
    """Seeds where a is strictly below b; a NaN on either side counts against."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(np.sum(np.isfinite(a) & np.isfinite(b) & (a < b)))


def full_median(v) -> float:
    """Median over all eight seeds; NaN if any seed is missing (inf is a value, NaN is a missing cell)."""
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) == len(SEEDS) and not np.isnan(v).any() else float("nan")


def dwell_or_inf(v) -> np.ndarray:
    """A chain with no complete dwell in a state stayed longer than the run: NaN mean dwell -> inf."""
    v = np.asarray(v, float)
    return np.where(np.isnan(v), np.inf, v)


def inside(x: float, lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and not np.isnan(x) and lo <= x <= hi)


def p4_force_ok(kern: float, lmmse: float, two_state: bool) -> bool:
    if not (np.isfinite(kern) and np.isfinite(lmmse) and lmmse > 0):
        return False
    return (lmmse - kern) / lmmse >= 0.05 if two_state else abs(kern / lmmse - 1.0) <= 0.03


def rel_diff(new: float, old: float) -> float:
    if not (np.isfinite(new) and np.isfinite(old)):
        return float("inf")
    return abs(new - old) / abs(old) if old != 0 else abs(new - old)


def noisy_bins(log_pi: np.ndarray, grid: np.ndarray, w: np.ndarray, sigma: float, edges=BIN_EDGES) -> np.ndarray:
    """Bin probabilities of y = a + sigma * xi with a from the grid density exp(log_pi) (trapezoid weights w)."""
    from scipy.special import ndtr
    p = np.exp(log_pi - np.max(log_pi)) * w
    p = p / p.sum()
    cdf = ndtr((edges[None, :] - grid[:, None]) / sigma)           # (M, B + 1)
    q = p @ np.diff(cdf, axis=1)
    return q / q.sum()


def hist_bins(y, edges=BIN_EDGES) -> np.ndarray:
    h = np.histogram(np.clip(np.asarray(y, float), edges[0], edges[-1]), bins=edges)[0].astype(float)
    return h / h.sum()


def tv(p, q) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def log_slope(F, k):
    """Least-squares slope of ln k against F over the finite, positive entries (NaN if fewer than 3)."""
    F, k = np.asarray(F, float), np.asarray(k, float)
    m = np.isfinite(k) & (k > 0)
    return float(np.polyfit(F[m], np.log(k[m]), 1)[0]) if m.sum() >= 3 else float("nan")


# ============================================================================================ loading

def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["failed"] = d["failed"].fillna(0).astype(int) if "failed" in d else 0
    if "force" in d:
        d["force"] = d["force"].astype(float).round(2)
    return d


def pooled(d: pd.DataFrame, keys) -> pd.DataFrame:
    x = d[(d.metric == "dsm") & (d.level == -1) & (d.failed == 0)]
    return x.drop_duplicates(list(keys), keep="last")


def load():
    for p in (E128, CHECK, E98K, E98N):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    raw = _clean(pd.read_csv(E128, low_memory=False))
    chk = _clean(pd.read_csv(CHECK, low_memory=False))
    old = pd.concat([_clean(pd.read_csv(E98K, low_memory=False)), _clean(pd.read_csv(E98N, low_memory=False))],
                    ignore_index=True)
    return raw, chk, old


def cell(t: pd.DataFrame, f: float, n: int, arm: str) -> np.ndarray:
    """Pooled test DSM for seeds 0-7 (NaN where missing)."""
    x = t[(t.force == round(f, 2)) & (t.n_req == n) & (t.arm == arm)].set_index("seed").value
    return np.array([float(x.get(s, np.nan)) for s in SEEDS])


def col(t: pd.DataFrame, f: float, n: int, arm: str, name: str) -> np.ndarray:
    x = t[(t.force == round(f, 2)) & (t.n_req == n) & (t.arm == arm)].set_index("seed")
    return np.array([float(x[name].get(s, np.nan)) if name in x else np.nan for s in SEEDS])


def ref(t: pd.DataFrame, f: float) -> np.ndarray:
    x = t[(t.force == round(f, 2)) & (t.arm == "lmmse")].set_index("seed").value
    return np.array([float(x.get(s, np.nan)) for s in SEEDS])


# ============================================================================================ gates

def gate_g1(chk):
    have = {round(float(f), 2): int(o) for f, o in zip(chk.force, chk.ok)}
    bad = [f for f in FORCES if have.get(round(f, 2), 0) != 1]
    return not bad, f"{len(FORCES) - len(bad)}/16 forces ok" + (f"; not ok or missing: {bad}" if bad else "")


def gate_g2(t, old):
    o = pooled(old, ("seed", "n_req", "arm"))
    worst, miss, fails = {"energy": 0.0, "nets": 0.0}, 0, 0
    for arm in ARMS:
        tol, fam = (1e-9, "energy") if arm == "energy" else (1e-4, "nets")
        for n in G2_SIZES:
            new = cell(t, G2_FORCE, n, arm)
            ox = o[(o.n_req == n) & (o.arm == arm)].set_index("seed").value
            for s, v in zip(SEEDS, new):
                r = rel_diff(v, float(ox.get(s, np.nan)))
                miss += int(not np.isfinite(r))
                fails += int(not r <= tol)
                worst[fam] = max(worst[fam], r)
    ok = fails == 0
    msg = (f"max rel diff kernel {worst['energy']:.2e} (tol 1e-9), nets {worst['nets']:.2e} (tol 1e-4); "
           f"{fails}/64 cells outside tolerance, {miss} missing")
    if not ok and miss == 0 and max(worst.values()) < 1e-5:
        msg += "\n     every difference is below 1e-5: round-off from different hardware, not a code difference"
    return ok, msg


def gate_g3(raw, t):
    want = [(f, n, a) for f in FORCES for n in SIZES for a in ARMS]
    have = sum(int(np.isfinite(cell(t, f, n, a)).sum()) for f, n, a in want)
    have_ref = sum(int(np.isfinite(ref(t, f)).sum()) for f in FORCES)
    failed = raw[(raw.failed == 1) | (raw.metric == "failed")]
    n_fail = len(failed.drop_duplicates(["force", "seed", "n_req", "arm"]))
    need, need_ref = len(want) * len(SEEDS), len(FORCES) * len(SEEDS)
    ok = have == need and have_ref == need_ref and n_fail == 0
    return ok, f"fits {have}/{need}, lmmse {have_ref}/{need_ref}, FAILED cells {n_fail}"


# ============================================================================================ predictions

def p1(t):
    print("\nP1  n = 32: energy below window, mlp, transformer in >= 6/8 seeds, at >= 12/16 forces")
    good = 0
    for f in FORCES:
        e = cell(t, f, 32, "energy")
        w = {a: wins(e, cell(t, f, 32, a)) for a in NETS}
        ok = all(v >= 6 for v in w.values())
        good += ok
        print(f"   {f:5.2f} pN  " + "  ".join(f"{a} {v}/8" for a, v in w.items()) + ("  ok" if ok else ""))
    return verdict("P1", good >= 12, f"{good}/16 forces")


def p2(t):
    print("\nP2  n = 934: energy below transformer in >= 6/8 seeds, at >= 8/16 forces")
    good, line = 0, []
    for f in FORCES:
        k = wins(cell(t, f, 934, "energy"), cell(t, f, 934, "transformer"))
        good += k >= 6
        line.append(f"{f:.2f}:{k}")
    print("   " + "  ".join(line))
    return verdict("P2", good >= 8, f"{good}/16 forces")


def p3(t, chk):
    print("\nP3  n = 934: kernel chain's seed-median mean dwell (steps) inside the test 90% band, both states, >= 12/16")
    good = 0
    for f in FORCES:
        c = chk[chk.force == round(f, 2)]
        res = []
        for st in ("low", "high"):
            v = col(t, f, 934, "energy", f"{st}_mean")
            med = full_median(np.where(np.isnan(cell(t, f, 934, "energy")), np.nan, dwell_or_inf(v)))
            lo = float(c[f"test_{st}_band_lo"].iloc[0]) if len(c) else np.nan
            hi = float(c[f"test_{st}_band_hi"].iloc[0]) if len(c) else np.nan
            tm = float(c[f"test_{st}_mean"].iloc[0]) if len(c) else np.nan
            res.append((st, med, tm, lo, hi, inside(med, lo, hi)))
        ok = all(r[-1] for r in res)
        good += ok
        print(f"   {f:5.2f} pN  " + "   ".join(f"{st}: chain {m:7.1f} test {tm:7.1f} [{lo:7.1f},{hi:7.1f}]{' in' if i else ''}"
                                             for st, m, tm, lo, hi, i in res))
    return verdict("P3", good >= 12, f"{good}/16 forces")


def p4(t):
    print("\nP4  n = 934 seed medians: two-state forces energy >= 5% below lmmse; noise-dominated within 3%")
    parts = {}
    for name, forces, two in (("two-state", TWO_STATE, True), ("noise-dominated", NOISE_DOM, False)):
        oks = []
        for f in forces:
            k, l_ = full_median(cell(t, f, 934, "energy")), full_median(ref(t, f))
            ok = p4_force_ok(k, l_, two)
            oks.append(ok)
            print(f"   {name:15s} {f:5.2f} pN  energy {k:.4f}  lmmse {l_:.4f}  "
                  f"(lmmse - energy)/lmmse {(l_ - k) / l_:+.3f}{'  ok' if ok else ''}")
        parts[name] = (sum(oks), len(oks))
    ok = all(a == b for a, b in parts.values())
    return verdict("P4", ok, "; ".join(f"{k} {a}/{b}" for k, (a, b) in parts.items()))


# ============================================================================================ descriptives

def d1(t):
    print("\nD1  test DSM, seed median (10%-90%), per n")
    for n in SIZES:
        print(f"  n = {n}")
        print("   force   " + "".join(f"{a:>26s}" for a in ARMS + ("lmmse",)))
        for f in FORCES:
            cells = [cell(t, f, n, a) for a in ARMS] + [ref(t, f)]
            txt = []
            for v in cells:
                v = v[np.isfinite(v)]
                txt.append(f"{np.median(v):.4f} ({np.quantile(v, .1):.4f}-{np.quantile(v, .9):.4f})" if len(v) else "missing")
            print(f"   {f:5.2f} " + "".join(f"{s:>26s}" for s in txt))


def d2(t, chk):
    print(f"\nD2  rates in 1/s (one step = {STEP_S * 1e3:.1f} ms): unfolding = 1/low_mean, folding = 1/high_mean")
    print("   force    unfold test [band]          kernel n934 [10-90]      fold test [band]            kernel n934 [10-90]")
    tab = {st: {"test": [], "kern": []} for st in ("low", "high")}
    for f in FORCES:
        c = chk[chk.force == round(f, 2)]
        out = []
        for st in ("low", "high"):
            tm = float(c[f"test_{st}_mean"].iloc[0]) if len(c) else np.nan
            lo = float(c[f"test_{st}_band_lo"].iloc[0]) if len(c) else np.nan
            hi = float(c[f"test_{st}_band_hi"].iloc[0]) if len(c) else np.nan
            v = col(t, f, 934, "energy", f"{st}_mean")
            v = dwell_or_inf(v[np.isfinite(cell(t, f, 934, "energy"))])
            r = 1.0 / (v * STEP_S) if len(v) else np.array([np.nan])
            km = float(np.median(r))
            tab[st]["test"].append(1.0 / (tm * STEP_S))
            tab[st]["kern"].append(km)
            out.append(f"{1 / (tm * STEP_S):8.1f} [{1 / (hi * STEP_S):7.1f},{1 / (lo * STEP_S):7.1f}]   "
                       f"{km:8.1f} [{np.quantile(r, .1):7.1f},{np.quantile(r, .9):7.1f}]")
        print(f"   {f:5.2f}  " + "    ".join(out))
    idx = [FORCES.index(f) for f in TWO_STATE]
    for st, name in (("low", "unfolding"), ("high", "folding")):
        for src in ("test", "kern"):
            s = log_slope(np.array(TWO_STATE), np.array(tab[st][src])[idx])
            print(f"   {name:9s} {'test block' if src == 'test' else 'kernel    '}: d ln k / dF = {s:+.2f} /pN, "
                  f"Bell distance k_B T x slope = {KT * s:+.2f} nm")


def d3(t):
    print("\nD3  checkpoints and at-cap counts (seeds 0-7), and ll_monotone_drop for the kernel")
    for a in ARMS:
        for n in SIZES:
            ck, cap = col_all(t, a, n, "checkpoint"), col_all(t, a, n, "at_cap")
            print(f"   {a:12s} n {n:4d}  median checkpoint {np.nanmedian(ck) if np.isfinite(ck).any() else np.nan:7.0f}  "
                  f"at cap {int(np.nansum(cap))}/{int(np.isfinite(cap).sum())}")
    drop = t[t.arm == "energy"]["ll_monotone_drop"] if "ll_monotone_drop" in t else pd.Series(dtype=float)
    print(f"   kernel log-evidence: largest drop {drop.max():.2e}, fits with a drop > 1e-6: {int((drop > 1e-6).sum())}")
    print("\n  stationary law + noise vs the test histogram (TV, 60 bins), n = 934 kernels, seed median [min, max]")
    try:
        stationary_tv(t)
    except Exception as e:  # noqa: BLE001 - a descriptive must not stop the read
        print(f"   not computed: {type(e).__name__}: {e}")


def col_all(t, arm, n, name):
    x = t[(t.arm == arm) & (t.n_req == n)]
    return x[name].astype(float).to_numpy() if name in x else np.array([np.nan])


def stationary_tv(t):
    sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
    import e98_hairpin as e98

    from markov_score.bp_grid import make_grid
    from markov_score.energy_kernel import NeuralEnergyKernel
    from markov_score.stationary import invariant_log_density_eig
    cfg = dict(e98.SETTINGS)
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    for f in FORCES:
        data = e98.load(dict(cfg, force=f))
        h_test = hist_bins(data["test"])
        floor = tv(hist_bins(data["train"]), h_test)
        x = t[(t.force == round(f, 2)) & (t.n_req == 934) & (t.arm == "energy")]
        vals = []
        for th in x.theta.dropna():
            k = NeuralEnergyKernel.from_theta([float(v) for v in str(th).split(";")], int(cfg["energy_hidden"]),
                                              float(cfg["half_width"]))
            try:
                lp = invariant_log_density_eig(k, grid, w).log_density
            except (RuntimeError, FloatingPointError, ValueError):
                vals.append(np.nan)
                continue
            vals.append(tv(noisy_bins(lp, grid, w, data["sigma"]), h_test))
        v = np.array(vals, float)
        fin = v[np.isfinite(v)]
        print(f"   {f:5.2f} pN  kernel TV {np.median(fin) if len(fin) else np.nan:.3f} "
              f"[{fin.min() if len(fin) else np.nan:.3f}, {fin.max() if len(fin) else np.nan:.3f}]  "
              f"({len(fin)}/{len(v)} laws)   train-vs-test floor {floor:.3f}")


# ============================================================================================ main

def main() -> int:
    raw, chk, old = load()
    t = pooled(raw, ("force", "seed", "n_req", "arm"))
    g1, m1 = gate_g1(chk)
    g2, m2 = gate_g2(t, old)
    g3, m3 = gate_g3(raw, t)
    print(f"G1 data check at every force: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 13.24 pN = E98: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")
    ok = g1 and g2 and g3
    p1(t)
    p2(t)
    p3(t, chk)
    p4(t)
    d1(t)
    d2(t, chk)
    d3(t)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
