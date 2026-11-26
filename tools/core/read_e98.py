#!/usr/bin/env python
"""Read E98 (the DNA hairpin extension: kernels inside BP against networks) against experiments/registry/E98.json.

    python tools/core/read_e98.py

Inputs: outputs/hpc_E98_kern/kernels.csv, outputs/hpc_E98_nets/{nets,ref,check}.csv. Written on 26 Nov 2026 BEFORE any
E98 output existed (a quick smoke run checked only that the driver runs; its losses were not printed).
Conventions fixed here:
  * a fit's test DSM loss is its level = -1 row; n = n_req; comparisons are paired by seed; a missing or FAILED cell is
    NaN and a comparison with a NaN side counts AGAINST the prediction;
  * G1 from check.csv (ok = 1); G2: the grid_check of the (seed 0, n = 256, energy) cell <= 1e-2, missing fails;
    G3: every (seed, n, arm) cell present and not FAILED (reported; missing cells count against through NaN);
  * P1: at each n in (16, 32, 64), energy below each of window, mlp, transformer in >= 6/8 seeds (all nine must hold);
    P2: the same at n = 256; P3: at every n the seed median of energy below the seed median of lmmse;
    P4: at n = 256 energy below free4 in >= 6/8 seeds.
Descriptive: D1 seed medians and quartiles per n and arm; D2 energy vs bigru seed counts per n; D3 per-level losses at
n = 64 and 256 (seed medians); D4 sigma and the selected kernel of (seed 0, n = 256) for the figure (theta printed).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, verdict

SEEDS, SIZES = tuple(range(8)), (16, 32, 64, 128, 256)
KERNELS, NETS = ("energy", "free4"), ("mlp", "window", "transformer", "bigru")
ARMS = KERNELS + NETS
TARGETS = ("window", "mlp", "transformer")


def load():
    k = pd.read_csv(ROOT / "outputs" / "hpc_E98_kern" / "kernels.csv")
    n = pd.read_csv(ROOT / "outputs" / "hpc_E98_nets" / "nets.csv")
    r = pd.read_csv(ROOT / "outputs" / "hpc_E98_nets" / "ref.csv")
    c = pd.read_csv(ROOT / "outputs" / "hpc_E98_nets" / "check.csv")
    for d in (k, n, r):
        d["failed"] = d.get("failed", 0)
        d["failed"] = d["failed"].fillna(0).astype(int)
    return k, n, r, c


def table(*frames):
    x = pd.concat(frames, ignore_index=True)
    x = x[(x.metric == "dsm") & (x.failed == 0)]
    return x.drop_duplicates(["seed", "n_req", "arm", "level"], keep="last")


def val(t, seed, n, arm, level=-1):
    v = t[(t.seed == seed) & (t.n_req == n) & (t.arm == arm) & (t.level == level)].value
    return float(v.iloc[0]) if len(v) else float("nan")


def wins(t, n, a, b):
    """Seeds in which arm a is strictly below arm b (NaN on either side counts against a)."""
    return sum(1 for s in SEEDS if np.isfinite(val(t, s, n, a)) and np.isfinite(val(t, s, n, b)) and val(t, s, n, a) < val(t, s, n, b))


def main() -> int:
    k, nets, ref, chk = load()
    t = table(k, nets)
    print("E98 gates")
    ok1 = bool(len(chk) and int(chk.ok.iloc[0]) == 1)
    print(f"  G1 data: sha_ok {int(chk.sha_ok.iloc[0])}, n_ok {int(chk.n_ok.iloc[0])}, sigma^2 {float(chk.sigma2.iloc[0]):.3f} "
          f"(ok {int(chk.sigma_ok.iloc[0])}) -> {'ok' if ok1 else 'FAIL'}")
    gc = k[(k.seed == 0) & (k.n_req == 256) & (k.arm == "energy") & (k.metric == "dsm") & (k.level == -1)]
    g = float(gc.grid_check.iloc[0]) if len(gc) and "grid_check" in gc else float("nan")
    ok2 = bool(np.isfinite(g) and g <= 1e-2)
    print(f"  G2 grid 401 vs 801 (seed 0, n = 256, energy): {g:.2e} -> {'ok' if ok2 else 'FAIL'}")
    want = [(s, n, a) for s in SEEDS for n in SIZES for a in ARMS]
    have = set(zip(t[t.level == -1].seed, t[t.level == -1].n_req, t[t.level == -1].arm))
    missing = [c for c in want if c not in have]
    nfail = int((pd.concat([k, nets]).metric == "failed").sum())
    print(f"  G3 coverage: {len(want) - len(missing)}/{len(want)} cells, {nfail} FAILED; missing (first 5) {missing[:5]} "
          f"-> {'ok' if not missing else 'INCOMPLETE (counts against)'}")
    gates = ok1 and ok2

    print("E98 predictions")
    p1 = {(n, b): wins(t, n, "energy", b) for n in (16, 32, 64) for b in TARGETS}
    verdict("P1", all(v >= 6 for v in p1.values()),
            "energy below (window, mlp, transformer), seeds of 8: " + "; ".join(
                f"n={n}: " + ", ".join(str(p1[(n, b)]) for b in TARGETS) for n in (16, 32, 64)))
    p2 = {b: wins(t, 256, "energy", b) for b in TARGETS}
    verdict("P2", all(v >= 6 for v in p2.values()), f"n = 256, energy below window/mlp/transformer in {p2} seeds of 8")
    lm = float(ref[(ref.metric == "dsm") & (ref.level == -1)].drop_duplicates(["seed"], keep="last").value.median())
    med = {n: float(np.nanmedian([val(t, s, n, "energy") for s in SEEDS])) for n in SIZES}
    verdict("P3", all(np.isfinite(med[n]) and med[n] < lm for n in SIZES),
            f"energy seed medians {', '.join(f'{n}: {med[n]:.4f}' for n in SIZES)} vs lmmse {lm:.4f}")
    p4 = wins(t, 256, "energy", "free4")
    verdict("P4", p4 >= 6, f"n = 256, energy below free4 in {p4}/8 seeds")
    print(f"\n(gates {'passed' if gates else 'NOT passed'}: verdicts stand only if G1-G3 passed)")

    print("\nD1 test DSM loss: seed median [q25, q75]; lmmse reference (whole training pool) "
          f"{lm:.4f}")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        rows = []
        for n in SIZES:
            r = {"n": n}
            for a in ARMS:
                v = np.array([val(t, s, n, a) for s in SEEDS])
                r[a] = f"{np.nanmedian(v):.4f} [{np.nanquantile(v, .25):.4f}, {np.nanquantile(v, .75):.4f}]" if np.isfinite(v).any() else "nan"
            rows.append(r)
        print(pd.DataFrame(rows).set_index("n").to_string())
    print("\nD2 energy vs bigru, seeds where each is lower: " + ", ".join(
        f"n={n}: {wins(t, n, 'energy', 'bigru')}-{wins(t, n, 'bigru', 'energy')}" for n in SIZES))
    print("\nD3 per-level test DSM loss, seed medians")
    levels = sorted(x for x in t.level.unique() if x >= 0)
    for n in (64, 256):
        tab = pd.DataFrame({a: [np.nanmedian([val(t, s, n, a, lv) for s in SEEDS]) for lv in levels] for a in ARMS},
                           index=pd.Index([f"{lv:.3g}" for lv in levels], name=f"t (n={n})"))
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
    sel = k[(k.seed == 0) & (k.n_req == 256) & (k.arm == "energy") & (k.level == -1) & (k.metric == "dsm")]
    if len(sel):
        print(f"\nD4 sigma {float(sel.sigma.iloc[0]):.3f}; energy kernel (seed 0, n = 256) checkpoint {int(sel.checkpoint.iloc[0])}, "
              f"{int(sel.n_params.iloc[0])} parameters (theta in kernels.csv for the figure)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
