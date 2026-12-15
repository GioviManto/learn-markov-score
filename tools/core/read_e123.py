#!/usr/bin/env python
"""Read E123 (single-molecule FRET of Hsp90: kernels inside BP against networks) against experiments/registry/E123.json.

    python tools/core/read_e123.py

Inputs: outputs/hpc_E123_kern/kernels.csv, outputs/hpc_E123_nets/{nets,ref,check}.csv. Adapted from read_e98.py on
16 Dec 2026 BEFORE any E123 output existed (a quick smoke run checked only that the driver runs and no cell failed).
Conventions fixed here:
  * a fit's test DSM loss is its level = -1 row; n = n_req; comparisons are paired by seed; a missing or FAILED cell is
    NaN and a comparison with a NaN side counts AGAINST the prediction;
  * G1 from check.csv (ok = 1); G2: the grid_check of the (seed 0, n = 256, energy) cell <= 1e-2, missing fails;
    G3: every (seed, n, arm) cell present and not FAILED (reported; missing cells count against through NaN);
  * P1: at n = 16 and n = 64, energy below each of window, mlp, transformer in >= 3/4 seeds (all six must hold);
    P2: the same at n = 256; P3: at every n the seed median of energy below the seed median of lmmse;
    P4: at n = 256 the seed medians of energy and free4 within 1% of each other (relative to free4).
Descriptive: D1 seed medians and quartiles per n and arm; D3 per-level losses at n = 64 and 256 (seed medians);
D4 sigma and the selected kernel of (seed 0, n = 256).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, verdict

SEEDS, SIZES = (0, 1, 2, 3), (16, 64, 256)
KERNELS, NETS = ("energy", "free4"), ("mlp", "window", "transformer")
ARMS = KERNELS + NETS
TARGETS = ("window", "mlp", "transformer")


def load():
    k = pd.read_csv(ROOT / "outputs" / "hpc_E123_kern" / "kernels.csv")
    n = pd.read_csv(ROOT / "outputs" / "hpc_E123_nets" / "nets.csv")
    r = pd.read_csv(ROOT / "outputs" / "hpc_E123_nets" / "ref.csv")
    c = pd.read_csv(ROOT / "outputs" / "hpc_E123_nets" / "check.csv")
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
    print("E123 gates")
    ok1 = bool(len(chk) and int(chk.ok.iloc[0]) == 1)
    print(f"  G1 data: sha_ok {int(chk.sha_ok.iloc[0])}, counts_ok {int(chk.counts_ok.iloc[0])}, sigma^2 {float(chk.sigma2.iloc[0]):.3f} "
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

    print("E123 predictions")
    p1 = {(n, b): wins(t, n, "energy", b) for n in (16, 64) for b in TARGETS}
    verdict("P1", all(v >= 3 for v in p1.values()),
            "energy below (window, mlp, transformer), seeds of 4: " + "; ".join(
                f"n={n}: " + ", ".join(str(p1[(n, b)]) for b in TARGETS) for n in (16, 64)))
    p2 = {b: wins(t, 256, "energy", b) for b in TARGETS}
    verdict("P2", all(v >= 3 for v in p2.values()), f"n = 256, energy below window/mlp/transformer in {p2} seeds of 4")
    lm = float(ref[(ref.metric == "dsm") & (ref.level == -1)].drop_duplicates(["seed"], keep="last").value.median())
    med = {n: float(np.nanmedian([val(t, s, n, "energy") for s in SEEDS])) for n in SIZES}
    verdict("P3", all(np.isfinite(med[n]) and med[n] < lm for n in SIZES),
            f"energy seed medians {', '.join(f'{n}: {med[n]:.4f}' for n in SIZES)} vs lmmse {lm:.4f}")
    fm = float(np.nanmedian([val(t, s, 256, "free4") for s in SEEDS]))
    rel = abs(med[256] - fm) / fm if np.isfinite(fm) else float("nan")
    verdict("P4", bool(np.isfinite(rel) and rel <= 0.01), f"n = 256, energy {med[256]:.4f} vs free4 {fm:.4f}: {rel:.2%}")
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
