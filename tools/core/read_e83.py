"""Read E83 (fractional Gaussian noise) against experiments/registry/E83.json.

    python tools/core/read_e83.py

Arms: first, pair (EM-BP), mlp, window (DSM), floor1 / floor2 (Gaussian denoisers of the best first- and second-order
chains). Risks: E03's pooled relative score error against the exact Gaussian posterior mean.
"""
from __future__ import annotations

import json

import numpy as np

from _jgb_review import ROOT, csvs, one_per_fit, seed_mean, seed_values, verdict, wins

SEEDS = tuple(range(8))
HURST = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
SIZES = (512, 2048)


def calibration():
    c = json.loads((ROOT / "experiments/registry/E83.json").read_text())["calibration_2026_11_19"]
    return {round(h, 2): dict(delta1=d1, floor1=f1, floor2=f2)
            for h, d1, f1, f2 in zip(c["H"], c["delta1"], c["floor1"], c["floor2"])}


def load():
    d = csvs("outputs/hpc_E83_h*/arms.csv")
    d["hurst"] = d.hurst.round(2)
    return one_per_fit(d, ["hurst", "seed", "n_chains", "arm"])


def gates(d, cal):
    ok = True
    for H in HURST:
        for arm, key in (("floor1", "floor1"), ("floor2", "floor2")):
            v = seed_mean(seed_values(d, SEEDS, hurst=H, arm=arm, n_chains=2048))
            ref = cal[H][key]
            good = (abs(v) < 1e-9) if ref == 0 else abs(v / ref - 1) <= 0.02
            ok &= bool(good)
            print(f"  G1/G2 H={H}: {arm} {v:.4f} vs closed form {ref:.4f} {'ok' if good else 'FAIL'}")
    return ok


def predictions(d, cal):
    v = lambda H, arm, n=2048: seed_values(d, SEEDS, hurst=H, arm=arm, n_chains=n)
    out = {}
    f = v(0.5, "first")
    out["P1"] = verdict("P1", wins(f, v(0.5, "mlp")) >= 7 and wins(f, v(0.5, "window")) >= 7,
                        f"H=0.5: first beats mlp {wins(f, v(0.5, 'mlp'))}/8, window {wins(f, v(0.5, 'window'))}/8")
    r = {H: seed_mean(v(H, "first")) / cal[H]["floor1"] for H in (0.3, 0.7, 0.8, 0.9)}
    out["P2"] = verdict("P2", all(np.isfinite(x) and 0.9 <= x <= 1.25 for x in r.values()),
                        "first / floor1: " + ", ".join(f"H={H} {x:.3f}" for H, x in r.items()))
    ratio = {H: seed_mean(v(H, "window")) / seed_mean(v(H, "first")) for H in (0.6, 0.9)}
    best_net = min(("mlp", "window"), key=lambda a: seed_mean(v(0.9, a)) if np.isfinite(seed_mean(v(0.9, a))) else np.inf)
    w9 = wins(v(0.9, best_net), v(0.9, "first"))
    out["P3"] = verdict("P3", ratio[0.6] > ratio[0.9] and w9 >= 6,
                        f"window/first H=0.6 {ratio[0.6]:.3f} > H=0.9 {ratio[0.9]:.3f}; {best_net} beats first at H=0.9 {w9}/8")
    ok4, det = True, []
    for H in (0.3, 0.6, 0.7, 0.8, 0.9):
        w = wins(v(H, "pair"), v(H, "first")); ok4 &= w >= 7; det.append(f"H={H} pair<first {w}/8")
    for H in (0.7, 0.8, 0.9):
        x = seed_mean(v(H, "pair")) / cal[H]["floor2"]; ok4 &= bool(np.isfinite(x) and x <= 1.25); det.append(f"H={H} pair/floor2 {x:.3f}")
    out["P4"] = verdict("P4", ok4, "; ".join(det))
    return out


def main():
    d, cal = load(), calibration()
    print("E83 gates"); gates(d, cal)
    print("E83 predictions"); predictions(d, cal)
    print("D2 seed means (n=2048):")
    t = d[d.n_chains == 2048].groupby(["hurst", "arm"]).risk.mean().unstack()
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
