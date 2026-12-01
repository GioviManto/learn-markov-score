"""Read E107 part A (window-radius ladder on fGn) against experiments/registry/E107.json.

    python tools/core/read_e107.py

Written before any E107 output was opened. G1-G3 and P1-P6 as worded in the registry; P7, P8 (part B, the three-lag neural
kernel) are not read here. Seed means need all eight seeds finite; a win count is over the eight registered seeds.
Radius 4 is E83's (n = 512, 2048) and E105's (n = 8192) window arm.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _jgb_review import ROOT, csvs, one_per_fit, seed_mean, seed_values, verdict

SEEDS = tuple(range(8))
H5 = (0.3, 0.6, 0.7, 0.8, 0.9)
RADII = (1, 2, 4, 8, 16)


def cal():
    c = json.loads((ROOT / "experiments/registry/E107.json").read_text())["calibration_2026_12_01"]
    return {int(k): dict(zip(c["H"], v)) for k, v in c["floor_k_by_order"].items()}


def load():
    new = csvs("outputs/hpc_E107_r*/arms.csv")
    new["arm"] = "window_r" + new.radius.astype(int).astype(str)
    old = csvs("outputs/hpc_E83_h*/arms.csv"); old["d"] = 32
    old = old[(old.arm == "window") & old.n_chains.isin([512, 2048])]
    e5 = csvs("outputs/hpc_E105_*/arms.csv")
    e5 = e5[(e5.d == 32) & (((e5.arm == "window") & (e5.n_chains == 8192)) | ((e5.arm == "nk2_h32") & (e5.n_chains == 512)))]
    old = pd.concat([old, e5], ignore_index=True, sort=False)
    old["arm"] = old.arm.replace({"window": "window_r4"})
    d = pd.concat([new, old], ignore_index=True, sort=False)
    d["hurst"] = d.hurst.round(2)
    return one_per_fit(d, ["hurst", "seed", "n_chains", "arm"])


def m(d, H, arm, n):
    return seed_mean(seed_values(d, SEEDS, hurst=H, arm=arm, n_chains=n))


def main():
    d, c = load(), cal()
    print("E107 gates")
    g1 = abs(c[1][0.3] - 0.1268) < 1e-3 and abs(c[2][0.3] - 0.0909) < 1e-3
    print(f"  G1 (floor_1, floor_2 vs E83 closed forms): {'ok' if g1 else 'FAIL'}")
    chk = csvs("outputs/hpc_E107_check/arms.csv", required=False)
    if chk is not None:
        e83 = csvs("outputs/hpc_E83_h*/arms.csv"); e83 = e83[(e83.arm == "window") & (e83.n_chains == 2048)]
        e83 = e83.drop_duplicates(["hurst", "seed"]).set_index(["hurst", "seed"]).risk_pooled
        v = chk.drop_duplicates(["hurst", "seed"]).set_index(["hurst", "seed"]).risk_pooled
        diffs = [abs(v[k] - e83[k]) for k in v.index if k in e83.index]
        print(f"  G2 (radius-4 rerun vs E83, n=2048 H=0.8): max |diff| {max(diffs):.4f} -> {'ok' if max(diffs) <= 5e-2 else 'FAIL'}")
    else:
        print("  G2: no rerun yet")
    miss = d[d.arm.str.startswith("window_r")].risk.isna().sum()
    print(f"  G3 (failed / missing window cells): {int(miss)}")
    print("E107 predictions (part A)")
    x = {H: m(d, H, "window_r1", 8192) / c[1][H] for H in H5}
    verdict("P1", all(np.isfinite(v) and 0.85 <= v <= 1.35 for v in x.values()),
            "r=1 / floor_1, n=8192: " + ", ".join(f"H={H} {v:.3f}" for H, v in x.items()))
    ok, det = True, []
    for H in H5:
        e = [m(d, H, f"window_r{r}", 8192) for r in (1, 2, 4, 8)]
        good = all(np.isfinite(e)) and all(e[i + 1] <= 1.03 * e[i] for i in range(3))
        ok &= bool(good); det.append(f"H={H} " + "/".join(f"{v:.4f}" for v in e))
    verdict("P2", ok, "r=1/2/4/8 at n=8192: " + "; ".join(det))
    r4, r16 = m(d, 0.9, "window_r4", 8192), m(d, 0.9, "window_r16", 8192)
    verdict("P3", np.isfinite(r16) and r16 < c[2][0.9] < r4, f"H=0.9 n=8192: r=16 {r16:.4f}, floor_2 {c[2][0.9]:.4f}, r=4 {r4:.4f}")
    r8 = m(d, 0.3, "window_r8", 8192)
    verdict("P4", np.isfinite(r8) and r8 < c[4][0.3], f"H=0.3 n=8192: r=8 {r8:.4f} vs floor_4 {c[4][0.3]:.4f}")
    big = {H: (m(d, H, "window_r16", 512), m(d, H, "window_r8", 512)) for H in (0.7, 0.8, 0.9)}
    verdict("P5", sum(np.isfinite(a) and np.isfinite(b) and a > b for a, b in big.values()) >= 2,
            "n=512 r=16 vs r=8: " + ", ".join(f"H={H} {a:.4f}/{b:.4f}" for H, (a, b) in big.items()))
    k = m(d, 0.6, "nk2_h32", 512)
    ws = {r: m(d, 0.6, f"window_r{r}", 512) for r in RADII}
    verdict("P6", np.isfinite(k) and all(np.isfinite(v) and k < v for v in ws.values()),
            f"H=0.6 n=512: nk2 {k:.4f} vs windows " + ", ".join(f"r={r} {v:.4f}" for r, v in ws.items()))
    print("P7, P8: part B not run")
    pd.set_option("display.width", 200)
    for n in (512, 2048, 8192):
        t = d[d.n_chains == n].groupby(["hurst", "arm"]).risk.mean().unstack()
        t = t[[a for a in [f"window_r{r}" for r in RADII] + ["nk2_h32"] if a in t.columns]]
        print(f"D1 n={n}"); print(t.round(4).to_string())
    print("floor_k by order:"); print(pd.DataFrame(c).T.round(4).to_string())


if __name__ == "__main__":
    main()
