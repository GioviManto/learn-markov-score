"""Read E105 (neural kernels on fractional Gaussian noise) against experiments/registry/E105.json.

    python tools/core/read_e105.py

Written before any E105 output was opened. Gates G1-G4 and predictions P1-P8 as worded in the registry; seed means need all
eight seeds finite, a win count is over the eight registered seeds (a missing or FAILED cell is a loss). At d = 32 the rows of
E83 (n = 512, 2048: first, pair, window, mlp, floors) are used for the arms E105 does not rerun.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _jgb_review import ROOT, csvs, one_per_fit, seed_mean, seed_values, verdict, wins

SEEDS = tuple(range(8))
HURST = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
KEYS = ["d", "hurst", "seed", "n_chains", "arm"]


def load():
    new = csvs("outputs/hpc_E105_*/arms.csv")
    old = csvs("outputs/hpc_E83_h*/arms.csv")
    old["d"] = 32
    old = old[old.arm.isin(["first", "pair", "window", "mlp"]) & old.n_chains.isin([512, 2048])]
    for d in (new, old):
        d["hurst"] = d.hurst.round(2)
    return one_per_fit(pd.concat([new, old], ignore_index=True, sort=False), KEYS)


def cal():
    c = json.loads((ROOT / "experiments/registry/E105.json").read_text())["calibration_2026_11_29"]
    return {(int(d), round(h, 2)): dict(floor1=f[0], floor2=f[1])
            for d, rows in c["floor1_floor2_by_d"].items() for h, f in zip(c["H"], rows)}


def sv(d, dd, H, arm, n):
    return seed_values(d, SEEDS, d=dd, hurst=H, arm=arm, n_chains=n)


def m(d, dd, H, arm, n):
    return seed_mean(sv(d, dd, H, arm, n))


def gates(d, c):
    ok = True
    for dd in (16, 32, 64):
        for H in (0.3, 0.6, 0.7, 0.8, 0.9):
            for arm in ("floor1", "floor2"):
                v, ref = m(d, dd, H, arm, 2048), c[(dd, H)][arm]
                good = bool(np.isfinite(v) and abs(v / ref - 1) <= 0.02)
                ok &= good
                if not good:
                    print(f"  G1 FAIL d={dd} H={H} {arm}: {v:.4f} vs {ref:.4f}")
    print(f"  G1 (floors vs closed form, 2%): {'ok' if ok else 'FAIL'}")
    # G2 needs the E83 rows next to the E105 rows: compare bundle hashes of any shared (H, seed, n)
    new = csvs("outputs/hpc_E105_*/arms.csv"); old = csvs("outputs/hpc_E83_h*/arms.csv")
    h = lambda x: x[(x.get("d", 32) == 32) if "d" in x else True].drop_duplicates(["hurst", "seed", "val_bundle", "test_bundle"])
    a, b = new[new.d == 32][["hurst", "seed", "val_bundle", "test_bundle"]].drop_duplicates(), old[["hurst", "seed", "val_bundle", "test_bundle"]].drop_duplicates()
    a["hurst"], b["hurst"] = a.hurst.round(2), b.hurst.round(2)
    mm = a.merge(b, on=["hurst", "seed"], suffixes=("_105", "_83"))
    g2 = bool(len(mm) and (mm.val_bundle_105 == mm.val_bundle_83).all() and (mm.test_bundle_105 == mm.test_bundle_83).all())
    print(f"  G2 (E83 bundle hashes at d=32, {len(mm)} (H, seed)): {'ok' if g2 else 'FAIL'}")
    x, y = m(d, 32, 0.5, "nk2_h32", 2048), m(d, 32, 0.5, "nk1_h32", 2048)
    g4 = bool(np.isfinite(x) and np.isfinite(y) and x <= 1.5 * y)
    print(f"  G4 (H=1/2: nk2 {x:.4f} vs nk1 {y:.4f}): {'ok' if g4 else 'FAIL'}")
    return ok and g2 and g4


def predictions(d, c):
    out, f = {}, lambda H, arm, n=2048, dd=32: sv(d, dd, H, arm, n)
    r = {H: m(d, 32, H, "nk1_h32", 2048) / c[(32, H)]["floor1"] for H in (0.3, 0.6, 0.7, 0.8, 0.9)}
    out["P1"] = verdict("P1", all(np.isfinite(x) and 0.98 <= x <= 1.30 for x in r.values()),
                        "nk1/floor1 d=32 n=2048: " + ", ".join(f"H={H} {x:.3f}" for H, x in r.items()))
    ok, det = True, []
    for H in (0.6, 0.7, 0.8):
        x = m(d, 32, H, "nk2_h32", 2048) / c[(32, H)]["floor2"]; w = wins(f(H, "nk2_h32"), f(H, "nk1_h32"))
        ok &= bool(np.isfinite(x) and 0.95 <= x <= 1.6 and w >= 7); det.append(f"H={H} nk2/floor2 {x:.3f}, nk2<nk1 {w}/8")
    out["P2"] = verdict("P2", ok, "; ".join(det))
    a = f(0.5, "nk1_h32", 512)
    w5 = (wins(a, f(0.5, "window", 512)), wins(a, f(0.5, "mlp", 512)))
    wh = {H: wins(f(H, "window"), f(H, "nk1_h32")) for H in (0.3, 0.6, 0.7, 0.8, 0.9)}
    out["P3"] = verdict("P3", min(w5) >= 7 and min(wh.values()) >= 6,
                        f"H=0.5 n=512 nk1 beats window {w5[0]}/8, mlp {w5[1]}/8; window beats nk1 at n=2048: {wh}")
    ok, det = True, []
    for H in (0.7, 0.8, 0.9):
        kn = m(d, 32, H, "nk1_h32", 8192) / m(d, 32, H, "nk1_h32", 512)
        wn = m(d, 32, H, "window", 8192) / m(d, 32, H, "window", 512) if np.isfinite(m(d, 32, H, "window", 512)) else np.nan
        ok &= bool(np.isfinite(kn) and np.isfinite(wn) and kn > 0.85 and wn < 0.75); det.append(f"H={H} nk1 x{kn:.3f}, window x{wn:.3f}")
    out["P4"] = verdict("P4", ok, "; ".join(det))
    ok, det = True, []
    for H in (0.3, 0.6, 0.7, 0.8, 0.9):
        v = [m(d, 32, H, f"nk1_h{h}", 2048) for h in (16, 32, 64)]
        sp = (max(v) / min(v) - 1) if all(np.isfinite(v)) else np.nan
        ok &= bool(np.isfinite(sp) and sp <= 0.10); det.append(f"H={H} spread {sp:.3f}")
    out["P5"] = verdict("P5", ok, "; ".join(det))
    ok, det = True, []
    for dd in (16, 64):
        for H in (0.6, 0.8, 0.9):
            x1 = m(d, dd, H, "nk1_h32", 2048) / c[(dd, H)]["floor1"]; x2 = m(d, dd, H, "nk2_h32", 2048) / c[(dd, H)]["floor2"]
            ok &= bool(np.isfinite(x1) and np.isfinite(x2) and 0.95 <= x1 <= 1.40 and 0.95 <= x2 <= 1.8)
            det.append(f"d={dd} H={H}: {x1:.2f}/{x2:.2f}")
    out["P6"] = verdict("P6", ok, "nk1/floor1 / nk2/floor2 " + "; ".join(det))
    nk = d[d.arm.str.startswith("nk") & (d.failed.fillna(0) == 0)] if "failed" in d else d[d.arm.str.startswith("nk")]
    nk = nk.copy(); frac = float(nk.stalled.fillna(0).mean()) if "stalled" in nk else np.nan
    allnk = d[d.arm.str.startswith("nk")]; nfail = int(allnk.risk.isna().sum())
    out["P7"] = verdict("P7", np.isfinite(frac) and frac < 0.02 and nfail / max(len(allnk), 1) < 0.02,
                        f"stalled fraction {frac:.3f}, failed/missing {nfail}/{len(allnk)}")
    ok, det = True, []
    for H in (0.3, 0.6, 0.7, 0.8, 0.9):
        a_, b_ = m(d, 32, H, "mix_clean", 2048), m(d, 32, H, "nk1_h32", 2048)
        sp = abs(a_ / b_ - 1) if np.isfinite(a_) and np.isfinite(b_) else np.nan
        ok &= bool(np.isfinite(sp) and sp <= 0.10); det.append(f"H={H} {sp:.3f}")
    out["P8"] = verdict("P8", ok, "|mix_clean/nk1 - 1|: " + "; ".join(det))
    return out


def descriptives(d, c):
    pd.set_option("display.width", 200)
    for dd, n in ((32, 128), (32, 512), (32, 2048), (32, 8192), (16, 2048), (64, 2048)):
        t = d[(d.d == dd) & (d.n_chains == n)].groupby(["hurst", "arm"]).risk.mean().unstack()
        print(f"D1 seed means, d={dd} n={n}:"); print(t.round(4).to_string())
    print("D2 first H (per n, d=32) at which the window CNN beats each kernel arm in >=6/8 seeds:")
    for n in (128, 512, 2048, 8192):
        for arm in ("nk1_h32", "nk2_h32", "mix_clean"):
            hs = [H for H in HURST if H != 0.5 and wins(sv(d, 32, H, "window", n), sv(d, 32, H, arm, n)) >= 6]
            print(f"  n={n} {arm}: {hs}")
    print("D3 stalled / failed fits per arm:")
    g = d[d.arm.str.startswith("nk") | (d.arm == "mix_clean")]
    print(g.groupby("arm").agg(cells=("risk", "size"), failed=("risk", lambda s: int(s.isna().sum())),
                               stalled=("stalled", lambda s: int(s.fillna(0).sum()))).to_string())
    print("D4 nk1 slope vs lag-1 correlation r(1) = 2^(2H-1) - 1 (n = 2048):")
    s = d[(d.arm == "nk1_h32") & (d.n_chains == 2048) & (d.d == 32)].groupby("hurst").fit_slope.mean()
    for H in HURST:
        print(f"  H={H}: slope {s.get(H, np.nan):.3f} vs r1 {2 ** (2 * H - 1) - 1:.3f}")


def main():
    d, c = load(), cal()
    print("E105 gates"); gates(d, c)
    print("E105 predictions"); predictions(d, c)
    descriptives(d, c)


if __name__ == "__main__":
    main()
