#!/usr/bin/env python
"""Reader of E149 (registry E149.json): seconds per update of E147's networks, of an EM iteration and of BP.

Gates G1 (quiet node) and G2 (E63's protocol); P1 from the timings; P2 and P3 join them to E147's and E94's curves
(Laplace, n = 2048, 16 seeds) once E147 is frozen. Writes outputs/E149_read/{seconds,curves}.csv; the figure of loss
against time (fig_wall_v3) reads curves.csv. Exit status 1 if a gate fails. Committed before any E149 output existed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[2] / "outputs"
NETS3 = ("window", "mlp", "transformer")


def seconds(t: pd.DataFrame) -> pd.DataFrame:
    """One row per (what, arm, size, batch): the median of the repeats and the largest over the smallest."""
    t = t.assign(size=t["size"].fillna(""), batch=t.batch.fillna(0).astype(int))
    g = t.groupby(["what", "arm", "size", "batch"]).seconds
    return pd.DataFrame({"seconds": g.median(), "spread": g.max() / g.min(), "repeats": g.size()}).reset_index()


def pick(s: pd.DataFrame, what: str, arm: str, size: str = "", batch: int = 0) -> float:
    r = s[(s.what == what) & (s.arm == arm) & (s["size"] == size) & (s.batch == batch)]
    if len(r) != 1:
        raise KeyError((what, arm, size, batch, len(r)))
    return float(r.seconds.iloc[0])


def gates(s: pd.DataFrame, old: pd.DataFrame) -> dict:
    u = s[s.what.isin(["update", "use"])]
    old = old[old.n_chains == 2048].set_index(["what", "arm"]).seconds
    pairs = {(w, a): pick(s, w, a, *(("M", 64) if a not in ("em_bp", "energy", "clean_energy", "bp") else ("", 0)))
             / float(old[w, a]) for w, a in [("update", x) for x in ("em_bp", "energy", "clean_energy", *NETS3)] + [("use", "bp")]}
    ratio = (pick(s, "update", "energy") / pick(s, "update", "transformer", "M", 64)) / (old["update", "energy"] / old["update", "transformer"])
    worst = u.loc[u.spread.idxmax()]
    return {"G1": (bool(u.spread.max() <= 1.25), f"largest spread {worst.spread:.2f} ({worst.what} {worst.arm} {worst['size']} {worst.batch})"),
            "G2": (bool(all(.5 <= v <= 2 for v in pairs.values()) and .7 <= ratio <= 1.3),
                   "over E63: " + ", ".join(f"{a} {v:.2f}" for (_, a), v in pairs.items()) + f"; EM/transformer ratio {ratio:.2f}")}


def parse(curve: str) -> pd.Series:
    kv = [p.split(":") for p in curve.split(";")]
    return pd.Series([float(v) for _, v in kv], index=[int(k) for k, _ in kv])


def net_curves(nets: pd.DataFrame) -> dict:
    """arch -> (size, lr, excess against steps, one column per seed): Laplace, n = 2048, the (size, lr) most often chosen
    over seeds. E147 stores these curves above the Bayes loss already; a curve that does not pass through the stored
    excess at the chosen checkpoint is refused."""
    d = nets[(nets.family == "synth") & (nets.key.astype(str) == "laplace") & (nets.n == 2048)]
    out = {}
    for a in NETS3:
        g = d[d.arm == a]
        best = g.loc[g.groupby("seed").val.idxmin()]
        size, lr = best.groupby(["size", "lr"]).size().sort_values(ascending=False, kind="stable").index[0]
        m = g[(g["size"] == size) & (g.lr == lr)]
        c = pd.DataFrame({r.seed: parse(r.test_curve) for r in m.itertuples()})
        if any(abs(c.loc[r.checkpoint, r.seed] / r.test - 1) > 1e-3 for r in m.itertuples()):
            raise ValueError(f"{a}: the stored curve is not the excess loss of the chosen checkpoint")
        out[a] = (size, float(lr), c)
    return out


def first_time(x, y, target: float) -> float:
    """The first x at which the running minimum of y is at or below target; inf if it never is."""
    hit = np.nonzero(np.asarray(y, float) <= target)[0]
    return float(np.asarray(x, float)[hit[0]]) if len(hit) else float("inf")


def wall(s: pd.DataFrame, nets: pd.DataFrame, e94: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    em = e94[(e94.arm == "energy_em") & (e94.failed == 0)]
    ck = sorted(em.checkpoint.unique())
    M = np.array([[g[g.checkpoint <= c].sort_values("checkpoint").excess.iloc[-1] for c in ck] for _, g in em.groupby("seed")])
    rows = [dict(arm="kernel_em", size="", lr=np.nan, step=c, seconds=c * pick(s, "update", "energy"), seed=sd, excess=M[i, j])
            for i, sd in enumerate(sorted(em.seed.unique())) for j, c in enumerate(ck)]
    kx, ky = np.array(ck) * pick(s, "update", "energy"), np.median(M, 0)
    verdict = {}
    for a, (size, lr, c) in net_curves(nets).items():
        sec = pick(s, "update", a, size, 128)
        rows += [dict(arm=a, size=size, lr=lr, step=k, seconds=k * sec, seed=sd, excess=c.loc[k, sd]) for sd in c for k in c.index]
        med = c.median(axis=1)
        verdict[a] = (first_time(kx, ky, med.min()), first_time(med.index.to_numpy() * sec, med, 1.1 * med.min()), float(med.min()))
    return pd.DataFrame(rows), verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=O / "hpc_E149")
    ap.add_argument("--out", type=Path, default=O / "E149_read")
    a = ap.parse_args()
    s = seconds(pd.read_csv(a.run / "timing.csv"))
    a.out.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out / "seconds.csv", index=False)
    print(s.assign(ms=lambda d: 1e3 * d.seconds).drop(columns="seconds").round(3).to_string(index=False))
    ok = True
    for g, (v, why) in gates(s, pd.read_csv(O / "hpc_E63/timing.csv")).items():
        ok &= v
        print(f"{g}: {'PASS' if v else 'FAIL'}  {why}")
    r = {n: pick(s, "update", n, "M", 128) / pick(s, "update", n, "M", 64) for n in s[(s.batch == 128)].arm.unique()}
    print(f"P1: {'CONFIRMED' if max(r.values()) < 2 else 'FALSIFIED'}  batch 128 over 64: " + ", ".join(f"{k} {v:.2f}" for k, v in r.items()))
    if (O / "hpc_E147/nets.csv").exists():
        c, v = wall(s, pd.read_csv(O / "hpc_E147/nets.csv", dtype={"key": str}, low_memory=False),
                    pd.concat([pd.read_csv(f) for f in sorted(O.glob("hpc_E94_s*/rows.csv"))]))
        c.to_csv(a.out / "curves.csv", index=False)
        for p, arms in (("P2", ("window", "mlp")), ("P3", ("transformer",))):
            print(f"{p}: {'CONFIRMED' if all(v[x][0] < v[x][1] for x in arms) else 'FALSIFIED'}  " + "; ".join(
                f"{x}: lowest {v[x][2]:.2e}, kernel there after {v[x][0]:.0f} s, the network within 10% after {v[x][1]:.0f} s" for x in arms))
    else:
        print("P2, P3: not read, E147 is not here yet")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
