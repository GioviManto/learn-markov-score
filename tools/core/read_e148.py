#!/usr/bin/env python
"""Reader of E148 (registry E148.json): gates G1-G3, predictions P1-P7, and the tables behind the figures on longer
sequences, generation, gaps and forecasts, and 32-site networks on 128 sites. Committed before any E148 output existed.
G0 is E147's own reading (tools/core/read_e147.py).

    python tools/core/read_e148.py [--run outputs/hpc_E148] [--out outputs/E148_read]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "outputs"
TOP = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512, "alanine": 4096}
SEEDS = {"laplace": 8, "field": 8, "hairpin": 8, "calcium": 4, "alanine": 4}
ONE_D = ("laplace", "field", "hairpin", "calcium")
CELL = ["dataset", "k", "seed", "n"]


def load(run: Path) -> dict[str, pd.DataFrame]:
    return {p: pd.read_csv(run / f"{p}.csv") for p in ("dsm", "gen", "cond", "slide128")}


def frozen(pattern: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(O.glob(pattern))], ignore_index=True)


def expected(part: str) -> dict:
    """(dataset, n) -> arms that every seed must have (the kernel gate arms are extra)."""
    out = {}
    for ds, top in TOP.items():
        low = {"laplace": 32, "field": 32, "hairpin": 16, "calcium": 16, "alanine": 16}[ds]
        one = ds in ONE_D
        for n in ((top,) if part == "gen" else (low, top)):
            if part == "dsm":
                out[ds, n] = {(a, "", L) for L in (32, 128, 512, 2048)
                              for a in ("tfm_slide", "tfm_plain") + (("window", "mlp_slide") if one else ())}
            elif part == "gen":
                out[ds, n] = {(a, "", 512) for a in ("tfm_slide",) + (("window", "mlp_slide") if one else ())}
            elif part == "cond" and one:
                out[ds, n] = ({(a, t, 32) for a in ("transformer_replace", "window_replace") for t in ("impute", "forecast")}
                              | {(a, "forecast_long", 128) for a in ("tfm_slide_replace", "mlp_slide_replace")})
            elif part == "slide128" and one:
                out[ds, n] = {(a, "", 128) for a in ("transformer", "window", "mlp")}
    return out


VALUE = {"dsm": "dsm", "gen": "var_gen", "cond": "crps", "slide128": "dsm"}


def gate_g3(d) -> list[str]:
    bad = []
    for part, col in VALUE.items():
        q = d[part][d[part].kind == part]
        for (ds, n), arms in expected(part).items():
            ks = range(1, 11) if (part == "slide128" and ds == "calcium") else (7,) if ds == "calcium" else (0,)
            for k in ks:
                for s in range(SEEDS[ds]):
                    c = q[(q.dataset == ds) & (q.k == k) & (q.seed == s) & (q.n == n)]
                    task = c.task.fillna("") if "task" in c else pd.Series("", index=c.index)
                    have = {(a, t, int(L)) for a, t, L, v in zip(c.arm, task, c.L, c[col]) if np.isfinite(v)}
                    if arms - have:
                        bad.append(f"{part} {ds} k={k} s={s} n={n}: missing {sorted(arms - have)[:3]}")
    return bad


def gate_g1(d, e126, e112) -> tuple[float, list]:
    out = []
    g = d["gen"][(d["gen"].kind == "gen") & (d["gen"].arm == "kernel")]
    for _, r in g.iterrows():
        o = e126[(e126.kind == "gen") & (e126.arm == "kernel") & (e126.L == 512) & (e126.dataset == r.dataset)
                 & (e126.seed == r.seed) & (e126.n == r.n)].iloc[0]
        out += [(f"gen {r.dataset} {c}", abs(r[c] / o[c] - 1)) for c in ("var_gen", "acf1_gen")]
    c = d["cond"][(d["cond"].kind == "cond") & (d["cond"].arm == "kernel_cond") & (d["cond"].n == 256)]
    for _, r in c.iterrows():
        o = e112[(e112.arm == "kernel_cond") & (e112.dataset == "hairpin") & (e112.seed == r.seed) & (e112.n == 256)
                 & (e112.task == r.task)].iloc[0]
        out.append((f"cond hairpin {r.task}", abs(r.crps / o.crps - 1)))
    full = len(g) == 3 and len(c) == 2
    return (max(v for _, v in out) if full else np.inf), out


def gate_g2(d) -> float:
    q = d["dsm"]
    net = q[(q.kind == "net") & q.dataset.isin(("laplace", "field"))].set_index(CELL + ["arm"]).e147_test
    ex = q[(q.kind == "dsm") & (q.L == 32) & q.dataset.isin(("laplace", "field"))].copy()
    ex["arm"] = ex.arm.map({"tfm_slide": "transformer", "window": "window", "mlp_slide": "mlp"})
    ex = ex.dropna(subset=["arm"]).set_index(CELL + ["arm"]).excess
    return float((ex / net - 1).abs().max()) if len(ex) == len(net) else np.inf


def _tab(q, value, index=CELL, columns="arm"):
    return q.pivot_table(index=index, columns=columns, values=value)


def p1(d) -> tuple[bool, list]:
    q = d["dsm"][(d["dsm"].kind == "dsm") & d["dsm"].arm.isin(("tfm_slide", "window", "mlp_slide"))]
    q = q[q.n == q.dataset.map(TOP)]
    m = q.pivot_table(index=["dataset", "arm"], columns="L", values="dsm", aggfunc="median")
    r = (m[2048] / m[32]).round(4)
    return bool((r <= 1.02).all()), list(r.items())


def p2(d, e110) -> tuple[bool, dict]:
    q = d["dsm"][(d["dsm"].kind == "dsm") & (d["dsm"].arm == "tfm_slide") & (d["dsm"].L == 2048)]
    k = e110[(e110.kind == "dsm") & (e110.arm == "kernel") & (e110.L == 2048)]
    j = q.merge(k, on=CELL, suffixes=("_net", "_ker"))
    j = j[j.n == j.dataset.map(TOP)]
    below = (j.dsm_ker < j.dsm_net).groupby(j.dataset).sum().to_dict()
    above = int((j[j.dataset == "calcium"].dsm_ker > j[j.dataset == "calcium"].dsm_net).sum())
    ok = all(below.get(x, 0) >= 7 for x in ("laplace", "field", "hairpin")) and below.get("alanine", 0) >= 3 and above >= 3
    return bool(ok), {**below, "calcium_above": above}


def _cond(d, arm, task):
    q = d[(d.kind == "cond") & (d.arm == arm) & (d.task == task)]
    return q[q.n == q.dataset.map(TOP)].groupby("dataset")


def p3(d, e112) -> tuple[bool, dict]:
    out = {}
    for task in ("impute", "forecast"):
        new, ker = _cond(d["cond"], "transformer_replace", task).crps.median(), _cond(e112, "kernel_cond", task).crps.median()
        out.update({(task, ds): (round(float(ker[ds]), 4), round(float(new[ds]), 4)) for ds in ONE_D})
    return all(a < b for a, b in out.values()), out


def p4(d) -> tuple[bool, dict]:
    out = {(task, ds): round(float(_cond(d["cond"], "transformer_replace", task).coverage.median()[ds]), 3)
           for task in ("impute", "forecast") for ds in ONE_D}
    return all(0.83 <= v <= 0.90 for v in out.values()), out


def acf(X: np.ndarray, r: int) -> float:
    """Correlation of two values r sites apart, pooled over sequences (one channel)."""
    Z = np.asarray(X, float) - np.mean(X)
    return float((Z[:, :-r] * Z[:, r:]).mean() / (Z * Z).mean())


def p5(run: Path, old: Path) -> tuple[bool, dict]:
    out = {}
    for ds in ("laplace", "field"):
        name = f"{ds}_k0_s%d_n{TOP[ds]}.npz"
        pairs = [(np.load(run / "samples" / (name % s))["window"], np.load(old / "samples" / (name % s))["kernel"]) for s in range(8)]
        out[ds] = int(sum(acf(w, 8) < acf(k, 8) for w, k in pairs))
    return all(v >= 6 for v in out.values()), out


def p6(d) -> tuple[bool, float]:
    q = d["gen"][(d["gen"].kind == "gen") & (d["gen"].dataset == "hairpin") & (d["gen"].arm == "mlp_slide")]
    v = float((q.var_gen / q.var_ref).median())
    return v >= 3, round(v, 2)


def p7(d) -> tuple[bool, float]:
    q = d["gen"][(d["gen"].kind == "gen") & (d["gen"].dataset == "hairpin") & (d["gen"].arm == "tfm_slide")]
    v = float(q.dwell_ratio.median())
    return bool(0.8 <= v <= 1.0), round(v, 3)


def spread(q, by, value) -> pd.DataFrame:
    g = q.groupby(by)[value]
    return pd.DataFrame({"q25": g.quantile(0.25), "median": g.median(), "q75": g.quantile(0.75), "seeds": g.size()}).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=O / "hpc_E148")
    ap.add_argument("--out", type=Path, default=O / "E148_read")
    a = ap.parse_args()
    d = load(a.run)
    e110, e112, e126 = frozen("hpc_E110_*/e110.csv"), frozen("hpc_E112_*/e112.csv"), frozen("hpc_E126/e126.csv")
    missing = gate_g3(d)
    g1, detail = gate_g1(d, e126, e112)
    g2 = gate_g2(d)
    print(f"G1 the kernel arms reproduce the frozen rows: {'PASS' if g1 <= 1e-6 else 'FAIL'} (largest relative difference {g1:.1e})")
    print("   " + "; ".join(f"{k} {v:.1e}" for k, v in detail))
    print(f"G2 E147's test loss at 32 sites: {'PASS' if g2 <= 1e-3 else 'FAIL'} ({g2:.1e})")
    print(f"G3 every cell present: {'PASS' if not missing else 'FAIL'} {missing[:5]}")
    ok = g1 <= 1e-6 and g2 <= 1e-3 and not missing
    if not ok:
        print("A gate failed: the verdicts below are provisional.")
    if missing:
        raise SystemExit("cells are missing; nothing below would be complete")
    for name, (verdict, what) in {"P1": p1(d), "P2": p2(d, e110), "P3": p3(d, e112), "P4": p4(d),
                                  "P5": p5(a.run, O / "hpc_E126"), "P6": p6(d), "P7": p7(d)}.items():
        print(f"{name} {'CONFIRMED' if verdict else 'FALSIFIED'}: {what}")
    a.out.mkdir(parents=True, exist_ok=True)
    new, old = {}, {}
    q = d["dsm"][d["dsm"].kind == "dsm"]
    new["length"] = spread(q, ["dataset", "n", "arm", "L"], "dsm")
    old["length"] = spread(e110[(e110.kind == "dsm")], ["dataset", "n", "arm", "L"], "dsm")
    c = d["cond"][d["cond"].kind == "cond"]
    new["crps"], new["coverage"] = (spread(c, ["dataset", "n", "task", "arm"], v) for v in ("crps", "coverage"))
    o = e112[e112.kind == "cond"]
    old["crps"], old["coverage"] = (spread(o, ["dataset", "n", "task", "arm"], v) for v in ("crps", "coverage"))
    g = d["gen"][d["gen"].kind == "gen"].assign(var_ratio=lambda x: x.var_gen / x.var_ref)
    f = e126[(e126.kind == "gen") & (e126.L == 512)].assign(var_ratio=lambda x: x.var_gen / x.var_ref)
    for v in ("var_ratio", "dwell_ratio", "acf1_gen"):
        new[f"gen_{v}"], old[f"gen_{v}"] = spread(g, ["dataset", "arm"], v), spread(f, ["dataset", "arm"], v)
    s = d["slide128"][d["slide128"].kind == "slide128"]
    s = s.groupby(["dataset", "seed", "n", "arm"], as_index=False).dsm.mean()                 # calcium: the ten data sets first
    new["slide128"] = spread(s, ["dataset", "n", "arm"], "dsm")
    for name, t in new.items():
        t.to_csv(a.out / f"{name}.csv", index=False)
    for name, t in old.items():
        t.to_csv(a.out / f"{name}_old.csv", index=False)
    print(new["length"].pivot_table(index=["dataset", "n", "arm"], columns="L", values="median").round(4).to_string())
    print(new["crps"].pivot_table(index=["dataset", "n", "task"], columns="arm", values="median").round(4).to_string())
    print(new["gen_var_ratio"].merge(new["gen_dwell_ratio"], on=["dataset", "arm"], suffixes=("_var", "_dwell"))
          [["dataset", "arm", "median_var", "median_dwell"]].round(3).to_string())


if __name__ == "__main__":
    main()
