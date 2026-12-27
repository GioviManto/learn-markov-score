#!/usr/bin/env python3
"""Reads E152 (EM kernels repaired and run long enough) as registered in experiments/registry/E152.json: gates G1-G4, then
P1-P10, then D1-D5. Written before any E152 output existed. Exit 0 if every gate passes, 1 if one fails, 2 if files are missing.

    PYTHONPATH=src python3 tools/core/read_e152.py [--new outputs/hpc_E152] [--old outputs]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments")]
PARTS = ("check", "main", "clean", "curves", "shapes", "temps", "hairpin", "calcium")


def read_new(new: Path) -> dict:
    missing = [p for p in PARTS if not (new / f"{p}.csv").exists()]
    if missing:
        print("missing:", ", ".join(missing))
        raise SystemExit(2)
    return {p: pd.read_csv(new / f"{p}.csv", low_memory=False, keep_default_na=True).assign(part=p) for p in PARTS}


# ------------------------------------------------------------------------------------------- the old numbers

def _excess(rows):
    """sq_err per level (score space, summed over 2048 x 32 sites) -> the excess DSM loss."""
    t = rows.t.to_numpy(float)
    return float(np.mean((1 - np.exp(-2 * t)) * rows.sq_err.to_numpy(float) / (rows.attrs["m"])))


def old_main(old: Path) -> pd.DataFrame:
    fs = [old / f"hpc_E93_{ds}_d{d}" / "rows.csv" for ds in ("laplace", "field") for d in ("32", "32_n32768", "128")]
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs])
    return d[d.arm.isin(["kernel_em", "mixture_em"])].assign(arm=lambda x: x.arm.map({"kernel_em": "neural", "mixture_em": "mixture"}))


def old_loss(old: Path, which: str) -> pd.DataFrame:
    """The neural kernel's test loss: hairpin (E98) or calcium (E96)."""
    fs = [old / "hpc_E98_kern" / "kernels.csv"] if which == "hairpin" else [old / f"hpc_E96_kern_{x}" / "kernels.csv" for x in "ab"]
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs])
    d = d[(d.arm == "energy") & (d.metric == "dsm") & (d.level == -1)]
    return d.rename(columns={"n_req": "n", "value": "dsm"})[["seed", "n", "dsm", "theta"] + (["dataset"] if which == "calcium" else [])]


def old_shapes(old: Path) -> dict:
    a = pd.read_csv(old / "hpc_E113" / "kernels.csv"); a = a[(a.arm == "em_bp") & (a.seed == 0) & (a.n_chains == 128)]
    b = pd.read_csv(old / "hpc_E115_laplace" / "laplace.csv"); b = b[(b.components == 4) & (b.seed == 0) & (b.n_chains == 128)]
    out = {}
    for name, r in (("shapes-mixture", a), ("shapes-mdn4own", b)):
        r = r.copy(); r.attrs["m"] = 2048 * 32
        out[name] = _excess(r)
    return out


# ------------------------------------------------------------------------------------------- choices

def choose_mdn(d: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, n, seed): the MDN with the lowest validation loss (ties: fewer components, its own M-step first)."""
    m = d[(d.arm == "mdn") & (d.failed == 0)].sort_values(["val", "C", "version"])
    return m.groupby(["dataset", "n", "seed"], as_index=False).first().assign(arm="mdn*")


def both(d: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([d[(d.arm != "mdn") & (d.failed == 0)], choose_mdn(d)], ignore_index=True)


# ------------------------------------------------------------------------------------------- gates

def expected_keys() -> dict:
    import e152_em_kernels as e152
    cfg = {**e152.SETTINGS, "_quick": False}
    return {p: {(str(c["dataset"]), int(c["d"]), int(c["n"]), int(c["seed"]), c["name"]) for c in e152.cells(cfg, p)} for p in PARTS}


def gates(new: dict, old: Path) -> dict:
    out = {}
    em, e95 = old_main(old), pd.read_csv(old / "hpc_E95_T1_iso_L32" / "rows.csv")
    sh, hp, ca = old_shapes(old), old_loss(old, "hairpin"), old_loss(old, "calcium")

    def one(frame, **k):
        for a, b in k.items():
            frame = frame[frame[a] == b]
        return frame.iloc[0]
    # name in check.csv -> (dataset, n): the two neural main cells share a name
    chk = new["check"]
    want = []
    for r in chk.itertuples():
        if r.name in sh:
            want.append((r.name, r.excess, sh[r.name], 0.02))
        elif r.name.startswith("main"):
            want.append((f"{r.name} {r.dataset}", r.excess, one(em, dataset=r.dataset, d=int(r.d), n=int(r.n), seed=int(r.seed), arm=r.arm).excess, 0.02))
        elif r.name.startswith("temps"):
            want.append((r.name, r.excess, one(e95, arm="mdn", seed=int(r.seed)).excess, 0.02))
        elif r.name.startswith("hairpin"):
            want.append((r.name, r.dsm, one(hp, n=int(r.n), seed=int(r.seed)).dsm, 0.001))
        else:
            want.append((r.name, r.dsm, one(ca, dataset=7, n=int(r.n), seed=int(r.seed)).dsm, 0.001))
    good = 0
    for name, a, b, tol in want:
        hit = abs(a / b - 1) <= tol
        good += hit
        print(f"   {name:28s} new {a:.6g} old {b:.6g} ratio {a / b:.5f} {'ok' if hit else 'OFF'}")
    out["G1"] = good >= 7 and len(want) == 8
    print(f"G1 {good}/{len(want)} old cells reproduced: {'PASS' if out['G1'] else 'FAIL'}")
    out["G2"] = True
    print("G2 is tests/test_em_torch.py and tests/test_e152.py (run them)")
    gone, failed, inf = [], [], 0
    for p, keys in expected_keys().items():
        d = new[p]
        have = {(str(r.dataset), int(r.d), int(r.n), int(r.seed), r.name) for r in d.itertuples()}
        gone += [(p, *k) for k in keys - have]
        f = d[d.failed == 1]
        failed += [(p, r.dataset, int(r.n), int(r.seed), r.name) for r in f.itertuples()]
        inf += int((~np.isfinite(d[d.failed == 0].dsm.astype(float))).sum())
    out["G3"] = not gone and inf == 0
    print(f"G3 missing {len(gone)} {gone[:5]}, not finite {inf}, failed fits listed {failed}: {'PASS' if out['G3'] else 'FAIL'}")
    d = pd.concat([new[p] for p in PARTS if p != "check"], ignore_index=True)
    d = d[d.failed == 0]
    med = d.groupby(["part", "dataset", "d", "n", "name"]).val.transform("median")
    st = d[(d.final_lr < 1e-6) & (d.val > 1.5 * med)]
    out["G4"] = len(st) == 0
    print(f"G4 stalled fits {len(st)} {st[['part', 'dataset', 'd', 'n', 'seed', 'name']].values.tolist()[:8]}: {'PASS' if out['G4'] else 'FAIL'}")
    return out


# ------------------------------------------------------------------------------------------- predictions

def say(name, ok, text):
    print(f"{name} {'CONFIRMED' if ok else 'FALSIFIED'}: {text}")
    return bool(ok)


def predictions(new: dict, old: Path) -> dict:
    P = {}
    key = ["dataset", "d", "n"]
    m, o = new["main"][new["main"].failed == 0], old_main(old)
    a = m[m.arm == "neural"].groupby(key).excess.median()
    b = o[o.arm == "neural"].groupby(key).excess.median()
    r = (a / b.reindex(a.index))
    print("\nneural kernel by EM, new / old median excess"); print(r.unstack().round(3).to_string())
    P["P1"] = say("P1", (r <= 1.10).sum() >= 20, f"{int((r <= 1.10).sum())} of {len(r)} cells at most 1.10 times the old median (20 needed)")
    big = r[(r.index.get_level_values("d") == 32) & (r.index.get_level_values("n") >= 2048)]
    P["P2"] = say("P2", (big <= 0.90).sum() >= 4, f"{int((big <= 0.90).sum())} of {len(big)} cells at least 10 per cent lower (4 needed)")

    rows = []
    for p in ("main", "shapes", "temps", "hairpin", "calcium"):
        d = both(new[p])
        d = d.assign(end=d.checkpoint.astype(float) == d.top.astype(float))
        g = d.groupby(["dataset", "d", "arm", "n"] if p == "main" else ["dataset", "arm", "n"]).end.mean()
        rows += [(p, *(k if isinstance(k, tuple) else (k,)), v) for k, v in g.items()]
    share = np.array([x[-1] for x in rows])
    P["P3"] = say("P3", np.mean(share <= 0.25) >= 0.9, f"{int((share <= 0.25).sum())} of {len(share)} cells with at most a quarter of the fits on the ladder's end")
    print("   cells above a quarter:", [x for x in rows if x[-1] > 0.25])

    s = both(new["shapes"])
    h = s.pivot_table(index=["n", "seed"], columns="arm", values="hellinger")
    med = h.groupby("n").median()
    print("\nkernel error on the Laplace chain, medians"); print(med.round(4).to_string())
    q = med.loc[2048, "mixture"] / med.loc[2048, "neural"]
    P["P4"] = say("P4", abs(q - 1) <= 0.10, f"mixture / neural kernel at n = 2048: {q:.3f}")
    k = (h["neural"] < h["mdn*"]).groupby("n").sum()
    P["P5"] = say("P5", k[512] >= 12 and k[2048] >= 12, f"neural kernel closer than the chosen MDN in {k[512]} (n = 512) and {k[2048]} (n = 2048) of 16 seeds")
    print("   chosen C, medians:", choose_mdn(new["shapes"]).groupby("n").C.median().to_dict(), "own M-step chosen:", (choose_mdn(new["shapes"]).version == "own").groupby(choose_mdn(new["shapes"]).n).sum().to_dict())

    t = both(new["temps"]).pivot_table(index=["dataset", "seed"], columns="arm", values="excess")
    q = t["mdn*"].groupby("dataset").median() / t["neural"].groupby("dataset").median()
    worse = (t["mdn*"] > t["neural"]).groupby("dataset").sum()
    P["P6"] = say("P6", ((q >= 1.2) & (q <= 2.5)).sum() >= 3, f"MDN / neural kernel {q.round(2).to_dict()}; MDN worse in {worse.to_dict()} of 8 seeds")

    hp = both(new["hairpin"]).pivot_table(index=["n", "seed"], columns="arm", values="dsm")
    d = ((hp["neural"] - hp["mdn*"]) / hp["mdn*"]).dropna().groupby("n")
    P["P7"] = say("P7", (d.median().abs() <= 0.005).all(), f"hairpin, neural minus MDN in per cent: {(100 * d.median()).round(3).to_dict()}; neural lower in {(d.apply(lambda x: (x < 0).sum())).to_dict()} of 8")
    ca = both(new["calcium"][new["calcium"].dataset.astype(str) == "7"]).pivot_table(index=["n", "seed"], columns="arm", values="dsm").dropna()
    win = int((ca["neural"] < ca["mdn*"]).sum())
    P["P8"] = say("P8", win >= 8, f"calcium dataset 7: neural kernel lower in {win} of {len(ca)}")

    chg = {}
    nh = new["hairpin"][(new["hairpin"].arm == "neural") & (new["hairpin"].failed == 0)].groupby("n").dsm.median()
    oh = old_loss(old, "hairpin").groupby("n").dsm.median()
    chg.update({f"hairpin {n}": nh[n] / oh[n] - 1 for n in nh.index})
    nc = new["calcium"][(new["calcium"].arm == "neural") & (new["calcium"].failed == 0)]
    split = lambda x: x.groupby(["n", "seed"]).dsm.mean().groupby("n").median()      # noqa: E731  mean over datasets, median over splits
    nn, oo = split(nc), split(old_loss(old, "calcium"))
    chg.update({f"calcium {n}": nn[n] / oo[n] - 1 for n in nn.index})
    P["P9"] = say("P9", all(abs(v) < 0.005 for v in chg.values()), "change of the loss, per cent: " + ", ".join(f"{k} {100 * v:+.3f}" for k, v in chg.items()))
    return P


# ------------------------------------------------------------------------------------------- descriptive

def below(theta, half=14.0, size=561, cut=-4.0, L=32) -> float:
    """The mean mass below `cut` over the L sites of a chain that starts from N(0, 1)."""
    from markov_score.bp_grid import make_grid
    from markov_score.energy_kernel import NeuralEnergyKernel
    g, w = make_grid(half, size)
    P = np.exp(NeuralEnergyKernel.from_theta([float(x) for x in theta.split(";")], 16, half).log_transition_matrix(g)) * w[:, None]
    p = np.exp(-0.5 * g ** 2) * w
    p, tot = p / p.sum(), 0.0
    for _ in range(L):
        tot += p[g < cut].sum()
        p = P @ p
        p = p / p.sum()
    return tot / L


def dsm_choice(new: dict) -> pd.DataFrame:
    """Synthetic parts: the test excess of the kernel that the plain DSM loss on validation would have kept, over the one kept
    (validation against the exact score, the rule of the sources and of the networks)."""
    d = pd.concat([new[p] for p in ("main", "clean", "curves", "shapes", "temps")])
    d = d[(d.failed == 0) & (d.arm != "mdn")]
    return d.assign(ratio=d.excess_dsm_choice / d.excess, other=d.checkpoint_dsm != d.checkpoint)


def descriptive(new: dict, old: Path) -> None:
    m, o = new["main"][new["main"].failed == 0], old_main(old)
    print("\nD1 median excess (new | old)")
    for arm in ("neural", "mixture"):
        a, b = (x[x.arm == arm].groupby(["dataset", "d", "n"]).excess.median().unstack() for x in (m, o))
        print(arm); print(a.map("{:.3g}".format).to_string()); print(b.map("{:.3g}".format).to_string())
    f = old / "hpc_E130"
    if (f / "clean_laplace.csv").exists():
        c = pd.concat([pd.read_csv(f / f"clean_{ds}.csv", low_memory=False) for ds in ("laplace", "field")])
        c = c[(c.arm == "kernel_clean") & (c.d == 32)].groupby(["dataset", "n"]).excess.median()
        a = m[(m.arm == "neural") & (m.d == 32)].groupby(["dataset", "n"]).excess.median()
        k = new["clean"][new["clean"].failed == 0]
        e = k.assign(end=k.checkpoint == k.top).groupby(["dataset", "n"])
        print("D2 EM / ML, both on the long ladder"); print((a / e.excess.median()).unstack().round(1).to_string())
        print("   ML, new / E130's median"); print((e.excess.median() / c).unstack().round(3).to_string())
        print("   ML fits on the ladder's end, of 8"); print(e.end.sum().unstack().to_string())
    ca = new["calcium"][(new["calcium"].arm == "neural") & (new["calcium"].failed == 0)]
    oc = old_loss(old, "calcium")
    if "theta" in ca:
        for name, d in (("new", ca), ("old", oc)):
            b = d.assign(low=[below(x) for x in d.theta])
            print(f"D3 {name}: calcium kernels with more than 1 per cent below -4, per n:", (b.low > 0.01).groupby(b.n).sum().to_dict())
    s = []
    for ds in ("laplace", "field"):
        g = lambda x: x[(x.dataset == ds) & (x.d == 32) & (x.n == 2048) & (x.arm == "neural")].dsm.median()     # noqa: E731,B023
        s.append((ds, g(m) / g(o) - 1))
    h, oh = new["hairpin"], old_loss(old, "hairpin")
    s.append(("hairpin", h[(h.arm == "neural") & (h.n == 256)].dsm.median() / oh[oh.n == 256].dsm.median() - 1))
    s.append(("calcium 7", ca[(ca.dataset.astype(str) == "7") & (ca.n == 512)].dsm.median() / oc[(oc.dataset == 7) & (oc.n == 512)].dsm.median() - 1))
    print("D4 change of the loss at the generating cells, per cent:", {k: round(100 * v, 3) for k, v in s},
          "-> the generation, forecast and memorization figures", "keep their kernels" if all(abs(v) < 0.01 for _, v in s) else "need their kernel arms rerun")


def choice_table(new: dict) -> bool:
    d = dsm_choice(new)
    g = d.groupby(["part", "arm", "dataset", "d", "n"])
    t = g.agg(kept=("excess", "median"), dsm_choice=("excess_dsm_choice", "median"), median_ratio=("ratio", "median"),
              largest_ratio=("ratio", "max"), other_checkpoint=("other", "sum"), fits=("ratio", "size"))
    print("\nD5 choosing by the plain DSM loss on validation instead of the distance to the exact score")
    print(t.to_string(float_format="{:.3g}".format))
    m = t.reset_index()
    m = m[(m.part == "main") & (m.arm == "neural") & (m.d == 32)]
    ok = bool((m.median_ratio < 1.25).all() and len(m) == 12)
    print(f"P10 {'CONFIRMED' if ok else 'FALSIFIED'}  largest median ratio, neural kernel, d = 32: {m.median_ratio.max():.3f} over {len(m)} cells")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(REPO / "outputs/hpc_E152"))
    ap.add_argument("--old", default=str(REPO / "outputs"))
    a = ap.parse_args()
    new, old = read_new(Path(a.new)), Path(a.old)
    G = gates(new, old)
    P = predictions(new, old)
    descriptive(new, old)
    P["P10"] = choice_table(new)
    print("\ngates", G, "\npredictions", P)
    return 0 if all(G.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
