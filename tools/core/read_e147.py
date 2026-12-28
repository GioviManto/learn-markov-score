#!/usr/bin/env python
"""E147 — the predeclared read (experiments/registry/E147.json): gates G1-G3 and G5, predictions P1-P9, D1-D5.

Inputs (frozen): outputs/hpc_E147/{ref,nets,rescore}.csv and, not rerun, the kernels of E93, E83 (through E89), E127, E98,
E96, E106 and E118, and the Bayes and linear losses of the same test sequences.

A network means the size, learning rate and checkpoint with the lowest validation loss. Writes
outputs/E147_read/{chosen,medians}.csv. Exit status 1 if G1, G2 or G3 fails, else 0; the predictions are printed verdicts.
G4 needs E145 and E146: `--g4` once both are read.

28 Dec 2026, after a first run that stopped at the gates, before any comparison was printed: the H labels of nets.csv lost
their last zero in a merge (`labels`), and laplace03's Bayes loss was compared across two formulas (`same_formula`).

If outputs/hpc_E147x exists (the budget rule: points of G5 trained longer), its networks join the choice, its weights pass
G2 on their own, and a point trained longer counts as limited only if the longer run also ends on its last checkpoint.

    PYTHONPATH=src python tools/core/read_e147.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
CELL = ["family", "key", "seed", "n"]
NS = (32, 128, 512, 2048, 8192, 32768)
N_MAX = NS[-1]


# ============================================================================================ inputs

def _read(paths, **kw):
    return pd.concat([pd.read_csv(p, low_memory=False, **kw) for p in paths], ignore_index=True)


def _hurst(name) -> str:
    """'0.35' or 'fgn:0.35' -> '0.35'"""
    return f"{float(str(name).split(':')[-1]):.2f}"


def labels(d: pd.DataFrame) -> pd.DataFrame:
    """Keys as text. The merge of the stacks read fgn files alone, where pandas turns the key 0.30 into the number 0.3."""
    key = d.key.astype(str)
    return d.assign(key=np.where(d.family == "fgn", [_hurst(k) if f == "fgn" else k for f, k in zip(d.family, key)], key))


def laplace03_bayes() -> pd.DataFrame:
    """Both Bayes losses of E87's test sequences, rebuilt from their tags: measured, mean (z - Z)^2 with the noise z that was
    drawn (stored by E87), and the formula 1 - mean Z^2 (stored by E147); Z is the exact noise prediction."""
    sys.path.insert(0, str(ROOT / "src"))
    import e03_baselines as e03
    import e56_kernel_families as e56
    from e147_paper_nets import FROZEN, T_SCHEDULE, alpha_delta

    from markov_score.bp_grid import make_grid
    from markov_score.priors import LaplaceAR1
    grid, w = make_grid(e56.SETTINGS["half_width"], e56.SETTINGS["grid_size"])
    prior = LaplaceAR1(FROZEN.rho)
    lk, rows = prior.log_transition_matrix(grid), []
    for s in range(8):
        A, b = e03._bundle(prior, lk, grid, w, "exp31-test", s, e56.SETTINGS["n_test"])
        two = []
        for t in T_SCHEDULE:
            al, de = alpha_delta(t)
            Z = (b[t][0] - al * b[t][1]) / np.sqrt(de)
            two.append((float((((b[t][0] - al * A) / np.sqrt(de) - Z) ** 2).mean()), 1.0 - float((Z ** 2).mean())))
        rows.append(dict(seed=s, measured=np.mean([x for x, _ in two]), formula=np.mean([y for _, y in two])))
    return pd.DataFrame(rows)


def same_formula(old: pd.DataFrame, both: pd.DataFrame) -> pd.DataFrame:
    """E87's measured Bayes loss replaced by the formula on the same sequences, only where the rebuilt sequences give E87's value."""
    b, new = both.set_index("seed"), old.copy()
    for i in new.index[new.family == "laplace03"]:
        s = new.at[i, "seed"]
        if abs(new.at[i, "old"] / b.measured[s] - 1) <= 1e-9:
            new.at[i, "old"] = b.formula[s]
    return new


def kernels(out: Path) -> pd.DataFrame:
    """family, key, seed, n, test: the frozen kernel of every figure on the sequences the networks see."""
    parts = []

    def add(d, family, key, seed, n, test, arm="kernel"):
        parts.append(pd.DataFrame(dict(family=family, key=np.asarray(key).astype(str), seed=np.asarray(seed, int),
                                       n=np.asarray(n, int), arm=arm, test=np.asarray(test, float))))

    e93 = {d: _read(sorted(out.glob(f"hpc_E93_*_d{d}*/rows.csv"))) for d in (32, 128)}
    for d, fam in ((32, "synth"), (128, "long_synth")):
        k = e93[d][(e93[d].arm == "kernel_em") & (e93[d].failed == 0)]
        add(k, fam, k.dataset, k.seed, k.n, k.excess)
    e89, e127 = pd.read_csv(out / "E89/dsm.csv", low_memory=False), pd.read_csv(out / "E127_dsm/dsm.csv")
    f = pd.concat([e89[(e89.source == "E83") & (e89.n_chains == 2048)], e127[e127.n_chains == 2048]])
    for arm in ("first", "pair"):
        g = f[f.arm == arm]
        add(g, "fgn", [_hurst(c) for c in g.family], g.seed, g.n_chains, g.excess, arm=arm)
    h = pd.read_csv(out / "hpc_E98_kern/kernels.csv", low_memory=False)
    h = h[(h.arm == "energy") & (h.metric == "dsm") & (h.level == -1)]
    add(h, "hairpin", ["13.24"] * len(h), h.seed, h.n_req, h.value)
    c = _read(sorted(out.glob("hpc_E96_kern_*/kernels.csv")))
    c = c[(c.arm == "energy") & (c.metric == "dsm") & (c.level == -1)]
    add(c, "calcium", c.dataset, c.seed, c.n_req, c.value)
    a = pd.read_csv(out / "hpc_E106_kern_2d/kernels.csv", low_memory=False)
    a = a[(a.dataset == "alanine") & (a.arm == "ours") & (a.L == 32) & (a.metric == "dsm") & (a.level == -1)]
    add(a, "alanine", a.dataset, a.seed, a.n_req, a.value)
    lh = pd.read_csv(out / "hpc_E118_hairpin/hairpin.csv", low_memory=False)
    lc = _read([out / f"hpc_E118_calcium_{x}/calcium.csv" for x in "ab"])
    for d, fam in ((lh, "long_hairpin"), (lc, "long_calcium")):
        d = d[(d.arm == "kernel") & (d.train_d == 128) & (d.test_d == 128)]
        add(d, fam, ["13.24"] * len(d) if fam == "long_hairpin" else d.k, d.seed, d.n, d.dsm)
    k = pd.concat(parts, ignore_index=True)
    if k.duplicated(CELL + ["arm"]).any():
        raise SystemExit("a frozen kernel appears twice for one cell")
    return k


def refitted(kern: pd.DataFrame, out: Path, dsm_choice: bool = False) -> pd.DataFrame:
    """The kernels fitted again in place of the paper's: E152 (EM: synthetic chains, hairpin, calcium) and E153 (alanine).

    dsm_choice: on the synthetic chains, the checkpoint that the plain DSM loss on validation keeps (E152, P10)."""
    m, h, c = (pd.read_csv(out / f"hpc_E152/{f}.csv", low_memory=False) for f in ("main", "hairpin", "calcium"))
    m, h, c = (d[(d.arm == "neural") & (d.failed == 0)] for d in (m, h, c))
    a = pd.read_csv(out / "E153_read/chosen.csv")
    loss = "excess_dsm_choice" if dsm_choice else "excess"
    new = pd.concat([m.assign(family=m.d.map({32: "synth", 128: "long_synth"}), key=m.dataset, test=m[loss]),
                     h.assign(family="hairpin", key="13.24", test=h.dsm), c.assign(family="calcium", key=c.dataset.astype(str), test=c.dsm),
                     a.assign(family="alanine", key="alanine", test=a.dsm_32)])[CELL + ["test"]]
    old = kern[(kern.arm == "kernel") & kern.family.isin(new.family.unique() if len(new) else [])]
    j = kern.merge(new.rename(columns={"test": "new"}), on=CELL, how="left", validate="many_to_one")
    lost = j[j.new.isna() & (j.arm == "kernel") & j.family.isin(["synth", "long_synth", "hairpin", "calcium", "alanine"])]
    if len(lost) or len(old) != len(new):
        raise SystemExit(f"the refitted kernels do not cover the paper's cells: {lost[CELL].values.tolist()[:5]}, {len(new)} new for {len(old)} old")
    return j.assign(test=j.new.where(j.arm.eq("kernel") & j.new.notna(), j.test)).drop(columns="new")


def frozen_refs(out: Path) -> pd.DataFrame:
    """The Bayes loss (known laws) or the linear denoiser's loss (real data) of the frozen test sequences."""
    parts = []
    for d, fam in ((32, "synth"), (128, "long_synth")):
        e = _read(sorted(out.glob(f"hpc_E93_*_d{d}*/rows.csv")))
        e = e[(e.failed == 0) & (e.arm == "lmmse")].drop_duplicates(["dataset", "seed"])
        parts.append(pd.DataFrame(dict(family=fam, key=e.dataset, seed=e.seed, old=e.bayes)))
    e94 = _read(sorted(out.glob("hpc_E94_s*/rows.csv")))
    e94 = e94[(e94.failed == 0) & (e94.seed >= 8)].drop_duplicates("seed")
    parts.append(pd.DataFrame(dict(family="synth", key="laplace", seed=e94.seed, old=e94.bayes)))
    e89, e127 = pd.read_csv(out / "E89/dsm.csv", low_memory=False), pd.read_csv(out / "E127_dsm/dsm.csv")
    f = pd.concat([e89[e89.source == "E83"], e127])
    f = f[(f.n_chains == 2048) & (f.arm == "first")]
    parts.append(pd.DataFrame(dict(family="fgn", key=[_hurst(c) for c in f.family], seed=f.seed, old=f.bayes)))
    l3 = e89[(e89.source == "E87") & (e89.cell == "laplace")].drop_duplicates("seed")
    parts.append(pd.DataFrame(dict(family="laplace03", key="laplace", seed=l3.seed, old=l3.bayes)))
    h = pd.read_csv(out / "hpc_E98_nets/ref.csv")
    parts.append(pd.DataFrame(dict(family="hairpin", key="13.24", seed=h[h.level == -1].seed, old=h[h.level == -1].value)))
    c = pd.read_csv(out / "hpc_E96_ref/ref.csv")
    c = c[c.level == -1]
    parts.append(pd.DataFrame(dict(family="calcium", key=c.dataset.astype(str), seed=c.seed, old=c.value)))
    a = pd.read_csv(out / "hpc_E106_prep/ref.csv")
    a = a[(a.dataset == "alanine") & (a.L == 32) & (a.level == -1)]
    parts.append(pd.DataFrame(dict(family="alanine", key="alanine", seed=0, old=a.value)))
    return pd.concat(parts, ignore_index=True)


def choose(nets: pd.DataFrame, by=("arm",)) -> pd.DataFrame:
    """Per cell and architecture, the row with the lowest validation loss over sizes and learning rates."""
    k = CELL + list(by)
    return nets.loc[nets.groupby(k).val.idxmin()].reset_index(drop=True)


def pool(nets: pd.DataFrame, longer: pd.DataFrame) -> pd.DataFrame:
    """The networks of E147 and of its extension; a point that was trained longer is judged by the longer run."""
    k = ["family", "key", "n", "arm", "size"]
    done = pd.MultiIndex.from_frame(nets[k]).isin(pd.MultiIndex.from_frame(longer[k].drop_duplicates()))
    return pd.concat([nets.assign(at_cap=np.where(done, 0, nets.at_cap)), longer], ignore_index=True)


# ============================================================================================ gates

def gate_g1(ref, old):
    e = labels(ref[(ref.kind == "eval") & (ref.ref != "none")])
    m = e.merge(old, on=["family", "key", "seed"], how="left")
    if m.old.isna().any():
        return False, f"{int(m.old.isna().sum())} bundles without a frozen value"
    rel = (m.value / m.old - 1).abs()
    per = ", ".join(f"{f} {v:.0e}" for f, v in rel.groupby(m.family).max().items())
    return bool(rel.max() <= 1e-6), f"{len(m)} test sets, largest relative difference: {per}"


def gate_g2(nets, rescore):
    c = nets[nets.chosen_lr == 1]
    m = c.merge(rescore, on=CELL + ["arm", "size"], suffixes=("", "_cpu"), how="left")
    rel = (m.test_cpu / m.test - 1).abs()
    return bool(len(m) == len(c) and rel.notna().all() and rel.max() <= 1e-3), f"{len(m)} networks, largest relative difference {rel.max():.1e}"


def gate_g3(nets):
    import e147_paper_nets as e147
    want = {(*c, a, s, lr) for f in e147.SETTINGS["families"] for c in e147.cells_of(e147.SETTINGS, f) for a in e147.ARCHS[f]
            for s in e147.SETTINGS["sizes"] for lr in e147.SETTINGS["lrs"]}
    have = set(nets[CELL + ["arm", "size", "lr"]].itertuples(index=False, name=None))
    finite = bool(np.isfinite(nets.test).all() and np.isfinite(nets.val).all())
    unique = nets.init_hash.nunique() == len(nets)
    return want == have and finite and unique, (f"{len(want & have)}/{len(want)} networks, extra {len(have - want)}, "
                                                f"finite {finite}, starts all different {unique}")


def gate_g4(paper, e145, e146):
    """The paper-size networks against the independent CPU runs: seed medians within the larger interquartile range."""
    a = e145.assign(family="fgn", key=[_hurst(c) for c in e145.family], n=e145.n_chains, test=e145.excess)
    b = e146[((e146.family == "hairpin") & (e146.key.astype(float) == 13.24) & (e146.n == 32)) | (e146.family == "calcium")]
    b = b.assign(key=[f"{float(k):.2f}" if f == "hairpin" else str(int(float(k))) for f, k in zip(b.family, b.key)])
    k = ["family", "key", "n", "arm"]

    def q(d):
        g = d.groupby(k).test
        return pd.DataFrame({"med": g.median(), "iqr": g.quantile(0.75) - g.quantile(0.25)})
    m = q(pd.concat([a[k + ["test"]], b[k + ["test"]]])).join(q(paper), rsuffix="_gpu", how="left")
    ok = (m.med - m.med_gpu).abs() <= m[["iqr", "iqr_gpu"]].max(axis=1)
    m["ratio"] = m.med_gpu / m.med
    per = m.groupby("family").ratio.median().round(3).to_dict()
    return bool(ok.mean() >= 0.9), f"{int(ok.sum())}/{len(m)} points agree, median ratio GPU over CPU {per}", m[~ok]


def g5(best):
    s = best.groupby(["family", "key", "n", "arm"]).at_cap.mean()
    return s[s > 0.2]


# ============================================================================================ predictions

def medians(d, by=("family", "key", "n", "arm")):
    return d.groupby(list(by)).test.median()


def ratio_at(target: float, curve: pd.Series, n_k: int):
    """(sequence ratio, reached): where the curve (index n) first falls to `target`, linear in log n and log loss."""
    ns, y = curve.index.to_numpy(float), curve.to_numpy(float)
    for i in range(len(ns)):
        if y[i] <= target:
            if i == 0:
                return ns[0] / n_k, True
            w = (np.log(y[i - 1]) - np.log(target)) / (np.log(y[i - 1]) - np.log(y[i]))
            return float(np.exp(np.log(ns[i - 1]) + w * (np.log(ns[i]) - np.log(ns[i - 1]))) / n_k), True
    return N_MAX / n_k, False


def best_net(med, family, key, n):
    s = med.loc[family, key, n]
    return s.idxmin(), float(s.min())


def wins(kern, best, family, key, n, arm, kernel="kernel"):
    k = kern[(kern.family == family) & (kern.key == key) & (kern.n == n) & (kern.arm == kernel)].set_index("seed").test
    b = best[(best.family == family) & (best.key == key) & (best.n == n) & (best.arm == arm)].set_index("seed").test
    common = k.index.intersection(b.index)
    return int((k[common] < b[common]).sum()), len(common)


def predictions(best, kern, old_tfm):
    med, km = medians(best), medians(kern)
    say = []
    # P1, P2
    ok1, ok2, l1, l2 = True, True, [], []
    for ds in ("laplace", "field"):
        curve = pd.Series({n: best_net(med, "synth", ds, n)[1] for n in NS})
        for n in NS:
            arm, b = best_net(med, "synth", ds, n)
            k = float(km["synth", ds, n, "kernel"])
            w, m = wins(kern, best, "synth", ds, n, arm)
            ok1 &= k < b and w >= 7 and m == 8
            l1.append(f"{ds} n={n}: kernel {k:.2e}, {arm} {b:.2e}, {w}/{m}")
        for n_k in (32, 128, 512, 2048):
            r, reached = ratio_at(float(km["synth", ds, n_k, "kernel"]), curve, n_k)
            ok2 &= r >= (4 if n_k == 32 else 10)
            l2.append(f"{ds} n_k={n_k}: {'' if reached else '>'}{r:.1f}")
    say += [("P1", ok1, l1), ("P2", ok2, l2)]
    fall = {ds: float(old_tfm[ds] / med["synth", ds, N_MAX, "transformer"]) for ds in ("laplace", "field")}
    say.append(("P3", all(v >= 2 for v in fall.values()), [f"{a}: {b:.2f}x lower" for a, b in fall.items()]))
    floor = float(med["synth", "laplace", N_MAX, "window"] / med["synth", "laplace", 2048, "window"])
    say.append(("P4", floor > 0.5, [f"window CNN n=32768 over n=2048: {floor:.2f}"]))
    ok, lines = True, []
    for H in sorted({k for f, k, *_ in med.index if f == "fgn"}):
        ks = float(km["fgn", H, 2048, "first"])
        per = {a: wins(kern, best, "fgn", H, 2048, a, "first") for a in ("transformer", "window", "mlp")}
        lines.append(f"H={H}: first-order {ks:.2e}; " + ", ".join(f"{a} {float(med['fgn', H, 2048, a]):.2e} ({w}/{m})" for a, (w, m) in per.items()))
        if H in ("0.45", "0.55"):
            ok &= all(w >= 7 and m == 8 for w, m in per.values())
        if float(H) <= 0.35 or float(H) >= 0.7:
            ok &= float(med["fgn", H, 2048, "transformer"]) < ks
    say.append(("P5", ok, lines))
    ok, lines = True, []
    for n in (16, 32, 64, 128, 256):
        arm, b = best_net(med, "hairpin", "13.24", n)
        k = float(km["hairpin", "13.24", n, "kernel"])
        w, m = wins(kern, best, "hairpin", "13.24", n, arm)
        ok &= k < b
        lines.append(f"n={n}: kernel {k:.5f}, {arm} {b:.5f}, {w}/{m}")
    say.append(("P6", ok, lines))
    # calcium: per seed the mean over the ten datasets, then the median (figs_v7's estimand)
    cal = lambda d: d[d.family == "calcium"].groupby(["n", "arm", "seed"]).test.mean().groupby(["n", "arm"]).median()  # noqa: E731
    cb, ck = cal(best), cal(kern)
    lines = [f"n={n}: kernel {ck[n, 'kernel']:.5f}, " + ", ".join(f"{a} {v:.5f}" for a, v in cb[n].sort_values().items())
             for n in (16, 32, 64, 128, 256, 512)]
    say.append(("P7", bool(ck[16, "kernel"] < cb[16].min() and ck[512, "kernel"] > cb[512].min()), lines))
    lines, ok = [], True
    for n in (16, 64, 256, 1024, 4096):
        k, b = float(km["alanine", "alanine", n, "kernel"]), float(med["alanine", "alanine", n, "transformer"])
        ok &= k < b or n > 256
        lines.append(f"n={n}: kernel {k:.5f}, transformer {b:.5f}, {'%d/%d' % wins(kern, best, 'alanine', 'alanine', n, 'transformer')}")
    say.append(("P8", ok, lines))
    lines, ok = [], True
    for fam, key, ns in (("long_synth", "laplace", (32, 2048)), ("long_synth", "field", (32, 2048)), ("long_hairpin", "13.24", (16, 256))):
        for n in ns:
            arm, b = best_net(med, fam, key, n)
            k = float(km[fam, key, n, "kernel"])
            ok &= k < b
            lines.append(f"{key} n={n}: kernel {k:.3e}, {arm} {b:.3e}, {'%d/%d' % wins(kern, best, fam, key, n, arm)}")
    lc = lambda d: d[d.family == "long_calcium"].groupby(["n", "arm", "seed"]).test.mean().groupby(["n", "arm"]).median()  # noqa: E731
    lb, lk = lc(best), lc(kern)
    ok &= bool(lb[512].min() < lk[512, "kernel"])
    lines += [f"calcium n={n}: kernel {lk[n, 'kernel']:.5f}, {lb[n].idxmin()} {lb[n].min():.5f}" for n in (16, 512)]
    say.append(("P9", ok, lines))
    return say


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--g4", action="store_true", help="compare with E145 and E146 (both read)")
    ap.add_argument("--refit", action="store_true", help="with the kernels of E152 and E153; written to E147_read/kernels_refit.csv")
    args = ap.parse_args()
    out = Path(args.outputs)
    d = out / "hpc_E147"
    nets, ref, rescore = (pd.read_csv(d / f"{x}.csv", low_memory=False) for x in ("nets", "ref", "rescore"))
    nets, rescore = labels(nets), labels(rescore)
    fails = 0
    for name, (ok, text) in (("G1", gate_g1(ref, same_formula(frozen_refs(out), laplace03_bayes()))), ("G2", gate_g2(nets, rescore)), ("G3", gate_g3(nets))):
        print(f"{name} {'PASS' if ok else 'FAIL'}: {text}")
        fails += not ok
    x = out / "hpc_E147x"
    if x.exists():
        longer, again = (pd.read_csv(x / f"{f}.csv", low_memory=False) for f in ("nets", "rescore"))
        longer, again = labels(longer), labels(again)
        ok, text = gate_g2(longer, again)
        print(f"G2, longer runs {'PASS' if ok else 'FAIL'}: {text}")
        fails += not ok
        nets = pool(nets, longer)
    if args.g4:
        dsm = pd.read_csv(out / "E145_dsm/dsm.csv", low_memory=False)
        ok, text, off = gate_g4(choose(nets[nets["size"] == "M"]), dsm, pd.read_csv(out / "E146_read/nets.csv", low_memory=False))
        print(f"G4 {'PASS' if ok else 'FAIL'}: {text}" + ("" if off.empty else "\n" + off.to_string()))
    best, kern = choose(nets), kernels(out)
    if args.refit:
        kern = refitted(kern, out)
    capped = g5(best)
    print(f"G5: {len(capped)} points limited by the budget (more than 20% of the chosen fits on the last checkpoint)")
    if len(capped):
        print(capped.to_string())
    e93 = _read(sorted(out.glob("hpc_E93_*_d32*/rows.csv")))
    old = e93[(e93.arm == "transformer") & (e93.n == N_MAX) & (e93.failed == 0)].groupby("dataset").excess.median()
    for name, ok, lines in predictions(best, kern, old):
        print(f"\n{name} {'CONFIRMED' if ok else 'FALSIFIED'}\n  " + "\n  ".join(lines))
    # D1-D3, D5
    paper = choose(nets[nets["size"] == "M"])
    table = pd.DataFrame({"median": medians(best), "q25": best.groupby(["family", "key", "n", "arm"]).test.quantile(0.25),
                          "q75": best.groupby(["family", "key", "n", "arm"]).test.quantile(0.75), "paper_size": medians(paper),
                          "at_cap": best.groupby(["family", "key", "n", "arm"]).at_cap.mean(),
                          "sizes": best.groupby(["family", "key", "n", "arm"])["size"].agg(lambda s: "".join(sorted(s))),
                          "lrs": best.groupby(["family", "key", "n", "arm"]).lr.agg(lambda s: "/".join(f"{x:g}" for x in sorted(set(s))))})
    print("\nD1, D3: medians over the seeds; paper_size fixes the size\n" + table.to_string(float_format=lambda v: f"{v:.4g}"))
    o = out / "E147_read"
    o.mkdir(exist_ok=True)
    best.drop(columns=["val_curve"]).to_csv(o / "chosen.csv", index=False)
    table.reset_index().to_csv(o / "medians.csv", index=False)
    kern.to_csv(o / ("kernels_refit.csv" if args.refit else "kernels.csv"), index=False)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
