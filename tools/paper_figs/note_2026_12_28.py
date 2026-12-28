#!/usr/bin/env python
"""The four figures of the note to Jérôme of 28 Dec 2026 (results since the call of 16 December), one row of panels each.

    fig1_marc_experiment     data, diffusion with our kernel, and the kernel learned directly and run forward, on the DNA
                             hairpin (E125); the error of the two fits against n (E133, E129)
    fig2_fractional_noise    fractional Gaussian noise: networks, first-order kernel, and the kernel with one general
                             correction (E147, E155); the same correction on calcium (E155)
    fig3_networks            the kernel against the networks trained again (E147), learned from noisy or clean sequences
                             (E152, E87)
    fig4_training_distance   distance from a generated window to its nearest training window (E150, E130)

Frozen outputs only, except three tables that repository scripts compute from them; `make note-figures` runs those first:
    outputs/E147_read/chosen.csv, kernels_refit.csv   tools/core/read_e147.py --refit
    outputs/E133_dsm/dsm.csv                          tools/core/e133_dsm.py (in git; about six minutes to recompute)
Every line is the median over seeds, the band the middle half of the seeds. The numbers quoted in the note are printed.

    PYTHONPATH=src python tools/paper_figs/note_2026_12_28.py [--out reports/note-2026-12-28]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
sys.path[:0] = [str(ROOT / d) for d in ("tools", "tools/paper_figs", "tools/core", "experiments", "src")]
import matplotlib

matplotlib.use("Agg")
import dwell_stats
import figs_v6 as v6
import figs_v6_gen as g6
import figstyle as fs
import matplotlib.pyplot as plt
import read_e125 as r125
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

NK, CNN, TFM, MLP, INK = v6.NK, v6.CNN, v6.TFM, v6.MLP, v6.INK
BIGRU, RED, GREY = v6.CAT[3], v6.CAT[7], "#d4d4d4"
DASH, DOT = (0, (4, 2)), (0, (1, 1.4))
WIDTH = 6.75
EXCESS = r"DSM loss $-$ Bayes loss"
NETS = {"bigru": ("BiGRU", BIGRU, "D"), "transformer": ("transformer", TFM, "s"), "window": ("window CNN", CNN, "^"),
        "mlp": ("global MLP", MLP, "v")}


# ------------------------------------------------------------------------------------------------ helpers
def row(widths=(1, 1, 1, 1), height=2.1, left=0.075, wspace=0.42, bottom=0.2, top=0.79):
    fig, axes = plt.subplots(1, len(widths), figsize=(WIDTH, height), gridspec_kw=dict(width_ratios=widths))
    fig.subplots_adjust(left=left, right=0.995, top=top, bottom=bottom, wspace=wspace)
    return fig, axes


def curve(ax, x, seeds, colour, marker=None, ls="-", hollow=False, lw=1.1, z=3) -> np.ndarray:
    """seeds: one row per seed, one column per x. Returns the medians."""
    a = np.asarray(seeds, float)
    mid = np.nanmedian(a, 0)
    ax.fill_between(x, np.nanquantile(a, 0.25, 0), np.nanquantile(a, 0.75, 0), color=colour, alpha=0.17, lw=0, zorder=1)
    ax.plot(x, mid, color=colour, ls=ls, lw=lw, marker=marker, ms=3.2, mfc="white" if hollow else colour, mec=colour,
            mew=0.8, zorder=z)
    return mid


def key(label, colour, marker=None, ls="-", hollow=False, lw=1.1) -> Line2D:
    return Line2D([], [], color=colour, marker=marker, ls=ls, lw=lw, ms=3.2, mfc="white" if hollow else colour,
                  mec=colour, mew=0.8, label=label)


def legend(fig, handles, ncol=None, y=0.885) -> None:
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.53, y), handlelength=2.1, columnspacing=1.3)


def name(ax, letter, text) -> None:
    ax.set_title(f"({letter}) {text}", loc="left", pad=3)


def ticks(ax, x=None, y=None) -> None:
    if x is not None:
        ax.set_xticks(x, [f"{v:,g}" for v in x])
        ax.xaxis.set_minor_locator(NullLocator())
    if y is not None:
        ax.set_yticks(y, [f"{v:g}" for v in y])
        ax.yaxis.set_minor_locator(NullLocator())


def numbers(s) -> np.ndarray:
    return np.array([float(v) for v in str(s).replace(",", ";").strip("[]").split(";") if v.strip()])


def show(label, values) -> None:
    print(f"  {label}: " + " ".join(f"{v:.3g}" for v in np.ravel(values)))


# ------------------------------------------------------------------------------------------------ 1: Marc's experiment
def fig1(out: Path) -> None:
    print("\nFigure 1: DNA hairpin at 13.24 pN, one step = 0.4 ms, n = 934 windows, 8 seeds (E125)")
    folder, dt = OUT / "hpc_E125", 0.4
    e = pd.read_csv(folder / "e125.csv", low_memory=False)
    ref = r125.ref_row(pd.read_csv(folder / "check.csv", low_memory=False), "real", "test")
    low, high = (float(v) for v in str(ref["thresholds"]).split(";")[0].split(","))
    arms = {"A": ("direct", "chain", NK, "o", DASH, True), "D": ("diffusion", "diffusion", RED, "s", "-", False)}
    fig, ax = row(widths=(1, 1, 1, 1), wspace=0.5)
    steps, rng = np.arange(0, 301, 5), np.random.default_rng(0)

    def lasting(d):
        return np.array([np.mean(np.asarray(d) > t) for t in steps])

    for i, (state, text) in enumerate((("low", "time spent folded"), ("high", "time spent unfolded"))):
        d = numbers(ref[f"q30_{state}_dwells"])
        boot = [lasting(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        ax[i].fill_between(steps * dt, *np.quantile(boot, [0.05, 0.95], 0), color=GREY, lw=0, zorder=0)
        ax[i].plot(steps * dt, lasting(d), color=INK, lw=1.4, zorder=4)
        for arm, (fit, sampler, c, _, ls, _) in arms.items():
            x = [np.load(folder / f"samples/real_n934_s{s}_{fit}.npz")[sampler].astype(float) for s in range(8)]
            curve(ax[i], steps * dt, [lasting(dwell_stats.pooled_dwells(v, low, high)[i]) for v in x], c, None, ls)
            mean = [dt * float(r[f"q30_{state}_mean"]) for r in r125.gens(e, "real", 934, arm).values()]
            show(f"{text}, mean (ms), {fit} fit by {sampler}, median and range", [np.median(mean), min(mean), max(mean)])
        show(f"{text}, mean (ms), data, one s.e., number of dwells",
             [dt * d.mean(), dt * d.std() / np.sqrt(len(d)), len(d)])
        ax[i].set_yscale("log")
        ax[i].set_ylim(0.02, 1.15)
        ax[i].set_xlim(0, 120)
        ticks(ax[i], None, [0.03, 0.1, 0.3, 1])
        ax[i].set_xlabel(r"duration $\tau$ (ms)", labelpad=1)
        name(ax[i], "ab"[i], text)
    ax[0].set_ylabel(r"$P(\mathrm{duration}>\tau)$", labelpad=1)
    lags = [1, 2, 4, 8, 16, 32, 64]
    c_data = numbers(ref["acf"])[lags]
    ax[2].plot(lags, c_data, color=INK, lw=1.4, zorder=4)
    show("correlation at distance 1 2 4 ... 64, data", c_data)
    for arm, (fit, sampler, c, mk, ls, hollow) in arms.items():
        rows = r125.gens(e, "real", 934, arm).values()
        show(f"  {fit} fit by {sampler}", curve(ax[2], lags, [numbers(r["acf"])[lags] for r in rows], c, mk, ls, hollow))
        show(f"  variance, {fit} fit by {sampler}", [np.median([float(r["var"]) for r in rows])])
    ax[2].set_xscale("log", base=2)
    ticks(ax[2], [1, 4, 16, 64])
    ax[2].set_ylim(0, 1)
    ax[2].set_xlabel("distance $r$", labelpad=1)
    ax[2].set_ylabel("correlation $C(r)$", labelpad=1)
    name(ax[2], "c", "correlation")
    d = pd.read_csv(OUT / "E133_dsm/dsm.csv")
    d = d[np.isclose(d.hurst, 0.55)]
    ns = sorted(d.n.unique())
    for fit, c, mk, ls, hollow in (("direct", NK, "o", DASH, True), ("diffusion", RED, "s", "-", False)):
        w = 1e3 * d[d.fit == fit].pivot(index="seed", columns="n", values="excess")
        show(f"fractional noise, H = 0.55, excess x1e3 at n = {ns}, {fit} fit", curve(ax[3], ns, w, c, mk, ls, hollow))
    floor = 1e3 * d[d.fit == "direct"].best_chain.iloc[0]
    show("  best first-order chain", [floor])
    ax[3].axhline(floor, color=INK, lw=0.9, ls=DOT)
    ax[3].set_xscale("log", base=2)
    ticks(ax[3], [256, 1024, 8192])
    ax[3].set_ylim(0, 0.75)
    ax[3].set_xlabel("training sequences $n$", labelpad=1)
    ax[3].set_ylabel(EXCESS + r" ($\times10^{-3}$)", labelpad=1)
    name(ax[3], "d", "error of the fits")
    legend(fig, [key("data", INK, lw=1.4), key("learned directly, run forward", NK, "o", DASH, True),
                 key("learned and sampled by diffusion", RED, "s"), key("best first-order chain", INK, ls=DOT, lw=0.9)])
    fs.save(fig, out / "fig1_marc_experiment.pdf")


# ------------------------------------------------------------------------------------------------ 2: fractional noise
def fgn_correlation(hurst: float, r: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(r + 1) ** (2 * hurst) - 2 * np.abs(r) ** (2 * hurst) + np.abs(r - 1) ** (2 * hurst))


def fig2(out: Path) -> None:
    print("\nFigure 2: fractional Gaussian noise, n = 2,048 sequences of 32 sites, 8 seeds (E147, E155)")
    d = pd.read_csv(OUT / "hpc_E155/fgn.csv", low_memory=False)
    d["H"] = d.key.astype(float).round(2)
    nets = pd.read_csv(OUT / "E147_read/chosen.csv", dtype={"key": str}, low_memory=False)
    nets = nets[nets.family == "fgn"].assign(H=lambda t: t.key.astype(float).round(2))
    fig, ax = row(widths=(1.35, 1, 1.15), height=2.2, wspace=0.34)
    hs = sorted(d.H.unique())
    ours = {a: 1e3 * d[d.arm == a].pivot(index="seed", columns="H", values="value") for a in ("kernel", "corr")}
    theirs = {a: 1e3 * nets[nets.arm == a].pivot(index="seed", columns="H", values="test") for a in ("transformer", "window", "mlp")}
    print("  H:", *hs)
    for a, c, mk in (("transformer", TFM, "s"), ("window", CNN, "^")):
        show(a, curve(ax[0], hs, theirs[a], c, mk))
    show("first-order kernel", curve(ax[0], hs, ours["kernel"], NK, "o"))
    show("with the general correction", curve(ax[0], hs, ours["corr"], RED, "o", lw=1.4, z=5))
    best = np.minimum.reduce([theirs[a].to_numpy() for a in theirs])
    for a, label in (("kernel", "first-order kernel"), ("corr", "with the correction")):
        print(f"  {label}: seeds of 8 below every network", dict(zip(hs, (ours[a].to_numpy() < best).sum(0).tolist())))
    ax[0].set_yscale("log")
    ax[0].axvline(0.5, color="0.5", ls=DOT, lw=0.8, zorder=0)
    ticks(ax[0], [0.3, 0.5, 0.7, 0.9])
    ax[0].set_xlabel("Hurst index $H$", labelpad=1)
    ax[0].set_ylabel(EXCESS + r" ($\times10^{-3}$)", labelpad=1)
    name(ax[0], "a", "fractional noise")
    lags, hurst = np.array([1, 2, 4, 8, 16]), 0.7
    exact = fgn_correlation(hurst, lags.astype(float))
    ax[1].plot(lags, exact, color=INK, lw=1.4, zorder=4)
    show(f"generated correlation at H = {hurst}, distance 1 2 4 8 16, exact", exact)
    for a, c in (("kernel", NK), ("corr", RED)):
        rows = d[(d.arm == a) & (d.H == hurst)].gen_acov
        show(f"  {a}", curve(ax[1], lags, [numbers(v)[lags] / numbers(v)[0] for v in rows], c, "o"))
    ax[1].axhline(0, color="0.7", lw=0.7, zorder=0)
    ax[1].set_xscale("log", base=2)
    ticks(ax[1], lags)
    ax[1].set_xlabel("distance $r$", labelpad=1)
    ax[1].set_ylabel("correlation $C(r)$", labelpad=1)
    name(ax[1], "b", f"generated, $H={hurst:g}$")
    r = pd.read_csv(OUT / "hpc_E155/rest.csv", low_memory=False)
    w = r.pivot_table(index=["family", "key", "n", "seed"], columns="arm", values="value")
    ratio = 100 * (w["corr"] / w["kernel"] - 1)
    for fam in ("laplace", "field", "hairpin"):
        m = ratio.loc[fam].groupby("n").median()
        print(f"  {fam}: change of the loss with the correction (%), median per n", m.round(3).to_dict())
    c512 = ratio.loc["calcium"].xs(512, level="n").unstack("seed")
    c512.index = c512.index.astype(int)
    c512 = c512.sort_index()
    mid = c512.median(axis=1)
    show("calcium, 512 windows, change of the loss (%) per dataset, median", mid)
    show("  smallest and largest of the 4 seeds", c512.agg(["min", "max"], axis=1).to_numpy())
    ax[2].axhline(0, color=NK, lw=1.1, zorder=1)
    ax[2].errorbar(c512.index, mid, yerr=[mid - c512.min(axis=1), c512.max(axis=1) - mid], fmt="o", color=RED, ms=3.6,
                   lw=0.9, capsize=1.6, zorder=3)
    ax[2].set_xticks(range(1, 11))
    ax[2].xaxis.set_minor_locator(NullLocator())
    ax[2].set_ylim(1.12 * c512.min().min(), 3)
    ax[2].set_xlabel("dataset", labelpad=1)
    ax[2].set_ylabel("change of the DSM loss (%)", labelpad=1)
    name(ax[2], "c", "calcium, 512 windows")
    legend(fig, [key("exact", INK, lw=1.4), key("first-order kernel", NK, "o"),
                 key("kernel + general correction", RED, "o", lw=1.4), key("transformer", TFM, "s"), key("window CNN", CNN, "^")])
    fs.save(fig, out / "fig2_fractional_noise.pdf")


# ------------------------------------------------------------------------------------------------ 3: the networks
def needed(best: pd.Series, loss: pd.Series) -> dict:
    """How many times more sequences the best network needs to reach the kernel's loss (log-log interpolation)."""
    x, y = -np.log(best.to_numpy()), np.log(best.index.to_numpy(float))
    out = {}
    for n, v in loss.items():
        out[n] = "<1" if v > best.max() else f">{best.index.max() / n:g}" if v < best.min() else round(
            float(np.exp(np.interp(-np.log(v), x, y))) / n, 1)
    return out


def fig3(out: Path) -> None:
    print("\nFigure 3: the kernel against the networks trained again")
    nets = pd.read_csv(OUT / "E147_read/chosen.csv", dtype={"key": str}, low_memory=False)
    kern = pd.read_csv(OUT / "E147_read/kernels_refit.csv", dtype={"key": str})
    ok = {f: pd.read_csv(OUT / f"hpc_E152/{f}.csv", low_memory=False).query("failed == 0") for f in ("shapes", "main", "clean")}
    e87 = pd.read_csv(OUT / "E89/dsm.csv", low_memory=False)
    e87 = e87[(e87.source == "E87") & (e87.cell == "laplace") & (e87.arm == "energy_clean")].rename(columns={"n_chains": "n"})
    m, s, c = ok["main"], ok["shapes"], ok["clean"]
    cases = (("a", "Laplace chain", "laplace03", "laplace", s[s["name"] == "neural"], e87),
             ("b", "field", "synth", "field", m[(m.arm == "neural") & (m.d == 32) & (m.dataset == "field")], c[c.dataset == "field"]))
    fig, ax = row(height=2.15, wspace=0.5)
    ns = [32, 128, 512, 2048]
    for a, (letter, text, family, k, noisy, clean) in zip(ax, cases):
        t = nets[(nets.family == family) & (nets.key == k) & (nets.seed < 8)]
        t = t.pivot_table(index=["seed", "n"], columns="arm", values="test")
        every_n = t.groupby("n").median().min(axis=1)       # the field's networks go up to n = 32,768
        t = t[t.index.get_level_values("n").isin(ns)]
        for arm, (_, colour, mk) in NETS.items():
            if arm in t:
                curve(a, ns, 1e3 * t[arm].unstack("n"), colour, mk)
        med = t.groupby("n").median()
        best = med.min(axis=1)
        print(f"  {text}: best network of {len(med.columns)}", med.idxmin(axis=1).to_dict())
        for label, q, ls, hollow in (("noisy", noisy, "-", False), ("clean", clean, DASH, True)):
            q = q[q.n.isin(ns) & (q.seed < 8)].pivot(index="seed", columns="n", values="excess")
            curve(a, ns, 1e3 * q, NK, "o", ls, hollow, lw=1.4, z=5)
            every = np.minimum.reduce([t[x].unstack("n").reindex(q.index).to_numpy() for x in t.columns])
            print(f"    kernel from {label} sequences: best network's loss / kernel's",
                  (best / q.median()).round(1).to_dict(), "| sequences needed", needed(every_n, q.median()),
                  "| seeds of 8 below every network", dict(zip(ns, (q.to_numpy() < every).sum(0).tolist())))
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        ticks(a, ns)
        a.set_xlabel("training sequences $n$", labelpad=1)
        name(a, letter, text)
    ax[0].set_ylabel(EXCESS + r" ($\times10^{-3}$)", labelpad=1)
    for a, letter, family, text in ((ax[2], "c", "hairpin", "DNA hairpin"), (ax[3], "d", "calcium", "calcium")):
        q = pd.concat([nets[nets.family == family], kern[kern.family == family]])
        w = q.groupby(["n", "seed", "arm"]).test.mean().unstack()
        rel = 100 * w.drop(columns="kernel").div(w.kernel, axis=0).sub(1)
        xs = sorted(rel.index.get_level_values("n").unique())
        for arm in ("transformer", "window", "bigru"):
            curve(a, xs, rel[arm].unstack("n").to_numpy(), NETS[arm][1], NETS[arm][2])
        print(f"  {text}: network's loss relative to the kernel's (%)\n" + rel.groupby("n").median().round(1).to_string())
        below = (w.kernel < w.drop(columns="kernel").min(axis=1)).groupby("n").agg(["sum", "size"])
        print(f"  {text}: seeds with the kernel below every network", below["sum"].to_dict(), "of", int(below["size"].iloc[0]))
        a.axhline(0, color=NK, lw=1.4)
        a.set_xscale("log", base=2)
        ticks(a, [16, 64, 256])
        a.set_xlabel("training windows $n$", labelpad=1)
        name(a, letter, text)
    ax[2].set_ylabel("loss, network over kernel (%)", labelpad=1)
    legend(fig, [key("kernel, noisy data", NK, "o", lw=1.4), key("kernel, clean data", NK, "o", DASH, True, lw=1.4)]
           + [key(t, colour, mk) for t, colour, mk in NETS.values()])
    fs.save(fig, out / "fig3_networks.pdf")


# ------------------------------------------------------------------------------------------------ 4: training windows
def fig4(out: Path) -> None:
    print("\nFigure 4: distance to the nearest training window per site, 4 seeds of 256 windows (E150; the kernel E130)")
    names = (("kernel", "neural kernel", NK), ("window", "window CNN", CNN), ("transformer", "transformer", TFM), ("mlp", "global MLP", MLP))

    def pooled(ds, n, arm):
        folder = OUT / ("hpc_E130" if arm == "kernel" else "hpc_E150") / "arrays_dyn"
        z = [np.load(folder / f"{ds}_n{n}_s{s}_{arm}.npz") for s in range(4)]
        return {k: np.concatenate([x[f] for x in z]) / np.sqrt(32)
                for k, f in (("start", "selected_d1"), ("end", "last_d1"), ("new", "selected_h1"))}

    for ds, n in (("laplace", 32), ("hairpin", 16)):
        for arm, text, _ in names:
            p = pooled(ds, n, arm)
            show(f"{ds}, {text}: median distance for new data, chosen checkpoint, long training", [np.median(p[k]) for k in ("new", "start", "end")])
    fig, ax = row(height=1.95, wspace=0.25)
    grid = np.linspace(np.log10(0.05), np.log10(25.0), 400)
    for a, letter, (arm, text, c) in zip(ax, "abcd", names):
        p = pooled("hairpin", 16, arm)
        a.fill_between(10 ** grid, g6._log_density(p["new"], grid), color=GREY, lw=0, zorder=0)
        a.plot(10 ** grid, g6._log_density(p["start"], grid), color=c, lw=1.2, ls=(0, (1, 1.2)), zorder=3)
        a.plot(10 ** grid, g6._log_density(p["end"], grid), color=c, lw=1.3, zorder=4)
        v6.logx(a, [0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        a.set_xlim(10 ** grid[0], 10 ** grid[-1])
        a.set_ylim(0, 6)
        a.set_xlabel("distance per site", labelpad=1)
        name(a, letter, text)
    ax[0].set_ylabel("density", labelpad=1)
    legend(fig, [Patch(color=GREY, lw=0, label="new data"), key("chosen checkpoint", "0.25", ls=(0, (1, 1.2)), lw=1.2),
                 key("after long training", "0.25", lw=1.3)])
    fs.save(fig, out / "fig4_training_distance.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "note-2026-12-28")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fs.apply()
    plt.rcParams.update(v6.BOX_RC)
    plt.rcParams.update({"legend.fontsize": 8, "axes.titlesize": 9, "axes.labelsize": 8.5})
    for draw in (fig1, fig2, fig3, fig4):
        draw(out)
        plt.close("all")


if __name__ == "__main__":
    main()
