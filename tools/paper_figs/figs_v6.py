"""The December 2026 figures of draft.tex: results drawn as figures instead of tables (14 Dec 2026).

    MSD_NSYM=n MSD_TIME=t/T PYTHONPATH=$PWD/src .venv/bin/python tools/paper_figs/make_paper_figures.py \
        --layout twocol --font times fig_results_all

Style (the user's request of 13 Dec, after the papers of Garnier-Brun, Mezard et al.): box axes with inward ticks on all
four sides and minor ticks, labels near the text size, a band over seeds around every curve (the interquartile range),
and the reference -- the Bayes loss subtracted, or the linear denoiser -- as a dashed line. Calcium imaging is the mean
over its ten recordings of the seed means (as Table 1 had it), so it has no band. Frozen outputs only; every figure
prints the numbers it draws.

    fig_results_all     Fig. 4  fig:results          DSM loss against n, five data sets (E93 d = 32, E98, E96, E106)
    fig_kernels_v8      App.    fig:families-main    K(eps | a = 0) of four kernel families at three n (E113, E56)
    fig_other_laplace   App.    fig:other-laplace    the neural kernel against six networks, clean Laplace data (E87/E89)
    fig_other_real      App.    fig:other-real       the same on the real data, with the MDN of E115
    fig_length_dsm      App.    fig:length           DSM loss against sequence length (E110, E119)
    fig_d128            App.    fig:d128             models learned from windows of 128 sites (E93 d = 128, E118)

The generation, gap-filling and memorization figures are in figs_v6_gen.py and share the helpers below.
"""
from __future__ import annotations

import functools
import glob
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    AutoMinorLocator,
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
)

NAMES = ("fig_results_all", "fig_kernels_v8", "fig_other_laplace", "fig_other_real", "fig_length_dsm", "fig_d128")

# tools/figstyle.py's CAT palette, checked against it when a figure is drawn (see boxed)
CAT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
NK, MIX, MLP, CNN, TFM, LIN, INK = CAT[6], CAT[0], CAT[1], CAT[2], "#3b3b3b", "0.45", "#0b0b0b"
STY = {  # key: (label, colour, marker, marker size, open marker)
    "nk": ("neural kernel", NK, "o", 3.6, False),
    "mix": ("mixture", MIX, "s", 3.2, False),
    "mlp": ("global MLP", MLP, "D", 3.0, False),
    "cnn": ("window CNN", CNN, "^", 3.6, False),
    "tfm": ("transformer", TFM, "<", 3.6, False),
    "bigru": ("BiGRU", CAT[3], "v", 3.6, False),
    "unet": ("U-Net", CAT[4], "P", 3.8, False),
    "tcn": ("TCN", CAT[5], "h", 3.8, False),
    "mdn": (r"MDN, $C$ chosen", CAT[7], "X", 4.0, False),
    "tfm_abs": ("transformer, abs. positions", TFM, "<", 3.6, True),
}
BIG = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512, "alanine": 4096}   # the largest n of each set
DS5 = (("laplace", "Laplace chain"), ("field", "Allen–Cahn field"), ("hairpin", "DNA hairpin"),
       ("calcium", "calcium imaging"), ("alanine", "alanine dipeptide"))
BOX_RC = {
    "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.color": "black", "ytick.color": "black",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
}


# ------------------------------------------------------------------------------------------------ helpers
def boxed(fn):
    """Draw fn(ctx) in the box style, inside an rc context so that no other figure inherits it."""
    @functools.wraps(fn)
    def run(ctx) -> None:
        assert tuple(ctx.fs.CAT) == CAT, "tools/figstyle.py's palette changed: update figs_v6.CAT"
        for p in (ctx.REPO / "tools" / "core", ctx.REPO / "src"):
            if str(p) not in sys.path:
                sys.path.append(str(p))
        with ctx.plt.rc_context():
            ctx.fs.apply()
            ctx.plt.rcParams.update(BOX_RC)
            fn(ctx)
    return run


def q(x) -> tuple[float, float, float]:
    """Median and interquartile range."""
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))


def logx(ax, ticks=None, labels=None) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels if labels is not None else [f"{t:g}" for t in ticks])


def logy(ax) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.yaxis.set_minor_formatter(NullFormatter())


def curve(ax, res: dict, key: str, band: bool = True) -> None:
    """res: {x: (median, q25, q75)}; the band is the interquartile range."""
    _, col, m, ms, op = STY[key]
    xs = sorted(res)
    med = np.array([res[x][0] for x in xs])
    lo, hi = np.array([res[x][1] for x in xs]), np.array([res[x][2] for x in xs])
    xs = np.array(xs, float)
    if band:
        ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
    ax.plot(xs, med, color=col, lw=0.9, ls="-", marker=m, ms=ms, mfc="white" if op else col, mec=col, mew=0.8, zorder=3)


def handle(key: str) -> Line2D:
    lab, col, m, ms, op = STY[key]
    return Line2D([], [], color=col, marker=m, ms=ms, lw=0.9, ls="-", mfc="white" if op else col, mec=col, mew=0.8,
                  label=lab)


def lin_handle() -> Line2D:
    return Line2D([], [], color=LIN, lw=0.9, ls=(0, (4, 2)), label="linear denoiser")


def medians(res: dict) -> dict:
    return {k: {int(x): round(v[0], 5) for x, v in sorted(r.items())} for k, r in res.items()}


# ------------------------------------------------------------------------------------------------ data
def e93(ctx, d: int = 32) -> pd.DataFrame:
    """E93's rows at window length d (the synthetic chains of Table 1), failed fits dropped."""
    fs_ = [f for c in ("laplace", "field") for f in glob.glob(str(ctx.REPO / "outputs" / f"hpc_E93_{c}_d{d}*" / "rows.csv"))]
    t = pd.concat([pd.read_csv(f) for f in fs_], ignore_index=True)
    return t[(t.d == d) & (t.failed.fillna(0) == 0)]


def e110(ctx) -> pd.DataFrame:
    fs_ = sorted((ctx.REPO / "outputs").glob("hpc_E110_*/e110.csv"))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs_], ignore_index=True)


def e119(ctx) -> pd.DataFrame:
    return pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E119_{x}/e119.csv", low_memory=False) for x in ("synth", "real")],
                     ignore_index=True)


def synthetic(ctx) -> dict:
    d = e93(ctx)
    arm = {"nk": "kernel_em", "mix": "mixture_em", "mlp": "mlp", "cnn": "window", "tfm": "transformer"}
    out = {}
    for ds in ("laplace", "field"):
        e = d[d.dataset == ds]
        res = {}
        for k, a in arm.items():
            gg = e[e.arm == a].groupby("n")
            assert (gg.seed.nunique() == 8).all(), (ds, a)
            res[k] = {n: q(v.excess.values) for n, v in gg}
        out[ds] = (res, float(e[e.arm == "lmmse"].groupby("n").excess.median().median()))
    return out


def hairpin(arms: dict | None = None) -> tuple[dict, float]:
    """E98 (DNA hairpin), the test DSM loss at every noise level, by arm and n; and the linear denoiser's."""
    import read_e98 as r98
    k, n, ref, _ = r98.load()
    t = r98.table(k, n)
    t = t[t.level == -1]
    arms = arms or {"nk": "energy", "mlp": "mlp", "cnn": "window", "tfm": "transformer"}
    res = {}
    for key, a in arms.items():
        gg = t[t.arm == a].groupby("n_req")
        assert (gg.seed.nunique() == 8).all(), a
        res[key] = {s: q(v.value.values) for s, v in gg}
    lv = ref[(ref.level == -1) & (ref.arm == "lmmse")].value
    return res, float(lv.median())


def calcium(arms: dict | None = None) -> tuple[dict, float]:
    """E96 (calcium imaging): the mean over the ten recordings of the seed means, as Table 1; no band."""
    import read_e96 as r96
    k, n, ref = r96.load()
    t = r96.table(k, n)
    arms = arms or {"nk": "energy", "mlp": "mlp", "cnn": "window", "tfm": "transformer"}
    sizes = sorted({key[2] for key in t.value.index})
    res = {}
    for key, a in arms.items():
        res[key] = {}
        for s in sizes:
            v = [np.mean([t.value.get((ds, sd, s, a), np.nan) for sd in r96.SEEDS]) for ds in r96.DATASETS]
            assert np.all(np.isfinite(v)), (a, s)
            m = float(np.mean(v))
            res[key][s] = (m, m, m)
    r = ref[(ref.level == -1) & (ref.arm == "lmmse")]
    return res, float(r.groupby("dataset").value.mean().mean())


def alanine(arms: dict | None = None) -> tuple[dict, float]:
    """E106 (alanine dipeptide), clips of D frames."""
    import read_e106 as r106
    _, t = r106.load()
    t = r106.dsm_table(t)
    arms = arms or {"nk": "ours", "tfm": "tfm_rel"}
    res = {key: {n: q([r106.val(t, "alanine", s, n, a, r106.D) for s in r106.SEEDS]) for n in r106.SIZES}
           for key, a in arms.items()}
    v = t[(t.dataset == "alanine") & (t.arm == "lmmse") & (t.L == r106.D) & (t.level == -1)].value
    return res, float(v.iloc[0])


def e118_real(ctx) -> dict:
    """E118: models learned from windows of 128 sites and scored on 128. Hairpin: seed medians and quartiles;
    calcium: the mean over the ten recordings of the seed means, as in fig_results_all."""
    h = pd.read_csv(ctx.REPO / "outputs/hpc_E118_hairpin/hairpin.csv", low_memory=False)
    c = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E118_calcium_{x}/calcium.csv", low_memory=False) for x in "ab"],
                  ignore_index=True)
    arm = {"nk": "kernel", "cnn": "window", "tfm": "transformer", "mlp": "mlp"}
    out = {}
    for name, d, ks, seeds in (("hairpin", h, 1, 8), ("calcium", c, 10, 4)):
        t = d[(d.train_d == 128) & (d.test_d == 128) & (d["mode"] == "direct") & (d.failed.fillna(0) == 0)]
        assert not t.duplicated(["k", "seed", "n", "arm"]).any()
        res = {}
        for key, a in arm.items():
            x = t[t.arm == a]
            assert (x.groupby("n").k.nunique() == ks).all() and (x.groupby(["n", "k"]).seed.nunique() == seeds).all()
            if ks == 1:
                res[key] = {int(n): q(v.dsm.values) for n, v in x.groupby("n")}
            else:
                m = x.groupby(["n", "k"]).dsm.mean().groupby("n").mean()
                res[key] = {int(n): (float(v), float(v), float(v)) for n, v in m.items()}
        out[name] = res
    return out


# ------------------------------------------------------------------------------------------------ Fig. 4
@boxed
def fig_results_all(ctx) -> None:
    """Fig. 4: the DSM loss against n on all five data sets; the synthetic chains above the Bayes loss."""
    plt = ctx.plt
    syn = synthetic(ctx)
    hp, hp_lin = hairpin()
    ca, ca_lin = calcium()
    al, al_lin = alanine()
    fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"], 3.55), gridspec_kw={"wspace": 0.42, "hspace": 0.62})
    order = ("mlp", "tfm", "cnn", "mix", "nk")
    panels = [(axs[0, 0], syn["laplace"], "(a) Laplace chain", True, None),
              (axs[0, 1], syn["field"], "(b) Allen–Cahn field", True, None),
              (axs[1, 0], (hp, hp_lin), "(c) DNA hairpin", False, (0.245, 0.34)),
              (axs[1, 1], (ca, ca_lin), "(d) calcium imaging", False, (0.14, 0.20)),
              (axs[1, 2], (al, al_lin), "(e) alanine dipeptide", False, (0.25, 0.35))]
    for ax, (res, lin), title, ly, ylim in panels:
        for key in order:
            if key in res:
                curve(ax, res[key], key)
        ax.axhline(lin, color=LIN, lw=0.9, ls=(0, (4, 2)), zorder=2)
        if ly:
            logy(ax)
        else:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(title, loc="left", pad=3)
        if ylim:
            ax.set_ylim(*ylim)
        print(f"  {title}: linear {lin:.5f}, medians {medians(res)}")
    for ax in axs[0, :2]:
        logx(ax, [1e2, 1e3, 1e4], [r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_xlim(22, 48000)
        ax.set_ylabel(r"DSM loss $-$ Bayes loss")
    logx(axs[1, 0], [16, 64, 256]); axs[1, 0].set_xlim(12, 340)
    logx(axs[1, 1], [16, 64, 256]); axs[1, 1].set_xlim(12, 680)
    logx(axs[1, 2], [16, 256, 4096])
    for ax in axs[1]:
        ax.set_ylabel("DSM loss")
    for ax in list(axs[0, :2]) + list(axs[1]):
        ax.set_xlabel(r"training sequences $n$")
    axs[0, 2].axis("off")
    axs[0, 2].legend(handles=[handle(k) for k in ("nk", "mix", "cnn", "tfm", "mlp")] + [lin_handle()], loc="center left",
                     frameon=False, handlelength=2.2, borderaxespad=0)
    ctx.save(fig, "fig_results_all")


# ------------------------------------------------------------------------------------------------ kernel shapes
def fig_kernels_v8(ctx) -> None:
    """K(eps | a = 0) at n = 128, 512, 2048 (seed 0) for the mixture and the MDN (E113) and for the Fourier and neural
    kernels (E56), against the true Laplace kernel. Drawn in the base style of make_paper_figures (not boxed)."""
    for p in (ctx.REPO / "tools" / "core",):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import fig_ch07 as c7
    import read_e113 as r113
    plt, fs, ink = ctx.plt, ctx.fs, ctx.INK
    dens = r113._cat("hpc_E56_s*/densities.csv")
    b = c7.laplace_scale(0.85)
    eps = np.linspace(-2.6, 2.6, 400)
    seed, sizes, cols = 0, (128, 512, 2048), (fs.BLUE_RAMP[1], fs.BLUE_RAMP[3], fs.BLUE_RAMP[4])
    fam = (("em_bp", "mixture, $C=8$"), ("fourier", "Fourier"), ("mdn", "MDN"), ("energy", "neural kernel"))
    fig = plt.figure(figsize=(ctx.W["full"] - 0.78, 1.75))   # the tight bounding box adds ~0.73 in of labels
    gsp = fig.add_gridspec(1, 4, wspace=0.1, left=0.055, right=0.99, top=0.78, bottom=0.22)
    axes = [fig.add_subplot(gsp[0])]
    axes += [fig.add_subplot(gsp[i], sharey=axes[0]) for i in (1, 2, 3)]
    for ax, (arm, label) in zip(axes, fam):
        for n, c in zip(sizes, cols):
            if arm in ("em_bp", "mdn"):
                z = np.load(ctx.REPO / "outputs" / "hpc_E113" / "kernels" / f"{seed}_{n}_{arm}.npz")
                j = int(np.argmin(np.abs(z["slice_a"])))
                ax.semilogy(z["grid"], np.exp(z["log_k_slices"][j]), color=c, lw=1.0)
            else:
                dd = dens[(dens.arm == arm) & (dens.n_chains == n) & (dens.seed == seed)]
                dd = dd[dd.what == "log_phi"] if arm == "fourier" else dd[(dd.what == "log_K") & (dd.a.abs() < 1e-9)]
                dd = dd.sort_values("x")
                ax.semilogy(dd.x, np.exp(dd.value), color=c, lw=1.0)
        ax.semilogy(eps, np.exp(-np.abs(eps) / b) / (2 * b), color=ink, ls="--", lw=0.9)
        ax.set_title(label, fontsize=8)
        ax.set_xlim(eps[0], eps[-1]); ax.set_ylim(1e-4, 6.0)
        ax.set_xticks([-2, 0, 2]); ax.set_xlabel(r"$\varepsilon$", labelpad=1)
        if ax is not axes[0]:
            plt.setp(ax.get_yticklabels(), visible=False)
    axes[0].set_ylabel(r"$K(\varepsilon\mid a=0)$", labelpad=1)
    hd = [Line2D([], [], color=c, lw=1.0, label=rf"$n={n}$") for n, c in zip(sizes, cols)]
    hd.append(Line2D([], [], color=ink, ls="--", lw=0.9, label="true (Laplace)"))
    fig.legend(handles=hd, loc="upper left", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.05, 1.0),
               handlelength=1.6, columnspacing=0.9)
    print(f"  true Laplace kernel scale b = {b:.4f}")
    ctx.save(fig, "fig_kernels_v8")


# ------------------------------------------------------------------------------------------------ other networks
@boxed
def fig_other_laplace(ctx) -> None:
    """The neural kernel against six networks, one panel each, on clean Laplace chains (E87, rescored by E89)."""
    plt = ctx.plt
    d = pd.read_csv(ctx.REPO / "outputs" / "E89" / "dsm.csv")
    d = d[(d.source == "E87") & (d.cell == "laplace")]

    def res(arm):
        gg = d[d.arm == arm].groupby("n_chains")
        assert (gg.seed.nunique() == 8).all(), arm
        return {n: q(v.excess.values) for n, v in gg}

    kern = res("energy_clean")
    nets = (("mlp", "mlp", "global MLP"), ("cnn", "window", "window CNN"), ("tfm", "transformer", "transformer"),
            ("tcn", "tcn", "TCN"), ("bigru", "bigru", "BiGRU"), ("unet", "unet", "U-Net"))
    fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"] * 0.82, 3.7), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.12, "hspace": 0.32})
    print(f"  neural kernel: {medians({'nk': kern})['nk']}")
    for ax, (key, arm, name), lab in zip(axs.flat, nets, "abcdef"):
        r = res(arm)
        curve(ax, kern, "nk")
        curve(ax, r, key)
        logx(ax, [32, 128, 512, 2048], ["32", "128", "512", "2048"])
        logy(ax)
        ax.set_title(f"({lab}) {name}", loc="left", pad=3)
        print(f"  {name}: {medians({key: r})[key]}")
    for ax in axs[1]:
        ax.set_xlabel(r"training sequences $n$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"DSM loss $-$ Bayes loss")
    hd = [Line2D([], [], color=NK, marker="o", ms=3.6, lw=0.9, label="neural kernel")]
    hd += [handle(k) for k, _, _ in nets]
    fig.legend(handles=hd, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.955), handlelength=1.8,
               columnspacing=0.9, fontsize=7.8)
    ctx.save(fig, "fig_other_laplace")


@boxed
def fig_other_real(ctx) -> None:
    """The neural kernel against the BiGRU, the MDN (E115, C chosen on validation windows), the U-Net and the
    transformer with absolute positions, on the three real data sets."""
    import read_e115 as r115
    plt = ctx.plt
    hp, hp_lin = hairpin({"nk": "energy", "bigru": "bigru"})
    ch = r115.choose(r115.real_cells(r115._read("hpc_E115_hairpin/hairpin.csv")))
    assert all(len(v) == 8 for _, v in ch.groupby("n").test)
    hp["mdn"] = {int(n): q(v.test.values) for n, v in ch.groupby("n")}
    ca, ca_lin = calcium({"nk": "energy", "bigru": "bigru"})
    al, al_lin = alanine({"nk": "ours", "tfm_abs": "tfm_abs", "unet": "unet"})
    fig, axs = plt.subplots(1, 3, figsize=(ctx.W["full"], 2.25), gridspec_kw={"wspace": 0.38})
    panels = [(axs[0], hp, hp_lin, "(a) DNA hairpin", ("bigru", "mdn", "nk"), (0.245, 0.29), [16, 64, 256], (12, 340)),
              (axs[1], ca, ca_lin, "(b) calcium imaging", ("bigru", "nk"), (0.14, 0.185), [16, 64, 256], (12, 680)),
              (axs[2], al, al_lin, "(c) alanine dipeptide", ("unet", "tfm_abs", "nk"), (0.25, 0.56), [16, 256, 4096],
               None)]
    for ax, r_, lin, title, order, ylim, xt, xl in panels:
        for key in order:
            curve(ax, r_[key], key)
        ax.axhline(lin, color=LIN, lw=0.9, ls=(0, (4, 2)), zorder=2)
        logx(ax, xt)
        if xl:
            ax.set_xlim(*xl)
        ax.set_ylim(*ylim)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel(r"training sequences $n$")
        print(f"  {title}: linear {lin:.5f}, medians {medians({k: r_[k] for k in order})}")
    axs[0].set_ylabel("DSM loss")
    hd = [handle(k) for k in ("nk", "bigru", "mdn", "tfm_abs", "unet")] + [lin_handle()]
    fig.legend(handles=hd, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.97), handlelength=1.8,
               columnspacing=1.0, fontsize=8)
    ctx.save(fig, "fig_other_real")


# ------------------------------------------------------------------------------------------------ longer sequences
@boxed
def fig_length_dsm(ctx) -> None:
    """The DSM loss on sequences of 32 to 2,048 sites, models learned at 32 (largest n): the kernel and the window CNN
    from E110; the transformer and the global MLP slide their 32-site window along the sequence (E119)."""
    plt = ctx.plt
    E110, E119 = e110(ctx), e119(ctx)
    src_ = {"nk": (E110, "kernel"), "cnn": (E110, "window"), "tfm": (E119, "tfm_slide"), "mlp": (E119, "mlp_slide")}
    fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"], 3.55), gridspec_kw={"wspace": 0.42, "hspace": 0.62})
    where = {"laplace": axs[0, 0], "field": axs[0, 1], "hairpin": axs[1, 0], "calcium": axs[1, 1], "alanine": axs[1, 2]}
    for j, (ds, name) in enumerate(DS5):
        ax, n, syn = where[ds], BIG[ds], ds in ("laplace", "field")
        for key in ("mlp", "tfm", "cnn", "nk"):
            src, a = src_[key]
            den = src[(src.dataset == ds) & (src.n == n) & (src.kind == "dsm") & (src.arm == a)]
            if len(den) == 0:
                continue
            gg = den.groupby("L")
            assert (gg.seed.nunique() == (4 if ds in ("calcium", "alanine") else 8)).all(), (ds, key)
            res = {L: q(v["excess" if syn else "dsm"].values) for L, v in gg}
            curve(ax, res, key)
            print(f"  {name}, {STY[key][0]}: {medians({key: res})[key]}")
        if syn:
            logy(ax)
            ax.set_ylabel(r"DSM loss $-$ Bayes loss")
        else:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_ylabel("DSM loss")
        logx(ax, [32, 128, 512, 2048], ["32", "128", "512", "2048"])
        ax.set_xlim(24, 2900)
        ax.set_xlabel("sites")
        ax.set_title(f"({'abcde'[j]}) {name}", loc="left", pad=3)
    axs[1, 2].set_ylim(0.250, 0.262)
    axs[1, 2].yaxis.set_major_locator(FixedLocator([0.250, 0.254, 0.258, 0.262]))
    axs[1, 2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    axs[0, 2].axis("off")
    axs[0, 2].legend(handles=[handle(k) for k in ("nk", "cnn", "tfm", "mlp")], loc="center left", frameon=False,
                     handlelength=2.2, borderaxespad=0)
    ctx.save(fig, "fig_length_dsm")


# ------------------------------------------------------------------------------------------------ d = 128
@boxed
def fig_d128(ctx) -> None:
    """Fig. 4's layout for models learned from windows of 128 sites and scored on 128: E93 at d = 128 (synthetic) and
    E118 (hairpin, calcium; n at the smallest and the largest value only)."""
    plt = ctx.plt
    arm = {"nk": "kernel_em", "mix": "mixture_em", "cnn": "window", "tfm": "transformer", "mlp": "mlp"}
    order = ("mlp", "tfm", "cnn", "mix", "nk")
    fig = plt.figure(figsize=(ctx.W["full"], 3.55))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.62], wspace=0.42, hspace=0.62, left=0.08, right=0.995,
                          top=0.95, bottom=0.11)
    e = e93(ctx, 128)
    for j, (ds, name) in enumerate((("laplace", "Laplace chain"), ("field", "Allen–Cahn field"))):
        ax = fig.add_subplot(gs[0, j])
        x = e[e.dataset == ds]
        for key in order:
            gg = x[x.arm == arm[key]].groupby("n")
            assert (gg.seed.nunique() == 8).all() and len(gg) == 5, (ds, key)
            res = {n: q(v.excess.values) for n, v in gg}
            curve(ax, res, key)
            print(f"  {name}, {STY[key][0]}: {medians({key: res})[key]}")
        ax.axhline(float(x[x.arm == "lmmse"].groupby("n").excess.median().median()), color=LIN, lw=0.9,
                   ls=(0, (4, 2)), zorder=2)
        logy(ax)
        logx(ax, [1e2, 1e3, 1e4], [r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_xlim(22, 12000)
        ax.set_ylabel(r"DSM loss $-$ Bayes loss")
        ax.set_title(f"({'ab'[j]}) {name}", loc="left", pad=3)
    real = e118_real(ctx)
    for j, (ds, name, xt, xl, yl) in enumerate((("hairpin", "DNA hairpin", [16, 64, 256], (12, 340), (0.235, 0.355)),
                                                ("calcium", "calcium imaging", [16, 64, 256], (12, 680), (0.125, 0.23)))):
        ax = fig.add_subplot(gs[1, j])
        for key in ("mlp", "tfm", "cnn", "nk"):
            curve(ax, real[ds][key], key, band=(ds == "hairpin"))
        print(f"  {name}: {medians(real[ds])}")
        logx(ax, xt)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel("DSM loss")
        ax.set_title(f"({'cd'[j]}) {name}", loc="left", pad=3)
    for ax in fig.axes:
        ax.set_xlabel(r"training sequences $n$")
    lax = fig.add_subplot(gs[0, 2])
    lax.axis("off")
    lax.legend(handles=[handle(k) for k in ("nk", "mix", "cnn", "tfm", "mlp")] + [lin_handle()], loc="center left",
               frameon=False, handlelength=2.2, borderaxespad=0)
    ctx.save(fig, "fig_d128")
