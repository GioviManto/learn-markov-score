"""Error bars on every chart of draft.tex (20 Dec 2026), after the 16 Dec call ("the true science involves the error
bar", Marc Mézard), and memorization as in Garnier-Brun et al. (2026), App. B.4 and Fig. 1c (Jérôme Garnier-Brun's email
of 15 Dec).

    MSD_NSYM=n MSD_TIME=t/T PYTHONPATH=$PWD/src python tools/paper_figs/make_paper_figures.py \
        --layout twocol --font times fig_nonmarkov_fgn_v2

One convention everywhere: the line is the median over seeds and the band the interquartile range over seeds (the
middle half). Calcium imaging is first averaged over its ten recordings, then the median and quartiles are taken over
the seeds. Bands of the data (a bootstrap of held-out sequences) are grey with a dashed black line, so they never look
like a model's band. The builders of figs_v5/figs_v6/figs_v6_gen are left as they are, so the figures now in Overleaf
still rebuild byte for byte; each figure here has a new name.

    fig_summary_v10          Fig. 1   v9 with seed bands in (c) and (d)
    fig_results_all_v2       Fig. 4   calcium imaging gets its seed band
    fig_nonmarkov_fgn_v2     Fig. 5   fGn with seed bands, H grid refined near 1/2 (E127)
    fig_kernels_v9           App.     kernel shapes: median over 16 seeds, band over seeds
    fig_clean_vs_em_v2       App.     clean ML against EM, seed bands
    fig_wall_v2              App.     DSM loss against wall-clock time, seed bands (E94, 16 seeds)
    fig_other_real_v2        App.     calcium imaging gets its seed band
    fig_d128_v2              App.     calcium imaging gets its seed band
    fig_generation_v2        App.     correlation at distance r: models over every seed (E126)
    fig_memorization_v7      App.     train/test loss and the nearest-neighbour divergence over training (E117, E120)

The nearest-training distance distributions (Garnier-Brun et al.'s Fig. 1c) are figs_v6_gen.fig_nn_distributions: the
4 seeds pooled, no band (per-seed densities are spikes wherever one seed's windows all sit at one distance).

Frozen outputs only, except outputs/E127_dsm (written by tools/core/read_e127.py from frozen hpc_E127_*). Every figure
prints the numbers it draws.
"""
from __future__ import annotations

import contextlib
import glob

import figs_v5 as v5
import figs_v6 as v6
import figs_v6_gen as g6
import numpy as np
import pandas as pd
from figs_v6 import BIG, CAT, DS5, INK, LIN, NK, STY, boxed, lin_handle, logx, logy, q
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, NullLocator

NAMES = ("fig_summary_v10", "fig_results_all_v2", "fig_nonmarkov_fgn_v2", "fig_kernels_v9", "fig_clean_vs_em_v2",
         "fig_wall_v2", "fig_other_real_v2", "fig_d128_v2", "fig_generation_v2", "fig_memorization_v7",
         "fig_kernel_vs_data", "fig_other_laplace_v2", "fig_length_dsm_v2", "fig_nn_distributions_v2")
GREY = g6.GREY
DASH = (0, (4, 2))


# ------------------------------------------------------------------------------------------------ helpers
def fit_width(fig, width: float, pad: float = 0.02) -> None:
    """Pull every axes towards the left edge until the tight bounding box (what savefig writes, plus its pad) is no
    wider than `width` inches: legends anchored outside the axes (d128, generation) otherwise overflow the text block
    once their labels say (EM) and (ML)."""
    for _ in range(6):
        fig.draw_without_rendering()
        bb = fig.get_tightbbox()
        over = bb.width + 2 * pad - (width - 0.01)
        if over <= 0.002:
            return
        s = 1.0 - over / fig.get_figwidth()
        for ax in fig.axes:
            p = ax.get_position()
            ax.set_position([p.x0 * s, p.y0, p.width * s, p.height])
    raise AssertionError(f"figure still {over:.3f} in too wide")


class _Renamed:
    """ctx with save() writing under another name: lets a v6 builder draw a new figure without being copied."""

    def __init__(self, ctx, name: str):
        self._ctx, self._name = ctx, name

    def __getattr__(self, k):
        return getattr(self._ctx, k)

    def save(self, fig, _old: str) -> None:
        fit_width(fig, self._ctx.W["full"])
        self._ctx.save(fig, self._name)


@contextlib.contextmanager
def _patched(module, **subs):
    """Swap module-level names for the length of the block (the v6 builders look their data helpers up at call time)."""
    old = {k: getattr(module, k) for k in subs}
    for k, v in subs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def iqr_rows(M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median and quartiles over the rows (seeds) of M, ignoring NaN."""
    M = np.asarray(M, float)
    return np.nanmedian(M, 0), np.nanquantile(M, 0.25, 0), np.nanquantile(M, 0.75, 0)


def band(ax, x, lo, hi, col, alpha: float = 0.16, z: int = 1) -> None:
    ax.fill_between(x, lo, hi, color=col, alpha=alpha, lw=0, zorder=z)


# ------------------------------------------------------------------------------------------------ EM against ML
# The neural kernel appears fitted two ways: by EM from noisy sequences ("neural kernel (EM)", filled marker, solid
# line) and by maximum likelihood on clean sequences ("neural kernel (ML)", open marker, dashed line). Inside em_ml(),
# STY["nk"] carries the EM label and STY["nk_ml"] the ML style, and v6's curve/handle draw nk_ml dashed.
ML_LS = (0, (3, 1.5))
EM_LAB, ML_LAB = "neural kernel (EM)", "neural kernel (ML)"


def curve_ml(ax, res: dict, key: str, band: bool = True) -> None:
    """figs_v6.curve, with the ML kernel (key nk_ml) dashed."""
    _, col, m, ms, op = STY[key]
    xs = sorted(res)
    med = np.array([res[x][0] for x in xs])
    lo, hi = np.array([res[x][1] for x in xs]), np.array([res[x][2] for x in xs])
    xs = np.array(xs, float)
    if band:
        ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
    ax.plot(xs, med, color=col, lw=0.9, ls=ML_LS if key == "nk_ml" else "-", marker=m, ms=ms,
            mfc="white" if op else col, mec=col, mew=0.8, zorder=3)


def handle_ml(key: str) -> Line2D:
    lab, col, m, ms, op = STY[key]
    return Line2D([], [], color=col, marker=m, ms=ms, lw=0.9, ls=ML_LS if key == "nk_ml" else "-",
                  mfc="white" if op else col, mec=col, mew=0.8, label=lab)


@contextlib.contextmanager
def em_ml():
    old = dict(STY)
    STY["nk"] = (EM_LAB, *old["nk"][1:])
    STY["nk_ml"] = (ML_LAB, NK, "o", 3.6, True)
    try:
        with _patched(v6, curve=curve_ml, handle=handle_ml):
            yield
    finally:
        STY.clear()
        STY.update(old)


def as_ml(res: dict) -> dict:
    """A result dict whose neural kernel was fitted by ML (alanine): key nk becomes nk_ml."""
    return {("nk_ml" if k == "nk" else k): v for k, v in res.items()}


# ------------------------------------------------------------------------------------------------ E130
# E130 (registry E130.json) reruns (i) E93's 13 stalled clean-data fits with the optimizer fix of 2 Nov and (ii) the
# kernel's generated sequences with the first site drawn from N(0, 1), the law EM and the score use. Its decision rule:
# once tools/core/read_e130.py passes its gates, the figures below take the kernel's rows from E130. Until then False.
E130 = True    # read_e130.py: every gate passes (21 Dec 2026)


def e93_d32_rows(ctx) -> pd.DataFrame:
    """E93's d = 32 rows; with E130, the kernel_clean rows are E130's."""
    _, d = v5._e93_d32(ctx)
    if not E130:
        return d
    new = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E130/clean_{ds}.csv") for ds in ("laplace", "field")])
    new = new[(new.arm == "kernel_clean") & (new.d == 32) & (new.failed == 0)]
    return pd.concat([d[d.arm != "kernel_clean"], new[[c for c in d.columns if c in new.columns]]], ignore_index=True)


def e120_dyn_rows(ctx) -> pd.DataFrame:
    """E120's every-checkpoint rows; with E130, the kernel's rows are E130's (N(0, 1) at the first site)."""
    Y = g6._e120_dyn(ctx)
    if not E130:
        return Y
    new = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E130/mem_{ds}.csv", low_memory=False)
                     for ds in ("laplace", "hairpin")], ignore_index=True)
    return pd.concat([Y[Y.arm != "kernel"], new], ignore_index=True)


# ------------------------------------------------------------------------------------------------ calcium, seed bands
def calcium_seeds(arms: dict | None = None) -> tuple[dict, float]:
    """E96: per seed, the mean over the ten recordings; then the median and quartiles over the 4 seeds."""
    import read_e96 as r96
    k, n, ref = r96.load()
    t = r96.table(k, n)
    arms = arms or {"nk": "energy", "mlp": "mlp", "cnn": "window", "tfm": "transformer"}
    sizes = sorted({key[2] for key in t.value.index})
    res = {}
    for key, a in arms.items():
        res[key] = {}
        for s in sizes:
            per_seed = [np.mean([t.value.get((ds, sd, s, a), np.nan) for ds in r96.DATASETS]) for sd in r96.SEEDS]
            assert np.all(np.isfinite(per_seed)), (a, s)
            res[key][s] = q(per_seed)
    r = ref[(ref.level == -1) & (ref.arm == "lmmse")]
    return res, float(r.groupby("dataset").value.mean().mean())


@boxed
def fig_results_all_v2(ctx) -> None:
    """Fig. 4 (figs_v6.fig_results_all) with a seed band on calcium imaging, and the alanine kernel, fitted by ML on
    clean sequences, drawn and labelled as such."""
    plt = ctx.plt
    with em_ml():
        syn = v6.synthetic(ctx)
        hp, hp_lin = v6.hairpin()
        ca, ca_lin = calcium_seeds()
        al, al_lin = v6.alanine()
        al = as_ml(al)
        fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"], 3.55), gridspec_kw={"wspace": 0.42, "hspace": 0.62})
        order = ("mlp", "tfm", "cnn", "mix", "nk", "nk_ml")
        panels = [(axs[0, 0], syn["laplace"], "(a) Laplace chain", True, None),
                  (axs[0, 1], syn["field"], "(b) Allen–Cahn field", True, None),
                  (axs[1, 0], (hp, hp_lin), "(c) DNA hairpin", False, (0.245, 0.34)),
                  (axs[1, 1], (ca, ca_lin), "(d) calcium imaging", False, (0.14, 0.20)),
                  (axs[1, 2], (al, al_lin), "(e) alanine dipeptide", False, (0.25, 0.35))]
        for ax, (res, lin), title, ly, ylim in panels:
            for key in order:
                if key in res:
                    curve_ml(ax, res[key], key)
            ax.axhline(lin, color=LIN, lw=0.9, ls=DASH, zorder=2)
            if ly:
                logy(ax)
            else:
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_title(title, loc="left", pad=3)
            if ylim:
                ax.set_ylim(*ylim)
            print(f"  {title}: linear {lin:.5f}, medians {v6.medians(res)}")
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
        axs[0, 2].legend(handles=[handle_ml(k) for k in ("nk", "nk_ml", "mix", "cnn", "tfm", "mlp")] + [lin_handle()],
                         loc="center left", frameon=False, handlelength=2.2, borderaxespad=0)
        ctx.save(fig, "fig_results_all_v2")


@boxed
def fig_other_real_v2(ctx) -> None:
    """figs_v6.fig_other_real with a seed band on calcium imaging and the alanine kernel marked as fitted by ML."""
    import read_e115 as r115
    plt = ctx.plt
    with em_ml():
        hp, hp_lin = v6.hairpin({"nk": "energy", "bigru": "bigru"})
        ch = r115.choose(r115.real_cells(r115._read("hpc_E115_hairpin/hairpin.csv")))
        assert all(len(v) == 8 for _, v in ch.groupby("n").test)
        hp["mdn"] = {int(n): q(v.test.values) for n, v in ch.groupby("n")}
        ca, ca_lin = calcium_seeds({"nk": "energy", "bigru": "bigru"})
        al, al_lin = v6.alanine({"nk": "ours", "tfm_abs": "tfm_abs", "unet": "unet"})
        al = as_ml(al)
        fig, axs = plt.subplots(1, 3, figsize=(ctx.W["full"], 2.25), gridspec_kw={"wspace": 0.38})
        panels = [(axs[0], hp, hp_lin, "(a) DNA hairpin", ("bigru", "mdn", "nk"), (0.245, 0.29), [16, 64, 256], (12, 340)),
                  (axs[1], ca, ca_lin, "(b) calcium imaging", ("bigru", "nk"), (0.14, 0.185), [16, 64, 256], (12, 680)),
                  (axs[2], al, al_lin, "(c) alanine dipeptide", ("unet", "tfm_abs", "nk_ml"), (0.25, 0.56),
                   [16, 256, 4096], None)]
        for ax, r_, lin, title, order, ylim, xt, xl in panels:
            for key in order:
                curve_ml(ax, r_[key], key)
            ax.axhline(lin, color=LIN, lw=0.9, ls=DASH, zorder=2)
            logx(ax, xt)
            if xl:
                ax.set_xlim(*xl)
            ax.set_ylim(*ylim)
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_title(title, loc="left", pad=3)
            ax.set_xlabel(r"training sequences $n$")
            print(f"  {title}: linear {lin:.5f}, medians {v6.medians({k: r_[k] for k in order})}")
        axs[0].set_ylabel("DSM loss")
        hd = [handle_ml(k) for k in ("nk", "nk_ml", "bigru", "mdn", "tfm_abs", "unet")] + [lin_handle()]
        fig.legend(handles=hd, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97),
                   handlelength=1.8, columnspacing=1.0, fontsize=8)
        ctx.save(fig, "fig_other_real_v2")


@boxed
def fig_other_laplace_v2(ctx) -> None:
    """figs_v6.fig_other_laplace with the kernel labelled as what it is: fitted by ML on the clean chains (E87)."""
    plt = ctx.plt
    d = pd.read_csv(ctx.REPO / "outputs" / "E89" / "dsm.csv")
    d = d[(d.source == "E87") & (d.cell == "laplace")]

    def res(arm):
        gg = d[d.arm == arm].groupby("n_chains")
        assert (gg.seed.nunique() == 8).all(), arm
        return {n: q(v.excess.values) for n, v in gg}

    with em_ml():
        kern = res("energy_clean")
        nets = (("mlp", "mlp", "global MLP"), ("cnn", "window", "window CNN"), ("tfm", "transformer", "transformer"),
                ("tcn", "tcn", "TCN"), ("bigru", "bigru", "BiGRU"), ("unet", "unet", "U-Net"))
        fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"] * 0.82, 3.7), sharex=True, sharey=True,
                                gridspec_kw={"wspace": 0.12, "hspace": 0.32})
        print(f"  neural kernel (ML): {v6.medians({'nk': kern})['nk']}")
        for ax, (key, arm, name), lab in zip(axs.flat, nets, "abcdef"):
            r = res(arm)
            curve_ml(ax, kern, "nk_ml")
            curve_ml(ax, r, key)
            logx(ax, [32, 128, 512, 2048], ["32", "128", "512", "2048"])
            logy(ax)
            ax.set_title(f"({lab}) {name}", loc="left", pad=3)
            print(f"  {name}: {v6.medians({key: r})[key]}")
        for ax in axs[1]:
            ax.set_xlabel(r"training sequences $n$")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"DSM loss $-$ Bayes loss")
        hd = [handle_ml("nk_ml")] + [handle_ml(k) for k, _, _ in nets]
        fig.legend(handles=hd, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.955),
                   handlelength=1.8, columnspacing=0.9, fontsize=7.8)
        ctx.save(fig, "fig_other_laplace_v2")


@boxed
def fig_length_dsm_v2(ctx) -> None:
    """figs_v6.fig_length_dsm with the alanine kernel (fitted by ML on clean sequences) marked as such."""
    plt = ctx.plt
    E110, E119 = v6.e110(ctx), v6.e119(ctx)
    src_ = {"nk": (E110, "kernel"), "cnn": (E110, "window"), "tfm": (E119, "tfm_slide"), "mlp": (E119, "mlp_slide")}
    with em_ml():
        fig, axs = plt.subplots(2, 3, figsize=(ctx.W["full"], 3.55), gridspec_kw={"wspace": 0.42, "hspace": 0.62})
        where = {"laplace": axs[0, 0], "field": axs[0, 1], "hairpin": axs[1, 0], "calcium": axs[1, 1],
                 "alanine": axs[1, 2]}
        for j, (ds, name) in enumerate(DS5):
            ax, n, syn = where[ds], BIG[ds], ds in ("laplace", "field")
            for key in ("mlp", "tfm", "cnn", "nk"):
                src, a = src_[key]
                den = src[(src.dataset == ds) & (src.n == n) & (src.kind == "dsm") & (src.arm == a)]
                if len(den) == 0:
                    continue
                gg = den.groupby("L")
                assert (gg.seed.nunique() == (4 if ds in ("calcium", "alanine") else 8)).all(), (ds, key)
                assert (gg.size() == gg.seed.nunique()).all(), (ds, key)          # one row per seed
                res = {L: q(v["excess" if syn else "dsm"].values) for L, v in gg}
                k_ = "nk_ml" if (key == "nk" and ds == "alanine") else key
                curve_ml(ax, res, k_)
                print(f"  {name}, {STY[k_][0]}: {v6.medians({k_: res})[k_]}")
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
        axs[0, 2].legend(handles=[handle_ml(k) for k in ("nk", "nk_ml", "cnn", "tfm", "mlp")], loc="center left",
                         frameon=False, handlelength=2.2, borderaxespad=0)
        ctx.save(fig, "fig_length_dsm_v2")


def e118_real_seeds(ctx) -> dict:
    """e118_real with calcium as per-seed means over the ten recordings, then median and quartiles over 4 seeds."""
    out = v6.e118_real(ctx)
    c = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E118_calcium_{x}/calcium.csv", low_memory=False) for x in "ab"],
                  ignore_index=True)
    t = c[(c.train_d == 128) & (c.test_d == 128) & (c["mode"] == "direct") & (c.failed.fillna(0) == 0)]
    arm = {"nk": "kernel", "cnn": "window", "tfm": "transformer", "mlp": "mlp"}
    res = {}
    for key, a in arm.items():
        x = t[t.arm == a]
        per = x.groupby(["n", "seed"]).dsm.mean()            # mean over the ten recordings, per seed
        assert (x.groupby(["n", "seed"]).k.nunique() == 10).all()
        res[key] = {int(n): q(v.values) for n, v in per.groupby(level="n")}
    out["calcium"] = res
    return out


@boxed
def fig_d128_v2(ctx) -> None:
    """fig_d128 with a seed band on calcium imaging as well (fig_d128 draws calcium without one)."""
    real = e118_real_seeds(ctx)

    def curve_all(ax, res, key, band=True):     # fig_d128 passes band=False for calcium
        curve_ml(ax, res, key, band=True)
    with em_ml(), _patched(v6, e118_real=lambda _ctx: real, curve=curve_all):
        v6.fig_d128.__wrapped__(_Renamed(ctx, "fig_d128_v2"))


# ------------------------------------------------------------------------------------------------ Fig. 5, fGn
FGN_ARMS = (("first", "first-order mixture (EM)", "o", CAT[0], 3.6), ("pair", "second-order mixture (EM)", "s", "#0f3f80", 3.2),
            ("window", "window CNN", "^", STY["cnn"][1], 3.6), ("mlp", "global MLP", "D", STY["mlp"][1], 3.0),
            ("transformer", "transformer", "<", STY["tfm"][1], 3.6))


def fgn_rows(ctx) -> pd.DataFrame:
    """E83 (via E89), E108 and E127 at n = 2048: one row per (H, arm, seed), the excess DSM loss."""
    d = v5._dsm(ctx)
    d = d[(d.source == "E83") & (d.n_chains == 2048)]
    e108 = pd.read_csv(ctx.REPO / "outputs/E108_dsm/dsm.csv")
    e127 = pd.read_csv(ctx.REPO / "outputs/E127_dsm/dsm.csv")
    t = pd.concat([d, e108[e108.n_chains == 2048], e127[e127.n_chains == 2048]], ignore_index=True)
    t = t.assign(H=t.family.astype(float))
    t = t.drop_duplicates(["source", "H", "arm", "seed"], keep="last")   # as fig_nonmarkov_fgn_dsm
    assert not t.duplicated(["H", "arm", "seed"]).any(), "two sources for one (H, arm, seed)"
    return t


@boxed
def fig_nonmarkov_fgn_v2(ctx) -> None:
    """Fig. 5: fractional Gaussian noise, DSM loss above the Bayes loss against H at n = 2048, medians and quartiles over
    8 seeds; H = 0.35, 0.4, 0.45, 0.55, 0.65 from E127, the rest from E83 (transformer: E108). Dotted: H = 1/2."""
    plt = ctx.plt
    t = fgn_rows(ctx)
    fig, ax = plt.subplots(figsize=(ctx.W["one"], 2.45))
    ax.axvline(0.5, color="0.8", lw=0.8, ls=":", zorder=0)
    for arm, lab, m, col, ms in FGN_ARMS:
        g = t[t.arm == arm].groupby("H").excess
        assert (g.size() == 8).all(), (arm, g.size().to_dict())
        hs = np.array(sorted(g.groups), float)
        band(ax, hs, g.quantile(0.25).values, g.quantile(0.75).values, col)
        ax.plot(hs, g.median().values, color=col, lw=0.9, marker=m, ms=ms, zorder=3)
        print(f"  {lab}: " + ", ".join(f"H={h:g} {v:.2e}" for h, v in g.median().items()))
    logy(ax)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.xaxis.set_minor_locator(FixedLocator([0.35, 0.45, 0.55, 0.65, 0.75, 0.85]))
    ax.set_xlim(0.27, 0.93)
    ax.set_xlabel(r"Hurst index $H$")
    ax.set_ylabel(r"DSM loss $-$ Bayes loss")
    hd = [Line2D([], [], color=col, marker=m, lw=0.9, ms=ms, label=lab) for _, lab, m, col, ms in FGN_ARMS]
    ax.legend(handles=hd, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.8,
              handlelength=1.8, columnspacing=1.0, borderaxespad=0.2)
    ctx.save(fig, "fig_nonmarkov_fgn_v2")


# ------------------------------------------------------------------------------------------------ kernel shapes
def fig_kernels_v9(ctx) -> None:
    """fig_kernels_v8 over all 16 seeds: K(eps | a = 0) at n = 128, 512, 2048, the median over seeds of log K and its
    interquartile range, for the mixture and the MDN (E113) and the Fourier and neural kernels (E56). Base style."""
    import sys
    if str(ctx.REPO / "tools" / "core") not in sys.path:
        sys.path.append(str(ctx.REPO / "tools" / "core"))
    import fig_ch07 as c7
    import read_e113 as r113
    plt, fs, ink = ctx.plt, ctx.fs, ctx.INK
    dens = r113._cat("hpc_E56_s*/densities.csv")
    b = c7.laplace_scale(0.85)
    eps = np.linspace(-2.6, 2.6, 261)
    sizes, cols = (128, 512, 2048), (fs.BLUE_RAMP[1], fs.BLUE_RAMP[3], fs.BLUE_RAMP[4])
    fam = (("em_bp", "mixture, $C=8$"), ("fourier", "Fourier"), ("mdn", "MDN"), ("energy", "neural kernel"))
    seeds = sorted(dens[dens.arm == "energy"].seed.unique())
    assert len(seeds) == 16, seeds

    def logk(arm, n, seed):
        if arm in ("em_bp", "mdn"):
            z = np.load(ctx.REPO / "outputs" / "hpc_E113" / "kernels" / f"{seed}_{n}_{arm}.npz")
            j = int(np.argmin(np.abs(z["slice_a"])))
            return np.interp(eps, z["grid"], z["log_k_slices"][j])
        dd = dens[(dens.arm == arm) & (dens.n_chains == n) & (dens.seed == seed)]
        dd = dd[dd.what == "log_phi"] if arm == "fourier" else dd[(dd.what == "log_K") & (dd.a.abs() < 1e-9)]
        dd = dd.sort_values("x")
        return np.interp(eps, dd.x.values, dd.value.values)

    fig = plt.figure(figsize=(ctx.W["full"] - 0.78, 1.75))
    gsp = fig.add_gridspec(1, 4, wspace=0.1, left=0.055, right=0.99, top=0.78, bottom=0.22)
    axes = [fig.add_subplot(gsp[0])]
    axes += [fig.add_subplot(gsp[i], sharey=axes[0]) for i in (1, 2, 3)]
    for ax, (arm, label) in zip(axes, fam):
        for n, c in zip(sizes, cols):
            M = np.array([logk(arm, n, s) for s in seeds])
            med, lo, hi = iqr_rows(M)
            ax.fill_between(eps, np.exp(lo), np.exp(hi), color=c, alpha=0.25, lw=0)
            ax.semilogy(eps, np.exp(med), color=c, lw=1.0)
            k0 = np.argmin(np.abs(eps))
            print(f"  {label}, n={n}: K(0|0) median {np.exp(med[k0]):.3f} [{np.exp(lo[k0]):.3f}, {np.exp(hi[k0]):.3f}], "
                  f"K(2|0) {np.exp(med[-31]):.2e} [{np.exp(lo[-31]):.2e}, {np.exp(hi[-31]):.2e}] ({len(seeds)} seeds)")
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
    ctx.save(fig, "fig_kernels_v9")


# ------------------------------------------------------------------------------------------------ clean ML against EM
@boxed
def fig_clean_vs_em_v2(ctx) -> None:
    """The neural kernel by EM from noisy sequences against the same kernel fitted on clean sequences (E93, d = 32,
    8 seeds), both chains, the linear denoiser dashed; medians and quartiles over seeds."""
    plt = ctx.plt
    d = e93_d32_rows(ctx)
    fig, axs = plt.subplots(1, 2, figsize=(ctx.W["full"] * 0.78, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    arms = (("kernel_em", EM_LAB, "-", False), ("kernel_clean", ML_LAB, ML_LS, True))
    for ax, (ds, title) in zip(axs, (("laplace", "(a) Laplace chain"), ("field", "(b) Allen–Cahn field"))):
        e = d[d.dataset == ds]
        for arm, lab, ls, op in arms:
            g = e[e.arm == arm].groupby("n").excess
            assert (g.size() == 8).all(), (ds, arm)
            ns = np.array(sorted(g.groups), float)
            band(ax, ns, g.quantile(0.25).values, g.quantile(0.75).values, NK)
            ax.plot(ns, g.median().values, color=NK, lw=0.9, ls=ls, marker="o", ms=3.6, mfc="white" if op else NK,
                    mec=NK, mew=0.8, zorder=3)
            print(f"  {title}, {lab}: " + ", ".join(f"{int(n)}: {v:.2e}" for n, v in g.median().items()))
        ax.axhline(float(e[e.arm == "lmmse"].groupby("n").excess.median().median()), color=LIN, lw=0.9, ls=DASH)
        r = e[e.arm == "kernel_em"].groupby("n").excess.median() / e[e.arm == "kernel_clean"].groupby("n").excess.median()
        print(f"  {title}: EM / ML " + ", ".join(f"{int(n)}: {v:.1f}" for n, v in r.items()))
        lo = float(e[(e.arm == "kernel_clean") & (e.n == 2048)].excess.median())
        hi = float(e[(e.arm == "kernel_em") & (e.n == 2048)].excess.median())
        ax.annotate("", xy=(2048 * 1.4, hi), xytext=(2048 * 1.4, lo),        # the gap at n = 2048
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0))
        print(f"  {title}: arrow at n = 2048 from {lo:.2e} (ML) to {hi:.2e} (EM), a factor {hi / lo:.1f}")
        logx(ax, [1e2, 1e3, 1e4], [r"$10^2$", r"$10^3$", r"$10^4$"])
        logy(ax)
        ax.set_xlim(22, 48000)
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel(r"training sequences $n$")
    axs[0].set_ylabel(r"DSM loss $-$ Bayes loss")
    hd = [Line2D([], [], color=NK, lw=0.9, ls=ls, marker="o", ms=3.6, mfc="white" if op else NK, mec=NK, label=lab)
          for _, lab, ls, op in arms] + [lin_handle()]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.97), fontsize=7.8,
               handlelength=2.0, columnspacing=1.0)
    ctx.save(fig, "fig_clean_vs_em_v2")


# ------------------------------------------------------------------------------------------------ wall-clock
WALL_ARMS = (("mixture_em", "mix", "mixture (EM)", "s", False), ("energy_em", "nk", EM_LAB, "o", False),
             ("energy_clean", "nk", ML_LAB, "o", True), ("mlp", "mlp", "global MLP", "D", False),
             ("window", "cnn", "window CNN", "^", False), ("transformer", "tfm", "transformer", "<", False))


def _e94_ladder_seeds(d, arm: str, ladder) -> np.ndarray:
    """figs_v5._e94_ladder before the median: one row per seed (a fit that stopped early carries its last value)."""
    rows = []
    for _, g in d[d.arm == arm].groupby("seed"):
        g = g.sort_values("checkpoint")
        rows.append([g[g.checkpoint <= c].excess.iloc[-1] if (g.checkpoint <= c).any() else np.nan for c in ladder])
    return np.array(rows, float)


@boxed
def fig_wall_v2(ctx) -> None:
    """DSM loss above the Bayes loss against wall-clock seconds (E94, Laplace chain, n = 2048, 16 seeds; seconds per
    update and setup from E63), medians and quartiles over seeds."""
    plt = ctx.plt
    d = v5._e94(ctx)
    tm = pd.read_csv(ctx.REPO / "outputs" / "hpc_E63" / "timing.csv")
    upd = tm[(tm.what == "update") & (tm.n_chains == 2048)].set_index("arm").seconds
    setup = tm[(tm.what == "setup") & (tm.n_chains == 2048)].set_index("arm").seconds
    spec = {a[0]: a for a in v5.E94_ARMS}
    fig, ax = plt.subplots(figsize=(ctx.W["one"], 2.5))
    hd = []
    for arm, ck, lab, m, op in WALL_ARMS:
        ladder, tarm = spec[arm][6], spec[arm][8]
        M = _e94_ladder_seeds(d, arm, ladder)
        med, lo, hi = iqr_rows(M)
        x = np.array(ladder, float) * upd[tarm] + float(setup.get(tarm, 0.0))
        col = STY[ck][1]
        band(ax, x, lo, hi, col)
        ls = (0, (3, 1.5)) if op else "-"
        ax.plot(x, med, color=col, lw=0.9, ls=ls, marker=m, ms=3.2, mfc="white" if op else col, mec=col, mew=0.8,
                zorder=3)
        hd.append(Line2D([], [], color=col, lw=0.9, ls=ls, marker=m, ms=3.2, mfc="white" if op else col, mec=col, label=lab))
        print(f"  {lab}: {len(M)} seeds, x {x[0]:.3g}..{x[-1]:.3g} s, median {med[0]:.2e} -> min {np.nanmin(med):.2e}, "
              f"last {med[-1]:.2e} [{lo[-1]:.2e}, {hi[-1]:.2e}]")
    logx(ax)
    logy(ax)
    ax.set_ylim(8e-6, 0.12)
    ax.set_xlabel("wall-clock seconds")
    ax.set_ylabel(r"DSM loss $-$ Bayes loss")
    ax.legend(handles=hd, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.5,
              handlelength=2.0, columnspacing=1.0, borderaxespad=0.2)
    ctx.save(fig, "fig_wall_v2")


# ------------------------------------------------------------------------------------------------ Fig. 1
def _summary_cd_bands(ctx, C, axd, axs) -> None:
    """figs_v5._summary_cd with the interquartile range over seeds shaded in (c) (E93 field, 8 seeds) and (d) (E94
    Laplace, 16 seeds)."""
    _, d = v5._e93_d32(ctx)
    f = d[d.dataset == "field"]
    bayes = float(f.groupby("seed").bayes.first().median())
    lin = float(f[f.arm == "lmmse"].groupby("n").excess.median().median())
    series = (("mlp", "global MLP", "o", C["mlp"]), ("transformer", "transformer", "<", v5.GREYS[0]),
              ("window", "window CNN", "^", C["cnn"]), ("kernel_em", "neural kernel (EM)", "p", C["nk"]))
    axd.axhline(bayes, color=C["ink"], lw=0.9, ls="-")
    axd.axhline(bayes + lin, color=C["ink"], lw=0.9, ls="--")
    for arm, lab, m, col in series:
        g = f[f.arm == arm].groupby("n").excess
        print(f"  (c) {lab}: seeds per n {g.size().to_dict()}")
        ns = np.array(sorted(g.groups), float)
        axd.fill_between(ns, bayes + g.quantile(0.25).values, bayes + g.quantile(0.75).values, color=col, alpha=0.18, lw=0)
        axd.semilogx(ns, bayes + g.median().values, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col, mec=col)
        print(f"  (c) {lab}: " + ", ".join(f"{int(n)}: {v:.4f}" for n, v in g.median().items()))
    v5.v2._log2_n(ctx, axd, [32, 512, 8192])
    axd.set_xlim(22, 48000)
    axd.set_ylim(bayes - 0.0025, bayes + 0.0305)
    ticks = [v for v in (0.26, 0.27, 0.28, 0.29, 0.30) if bayes - 0.0025 < v < bayes + 0.0305]
    axd.set_yticks(ticks); axd.set_yticklabels([f"{v:g}" for v in ticks])
    axd.set_xlabel(rf"training sequences ${ctx.NSYM}$", labelpad=1)
    axd.set_ylabel("DSM loss", labelpad=1)
    axd.text(40000, bayes - 0.0004, "Bayes", fontsize=7, va="top", ha="right")
    axd.text(24, bayes + lin + 0.0006, "linear", fontsize=6.5, va="bottom", ha="left")
    axd.set_title(r"(c) Allen–Cahn, $\Theta=0.3$", loc="left", fontsize=9)
    hd = [Line2D([], [], color=col, marker=m, ls="-", lw=1.0, ms=3.6, mfc=col, mec=col, label=lab)
          for _, lab, m, col in series]
    axd.legend(handles=hd, loc="center right", frameon=False, fontsize=6.5, handlelength=1.8, borderaxespad=0.2,
               labelspacing=0.2, bbox_to_anchor=(1.0, 0.56))

    d94 = v5._e94(ctx)
    by_arm = {a_[0]: a_ for a_ in v5.E94_ARMS}
    for arm, lab, m, ck in v5.V6_ARMS:
        ladder, scale = by_arm[arm][6], by_arm[arm][7]
        col = v5.GREYS[0] if ck is None else C[ck]
        med, lo, hi = iqr_rows(_e94_ladder_seeds(d94, arm, ladder))
        x = np.array(ladder, float) * scale
        axs.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        axs.loglog(x, med, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col, mec=col)
        print(f"  (d) {lab}: last {med[-1]:.2e} [{lo[-1]:.2e}, {hi[-1]:.2e}]")
    axs.set_ylim(1e-4, 0.12)
    v5.pow10_y(axs, -4, -1)
    axs.set_xlim(60, 5e4)
    axs.set_xlabel("parameter updates", labelpad=1)
    axs.set_ylabel(r"DSM loss $-$ Bayes", labelpad=1)
    axs.set_title(rf"(d) Laplace chain, ${ctx.NSYM}=2048$", loc="left", fontsize=9)


def fig_summary_v10(ctx) -> None:
    """Fig. 1 = fig_summary_v9 with the seed bands of _summary_cd_bands."""
    with _patched(v5, _summary_cd=_summary_cd_bands):
        v5.fig_summary_v9(_Renamed(ctx, "fig_summary_v10"))


# ------------------------------------------------------------------------------------------------ generation, E126
def e126_samples(ctx, ds: str, seed: int) -> dict:
    n = BIG[ds]
    f = glob.glob(str(ctx.REPO / f"outputs/hpc_E126/samples/{ds}_k*_s{seed}_n{n}.npz"))
    assert len(f) == 1, (ds, seed, f)
    z = np.load(f[0])
    keys = {"nk": "kernel", "cnn": "window", "tfm": "tfm_slide", "mlp": "mlp_slide"}
    out = {k: z[v] for k, v in keys.items() if v in z.files}
    out["data"] = z["reference"]
    if E130 and ds in ("laplace", "hairpin", "calcium"):    # the kernel started from N(0, 1), as in training
        f130 = glob.glob(str(ctx.REPO / f"outputs/hpc_E130/samples/{ds}_k*_s{seed}_n{n}.npz"))
        assert len(f130) == 1, (ds, seed, f130)
        z130 = np.load(f130[0])
        assert np.array_equal(z130["reference"], z["reference"]), (ds, seed)
        out["nk"] = z130["kernel"]
    return out


@boxed
def fig_generation_v2(ctx) -> None:
    """fig_generation with every seed (E126): (a) as before (seed 0); (b-f) each model's correlation at distance r,
    computed per seed on its 64 generated sequences of 512 sites (16 on alanine), median over seeds and interquartile
    range; grey, the middle 90% of a bootstrap of the held-out data (E126's seed-0 reference stretches)."""
    plt = ctx.plt
    LAGS = g6.LAGS
    fig = plt.figure(figsize=(ctx.W["full"], 5.0))
    top = fig.add_gridspec(1, 1, left=0.11, right=0.99, top=0.93, bottom=0.71)
    _traces_panel(ctx, fig.add_subplot(top[0]))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.99, top=0.6, bottom=0.07, wspace=0.32, hspace=0.6)
    axs = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    for ax, (j, (ds, name)) in zip(axs[:5], enumerate(DS5)):
        seeds = range(4 if ds in ("calcium", "alanine") else 8)
        S = [e126_samples(ctx, ds, s) for s in seeds]
        data = np.asarray(S[0]["data"], float)
        ref = g6.acf(data, LAGS)
        lo, hi = g6.data_band(data, LAGS)
        ax.fill_between(LAGS, lo, hi, color=GREY, lw=0, zorder=0)
        ax.plot(LAGS, ref, color=INK, lw=1.0, ls=DASH, zorder=5)
        print(f"  {name}: data at r = 1, 8, 32: {np.round(ref[[0, 3, 5]], 3).tolist()} ({len(data)} stretches)")
        for key in ("mlp", "tfm", "cnn", "nk"):
            if key not in S[0]:
                continue
            M = np.array([g6.acf(s[key], LAGS) for s in S])
            med, qlo, qhi = iqr_rows(M)
            _, col, m, ms, _ = STY[key]
            ml = key == "nk" and ds == "alanine"            # alanine's kernel: ML on clean sequences
            band(ax, LAGS, qlo, qhi, col, alpha=0.22, z=2)
            ax.plot(LAGS, med, color=col, lw=0.9, ls=ML_LS if ml else "-", marker=m, ms=ms - 0.4,
                    mfc="white" if ml else col, mec=col, zorder=3)
            print(f"    {STY[key][0]}: median {np.round(med[[0, 3, 5]], 3).tolist()}, quartiles "
                  f"{np.round(qlo[[0, 3, 5]], 3).tolist()}-{np.round(qhi[[0, 3, 5]], 3).tolist()} over {len(M)} seeds; "
                  f"median inside the data band at {int(np.sum((med >= lo) & (med <= hi)))}/7")
        logx(ax, [1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_xlim(0.8, 80)
        ax.axhline(0, color="0.75", lw=0.5, zorder=0)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(f"({'bcdef'[j]}) {name}", loc="left", pad=3)
        ax.set_xlabel(r"distance $r$ (sites)")
    for ax in (axs[0], axs[3]):
        ax.set_ylabel(r"correlation at distance $r$")
    axs[5].axis("off")
    hd = [(Patch(color=GREY, lw=0), Line2D([], [], color=INK, lw=1.0, ls=DASH))]
    with em_ml():
        keys = ("nk", "nk_ml", "cnn", "tfm", "mlp")
        hd += [(Patch(color=STY[k][1], alpha=0.22, lw=0), handle_ml(k)) for k in keys]
        labels = ["held-out data"] + [STY[k][0] for k in keys]
    axs[5].legend(hd, labels, loc="center left", frameon=False, handlelength=2.2, borderaxespad=0,
                  handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    fit_width(fig, ctx.W["full"])
    ctx.save(fig, "fig_generation_v2")


def _traces_panel(ctx, ax) -> None:
    """fig_generation's panel (a), unchanged: seed 0, the sequence with the median number of switches per model."""
    z = g6.samples(ctx, "hairpin")
    t = np.arange(g6.LG) * 0.4
    step = 7.0
    lo_t, hi_t = np.quantile(np.asarray(z["data"], float), [0.3, 0.7])

    def switches(x) -> int:
        state, k = None, 0
        for v in x:
            s_ = 0 if v < lo_t else (1 if v > hi_t else None)
            if s_ is not None:
                k += state is not None and s_ != state
                state = s_
        return k

    def typical(X):
        sw = np.array([switches(x) for x in np.asarray(X, float)])
        return np.asarray(X, float)[int(np.argsort(sw, kind="stable")[len(sw) // 2])]
    rows = [("data", z["data"], INK), (EM_LAB, z["nk"], NK), ("window CNN", z["cnn"], STY["cnn"][1]),
            ("transformer", z["tfm"], STY["tfm"][1])]
    for i, (lab, X, c) in enumerate(rows):
        ax.plot(t, typical(X) - i * step, color=c, lw=0.55)
        ax.text(-3, -i * step, lab, fontsize=8, ha="right", va="center")
    ax.set_xlim(0, t[-1]); ax.set_ylim(-3 * step - 3.5, 3.8)
    ax.set_yticks([]); ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", top=False)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("time (ms)", labelpad=1)
    ax.set_title(r"(a) DNA hairpin: held-out data and generated sequences of 512 steps", loc="left", pad=3)


# ------------------------------------------------------------------------------------------------ memorization
def _nn_div_row(ctx, fig, gs, letters: str) -> None:
    """The nearest-neighbour divergence at every checkpoint (E120, App. B.4 of Garnier-Brun et al.), medians and
    quartiles over 4 seeds, Laplace n = 32 (light) and hairpin n = 16 (dark), the selected checkpoint circled; grey, a
    perfect generator (fresh windows of the true Laplace chain), the middle 90% of its draws."""
    Y = e120_dyn_rows(ctx)
    fl = Y[Y.kind == "floor"].nn_kl.astype(float)
    flo, fhi = np.quantile(fl, [0.05, 0.95])
    print(f"  perfect generator (Laplace): median {fl.median():.3f}, middle 90% {flo:.3f}-{fhi:.3f} ({len(fl)} draws)")
    for i, (a, key, name) in enumerate(g6.MEM_ARMS):
        ax = fig.add_subplot(gs[i])
        ax.axhspan(flo, fhi, color=GREY, lw=0, zorder=0)
        col = STY[key][1]
        for ds, n, _, alpha in g6.MEM_CELLS:
            m = Y[(Y.kind == "mem") & (Y.dataset == ds) & (Y.n == n) & (Y.arm == a)]
            cnt = m.groupby("step").seed.nunique()
            m = m[m.step.isin(cnt[cnt == cnt.max()].index)]
            g = m.groupby("step").nn_kl
            med = g.median()
            band(ax, med.index, g.quantile(0.25).values, g.quantile(0.75).values, col, alpha=0.2 * alpha)
            ax.plot(med.index, med.values, color=col, alpha=alpha, lw=1.0, marker="o", ms=1.8, zorder=3)
            sel = m[m.which == "selected"]
            sx = float(sel.step.median())
            sy = float(np.interp(np.log(sx), np.log(med.index), med.values))
            ax.plot([sx], [sy], marker="o", ms=5.5, mfc="none", mec="0.2", mew=0.8, zorder=5)
            last = m[m.which == "last"]
            print(f"  {ds:7s} n={n:<3d} {name:13s} selected (step {sx:.0f}) {sel.nn_kl.median():.2f}; minimum "
                  f"{med.min():.2f} at {med.idxmin():.0f}; last {last.nn_kl.median():.2f} "
                  f"(seeds {sorted(np.round(last.nn_kl.values, 2))}); {int(cnt.max())} seeds")
        logx(ax)
        ax.set_yscale("log")
        ax.set_ylim(0.008, 10)
        ax.set_title(f"({letters[i]}) {name}", loc="left", pad=3)
        ax.set_xlabel("EM iterations" if a == "kernel" else "training steps", labelpad=1)
        if i == 0:
            ax.set_ylabel("NN divergence")


@boxed
def fig_memorization_v7(ctx) -> None:
    """(a-d) E117: train and test DSM loss over training on the hairpin (n = 16), medians and quartiles over 4 seeds,
    the selected checkpoint dotted; (e-h) E120: the nearest-neighbour divergence over training with seed bands."""
    plt = ctx.plt
    D = pd.read_csv(ctx.REPO / "outputs/hpc_E117_hairpin/hairpin.csv", low_memory=False)
    fig = plt.figure(figsize=(ctx.W["full"], 4.3))
    g1 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.88, bottom=0.63, wspace=0.3)
    with _patched(g6, MEM_ARMS=MEM_ARMS_EM):
        _memorization_rows(ctx, fig, g1, D)
    ctx.save(fig, "fig_memorization_v7")


MEM_ARMS_EM = (("kernel", "nk", EM_LAB),) + g6.MEM_ARMS[1:]


def _memorization_rows(ctx, fig, g1, D) -> None:
    g6._loss_row(ctx, fig, g1, D)
    for i, ax in enumerate(fig.axes):
        ax.set_xlabel("EM iterations" if i == 0 else "training steps", labelpad=1)
    hd = [Line2D([], [], color="0.25", lw=1.0, label="test windows"),
          Line2D([], [], color="0.25", lw=1.0, ls=(0, (3, 1.6)), label="training windows"),
          Line2D([], [], color="0.45", lw=0.7, ls=":", label="selected checkpoint")]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    g2 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.41, bottom=0.105, wspace=0.3)
    _nn_div_row(ctx, fig, g2, "efgh")
    hd2 = [Line2D([], [], color="0.6", lw=1.0, marker="o", ms=1.8, label="Laplace chain, $n=32$"),
           Line2D([], [], color="0.15", lw=1.0, marker="o", ms=1.8, label="DNA hairpin, $n=16$"),
           Line2D([], [], color="0.2", lw=0, marker="o", ms=5.5, mfc="none", mew=0.8, label="selected checkpoint"),
           Patch(color=GREY, lw=0, label="perfect generator")]
    fig.legend(handles=hd2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.435), fontsize=8,
               handlelength=2.0, columnspacing=1.4)


_NN_POOLED = g6._nn_pooled


def _nn_pooled(ctx, ds: str, n: int, arm: str) -> dict | None:
    """figs_v6_gen._nn_pooled; with E130, the kernel's windows are E130's (N(0, 1) at the first site)."""
    if not (E130 and arm == "kernel"):
        return _NN_POOLED(ctx, ds, n, arm)
    out = {"selected": [], "last": [], "held": []}
    for seed in (0, 1, 2, 3):
        z = np.load(ctx.REPO / f"outputs/hpc_E130/arrays_dyn/{ds}_n{n}_s{seed}_{arm}.npz")
        for w in ("selected", "last"):
            out[w].append(z[f"{w}_d1"] / np.sqrt(32))
        out["held"].append(z["selected_h1"] / np.sqrt(32))
    return {k: np.concatenate(v) for k, v in out.items()}


@boxed
def fig_nn_distributions_v2(ctx) -> None:
    """Garnier-Brun et al. (2026), Fig. 1c, for our four models: the distance from each generated window to its nearest
    training window, per site (E120; with E130, the kernel's windows from N(0, 1) at the first site), the 4 seeds'
    256 windows each pooled, at the selected checkpoint (dotted) and after long training (solid); grey, the same distance
    for new windows of the data. One column per model, one row per data set."""
    plt = ctx.plt
    fig = plt.figure(figsize=(ctx.W["full"], 3.5))
    gs = fig.add_gridspec(2, 4, left=0.075, right=0.995, top=0.86, bottom=0.12, wspace=0.25, hspace=0.42)
    grid = np.linspace(np.log10(0.05), np.log10(25.0), 400)
    rows = (("laplace", 32, "Laplace chain"), ("hairpin", 16, "DNA hairpin"))
    for r, (ds, n, rname) in enumerate(rows):
        for i, (a, key, name) in enumerate(MEM_ARMS_EM):
            ax = fig.add_subplot(gs[r, i])
            ax.set_title(f"({'abcdefgh'[4 * r + i]}) {name}", loc="left", pad=3)
            P = _nn_pooled(ctx, ds, n, a)
            col = STY[key][1]
            ax.fill_between(10 ** grid, g6._log_density(P["held"], grid), color=GREY, lw=0, zorder=0)
            ax.plot(10 ** grid, g6._log_density(P["selected"], grid), color=col, lw=1.1, ls=(0, (1, 1.2)), zorder=3)
            ax.plot(10 ** grid, g6._log_density(P["last"], grid), color=col, lw=1.2, zorder=4)
            med = {k: float(np.median(v)) for k, v in P.items()}
            far = {k: float(np.mean(v > 3)) for k, v in P.items()}
            print(f"  {ds} n={n} {name}: median distance per site, new data {med['held']:.3f}, selected "
                  f"{med['selected']:.3f}, after long training {med['last']:.3f}; share beyond 3: selected "
                  f"{far['selected']:.3f}, last {far['last']:.3f}; windows {len(P['selected'])}/{len(P['held'])}")
            logx(ax, [0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
            ax.set_xlim(10 ** grid[0], 10 ** grid[-1])
            ax.set_ylim(bottom=0)
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if i == 0:
                ax.set_ylabel(rname)
            if r == 1:
                ax.set_xlabel("nearest-training distance", labelpad=1)
    hd = [Patch(color=GREY, lw=0, label="new data"),
          Line2D([], [], color="0.25", lw=1.1, ls=(0, (1, 1.2)), label="selected checkpoint"),
          Line2D([], [], color="0.25", lw=1.2, label="after long training")]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    ctx.save(fig, "fig_nn_distributions_v2")


# ------------------------------------------------------------------------------------------------ kernel against data
def _pair_law(lks, grid, w, sig, bins) -> np.ndarray:
    """The law of a measured pair (y_k, y_{k+1}), y = a + sigma z, predicted by the kernels: each seed's stationary
    joint pi(a) K(a'|a) (unit mass), averaged over seeds, smoothed by the noise N(0, sigma^2) on each axis and integrated
    over the histogram's bins (midpoint rule). sig: one noise level per pair group, with its weight. Rows: y_{k+1}."""
    import figs_app as fa
    J = np.zeros((len(grid), len(grid)))
    for lk in lks:
        K = fa._norm_cols(lk, w)
        Jk = K * fa._stationary(K, w)[None, :] * w[None, :] * w[:, None]
        J += Jk / Jk.sum()
    J /= len(lks)
    c = 0.5 * (bins[1:] + bins[:-1])
    P = np.zeros((len(c), len(c)))
    for s, wt in sig:
        A = np.exp(-0.5 * ((c[:, None] - grid[None, :]) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * np.diff(bins)[:, None]
        P += wt * (A @ J @ A.T)
    return P / sum(wt for _, wt in sig)


def _pairs_hist(series, bins) -> np.ndarray:
    """Histogram of consecutive pairs pooled over the given series. Rows: y_{k+1}, columns: y_k."""
    H = sum(np.histogram2d(x[1:], x[:-1], bins=[bins, bins])[0] for x in series)
    return H / H.sum()


def _show(ax, P, ext, view: str) -> None:
    img = P / P.max() if view == "joint" else P / np.maximum(P.max(axis=0, keepdims=True), 1e-300)
    ax.imshow(np.log10(np.maximum(img, 1e-3)), origin="lower", extent=(*ext, *ext), cmap="Blues", aspect="auto",
              interpolation="nearest", vmin=-3, vmax=0)
    ax.minorticks_off()


def fig_kernel_vs_data(ctx) -> None:
    """Marc Mézard's request of 16 Dec (F): the learned kernel next to the data. For the DNA hairpin (E98, n = 256,
    8 seeds) and calcium imaging (E96, dataset 7, n = 512, 4 seeds): left, the histogram of consecutive measured pairs
    (y_k, y_{k+1}) of the training data; right, the same law predicted by the learned kernels (seed average of the joint
    pi(a) K(a'|a)) with the instrument noise added, sigma as each experiment estimated it. Hairpin: joint law, the
    training block at 0.4 ms. Calcium: the conditional law of y_{k+1} given y_k (each column scaled to its maximum, as in
    Fig. 6), every neuron of dataset 7 with its own sigma. log10 colour scale from -3 to 0, as in Fig. 6."""
    import sys
    for p in (ctx.REPO / "experiments", ctx.REPO / "tools" / "paper_figs"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import e88_spikefinder as e88
    import e98_hairpin as e98
    import figs_app as fa

    from markov_score.bp_grid import make_grid
    from markov_score.energy_kernel import NeuralEnergyKernel
    plt = ctx.plt
    # hairpin
    d = e98.load(dict(e98.SETTINGS, data_dir=str(fa._data_dir(ctx) / "pymbar-hairpin-20R55_4T")))
    grid, w = make_grid(e98.SETTINGS["half_width"], e98.SETTINGS["grid_size"])
    k = pd.read_csv(ctx.REPO / "outputs" / "hpc_E98_kern" / "kernels.csv", usecols=lambda c: c != "val_curve")
    lks = [NeuralEnergyKernel.from_theta(fa._theta(k[(k.arm == "energy") & (k.seed == s) & (k.n_req == 256)].iloc[0]),
                                         e98.SETTINGS["energy_hidden"], e98.SETTINGS["half_width"]
                                         ).log_transition_matrix(grid) for s in range(8)]
    bh = np.linspace(-2.6, 2.6, 66)
    Hd = _pairs_hist([d["train"]], bh)
    Hm = _pair_law(lks, grid, w, [(d["sigma"], 1.0)], bh)
    m, s = d["mean_nm"], d["sd_nm"]
    ext_h = (m + s * bh[0], m + s * bh[-1])
    tv_h = 0.5 * np.abs(Hd - Hm / Hm.sum()).sum()
    print(f"  hairpin: sigma {d['sigma']:.3f} (standardised), {len(d['train']) - 1} training pairs; total variation "
          f"between the two histograms {tv_h:.3f}; lag-1 correlation data {np.corrcoef(d['train'][1:], d['train'][:-1])[0, 1]:.3f}")
    # calcium
    cfg = dict(e88.SETTINGS, data_dir=str(fa._data_dir(ctx) / "spikefinder" / "train" / "spikefinder.train"))
    neurons = e88.load_dataset(cfg, fa.CALCIUM_DS)
    grid_c, w_c = make_grid(cfg["half_width"], cfg["grid_size"])
    kc = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E96_kern_{x}/kernels.csv", usecols=lambda c: c != "val_curve")
                    for x in ("a", "b")], ignore_index=True)
    lkc = [NeuralEnergyKernel.from_theta(
        fa._theta(kc[(kc.arm == "energy") & (kc.seed == sd) & (kc.n_req == 512) & (kc.dataset == fa.CALCIUM_DS)].iloc[0]),
        cfg["energy_hidden"], cfg["half_width"]).log_transition_matrix(grid_c) for sd in range(4)]
    bc = np.linspace(-1.5, 6.0, 76)
    Cd = _pairs_hist([nn["F"] for nn in neurons], bc)
    Cm = _pair_law(lkc, grid_c, w_c, [(nn["sigma"], len(nn["F"]) - 1) for nn in neurons], bc)
    print(f"  calcium dataset {fa.CALCIUM_DS}: {len(neurons)} neurons, sigma {min(nn['sigma'] for nn in neurons):.2f}-"
          f"{max(nn['sigma'] for nn in neurons):.2f}; pairs outside the drawn range "
          f"{1 - sum(np.histogram2d(nn['F'][1:], nn['F'][:-1], bins=[bc, bc])[0].sum() for nn in neurons) / sum(len(nn['F']) - 1 for nn in neurons):.3%}")
    fig, axs = plt.subplots(1, 4, figsize=(ctx.W["full"], 1.95), gridspec_kw={"wspace": 0.42})
    panels = ((axs[0], Hd, ext_h, "joint", "(a) hairpin, data"), (axs[1], Hm, ext_h, "joint", "(b) hairpin, kernel (EM)"),
              (axs[2], Cd, (bc[0], bc[-1]), "cond", "(c) calcium, data"),
              (axs[3], Cm, (bc[0], bc[-1]), "cond", "(d) calcium, kernel (EM)"))
    for ax, P, ext, view, title in panels:
        _show(ax, P, ext, view)
        fa._title(ax, title)
        ax.set_xlabel(r"$y_k$", labelpad=0)
        ax.set_ylabel(r"$y_{k+1}$", labelpad=0)
    for ax in axs[:2]:
        ax.set_xlabel(r"$y_k$ (nm)", labelpad=0)
        ax.set_ylabel(r"$y_{k+1}$ (nm)", labelpad=0)
    for ax in axs[2:]:
        ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([0, 2, 4, 6])
    ctx.save(fig, "fig_kernel_vs_data")
