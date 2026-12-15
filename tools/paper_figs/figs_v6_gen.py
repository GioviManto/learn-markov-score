"""The December 2026 figures of draft.tex on what the models generate (14 Dec 2026), in figs_v6.py's box style.

    MSD_NSYM=n MSD_TIME=t/T PYTHONPATH=$PWD/src .venv/bin/python tools/paper_figs/make_paper_figures.py \
        --layout twocol --font times fig_generation

    fig_generation       App.  fig:generation          sequences of 512 sites: hairpin traces, correlation at distance r
    fig_forecast_v7      App.  fig:forecast            filling a gap and continuing a sequence: one case, then CRPS
    fig_memorization_v5  App.  fig:memorization-time   training far past the selected checkpoint (E117)
    fig_memorization_v6  App.  fig:memorization-time   loss and nearest-neighbour divergence over training (E117, E120)
    fig_nn_distributions App.  (new)                   nearest-training distances: generated against new data (E120)

Generation is compared at 512 sites: the hairpin's held-out data hold seven stretches of 512 sites but a single one of
2,048, and the spread of the correlation over those stretches (a bootstrap) is drawn as a grey band. Every model was
learned at 32 sites with the largest n; the transformer and the global MLP generate by sliding their 32-site window
(E119), the kernel and the window CNN as in E110. Frozen outputs only; every figure prints the numbers it draws.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from figs_v6 import BIG, DS5, INK, NK, STY, TFM, boxed, e119, handle, logx
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, NullLocator

NAMES = ("fig_generation", "fig_forecast_v7", "fig_memorization_v5", "fig_memorization_v6", "fig_nn_distributions")
GREY = "#d4d4d4"
LG = 512                                   # generation is compared on sequences of this many sites
LAGS = np.array([1, 2, 4, 8, 16, 32, 64])  # longer lags: too few independent stretches in 16 sequences


# ------------------------------------------------------------------------------------------------ generation
def acf(X, lags) -> np.ndarray:
    """Correlation between values r sites apart, pooled over sequences (and averaged over coordinates)."""
    X = np.asarray(X, float)
    X = X[..., None] if X.ndim == 2 else X
    out = []
    for c in range(X.shape[2]):
        x = X[..., c] - X[..., c].mean()
        v = np.mean(x ** 2)
        out.append([np.mean(x[:, :-r] * x[:, r:]) / v for r in lags])
    return np.mean(out, axis=0)


def data_band(X, lags, B: int = 2000, seed: int = 0) -> np.ndarray:
    """Middle 90% of the correlation curve over resamples (with replacement) of the held-out sequences."""
    rng = np.random.default_rng(seed)
    cs = np.array([acf(X[rng.integers(0, len(X), len(X))], lags) for _ in range(B)])
    return np.quantile(cs, [0.05, 0.95], axis=0)


def samples(ctx, ds: str, L: int = LG) -> dict:
    """Seed 0 at the largest n: the held-out data and 16 generated sequences per model, all of L sites."""
    n = BIG[ds]
    f110 = sorted(glob.glob(str(ctx.REPO / f"outputs/hpc_E110_*/samples/{ds}_k*_s0_n{n}.npz")))
    f119 = sorted(glob.glob(str(ctx.REPO / f"outputs/hpc_E119_*/samples/{ds}_k*_s0_n{n}.npz")))
    assert len(f110) == 1 and len(f119) == 1, (ds, f110, f119)
    z0, z1 = np.load(f110[0]), np.load(f119[0])
    assert np.allclose(z0[f"reference_L{L}"], z1[f"reference_L{L}"]), ds
    out = {"data": z0[f"reference_L{L}"], "nk": z0[f"kernel_L{L}"], "tfm": z1[f"tfm_slide_L{L}"]}
    if f"window_L{L}" in z0.files:
        out["cnn"] = z0[f"window_L{L}"]
    if f"mlp_slide_L{L}" in z1.files:
        out["mlp"] = z1[f"mlp_slide_L{L}"]
    assert all(len(v) == 16 for k, v in out.items() if k != "data"), ds
    return out


@boxed
def fig_generation(ctx) -> None:
    """(a) the hairpin: one held-out stretch and one generated sequence per model, each the one with the median number
    of switches between the two states; (b-f) the correlation at distance r against the held-out data's band."""
    plt = ctx.plt
    fig = plt.figure(figsize=(ctx.W["full"], 5.0))
    top = fig.add_gridspec(1, 1, left=0.11, right=0.99, top=0.93, bottom=0.71)
    ax = fig.add_subplot(top[0])
    z = samples(ctx, "hairpin")
    t = np.arange(LG) * 0.4
    step = 7.0
    lo_t, hi_t = np.quantile(np.asarray(z["data"], float), [0.3, 0.7])

    def switches(x) -> int:
        """Switches between the two states: from the data's lowest 30% to its highest 30%, or back."""
        state, k = None, 0
        for v in x:
            s_ = 0 if v < lo_t else (1 if v > hi_t else None)
            if s_ is not None:
                k += state is not None and s_ != state
                state = s_
        return k

    def typical(X, name):
        sw = np.array([switches(x) for x in np.asarray(X, float)])
        i = int(np.argsort(sw, kind="stable")[len(sw) // 2])
        print(f"  (a) {name}: switches per sequence median {np.median(sw):.1f}; shown: sequence {i} with {sw[i]}")
        return np.asarray(X, float)[i]

    rows = [("data", typical(z["data"], "data"), INK), ("neural kernel", typical(z["nk"], "neural kernel"), NK),
            ("window CNN", typical(z["cnn"], "window CNN"), STY["cnn"][1]),
            ("transformer", typical(z["tfm"], "transformer"), STY["tfm"][1])]
    for i, (lab, y, c) in enumerate(rows):
        ax.plot(t, y - i * step, color=c, lw=0.55)
        ax.text(-3, -i * step, lab, fontsize=8, ha="right", va="center")
    ax.set_xlim(0, t[-1]); ax.set_ylim(-3 * step - 3.5, 3.8)
    ax.set_yticks([]); ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", top=False)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("time (ms)", labelpad=1)
    ax.set_title(r"(a) DNA hairpin: held-out data and generated sequences of 512 steps", loc="left", pad=3)
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.99, top=0.6, bottom=0.07, wspace=0.32, hspace=0.6)
    axs = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    for ax, (j, (ds, name)) in zip(axs[:5], enumerate(DS5)):
        z = samples(ctx, ds)
        ref = acf(z["data"], LAGS)
        lo, hi = data_band(np.asarray(z["data"], float), LAGS)
        ax.fill_between(LAGS, lo, hi, color=GREY, lw=0, zorder=0)
        ax.plot(LAGS, ref, color=INK, lw=1.0, ls=(0, (4, 2)), zorder=5)
        print(f"  {name}: data at r = 1, 8, 32: {np.round(ref[[0, 3, 5]], 3).tolist()}, band "
              f"{np.round(lo[[0, 3, 5]], 2).tolist()} to {np.round(hi[[0, 3, 5]], 2).tolist()} ({len(z['data'])} stretches)")
        for key in ("mlp", "tfm", "cnn", "nk"):
            if key in z:
                c_ = acf(z[key], LAGS)
                _, col, m, ms, _ = STY[key]
                ax.plot(LAGS, c_, color=col, lw=0.9, marker=m, ms=ms - 0.4, zorder=3)
                inside = int(np.sum((c_ >= lo) & (c_ <= hi)))
                var = float(np.var(np.asarray(z[key], float)) / np.var(np.asarray(z["data"], float)))
                print(f"    {STY[key][0]}: {np.round(c_[[0, 3, 5]], 3).tolist()}, inside the band at {inside}/7 "
                      f"distances, variance / data's {var:.2f}")
        logx(ax, [1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_xlim(0.8, 80)
        ax.axhline(0, color="0.75", lw=0.5, zorder=0)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(f"({'bcdef'[j]}) {name}", loc="left", pad=3)
        ax.set_xlabel(r"distance $r$ (sites)")
    for ax in (axs[0], axs[3]):
        ax.set_ylabel(r"correlation at distance $r$")
    axs[5].axis("off")
    hd = [(Patch(color=GREY, lw=0), Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 2))))]
    hd += [handle(k) for k in ("nk", "cnn", "tfm", "mlp")]
    labels = ["held-out data"] + [STY[k][0] for k in ("nk", "cnn", "tfm", "mlp")]
    axs[5].legend(hd, labels, loc="center left", frameon=False, handlelength=2.2, borderaxespad=0,
                  handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    ctx.save(fig, "fig_generation")


# ------------------------------------------------------------------------------------------------ gaps and forecasts
def _crps_rows(ctx) -> pd.DataFrame:
    """E112's conditional-sampling rows at the largest n, with the 96-ahead transformer from E119's sliding window."""
    d = pd.concat([pd.read_csv(ctx.REPO / f"outputs/hpc_E112_{x}/e112.csv") for x in ("synth", "real")])
    c = d[d.kind == "cond"]
    c = c[c.apply(lambda r: r.n == BIG[r.dataset], axis=1)]
    E119 = e119(ctx)
    c19 = E119[(E119.kind == "cond") & (E119.task == "forecast_long") & (E119.arm == "tfm_slide_replace")]
    c19 = c19[c19.apply(lambda r: r.n == BIG[r.dataset], axis=1)].assign(arm="transformer_replace")
    return pd.concat([c[~((c.task == "forecast_long") & (c.arm == "transformer_replace"))], c19], ignore_index=True)


@boxed
def fig_forecast_v7(ctx) -> None:
    """(a-d) one case each: a gap of 8 sites and 16 sites ahead, Laplace and hairpin, with the 5-95% range of the
    kernel's samples (BP), the transformer's (replacement) and the true chain's (Laplace); (e-g) CRPS, the median over
    test cases and seeds, whiskers the interquartile range over seeds, the true chain as a black line."""
    plt = ctx.plt
    c = _crps_rows(ctx)
    src = {"laplace": ctx.REPO / "outputs/hpc_E112_synth/samples/laplace_k0_s0_n2048.npz",
           "hairpin": ctx.REPO / "outputs/hpc_E112_real/samples/hairpin_k0_s0_n256.npz"}
    task_ = {"impute": ("gap of 8 sites", np.arange(12, 20)), "forecast": ("16 sites ahead", np.arange(16, 32))}
    case, exact = 1, GREY
    fig = plt.figure(figsize=(ctx.W["full"], 3.9))
    gs1 = fig.add_gridspec(1, 4, left=0.07, right=0.995, top=0.88, bottom=0.6, wspace=0.34)
    i = 0
    for ds, lab, ylab in (("laplace", "Laplace", "value"), ("hairpin", "hairpin", "extension")):
        z = np.load(src[ds])
        for task in ("impute", "forecast"):
            title, miss = task_[task]
            cases = z[f"{task}_cases"]
            ax = fig.add_subplot(gs1[i])
            if f"{task}_oracle" in z.files:
                lo, hi = np.quantile(z[f"{task}_oracle"][case], [0.05, 0.95], axis=0)
                ax.fill_between(miss, lo, hi, color=exact, lw=0)
            lo, hi = np.quantile(z[f"{task}_kernel_cond"][case], [0.05, 0.95], axis=0)
            ax.fill_between(miss, lo, hi, color=NK, alpha=0.35, lw=0)
            lo, hi = np.quantile(z[f"{task}_transformer_replace"][case], [0.05, 0.95], axis=0)
            ax.plot(miss, lo, color=TFM, ls="--", lw=0.9)
            ax.plot(miss, hi, color=TFM, ls="--", lw=0.9)
            ax.plot(np.arange(32), cases[case], color=INK, lw=0.9)
            ax.plot(miss, cases[case][miss], "o", color=INK, ms=2.2)
            ax.set_xlim(-0.5, 31.5)
            ax.set_xticks([0, 10, 20, 30])
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_title(f"({'abcd'[i]}) {lab}: {title}", loc="left", pad=3, fontsize=8.5)
            ax.set_xlabel("site $k$", labelpad=1)
            if task == "impute":
                ax.set_ylabel(ylab, labelpad=1)
            i += 1
    gs2 = fig.add_gridspec(1, 3, left=0.07, right=0.995, top=0.43, bottom=0.08, wspace=0.22)
    dsc = (("laplace", "Laplace"), ("field", "Allen–\nCahn"), ("hairpin", "hairpin"), ("calcium", "calcium"))
    w = 0.34
    for j, (task, title) in enumerate((("impute", "(e) gap of 8 sites"), ("forecast", "(f) 16 sites ahead"),
                                       ("forecast_long", "(g) 96 sites ahead"))):
        ax = fig.add_subplot(gs2[j])
        for x, (ds, _) in enumerate(dsc):
            row = []
            for o, arm, col in ((-w / 2, "kernel_cond", NK), (w / 2, "transformer_replace", TFM)):
                s = c[(c.dataset == ds) & (c.task == task) & (c.arm == arm)]
                per = s.groupby(["k", "seed"]).crps.median()
                med = float(per.groupby("k").median().median())
                lo, hi = np.quantile(per.groupby("seed").median().values, [0.25, 0.75])
                ax.bar(x + o, med, width=w, color=col, alpha=0.85 if arm == "kernel_cond" else 0.75, lw=0, zorder=2)
                ax.plot([x + o, x + o], [lo, hi], color="black", lw=0.7, zorder=3)
                row.append(f"{arm} {med:.3f}")
            s = c[(c.dataset == ds) & (c.task == task) & (c.arm == "oracle")]
            if len(s):
                med = float(s.groupby(["k", "seed"]).crps.median().groupby("k").median().median())
                ax.plot([x - w, x + w], [med, med], color=INK, lw=1.2, zorder=4, solid_capstyle="butt")
                row.append(f"true chain {med:.3f}")
            print(f"  {task}, {ds}: " + ", ".join(row))
        ax.set_xticks(range(4))
        ax.set_xticklabels([t for _, t in dsc], fontsize=8)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(0, 0.68)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(title, loc="left", pad=3)
        if j == 0:
            ax.set_ylabel("CRPS (lower is better)")
    hd = [Line2D([], [], color=INK, lw=0.9, marker="o", ms=2.2, label="true values"),
          Patch(color=exact, label="true chain"), Patch(color=NK, alpha=0.5, label="kernel, BP"),
          Line2D([], [], color=TFM, ls="--", lw=0.9, label="transformer, replacement")]
    fig.legend(handles=hd, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.93), handlelength=1.8,
               columnspacing=1.2, fontsize=8)
    hd2 = [Patch(color=NK, alpha=0.85, label="kernel, BP"), Patch(color=TFM, alpha=0.75, label="transformer, repl."),
           Line2D([], [], color=INK, lw=1.2, label="true chain")]
    fig.axes[4].legend(handles=hd2, loc="upper right", frameon=False, fontsize=7.5, handlelength=1.4, borderaxespad=0.3,
                       labelspacing=0.25)
    ctx.save(fig, "fig_forecast_v7")


# ------------------------------------------------------------------------------------------------ memorization
@boxed
def fig_memorization_v5(ctx) -> None:
    """E117: (a-d) train and test DSM loss over training on the hairpin (n = 16), medians and quartiles over seeds, the
    checkpoint selected on validation windows dotted; (e) the share of generated windows that copy a training window,
    (f) the distance from a generated window to the nearest training window over the same for new data, both after
    long training, medians over seeds, Laplace (n = 32) and hairpin (n = 16)."""
    plt = ctx.plt
    arms = (("kernel", "nk", "neural kernel"), ("window", "cnn", "window CNN"), ("transformer", "tfm", "transformer"),
            ("mlp", "mlp", "global MLP"))
    D = {ds: pd.read_csv(ctx.REPO / f"outputs/hpc_E117_{ds}/{ds}.csv", low_memory=False) for ds in ("laplace", "hairpin")}
    n0 = {"laplace": 32, "hairpin": 16}
    fig = plt.figure(figsize=(ctx.W["full"], 4.1))
    g1 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.86, bottom=0.6, wspace=0.3)
    d = D["hairpin"]
    cur, fit = d[(d.kind == "curve") & (d.n == 16)], d[(d.kind == "fit") & (d.n == 16)]
    for i, (a, key, name) in enumerate(arms):
        ax = fig.add_subplot(g1[i])
        s = cur[cur.arm == a]
        cnt = s.groupby("step").seed.nunique()
        s = s[s.step.isin(cnt[cnt == cnt.max()].index)]
        col = STY[key][1]
        for v, ls in (("test_dsm", "-"), ("train_dsm", (0, (3, 1.6)))):
            g = s.groupby("step")[v]
            ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=col, alpha=0.16, lw=0)
            ax.plot(g.median().index, g.median().values, color=col, lw=1.0, ls=ls)
        last = s[s.step == s.step.max()]
        print(f"  {name}: at step {int(s.step.max())} test {last.test_dsm.median():.3f}, "
              f"train {last.train_dsm.median():.3f}")
        ax.axvline(float(fit[fit.arm == a].selected.median()), color="0.45", lw=0.7, ls=":", zorder=0)
        logx(ax)
        ax.set_ylim(0, 0.7)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(f"({'abcd'[i]}) {name}", loc="left", pad=3)
        ax.set_xlabel("EM iterations" if a == "kernel" else "training steps", labelpad=1)
        if i == 0:
            ax.set_ylabel("DSM loss")
    hd = [Line2D([], [], color="0.25", lw=1.0, label="test windows"),
          Line2D([], [], color="0.25", lw=1.0, ls=(0, (3, 1.6)), label="training windows"),
          Line2D([], [], color="0.45", lw=0.7, ls=":", label="checkpoint selected on validation")]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    g2 = fig.add_gridspec(1, 2, left=0.075, right=0.995, top=0.43, bottom=0.08, wspace=0.22)
    axc, axr = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
    w = 0.36
    dsl = (("laplace", -w / 2, 0.45, "Laplace chain, $n=32$"), ("hairpin", w / 2, 0.9, "DNA hairpin, $n=16$"))
    for x, (a, key, name) in enumerate(arms):
        col = STY[key][1]
        for ds, o, alpha, _ in dsl:
            m = D[ds][(D[ds].kind == "mem") & (D[ds].n == n0[ds]) & (D[ds].arm == a)]
            last, sel = m[m.which == "last"], m[m.which == "selected"]
            assert len(last) == 4 and len(sel) == 4 and (sel.f_mem == 0).all()
            cp, rt = 100 * float(last.f_mem.median()), float(last.med_ratio.median())
            axc.bar(x + o, cp, width=w, color=col, alpha=alpha, lw=0, zorder=2)
            if cp == 0:
                axc.text(x + o, 0.6, "0", ha="center", va="bottom", fontsize=7, color="0.25")
            axr.bar(x + o, rt, width=w, color=col, alpha=alpha, lw=0, zorder=2)
            print(f"  {ds}, {name}: copies {cp:.1f}%, distance ratio {rt:.2f} after long training "
                  f"({float(sel.med_ratio.median()):.2f} at the selected checkpoint)")
    for ax in (axc, axr):
        ax.set_xticks(range(4))
        ax.set_xticklabels([n for _, _, n in arms], fontsize=8)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-0.6, 3.6)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.legend(handles=[Patch(color="0.35", alpha=al, label=lab) for _, _, al, lab in dsl],
                  loc="upper left", frameon=False, fontsize=7.5, handlelength=1.2)
    axc.set_ylim(0, 34)
    axc.set_ylabel("copies (%)")
    axc.set_title("(e) copies after long training", loc="left", pad=3)
    axr.axhline(1, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
    axr.set_ylim(0, 1.75)
    axr.set_yticks([0, 0.5, 1, 1.5])
    axr.set_ylabel("distance to training windows\n(new data $=1$)", fontsize=8.5)
    axr.set_title("(f) closeness to the training windows after long training", loc="left", pad=3)
    ctx.save(fig, "fig_memorization_v5")


# ------------------------------------------------------------------------------------------------ memorization, v6
MEM_ARMS = (("kernel", "nk", "neural kernel"), ("window", "cnn", "window CNN"), ("transformer", "tfm", "transformer"),
            ("mlp", "mlp", "global MLP"))
MEM_CELLS = (("laplace", 32, "Laplace chain, $n=32$", 0.45), ("hairpin", 16, "DNA hairpin, $n=16$", 1.0))


def _e120_dyn(ctx) -> pd.DataFrame:
    """E120's every-checkpoint rows (Garnier-Brun et al.'s App. B.4), all jobs."""
    fs = [ctx.REPO / "outputs/hpc_E120_dyn_laplace/laplace_dyn.csv"] + [
        ctx.REPO / f"outputs/hpc_E120_dyn_hairpin_{x}/hairpin_dyn.csv" for x in ("k", "nets")]
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs if f.exists()], ignore_index=True)


def _loss_row(ctx, fig, gs, D) -> None:
    """(a-d): train and test DSM loss over training on the hairpin (n = 16), the selected checkpoint dotted (E117)."""
    cur, fit = D[(D.kind == "curve") & (D.n == 16)], D[(D.kind == "fit") & (D.n == 16)]
    for i, (a, key, name) in enumerate(MEM_ARMS):
        ax = fig.add_subplot(gs[i])
        s = cur[cur.arm == a]
        cnt = s.groupby("step").seed.nunique()
        s = s[s.step.isin(cnt[cnt == cnt.max()].index)]
        col = STY[key][1]
        for v, ls in (("test_dsm", "-"), ("train_dsm", (0, (3, 1.6)))):
            g = s.groupby("step")[v]
            ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=col, alpha=0.16, lw=0)
            ax.plot(g.median().index, g.median().values, color=col, lw=1.0, ls=ls)
        ax.axvline(float(fit[fit.arm == a].selected.median()), color="0.45", lw=0.7, ls=":", zorder=0)
        logx(ax)
        ax.set_ylim(0, 0.7)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_title(f"({'abcd'[i]}) {name}", loc="left", pad=3)
        if i == 0:
            ax.set_ylabel("DSM loss, hairpin")


@boxed
def fig_memorization_v6(ctx) -> None:
    """(a-d) E117: train and test DSM loss over training on the hairpin (n = 16); (e-h) E120: the nearest-neighbour
    divergence over training (Garnier-Brun et al. 2026, App. B.4): at every checkpoint, the KL between the distribution of
    the distance from 256 generated windows to their nearest training window and the same for held-out windows; medians
    over 4 seeds, Laplace (n = 32, light) and hairpin (n = 16, dark), the selected checkpoint circled; grey: a perfect
    generator (fresh windows of the true Laplace chain), the middle 90% of 16 draws."""
    plt = ctx.plt
    D = pd.read_csv(ctx.REPO / "outputs/hpc_E117_hairpin/hairpin.csv", low_memory=False)
    Y = _e120_dyn(ctx)
    fig = plt.figure(figsize=(ctx.W["full"], 3.9))
    g1 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.87, bottom=0.6, wspace=0.3)
    _loss_row(ctx, fig, g1, D)
    hd = [Line2D([], [], color="0.25", lw=1.0, label="test windows"),
          Line2D([], [], color="0.25", lw=1.0, ls=(0, (3, 1.6)), label="training windows"),
          Line2D([], [], color="0.45", lw=0.7, ls=":", label="selected checkpoint")]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    g2 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.43, bottom=0.12, wspace=0.3)
    fl = Y[Y.kind == "floor"].nn_kl.astype(float)
    for i, (a, key, name) in enumerate(MEM_ARMS):
        ax = fig.add_subplot(g2[i])
        if len(fl):
            lo, hi = np.quantile(fl, [0.05, 0.95])
            ax.axhspan(lo, hi, color=GREY, lw=0, zorder=0)
        col = STY[key][1]
        for ds, n, lab, alpha in MEM_CELLS:
            m = Y[(Y.kind == "mem") & (Y.dataset == ds) & (Y.n == n) & (Y.arm == a)]
            if m.empty:
                print(f"  MISSING {ds} {name}")
                continue
            g = m.groupby("step").nn_kl
            cnt = m.groupby("step").seed.nunique()
            med = g.median()[cnt == cnt.max()]
            ax.plot(med.index, med.values, color=col, alpha=alpha, lw=1.0, marker="o", ms=1.8)
            sel = m[m.which == "selected"]
            sx, sy = float(sel.step.median()), float(np.interp(np.log(sel.step.median()), np.log(med.index), med.values))
            ax.plot([sx], [sy], marker="o", ms=5.5, mfc="none", mec="0.2", mew=0.8, zorder=5)
            print(f"  {ds} {name}: divergence at the selected checkpoint (median step {sx:.0f}) {float(sel.nn_kl.median()):.2f}, "
                  f"at the last {float(m[m.which == 'last'].nn_kl.median()):.2f}; minimum {med.min():.2f} at step "
                  f"{med.idxmin():.0f}; seeds {int(cnt.max())}")
        logx(ax)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 10)
        ax.set_title(f"({'efgh'[i]}) {name}", loc="left", pad=3)
        ax.set_xlabel("EM iterations" if a == "kernel" else "training steps", labelpad=1)
        if i == 0:
            ax.set_ylabel("NN divergence")
    if len(fl):
        print(f"  perfect generator (laplace): divergence median {fl.median():.3f}, middle 90% {lo:.3f}-{hi:.3f} ({len(fl)} draws)")
    hd2 = [Line2D([], [], color="0.55", lw=1.0, marker="o", ms=1.8, label="Laplace chain, $n=32$"),
           Line2D([], [], color="0.15", lw=1.0, marker="o", ms=1.8, label="DNA hairpin, $n=16$"),
           Line2D([], [], color="0.2", lw=0, marker="o", ms=5.5, mfc="none", mew=0.8, label="selected checkpoint"),
           Patch(color=GREY, lw=0, label="perfect generator")]
    fig.legend(handles=hd2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.47), fontsize=8,
               handlelength=2.0, columnspacing=1.4)
    ctx.save(fig, "fig_memorization_v6")


def _nn_pooled(ctx, ds: str, n: int, arm: str) -> dict | None:
    """E120's nearest-training distances per site (d1 / sqrt(32)), the 4 seeds pooled: generated windows at the selected
    and the last checkpoint, and the held-out windows."""
    out = {"selected": [], "last": [], "held": []}
    for seed in (0, 1, 2, 3):
        f = ctx.REPO / f"outputs/hpc_E120_{ds}/arrays/{ds}_n{n}_s{seed}_{arm}.npz"
        if not f.exists():
            print(f"  MISSING {f.name}: the panel is incomplete")
            continue
        z = np.load(f)
        for w in ("selected", "last"):
            out[w].append(z[f"{w}_d1"] / np.sqrt(32))
        out["held"].append(z["selected_h1"] / np.sqrt(32))
    return {k: np.concatenate(v) for k, v in out.items()} if out["held"] else None


def _log_density(x, grid) -> np.ndarray:
    """Gaussian kernel density of log10 x on grid (Scott's bandwidth)."""
    from scipy.stats import gaussian_kde
    return gaussian_kde(np.log10(x))(grid)


@boxed
def fig_nn_distributions(ctx) -> None:
    """E120: the distance from a generated window to its nearest training window, per site, at the selected checkpoint
    (dotted) and after long training (solid), against the same distance for held-out windows (grey), the 256 windows of
    each of 4 seeds pooled (Garnier-Brun et al. 2026, Fig. 1c): (a-d) Laplace chain, n = 32; (e-h) DNA hairpin, n = 16."""
    plt = ctx.plt
    fig = plt.figure(figsize=(ctx.W["full"], 3.6))
    rows = (("laplace", 32, "Laplace", 0.85, 0.56, "abcd"), ("hairpin", 16, "hairpin", 0.42, 0.13, "efgh"))
    grid = np.linspace(np.log10(0.05), np.log10(25.0), 400)
    for ds, n, short, top, bot, letters in rows:
        gs = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=top, bottom=bot, wspace=0.3)
        for i, (a, key, name) in enumerate(MEM_ARMS):
            ax = fig.add_subplot(gs[i])
            ax.set_title(f"({letters[i]}) {short}, {name}", loc="left", pad=3)
            P = _nn_pooled(ctx, ds, n, a)
            if P is None:
                continue
            col = STY[key][1]
            ax.fill_between(10 ** grid, _log_density(P["held"], grid), color=GREY, lw=0, zorder=0)
            ax.plot(10 ** grid, _log_density(P["selected"], grid), color=col, lw=1.1, ls=(0, (1, 1.2)), zorder=3)
            ax.plot(10 ** grid, _log_density(P["last"], grid), color=col, lw=1.2, zorder=4)
            med = {k: float(np.median(v)) for k, v in P.items()}
            print(f"  {ds} n={n} {name}: median distance per site, new data {med['held']:.3f}, selected "
                  f"{med['selected']:.3f}, after long training {med['last']:.3f}; pooled windows "
                  f"{len(P['selected'])}/{len(P['held'])}")
            logx(ax, [0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
            ax.set_xlim(10 ** grid[0], 10 ** grid[-1])
            ax.set_ylim(bottom=0)
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if i == 0:
                ax.set_ylabel("density")
            if ds == "hairpin":
                ax.set_xlabel("distance to nearest training window", labelpad=1)
    hd2 = [Patch(color=GREY, lw=0, label="new data"),
           Line2D([], [], color="0.25", lw=1.1, ls=(0, (1, 1.2)), label="generated, selected checkpoint"),
           Line2D([], [], color="0.25", lw=1.2, label="generated, after long training")]
    fig.legend(handles=hd2, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.92), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    ctx.save(fig, "fig_nn_distributions")
