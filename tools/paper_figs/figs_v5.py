"""Figures for draft-updated (20 Nov 2026): every metric is the standard DSM loss (E89), the summary figure follows
Jerome's sketch on the title page of the 18 Nov copy.

    fig_summary_v5      (a) one Allen-Cahn chain at t = 0, 0.3, 3; (b) the posterior's factor graph with the kernel
                        learned by EM from noisy chains (E55, n = 2048) as a heat map; (c) one chain at t = 0.3 denoised
                        by BP with that kernel and by the best linear denoiser; (d) the DSM loss against n on the field,
                        with the Bayes loss below (E93, d = 32: the same 8 seeds, n and test bundle for every model)
    fig_results_dsm     excess DSM loss (DSM loss minus the Bayes loss) against n: Laplace chain, Allen-Cahn field
    fig_nonmarkov_dsm   second-order chains against phi2/phi1 (Jerome's pen sketch 'L_DSM vs phi2/phi1, EM vs nets'):
                        (a) the DSM loss with the Bayes loss, (b) the excess on a log axis, with BP plus a learned
                        correction (E81); (c) fGn against H (E83)
    fig_params_dsm      excess DSM loss against the number of parameters, Laplace chain, n = 2048
    fig_networks_dsm    the six networks (E87) against the two EM kernels, Laplace chain
    fig_memorization_gen  E92: fraction of samples copied from the training set and median-distance ratio against n

Saved under the names draft-updated.tex includes (fig_summary, fig_results, fig_nonmarkov, fig_params, fig_networks).
Same contract as figs_v2-v4: `ctx` is make_paper_figures, only frozen outputs and outputs/E89 (computed from them) are
read.
"""
from __future__ import annotations

import sys

import numpy as np

import figs_v2 as v2
import figs_v3 as v3

GREYS = ("#3b3b3b", "#8f8f8f")
FIELD = "T0.3_h1_L32"
NS = [32, 128, 512, 2048, 8192, 32768]


def pow10_y(ax, lo: int, hi: int) -> None:
    """Log y axis labelled 10^k for k = lo..hi, no minor labels."""
    from matplotlib.ticker import NullFormatter
    ticks = [10.0 ** k for k in range(lo, hi + 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([rf"$10^{{{k}}}$" for k in range(lo, hi + 1)])
    ax.yaxis.set_minor_formatter(NullFormatter())
EM55_SEED = 0


def _dsm(ctx, reruns: bool = True):
    """E89's DSM table; with `reruns`, E91's reruns (outputs/E91_dsm, same bundles, same formula) replace the 29
    stalled E58 clean fits they rerun (E91 read 21 Nov 2026: P1-P3 confirmed)."""
    pd = v2._pd()
    d = pd.read_csv(ctx.REPO / "outputs" / "E89" / "dsm.csv")
    if reruns:
        rr = pd.read_csv(ctx.REPO / "outputs" / "E91_dsm" / "dsm.csv")
        key = ["source", "cell", "arm", "seed", "n_chains"]
        hit = d.set_index(key).index.isin(rr.set_index(key).index)
        assert hit.sum() == len(rr) == 29, f"E91 reruns: {hit.sum()} E89 rows matched, {len(rr)} reruns"
        d = pd.concat([d[~hit], rr], ignore_index=True)
        # E86 at n = 32,768 (frozen 21 Nov 2026, after E89): tools/core/e86_dsm.py, E89's formula and checks
        e86 = pd.read_csv(ctx.REPO / "outputs" / "E86_dsm" / "dsm.csv")
        key = ["source", "cell", "arm", "seed", "n_chains"]
        assert not d.set_index(key).index.isin(e86.set_index(key).index).any(), "E86_dsm overlaps E89"
        assert len(e86) == 16 and set(e86.n_chains) == {32768}, "E86_dsm: expected 16 fits at n = 32,768"
        d = pd.concat([d, e86], ignore_index=True)
    d["family"] = d["family"].astype(str)
    return d


def _med(d, source, cell, arm, col="excess", family=None):
    x = d[(d.source.isin(source if isinstance(source, (list, tuple)) else [source])) & (d.cell == cell) & (d.arm == arm)]
    if family is not None:
        x = x[x.family == str(family)]
    x = x.drop_duplicates(["source", "seed", "n_chains", "family"], keep="last")
    return x.groupby("n_chains")[col].median().sort_index()


def results_series(ctx, d=None):
    """Seed medians of the excess DSM loss by panel and arm (the data of fig_results_dsm and of panel (d))."""
    pd = v2._pd()
    d = _dsm(ctx) if d is None else d
    lap = {"mix": _med(d, ["E02a", "E86"], "laplace", "mixture_em"),
           "nk": pd.concat([_med(d, "E56", "laplace", "energy"), _med(d, "E86", "laplace", "energy")]).sort_index(),
           "nk_clean": _med(d, "E58", "laplace", "energy_h16"), "mlp": _med(d, "E58", "laplace", "mlp"),
           "cnn": _med(d, "E58", "laplace", "window"), "lin": _med(d, "E58", "laplace", "lmmse"),
           "transformer": _med(d, "E87", "laplace", "transformer"), "bigru": _med(d, "E87", "laplace", "bigru"),
           "bayes": _med(d, "E58", "laplace", "lmmse", col="bayes")}
    fld = {"mix": _med(d, "E33", FIELD, "mixture_em"), "nk": _med(d, "E55", FIELD, "energy_em"),
           "nk_clean": _med(d, "E58", FIELD, "energy_h16"), "mlp": _med(d, "E58", FIELD, "mlp"),
           "cnn": _med(d, "E58", FIELD, "window"), "lin": _med(d, "E58", FIELD, "lmmse"),
           "transformer": _med(d, "E85", FIELD, "transformer"), "bigru": _med(d, "E85", FIELD, "bigru"),
           "bayes": _med(d, "E58", FIELD, "lmmse", col="bayes")}
    return lap, fld


EXTRA = (("transformer", "transformer", "<", GREYS[0]), ("bigru", "BiGRU", "D", GREYS[1]))


# ================================================================================================ summary ==
def _learned_field_kernel(ctx):
    """E55's neural kernel learned by EM from 2048 noisy field chains (seed 0), its grid, and E58's field context."""
    sys.path.insert(0, str(ctx.REPO / "experiments"))
    import e58_clean_kernel as e58
    from markov_score.energy_kernel import NeuralEnergyKernel
    pd = v2._pd()
    k = pd.read_csv(ctx.REPO / "outputs" / "hpc_E55_kern_T0.3_h1_L32" / "kernels.csv")
    r = k[(k.selection == "risk") & (k.seed == EM55_SEED) & (k.n_chains == 2048)].iloc[-1]
    cfg = dict(e58.SETTINGS)
    c = e58.context(cfg, FIELD, EM55_SEED, 32)
    import json
    kern = NeuralEnergyKernel.from_theta([float(x) for x in str(r.theta).split(";")], int(json.loads(r.hp)["hidden"]),
                                         float(np.max(np.abs(c["grid"]))))
    return kern, c, e58


def _factor_graph_v5(ax, C) -> None:
    """The posterior's factor graph of the summary figure. Clean values a_k (white circles), noisy values x_k (grey),
    black squares for the transition kernel K(a_{k+1} | a_k) between neighbours and for the noise factor l_t(x_k | a_k)
    under each site; the forward and backward messages of BP run above the chain, which continues between a_2 and a_d."""
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
    ax.set_xlim(0, 10); ax.set_ylim(0, 9.2); ax.set_aspect("equal"); ax.axis("off")
    xs = (1.2, 4.3, 8.8)
    lab_a = (r"$a_1$", r"$a_2$", r"$a_d$")
    lab_x = (r"$x_1$", r"$x_2$", r"$x_d$")
    r, sq, yh, yo = 1.0, 0.5, 4.8, 1.2
    ink = C["ink"]
    for i, x in enumerate(xs):
        ax.plot([x, x], [yo + r, yh - r], color=ink, lw=0.8, zorder=1)
        ax.add_patch(Rectangle((x - sq / 2, (yo + yh) / 2 - sq / 2), sq, sq, fc=ink, zorder=2))
        ax.add_patch(Circle((x, yh), r, fc="white", ec=ink, lw=0.9, zorder=3))
        ax.add_patch(Circle((x, yo), r, fc="#d9d9d9", ec=ink, lw=0.9, zorder=3))
        ax.text(x, yh, lab_a[i], ha="center", va="center", fontsize=8, zorder=4)
        ax.text(x, yo, lab_x[i], ha="center", va="center", fontsize=8, zorder=4)
    # kernel factors between neighbours; the chain continues (dots) between a_2 and a_d
    xm = (xs[0] + xs[1]) / 2
    ax.plot([xs[0] + r, xs[1] - r], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.add_patch(Rectangle((xm - sq / 2, yh - sq / 2), sq, sq, fc=ink, zorder=2))
    ax.plot([xs[1] + r, xs[1] + r + 0.5], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.plot([xs[2] - r - 0.5, xs[2] - r], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.text((xs[1] + xs[2]) / 2, yh - 0.05, r"$\cdots$", ha="center", va="center", fontsize=9)
    ax.text(xm, yh + 0.75, r"$K$", ha="center", va="bottom", fontsize=8)
    ax.text(xs[0] + 0.45, (yo + yh) / 2, r"$\ell_t$", ha="left", va="center", fontsize=8)
    for y, (a_, b_), lab in ((7.25, (xs[0], xs[2]), r"$f_k$"), (8.55, (xs[2], xs[0]), r"$b_k$")):
        ax.add_patch(FancyArrowPatch((a_, y), (b_, y), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=ink))
        ax.text(xs[2] + 0.55 if a_ < b_ else xs[0] - 0.55, y, lab, ha="left" if a_ < b_ else "right", va="center",
                fontsize=8, color=ink)


EXAMPLE_SEED = 20261125            # the pool of the summary's example (25 Nov 2026, after Jerome's question on panel (a))


ROW_MID = 0.3                    # the middle row of panel (a): t = 0, ROW_MID, 3
T_C = 0.7                        # the time of panel (c): noisy enough that the posterior mean visibly beats A_t x
ROUGH = {0.0: 0.20, 0.3: 0.37, 0.5: 0.418, 0.7: 0.446, 3.0: 0.49}   # median over random draws of a row's smoothest
                                                                     # 6-site stretch (measured 25 Nov 2026)
NOISE_SD = (1.06, 1.20)          # the upper quarter (75th to ~97th percentile) of the sd of 32 standard normals
PER_CHAIN = 30                   # noise draws kept per chain


def _smoothest(row: np.ndarray) -> float:
    """Mean |step| over the smoothest 6 consecutive sites of a row: small where the row looks flat or noiseless."""
    return float(np.lib.stride_tricks.sliding_window_view(np.abs(np.diff(row)), 5).mean(1).min())


def _summary_example(kern, c, e58, t: float = T_C, pool: int = 4000, d: int = 32):
    """The sequence and noise draw of panels (a) and (c), by a rule fixed in code. Until 25 Nov 2026 the figure showed
    the first of 64 draws with one jump and noise seed 7: the chain had a near-constant stretch (two consecutive steps
    < 0.003, a 1-in-25 coincidence for 64 chains; the sampler's rate of short steps matches the exact kernel's) and the
    noise had |mean| in the top 1.1% and sd in the bottom 10% of draws, so the t = 0.3 row looked nearly noiseless.

    Chains: `pool` stationary chains (rng EXAMPLE_SEED); chain i is kept if it has exactly one sign change, after site
    9..24 (the jump panel (b)'s kernel makes), starts in the lower well (panel (c)'s legend sits in the upper left), has
    no two consecutive steps both shorter than 0.02, and its smoothest 6-site stretch is at least the median one
    (ROUGH[0]). Noise for chain i: the first draw j = 0, 1, ... from rng([EXAMPLE_SEED, i, j]) that looks like noise
    everywhere: |mean| <= 1/sqrt(d), sd in NOISE_SD, |corr(xi, a)| <= 1/sqrt(d) (the t = 3 row is almost xi and must
    not show the chain's step), every value of the three rows of (a) (t = 0, ROW_MID, 3) within +-2.7 (their y range is
    +-3), and in the noisy rows the smoothest 6-site stretch at least the median one (ROUGH); the first PER_CHAIN such
    draws are kept. In panel (c) (time t = T_C) nothing may enter the legend's corner (sites 1-18 above 1.2). Of the
    kept pairs, the one where BP's posterior mean is most VISIBLY closer to a than the linear estimator at time t: the
    largest sum over sites of (|lin - a| - |bp - a|) where that difference exceeds 0.15, minus the same where BP is worse.

    ILLUSTRATIVE, not typical (the user's choice, 25 Nov 2026: the noise should change the clean sequence visibly, (c)
    should be very noisy and the posterior mean visibly closer to the clean sequence than the linear estimator):
    NOISE_SD is the upper quarter of sds of d standard normals and the pick maximises the visible gain; the caption
    must say the sequence is chosen to illustrate. Median MSE ratio (linear / BP) on random sequences: 1.15 at t = 0.3,
    1.10 at t = 0.7."""
    from markov_score.field import Phi4Chain
    A = Phi4Chain(T=0.3, h=1.0).sample_batch(np.random.default_rng(EXAMPLE_SEED), pool, d)

    def chain_ok(a):
        cuts = np.flatnonzero(np.diff(np.sign(a)) != 0)
        small = np.abs(np.diff(a)) < 0.02
        return (len(cuts) == 1 and 8 <= cuts[0] <= d - 9 and a[0] < 0 and not np.any(small[:-1] & small[1:])
                and _smoothest(a) >= ROUGH[0.0])

    def noise_ok(a, xi):
        if not (abs(xi.mean()) <= 1 / np.sqrt(d) and NOISE_SD[0] <= xi.std() <= NOISE_SD[1]
                and abs(np.corrcoef(xi, a)[0, 1]) <= 1 / np.sqrt(d)):
            return False
        for s in (0.0, ROW_MID, 3.0):
            r = np.exp(-s) * a + np.sqrt(1.0 - np.exp(-2 * s)) * xi
            if np.abs(r).max() > 2.7 or (s > 0 and _smoothest(r) < ROUGH[s]):
                return False
        return True

    idx, XI = [], []
    for i in (i for i in range(pool) if chain_ok(A[i])):
        got = 0
        for j in range(3000):
            xi = np.random.default_rng([EXAMPLE_SEED, i, j]).standard_normal(d)
            if noise_ok(A[i], xi):
                idx.append(i); XI.append(xi); got += 1
                if got == PER_CHAIN:
                    break
    idx, XI = np.array(idx), np.stack(XI)
    al, de = np.exp(-t), 1.0 - np.exp(-2 * t)
    X = al * A[idx] + np.sqrt(de) * XI
    MB, ML = e58.kernel_mean_fn(c, kern)(X, t), e58.lmmse_mean_fn(c["cov"])(X, t)
    eb, el = np.abs(MB - A[idx]), np.abs(ML - A[idx])
    gap = el - eb
    score = np.where(gap > 0.15, gap, 0.0).sum(1) - np.where(gap < -0.15, -gap, 0.0).sum(1)
    corner = np.max(np.stack([X, A[idx], MB, ML])[:, :, :18], axis=(0, 2)) > 1.2      # the legend's corner of (c)
    score = np.where(corner, -np.inf, score)
    r = (el ** 2).mean(1) / (eb ** 2).mean(1)
    j = int(np.argmax(score))
    print(f"    summary example (t = {t:g}): {len(idx)} kept pairs, chain {idx[j]}, visible-gain score {score[j]:.2f}, "
          f"MSE ratio {r[j]:.3f} (kept median {np.median(r):.3f})")
    return A[idx[j]], XI[j]


def fig_summary_v5(ctx) -> None:
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    blue, orange = C["nk"], C["mlp"]
    kern, c, e58 = _learned_field_kernel(ctx)
    grid = c["grid"]
    a, xi = _summary_example(kern, c, e58)
    d_sites = len(a)
    k = np.arange(1, d_sites + 1)

    fig = ctx.plt.figure(figsize=(ctx.W["full"], 2.6))
    # panels (a)-(d) at columns 0, 2, 4, 6; columns 1, 3, 5 are the gaps (the same total as a uniform wspace of 0.40:
    # a little less between (b) and (c), more between (c) and (d), where the y label of (d) needs room)
    outer = fig.add_gridspec(1, 7, width_ratios=[0.92, 0.44, 1.52, 0.30, 1.10, 0.58, 1.2], wspace=0.0,
                             left=0.03, right=0.995, bottom=0.15, top=0.9)

    # (a) data and noise: the same chain at t = 0, 0.3, 3 (one noise draw)
    ga = outer[0].subgridspec(3, 1, hspace=0.12)
    for i, t in enumerate((0.0, ROW_MID, 3.0)):
        ax = fig.add_subplot(ga[i])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.8, marker="o", ms=1.5)
        ax.set_xlim(0.3, d_sites + 0.7); ax.set_ylim(-3.0, 3.0)
        ax.set_yticks([]); ax.set_yticks([], minor=True)
        ax.set_xticks([1, d_sites] if i == 2 else []); ax.set_xticks([], minor=True)
        # the time outside the box (left, where the empty y axis is), so no noise draw can run through it
        ax.set_ylabel(rf"$t={t:g}$", fontsize=8, labelpad=1)
        if i == 0:
            ax.set_title("(a) data and noise", loc="left", fontsize=9)
        if i == 2:
            ax.set_xticklabels(["1", r"$d$"])
            ax.set_xlabel(r"site $k$", labelpad=1)

    # (b) the posterior's chain (BP sweeps above it) and the kernel learned by EM from noisy chains
    gb = outer[2].subgridspec(2, 1, height_ratios=[1.45, 1.1], hspace=0.18)
    axg = fig.add_subplot(gb[0])
    _factor_graph_v5(axg, C)
    axg.set_title("(b) kernel and BP", loc="left", fontsize=9)
    axk = fig.add_subplot(gb[1])
    lk = kern.log_transition_matrix(grid)                 # [out, in]
    sel = np.abs(grid) <= 2.6
    G = grid[sel]
    img = np.exp(lk[np.ix_(sel, sel)])
    img = img / img.max(axis=0, keepdims=True)
    axk.imshow(img, origin="lower", extent=(G[0], G[-1], G[0], G[-1]), cmap="Blues", aspect="auto",
               interpolation="nearest", vmin=0, vmax=1)
    axk.set_xticks([-2, 0, 2]); axk.set_yticks([-2, 0, 2])
    axk.set_xlabel(r"$a_k$", labelpad=0); axk.set_ylabel(r"$a_{k+1}$", labelpad=0)
    axk.tick_params(labelsize=7)
    axk.text(0.04, 0.94, r"$K$", transform=axk.transAxes, ha="left", va="top", fontsize=8)

    # (c) one chain at t = 0.3 denoised by BP with the learned kernel and by the best linear denoiser
    axc = fig.add_subplot(outer[4])
    t = T_C
    al, de = np.exp(-t), 1.0 - np.exp(-2 * t)
    x = al * a + np.sqrt(de) * xi
    m_bp = e58.kernel_mean_fn(c, kern)(x[None, :], t)[0]
    m_lin = e58.lmmse_mean_fn(c["cov"])(x[None, :], t)[0]
    axc.plot(k, x, ls="none", marker="o", ms=2.2, mfc="white", mec=C["grey"], mew=0.6)
    axc.plot(k, a, color=C["ink"], lw=1.6, alpha=0.35)
    axc.plot(k, m_lin, color=C["ink"], lw=1.0, ls="--")
    axc.plot(k, m_bp, color=blue, lw=1.2)
    axc.set_xlim(0.3, d_sites + 0.7)
    axc.set_xticks([1, d_sites]); axc.set_xticklabels(["1", r"$d$"]); axc.set_xticks([], minor=True)
    axc.set_xlabel(r"site $k$", labelpad=1)
    axc.set_title(rf"(c) denoising at $t={T_C:g}$", loc="left", fontsize=9)
    hc = [Line2D([], [], color=C["ink"], lw=1.6, alpha=0.35, label=r"clean $\mathbf{a}$"),
          Line2D([], [], ls="none", marker="o", ms=2.6, mfc="white", mec=C["grey"], label=r"noisy $\mathbf{x}$"),
          Line2D([], [], color=blue, lw=1.2, label=r"$\mathbb{E}[\mathbf{a}|\mathbf{x}]$"),
          Line2D([], [], color=C["ink"], lw=1.0, ls="--", label=r"$\mathbf{A}_t\mathbf{x}$")]
    axc.legend(handles=hc, loc="upper left", frameon=False, fontsize=6.5, handlelength=1.6, borderaxespad=0.2,
               labelspacing=0.25)
    axc.set_ylim(-3.2, 3.3)

    # (d) the DSM loss against n on the field, Bayes loss below
    axd = fig.add_subplot(outer[6])
    fld = _e93_field_series(ctx)
    bayes = float(fld["bayes"].median())
    lin = float(fld["lin"].median())
    series = (("mlp", "global MLP", "o", "-", C["mlp"]), ("transformer", "transformer", "<", "-", GREYS[0]),
              ("cnn", "window CNN", "^", "-", C["cnn"]), ("nk", "neural kernel (EM)", "p", "-", blue))
    axd.axhline(bayes, color=C["ink"], lw=0.9, ls="-")
    axd.axhline(bayes + lin, color=C["ink"], lw=0.9, ls="--")
    for key, lab, m, ls, col in series:
        s_ = fld[key]
        axd.semilogx(s_.index, bayes + s_.values, marker=m, ls=ls, color=col, lw=1.0, ms=3.8, mfc=col, mec=col,
                     mew=0.9, label=lab)          # the MLP leaves the top of the axis for n <= 512 (stated in the caption)
    v2._log2_n(ctx, axd, [32, 512, 8192])
    axd.set_xlim(22, 48000)
    axd.set_ylim(bayes - 0.0025, bayes + 0.0305)
    ticks = [v for v in (0.26, 0.27, 0.28, 0.29, 0.30) if bayes - 0.0025 < v < bayes + 0.0305]
    axd.set_yticks(ticks); axd.set_yticklabels([f"{v:g}" for v in ticks])
    axd.set_xlabel(rf"training sequences ${ctx.NSYM}$", labelpad=1)
    axd.set_ylabel("DSM loss", labelpad=1)
    axd.text(40000, bayes - 0.0004, "Bayes", fontsize=7, va="top", ha="right")
    axd.text(24, bayes + lin + 0.0006, "linear", fontsize=6.5, va="bottom", ha="left")
    axd.set_title(r"(d) Allen–Cahn, $\Theta=0.3$", loc="left", fontsize=9)
    hd = [Line2D([], [], color=col, marker=m, ls=ls, lw=1.0, ms=3.8, mfc=col, mec=col, label=lab)
          for key, lab, m, ls, col in series]
    axd.legend(handles=hd, loc="center right", frameon=False, fontsize=6.5, handlelength=1.8, borderaxespad=0.2,
               labelspacing=0.2, bbox_to_anchor=(1.0, 0.56))

    ctx.save(fig, "fig_summary")
    print(f"    summary (d): bayes {bayes:.4f}, best linear +{lin:.4f}; " + "  ".join(
        f"{key} " + " ".join(f"{v:.2e}" for v in fld[key].reindex(NS).to_numpy()) for key, *_ in series))


# ================================================================================================ results ==
def fig_results_dsm(ctx) -> None:
    _fig_results(ctx, EXTRA, "fig_results")


def fig_results_draft(ctx) -> None:
    """The same figure for draft.tex: the two kernels learned by EM, the global MLP, the window CNN and the transformer
    (no BiGRU, no clean-data kernel: that comparison is fig_clean_vs_em)."""
    _fig_results(ctx, EXTRA[:1], "fig_results_draft", keys=("mix", "nk", "mlp", "cnn"), arrow=False)


def fig_clean_vs_em(ctx) -> None:
    """The neural kernel learned by EM from noisy sequences against the same kernel fitted on the clean sequences, both
    chains; the best linear denoiser dotted; the arrow is the price of learning from noisy data."""
    _fig_results(ctx, (), "fig_clean_vs_em", keys=("nk", "nk_clean"), arrow=True, height=2.3)


def _fig_results(ctx, extra, out_name, keys=None, arrow=True, height=2.5) -> None:
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    lap, fld = results_series(ctx)
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=height, sharey=True)
    series = [x for x in v2.SERIES if keys is None or x[0] in keys]
    for ax, data, title in zip(axes, (lap, fld), ("(a) Laplace chain", r"(b) Allen–Cahn, $\Theta=0.3$")):
        ax.axhline(float(data["lin"].median()), color=C["ink"], lw=0.9, ls=":")
        for arch, _, m, col in extra:
            s = data[arch]
            ax.loglog(s.index, s.values, marker=m, ls="-", color=col, lw=0.9, ms=3.8)
        for key, _, m, ls, filled in series:
            s = data[key]
            col = C["nk"] if key.startswith("nk") else C[key]
            ax.loglog(s.index, s.values, marker=m, ls=ls, color=col, lw=1.0, ms=4.5,
                      mfc=col if filled else "white", mec=col, mew=1.0)
        x = 2048 * 1.32
        lo, hi = float(data["nk_clean"][2048]), float(data["nk"][2048])
        if arrow:
          ax.annotate("", xy=(x, hi), xytext=(x, lo),
                      arrowprops=dict(arrowstyle="<|-|>", color=C["nk"], lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
        v2._log2_n(ctx, ax, NS)
        ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
        ax.set_title(title, loc="left")
    axes[0].set_ylim(8e-7, 0.25)
    pow10_y(axes[0], -6, -1)
    axes[0].set_ylabel("DSM loss $-$ Bayes loss")
    handles = [Line2D([], [], color=(C["nk"] if k.startswith("nk") else C[k]), marker=m, ls=ls, lw=1.0, ms=4.5,
                      mfc=((C["nk"] if k.startswith("nk") else C[k]) if f else "white"), label=lab)
               for k, lab, m, ls, f in series]
    handles += [Line2D([], [], color=col, marker=m, lw=0.9, ms=3.8, label=lab) for _, lab, m, col in extra]
    handles.append(Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="linear"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8.5,
               handlelength=2.4, columnspacing=1.4)
    ctx.save(fig, out_name)
    keys = [k for k, *_ in series] + [a for a, *_ in extra] + ["lin", "bayes"]
    for name, data in (("Laplace", lap), ("Allen-Cahn", fld)):
        print(f"    {name}: " + "  ".join(f"{k} " + " ".join(f"{v:.2e}" for v in data[k].reindex(NS).to_numpy()) for k in keys))
        print(f"      noisy/clean at 2048: {float(data['nk'][2048]) / float(data['nk_clean'][2048]):.1f}")


# ============================================================================================= non-Markov ==
PHI2 = (-0.3, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6)


def _ratio(phi2):
    return np.asarray(phi2, float) / (0.85 * (1.0 - np.asarray(phi2, float)))


def nonmarkov_series(ctx, n=2048):
    d = _dsm(ctx)
    out = {}
    for arm, src in (("first", "E62"), ("pair", "E62"), ("window", "E62"), ("mlp", "E62"), ("lmmse", "E62")):
        x = d[(d.source == src) & (d.arm == arm) & (d.n_chains == n)].drop_duplicates(["seed", "family"], keep="last")
        out[arm] = x.groupby(x.family.astype(float)).agg(excess=("excess", "median"), dsm=("dsm", "median"),
                                                         bayes=("bayes", "median"))
    e81 = d[(d.source == "E81") & (d.n_chains == n) & d.family.str.startswith("ar2:")].copy()
    e81["phi2"] = e81.family.str.split(":").str[1].astype(float)
    for arm in ("hybrid_bigru", "bigru"):
        x = e81[e81.arm == arm].drop_duplicates(["seed", "phi2"], keep="last")
        out[arm] = x.groupby("phi2").agg(excess=("excess", "median"), dsm=("dsm", "median"), bayes=("bayes", "median"))
    return out


def fig_nonmarkov_dsm(ctx) -> None:
    """Appendix app:nonmarkov (6 Dec 2026, the user: simple, no exotic models): second-order chains against
    phi2/phi1, n = 2048, seed medians over 8 seeds (E62 via E89). The same four models and styles as the body chart
    fig_nonmarkov_fgn: first- and second-order mixture kernels by EM through BP, window CNN, global MLP. (a) DSM loss with
    the Bayes loss (solid black; the global MLP is above the axis); (b) DSM loss above the Bayes loss."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    s = nonmarkov_series(ctx)
    arms = (("first", "first-order kernel (EM)", "o", C["mix"], 4.0),
            ("pair", "second-order kernel (EM)", "s", "#0f3f80", 3.8),
            ("window", "window CNN", "^", C["cnn"], 4.2),
            ("mlp", "global MLP", "D", C["mlp"], 3.5))
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=2.35)
    a, b = axes
    bay = s["first"]["bayes"]
    a.plot(_ratio(bay.index), bay.values, color=C["ink"], lw=1.0, ls="-", zorder=2)
    for key, lab, m, col, ms in arms:
        y = s[key]
        if key != "mlp":
            a.plot(_ratio(y.index), y["dsm"].values, marker=m, color=col, lw=1.2, ms=ms, zorder=3)
        b.semilogy(_ratio(y.index), y["excess"].values, marker=m, color=col, lw=1.2, ms=ms, zorder=3)
    for ax in axes:
        ax.set_xlabel(r"$\phi_2/\phi_1$")
        ax.axvline(0.0, color="#cfcfcf", lw=0.8, ls=":", zorder=1)
    a.set_ylabel("DSM loss")
    b.set_ylabel("DSM loss $-$ Bayes loss")
    a.set_title("(a)", loc="left"); b.set_title("(b)", loc="left")
    b.set_ylim(6e-6, 0.08)
    pow10_y(b, -5, -2)
    handles = [Line2D([], [], color=col, marker=m, lw=1.2, ms=ms, label=lab) for _, lab, m, col, ms in arms]
    handles.append(Line2D([], [], color=C["ink"], lw=1.0, label="Bayes loss"))
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False, fontsize=8.2, handlelength=2.0,
               columnspacing=1.2)
    ctx.save(fig, "fig_nonmarkov")
    for key, *_ in arms:
        print(f"    {key:13s} excess: " + " ".join(f"{p:+.1f}:{v:.2e}" for p, v in s[key]["excess"].items()))


# ============================================================================================ parameters ==
FAM = {"spline": "B-spline", "rbf": "RBF", "fourier": "Fourier", "legendre": "Legendre", "loglinear2d": "log-linear 2-D",
       "energy": "neural kernel"}


def fig_params_dsm(ctx, n: int = 2048) -> None:
    pd = v2._pd()
    C = v2._c(ctx)
    d = _dsm(ctx)
    lap, _ = results_series(ctx, d)
    e56 = pd.concat([pd.read_csv(f) for f in sorted((ctx.REPO / "outputs").glob("hpc_E56_s*/kernels.csv"))])
    npar = e56.drop_duplicates("arm").set_index("arm")["n_params"]
    e87 = pd.concat([pd.read_csv(f) for f in sorted((ctx.REPO / "outputs").glob("hpc_E87_s*/curves.csv"))])
    npar_net = e87.drop_duplicates("arch").set_index("arch")["n_params"]
    fig, ax = ctx.figure(height=2.35)
    ax.axhline(float(lap["lin"].median()), color=C["ink"], lw=0.9, ls=":")
    pts = [(25, float(lap["mix"][n]), C["mix"], "s", True)]
    for arm in FAM:
        v = _med(d, "E56", "laplace", arm).get(n)
        pts.append((int(npar[arm]), float(v), C["nk"] if arm in ("energy", "loglinear2d") else C["mix"],
                    "p" if arm == "energy" else "D", True))
    pts.append((337, float(lap["nk_clean"][n]), C["nk"], "p", False))
    for x, y, col, m, f in pts:
        ax.loglog(x, y, marker=m, ls="none", color=col, ms=5, mfc=col if f else "white", mec=col)
    for arch, col in (("mlp", C["mlp"]), ("window", C["cnn"]), ("tcn", GREYS[1]), ("bigru", GREYS[1]),
                      ("transformer", GREYS[0]), ("unet", GREYS[1])):
        v = _med(d, "E87", "laplace", arch).get(n)
        ax.loglog(int(npar_net[arch]), float(v), marker="o", ls="none", color=col, ms=5)
        if arch in ("mlp", "window"):
            ax.annotate({"mlp": "MLP", "window": "window CNN"}[arch], (int(npar_net[arch]), float(v)), xytext=(-5, 0),
                        textcoords="offset points", fontsize=7, va="center", ha="right")
    ax.annotate("sequence models", (1.5e4, 1.2e-3), xytext=(1.4e4, 2.6e-4), fontsize=7, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C["grey"]))
    ax.set_xlim(12, 6e4)
    pow10_y(ax, -5, -1)
    ax.set_ylim(8e-6, 0.06)
    ax.set_xlabel("number of parameters")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    ctx.save(fig, "fig_params")


# ============================================================================================== networks ==
def fig_networks_dsm(ctx) -> None:
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    d = _dsm(ctx)
    lap, _ = results_series(ctx, d)
    fig, ax = ctx.figure(height=2.9)
    ns = [32, 128, 512, 2048]
    for arch, lab, col, m in (("mlp", "global MLP", C["mlp"], "o"), ("window", "window CNN", C["cnn"], "^"),
                              ("tcn", "TCN", "#b07a2a", "v"), ("unet", "U-Net", "#6b8e23", ">"),
                              ("transformer", "transformer", GREYS[0], "<"), ("bigru", "BiGRU", GREYS[1], "D")):
        s = _med(d, "E87", "laplace", arch).reindex(ns)
        ax.loglog(s.index, s.values, marker=m, color=col, lw=0.9, ms=3.8, label=lab)
    for key, lab, m in (("mix", "mixture (EM)", "s"), ("nk", "neural kernel (EM)", "p")):
        s = lap[key].reindex(ns)
        col = C["nk"] if key == "nk" else C["mix"]
        ax.loglog(s.index, s.values, marker=m, color=col, lw=1.1, ms=4.5, label=lab)
    v2._log2_n(ctx, ax, ns)
    ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7, ncol=3, columnspacing=0.9,
              handlelength=1.6)
    ctx.save(fig, "fig_networks")


# =============================================================================================== closure ==
def _closure_dsm(ctx, n_seq: int = 2000, L: int = 32, alpha: float = 0.85, batch: int = 200):
    """figs_v2._closure_sweep (same sequences, same seeds) in the DSM loss: per sequence and level, the excess
    Delta_t ||S_hat - S||^2 / L over the Bayes loss, for the Gaussian approximation and grid BP on 401 points, with
    grid BP on 801 points as S; plus the Bayes loss itself per level. Cached (deterministic)."""
    pd = v2._pd()
    path = ctx.REPO / "reports" / "paper-figures" / "data" / f"closure_dsm_{n_seq}.csv"
    if path.exists():
        return pd.read_csv(path)
    b = float(np.sqrt((1.0 - alpha ** 2) / 2.0))
    dd = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    S0 = alpha ** dd
    rows = []
    for t in v2.T12:
        rng = np.random.default_rng([20261108, round(t * 1e4)])
        A = np.empty((n_seq, L))
        A[:, 0] = rng.standard_normal(n_seq)
        E = rng.laplace(0.0, b, size=(n_seq, L - 1))
        for i in range(1, L):
            A[:, i] = alpha * A[:, i - 1] + E[:, i - 1]
        mu, D = float(np.exp(-t)), float(1.0 - np.exp(-2.0 * t))
        X = mu * A + np.sqrt(D) * rng.standard_normal((n_seq, L))
        lin, grid, bayes = [], [], []
        for s0 in range(0, n_seq, batch):
            x = X[s0:s0 + batch]
            m_ref = v2._grid_bp_means(x, t, alpha, b, 801)
            m_401 = v2._grid_bp_means(x, t, alpha, b, 401)
            m_lin = mu * (S0 @ np.linalg.solve(mu * mu * S0 + D * np.eye(L), x.T)).T
            s_ref, s_401, s_lin = ((mu * m - x) / D for m in (m_ref, m_401, m_lin))
            lin.append(D * ((s_lin - s_ref) ** 2).mean(axis=1))
            grid.append(D * ((s_401 - s_ref) ** 2).mean(axis=1))
            bayes.append(1.0 - D * (s_ref ** 2).mean(axis=1))
        le, ge, be = (np.concatenate(v) for v in (lin, grid, bayes))
        rows.append({"t": t, "n_seq": n_seq, "lin_med": np.median(le), "lin_q10": np.quantile(le, 0.1),
                     "lin_q90": np.quantile(le, 0.9), "lin_mean": le.mean(), "grid_med": np.median(ge),
                     "grid_q90": np.quantile(ge, 0.9), "grid_mean": ge.mean(), "bayes_mean": be.mean()})
        print(f"    t={t:<7g} Gaussian approx. excess median {rows[-1]['lin_med']:.2e}  grid {rows[-1]['grid_med']:.2e}"
              f"  Bayes {rows[-1]['bayes_mean']:.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def fig_closure_dsm(ctx) -> None:
    C = v2._c(ctx)
    d = _closure_dsm(ctx)
    t = d.t.to_numpy()
    fig, ax = ctx.figure(height=2.3)
    ax.fill_between(t, d.lin_q10, d.lin_q90, color=C["grey"], alpha=0.18, lw=0)
    ax.loglog(t, d.lin_med, "o-", color=C["grey"], lw=1.0, ms=4.0)
    ax.loglog(t, d.grid_med, "s-", color=C["mix"], lw=1.0, ms=4.0)
    ax.text(t[0] * 1.08, float(d.lin_q90.max()) * 1.6, "Gaussian approximation", color=C["grey"], va="bottom", ha="left")
    ax.text(t[0] * 1.08, float(d.grid_med.min()) / 3, "grid BP", color=C["mix"], va="top", ha="left")
    ax.set_xlim(t[0] / 1.2, t[-1] * 1.2)
    lo = float(min(d.grid_med.min(), d.lin_q10.min()))
    ax.set_ylim(lo / 30, float(d.lin_q90.max()) * 30)
    ax.set_xlabel(r"diffusion time $t$")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    ctx.save(fig, "fig_closure")
    print(f"    t=0.05: Gaussian approx. excess median {d.lin_med[0]:.2e} (10-90%: {d.lin_q10[0]:.1e}-{d.lin_q90[0]:.1e}),"
          f" grid {d.grid_med[0]:.1e}, Bayes {d.bayes_mean[0]:.3f}; t=3: {d.lin_med.iloc[-1]:.1e}, grid {d.grid_med.iloc[-1]:.1e}")


def _closure_grid_sweep(ctx, n_seq: int = 2000, L: int = 32, alpha: float = 0.85, batch: int = 200,
                        grids=(51, 101, 201, 401)):
    """The same sequences and seeds as _closure_dsm, with the DSM loss averaged over the twelve levels: Bayes (grid BP
    on 801 points = the reference), grid BP on each N_g of `grids`, and Gaussian messages (the best linear denoiser).
    Per level and per N_g the MEAN over sequences of the excess Delta_t ||S_hat - S||^2 / L (the expected loss), cached."""
    pd = v2._pd()
    path = ctx.REPO / "reports" / "paper-figures" / "data" / f"closure_gridsweep_{n_seq}.csv"
    if path.exists():
        return pd.read_csv(path)
    b = float(np.sqrt((1.0 - alpha ** 2) / 2.0))
    dd = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    S0 = alpha ** dd
    rows = []
    for t in v2.T12:
        rng = np.random.default_rng([20261108, round(t * 1e4)])
        A = np.empty((n_seq, L))
        A[:, 0] = rng.standard_normal(n_seq)
        E = rng.laplace(0.0, b, size=(n_seq, L - 1))
        for i in range(1, L):
            A[:, i] = alpha * A[:, i - 1] + E[:, i - 1]
        mu, D = float(np.exp(-t)), float(1.0 - np.exp(-2.0 * t))
        X = mu * A + np.sqrt(D) * rng.standard_normal((n_seq, L))
        acc = {k: [] for k in ("bayes", "lin") + tuple(f"g{n}" for n in grids)}
        for s0 in range(0, n_seq, batch):
            x = X[s0:s0 + batch]
            s_ref = (mu * v2._grid_bp_means(x, t, alpha, b, 801) - x) / D
            m_lin = mu * (S0 @ np.linalg.solve(mu * mu * S0 + D * np.eye(L), x.T)).T
            acc["bayes"].append(1.0 - D * (s_ref ** 2).mean(axis=1))
            acc["lin"].append(D * (((mu * m_lin - x) / D - s_ref) ** 2).mean(axis=1))
            for n in grids:
                s_n = (mu * v2._grid_bp_means(x, t, alpha, b, n) - x) / D
                acc[f"g{n}"].append(D * ((s_n - s_ref) ** 2).mean(axis=1))
        row = {"t": t, "n_seq": n_seq}
        row.update({k: float(np.concatenate(v).mean()) for k, v in acc.items()})
        rows.append(row)
        print("    t=%-7g " % t + "  ".join(f"{k} {row[k]:.2e}" for k in acc), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def fig_grid_check(ctx) -> None:
    """Grid BP against the Gaussian approximation, in the DSM loss averaged over the twelve noise levels: the Bayes
    loss is a horizontal line (grid BP on 801 points), grid BP on fewer points sits on it, and Gaussian messages
    (the best linear denoiser) sit above it by the cost of the approximation."""
    C = v2._c(ctx)
    d = _closure_grid_sweep(ctx)
    grids = [int(c[1:]) for c in d.columns if c.startswith("g")]
    bayes = float(d.bayes.mean())
    lin = bayes + float(d.lin.mean())
    ys = [bayes + float(d[f"g{n}"].mean()) for n in grids]
    fig, ax = ctx.figure(height=2.3)
    ax.axhline(bayes, color=C["ink"], lw=0.9, ls="-")
    ax.axhline(lin, color=C["grey"], lw=0.9, ls="--")
    ax.semilogx(grids, ys, "s-", color=C["mix"], lw=1.0, ms=4.0)
    ax.semilogx([801], [bayes], "s", color=C["mix"], mfc="white", ms=4.0, mew=0.9)     # the reference, by definition
    ax.set_xticks(grids + [801]); ax.set_xticklabels([str(n) for n in grids] + ["801"]); ax.minorticks_off()
    ax.set_xlim(grids[0] / 1.25, 801 * 1.25)
    gap = lin - bayes
    ax.set_ylim(bayes - 0.28 * gap, lin + 0.35 * gap)
    ax.text(grids[0] / 1.15, lin + 0.05 * gap, "Gaussian approximation", color=C["grey"], va="bottom", ha="left")
    ax.text(801 * 1.2, bayes - 0.05 * gap, "Bayes", color=C["ink"], va="top", ha="right")
    ax.text(grids[0] / 1.15, bayes + 0.07 * gap, "grid BP", color=C["mix"], va="bottom", ha="left")
    xa = 232
    ax.annotate("", xy=(xa, bayes + 0.02 * gap), xytext=(xa, lin - 0.02 * gap),
                arrowprops=dict(arrowstyle="<->", color=C["ink"], lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(xa * 1.1, (bayes + lin) / 2, "cost", color=C["ink"], va="center", ha="left")
    ax.set_xlabel(r"grid points $N_g$")
    ax.set_ylabel("DSM loss")
    ctx.save(fig, "fig_grid_check")
    print(f"    Bayes {bayes:.4f}; Gaussian approx. {lin:.4f} (cost {gap:.2e}); grid BP excess "
          + "  ".join(f"N={n}: {y - bayes:.1e}" for n, y in zip(grids, ys)))


def fig_closure_cost(ctx) -> None:
    """fig_closure_dsm (excess DSM loss against the noise level, grid BP on 401 points and Gaussian messages, medians over
    2,000 sequences, 10-90% shaded) with an arrow for the cost of the Gaussian approximation. Same data."""
    C = v2._c(ctx)
    d = _closure_dsm(ctx)
    t = d.t.to_numpy() / (ctx.T_FINAL if ctx.TIME_T == "t/T" else 1.0)
    fig, ax = ctx.figure(height=2.3)
    ax.fill_between(t, d.lin_q10, d.lin_q90, color=C["grey"], alpha=0.18, lw=0)
    ax.loglog(t, d.lin_med, "o-", color=C["grey"], lw=1.0, ms=4.0)
    ax.loglog(t, d.grid_med, "s-", color=C["mix"], lw=1.0, ms=4.0)
    ax.set_xlim(t[0] / 1.2, t[-1] * 1.2)
    lo = float(min(d.grid_med.min(), d.lin_q10.min()))
    hi = float(d.lin_q90.max())
    ax.set_ylim(lo / 1e3, hi * 3e3)
    ax.text(t[0] * 1.08, hi * 6.0, "Gaussian approximation", color=C["grey"], va="bottom", ha="left")
    ax.text(t[0] * 1.08, float(d.grid_med.iloc[0]) / 60, "grid BP", color=C["mix"], va="top", ha="left")
    i = 2                                                     # t = 0.105: the arrow between the two curves
    top, bot = float(d.lin_med.iloc[i]), float(d.grid_med.iloc[i])
    ax.annotate("", xy=(t[i], bot * 2.5), xytext=(t[i], top / 2.5),
                arrowprops=dict(arrowstyle="<->", color=C["ink"], lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(t[i] * 1.12, float(np.sqrt(top * bot)), "cost", color=C["ink"], va="center", ha="left")
    ax.set_xlabel(r"$t/T$" if ctx.TIME_T == "t/T" else r"diffusion time $t$")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    ctx.save(fig, "fig_closure_cost")


# ======================================================================================= families, delta ==
def fig_families_error_dsm(ctx) -> None:
    """Every kernel family learned by EM (E56; mixture E02a rescored) and the best of E87's six networks, from n = 128
    (open) and 2048 (filled), excess DSM loss, Laplace chain, seed medians."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    d = _dsm(ctx)
    lap, _ = results_series(ctx, d)
    rows = [("mixture", lap["mix"].get(128), lap["mix"].get(2048), C["mix"])]
    for arm in ("fourier", "spline", "rbf", "legendre", "energy", "loglinear2d"):
        s = _med(d, "E56", "laplace", arm)
        rows.append((FAM[arm], s.get(128), s.get(2048), C["nk"] if arm in ("energy", "loglinear2d") else C["mix"]))
    nets = {a: _med(d, "E87", "laplace", a) for a in ("mlp", "window", "tcn", "unet", "transformer", "bigru")}
    best = {n: min(v.get(n) for v in nets.values()) for n in (128, 2048)}
    rows.append(("best network", best[128], best[2048], C["grey"]))
    fig, ax = ctx.figure(height=2.4)
    for i, (lab, a, b, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([b, a], [y, y], color=col, lw=1.2)
        ax.plot(a, y, "o", mfc="white", mec=col, ms=5)
        ax.plot(b, y, "o", color=col, ms=5)
    ax.axvline(float(lap["lin"].median()), color=C["ink"], lw=0.9, ls=":")
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    ax.set_xticks([1e-4, 1e-3, 1e-2]); ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(8e-5, 1.3e-2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_yticks([], minor=True)
    ax.set_xlabel("DSM loss $-$ Bayes loss")
    h = [Line2D([], [], ls="none", marker="o", mfc="white", mec=C["ink"], label=rf"${ctx.NSYM}=128$"),
         Line2D([], [], ls="none", marker="o", color=C["ink"], label=rf"${ctx.NSYM}=2048$"),
         Line2D([], [], color=C["ink"], ls=":", label="linear")]
    # one row above the axes (6 Dec 2026): inside, the dotted line of the best linear denoiser crossed the legend
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    ctx.save(fig, "fig_families_error")


def fig_nonmarkov_delta_dsm(ctx) -> None:
    """Appendix: (a) network excess / first-order EM-BP excess against delta for the second-order chains (E62) and fGn
    (E83), n = 2048, seed medians; (b) fGn against H with the excess of the best first- and second-order chains (E83's
    closed-form floor arms, converted like every other arm)."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    import figs_v4 as v4
    _, _, _, _, _, r62, _, cal = v2._nonmarkov_data(ctx)
    _, _, cal83 = v4._e83(ctx)
    d = _dsm(ctx)
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=2.3)
    a, b = axes
    def med(src, arm, fam):
        x = d[(d.source == src) & (d.arm == arm) & (d.n_chains == 2048) & (d.family == str(fam))]
        return float(x.drop_duplicates(["seed"], keep="last").excess.median())
    for net, col in (("window", C["cnn"]), ("mlp", C["mlp"])):
        xs = [cal[p]["delta_exact"] for p in (0.1, 0.2, 0.3, 0.4, 0.6)]
        ys = [med("E62", net, p) / med("E62", "first", p) for p in (0.1, 0.2, 0.3, 0.4, 0.6)]
        a.loglog(xs, ys, "o-", color=col, lw=0.8, ms=4)
        Hs = (0.3, 0.6, 0.7, 0.8, 0.9)
        xs = [cal83[h]["delta1"] for h in Hs]
        ys = [med("E83", net, h) / med("E83", "first", h) for h in Hs]
        a.loglog(xs, ys, "s", color=col, mfc="white", ms=4.5, ls="none")
    a.axhline(1.0, color=C["ink"], lw=0.8, ls="--")
    a.set_xlabel(r"distance $\delta$ (nats per site)")
    a.set_ylabel("network / first-order kernel")
    a.set_title("(a)", loc="left")
    Hs = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
    for arm, lab, m, col, ls in (("first", "first-order kernel (EM)", "o", C["nk"], "none"), ("pair", "BP on pairs (EM)", "s", C["mix"], "none"),
                                 ("window", "window CNN", "^", C["cnn"], "-"), ("mlp", "global MLP", "o", C["mlp"], "-")):
        b.semilogy(Hs, [med("E83", arm, h) for h in Hs], marker=m, color=col, ls=ls, lw=0.8, ms=4)
    for arm, ls in (("floor1", "-"), ("floor2", "--")):
        hh = [h for h in Hs if h != 0.5]
        b.semilogy(hh, [med("E83", arm, h) for h in hh], color=C["ink"], lw=0.9, ls=ls)
    b.set_xlabel(r"Hurst index $H$")
    b.set_ylabel("DSM loss $-$ Bayes loss")
    b.set_title("(b) fGn", loc="left")
    h = [Line2D([], [], color=C["cnn"], marker="o", label="window CNN"), Line2D([], [], color=C["mlp"], marker="o", label="global MLP"),
         Line2D([], [], color=C["grey"], marker="o", ls="none", label="second-order chains"),
         Line2D([], [], color=C["grey"], marker="s", mfc="white", ls="none", label="fGn"),
         Line2D([], [], color=C["nk"], marker="o", ls="none", label="first-order kernel"),
         Line2D([], [], color=C["mix"], marker="s", ls="none", label="BP on pairs"),
         Line2D([], [], color=C["ink"], label="best first-order chain"), Line2D([], [], color=C["ink"], ls="--", label="best second-order chain")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False, fontsize=7.8)
    ctx.save(fig, "fig_nonmarkov_delta")



def _nonmarkov_med(ctx):
    d = _dsm(ctx)

    def med(src, arm, fam):
        x = d[(d.source == src) & (d.arm == arm) & (d.n_chains == 2048) & (d.family == str(fam))]
        return float(x.drop_duplicates(["seed"], keep="last").excess.median())
    return med


def fig_nonmarkov_fgn_dsm(ctx) -> None:
    """Body, Sec. 4.4 (6 Dec 2026, the user: one simple standard chart, no ratios, no 'best'): fractional Gaussian noise,
    DSM loss above the Bayes loss against the Hurst index H, n = 2048, seed medians over 8 seeds (E83 via E89): the
    first-order and the second-order (pair) mixture kernel learned by EM through BP, the window CNN and the global MLP,
    and (E108, 6 Dec 2026, read by tools/core/read_e108.py into outputs/E108_dsm with E89's formula) E03's transformer on
    the same bundles. A dotted line at H = 1/2, where fGn is white noise, a first-order chain."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    med83 = _nonmarkov_med(ctx)
    e108 = v2._pd().read_csv(ctx.REPO / "outputs" / "E108_dsm" / "dsm.csv")
    assert set(e108.source) == {"E108"} and set(e108.arm) == {"transformer"} and len(e108) == 48, "E108_dsm"

    def med(src, arm, h):
        if src == "E108":
            x = e108[(e108.n_chains == 2048) & (e108.family.astype(str) == str(h))]
            return float(x.drop_duplicates(["seed"], keep="last").excess.median())
        return med83(src, arm, h)
    hs = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
    arms = (("E83", "first", "first-order kernel (EM)", "o", C["mix"], 4.0),
            ("E83", "pair", "second-order kernel (EM)", "s", "#0f3f80", 3.8),
            ("E83", "window", "window CNN", "^", C["cnn"], 4.2),
            ("E83", "mlp", "global MLP", "D", C["mlp"], 3.5),
            ("E108", "transformer", "transformer", "<", GREYS[0], 4.2))
    fig, ax = ctx.figure(1, height=2.35)
    ax.axvline(0.5, color="#cfcfcf", lw=0.8, ls=":", zorder=1)
    for src, arm, lab, m, col, ms in arms:
        ax.semilogy(hs, [med(src, arm, h) for h in hs], marker=m, color=col, lw=1.2, ms=ms, zorder=3)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlim(0.27, 0.93)
    ax.set_xlabel(r"Hurst index $H$")
    ax.set_ylabel(r"DSM loss $-$ Bayes loss")
    fig.legend(handles=[Line2D([], [], color=col, marker=m, lw=1.2, ms=ms, label=lab)
                        for _, _, lab, m, col, ms in arms],
               loc="outside upper center", ncol=2, frameon=False, fontsize=8)
    for src, arm, *_ in arms:
        print(f"    fGn {arm}: " + ", ".join(f"H={h} {med(src, arm, h):.2e}" for h in hs))
    ctx.save(fig, "fig_nonmarkov_fgn")

GRID_TS = (0.005, 0.01, 0.02) + tuple(v2.T12)


def _grid_gauss_means(X: np.ndarray, t: float, alpha: float, N: int, A: float = 8.0) -> np.ndarray:
    """Posterior means of a batch of Gaussian chains (B, L) by grid BP: the recursion of figs_v2._grid_bp_means with
    the Gaussian kernel N(alpha a, 1 - alpha^2) in place of the Laplace one (same grid, same N(0, 1) first site)."""
    mu, D = float(np.exp(-t)), float(1.0 - np.exp(-2.0 * t))
    g = np.linspace(-A, A, N)
    K = np.exp(-((g[:, None] - alpha * g[None, :]) ** 2) / (2.0 * (1.0 - alpha ** 2)))     # K[out, in]
    B, L = X.shape
    ll = -((X[:, :, None] - mu * g[None, None, :]) ** 2) / (2.0 * D)
    ell = np.exp(ll - ll.max(axis=2, keepdims=True))
    fwd = np.empty((L, B, N))
    m = np.exp(-g ** 2 / 2.0)[None, :] * ell[:, 0, :]
    fwd[0] = m / m.sum(axis=1, keepdims=True)
    for i in range(1, L):
        m = (fwd[i - 1] @ K.T) * ell[:, i, :]
        fwd[i] = m / m.sum(axis=1, keepdims=True)
    bwd = np.ones((L, B, N))
    for i in range(L - 2, -1, -1):
        m = (ell[:, i + 1, :] * bwd[i + 1]) @ K
        bwd[i] = m / m.max(axis=1, keepdims=True)
    post = fwd * bwd
    post /= post.sum(axis=2, keepdims=True)
    return np.einsum("lbn,n->bl", post, g)


def _grid_gauss_dsm(ctx, n_seq: int = 2000, L: int = 32, alpha: float = 0.85, batch: int = 200):
    """Grid BP on 101, 201 and 401 points against the exact score -(mu^2 Sigma + Delta I)^{-1} x of the Gaussian chain
    (the chain of Figure 2 with Gaussian steps): per sequence and level, the excess Delta_t ||S_hat - S||^2 / L over
    the Bayes loss; 'ulp' is the excess one double-precision ulp of relative error on S would give. Cached."""
    pd = v2._pd()
    path = ctx.REPO / "reports" / "paper-figures" / "data" / f"grid_gauss_dsm_{n_seq}.csv"
    if path.exists():
        return pd.read_csv(path)
    dd = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    S0 = alpha ** dd
    rows = []
    for t in GRID_TS:
        rng = np.random.default_rng([20261120, round(t * 1e4)])
        A = np.empty((n_seq, L))
        A[:, 0] = rng.standard_normal(n_seq)
        E = rng.normal(0.0, np.sqrt(1.0 - alpha ** 2), size=(n_seq, L - 1))
        for i in range(1, L):
            A[:, i] = alpha * A[:, i - 1] + E[:, i - 1]
        mu, D = float(np.exp(-t)), float(1.0 - np.exp(-2.0 * t))
        X = mu * A + np.sqrt(D) * rng.standard_normal((n_seq, L))
        s_ex = -np.linalg.solve(mu * mu * S0 + D * np.eye(L), X.T).T
        row = {"t": t, "n_seq": n_seq, "ulp": float(D * (2.2e-16 ** 2) * (s_ex ** 2).mean())}
        for N in (101, 201, 401):
            m = np.concatenate([_grid_gauss_means(X[s:s + batch], t, alpha, N) for s in range(0, n_seq, batch)])
            ex = D * (((mu * m - X) / D - s_ex) ** 2).mean(axis=1)
            row.update({f"g{N}_med": float(np.median(ex)), f"g{N}_q90": float(np.quantile(ex, 0.9)),
                        f"g{N}_mean": float(ex.mean())})
        rows.append(row)
        print(f"    t={t:<7g} excess median  101: {row['g101_med']:.1e}  201: {row['g201_med']:.1e}"
              f"  401: {row['g401_med']:.1e}  (ulp {row['ulp']:.1e})")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def fig_grid_gaussian_dsm(ctx) -> None:
    """Appendix C: fig_grid_gaussian in the DSM loss (replaces the thesis exp_01 relative-error sweep)."""
    d = _grid_gauss_dsm(ctx)
    t = d.t.to_numpy() / (ctx.T_FINAL if ctx.TIME_T == "t/T" else 1.0)
    fs = ctx.fs
    fig, ax = ctx.figure(height=2.45)
    for N, c, mk in zip((101, 201, 401), (fs.BLUE_RAMP[0], fs.BLUE_RAMP[2], fs.BLUE_RAMP[4]), "o^s"):
        ax.loglog(t, np.maximum(d[f"g{N}_med"], 1e-40), marker=mk, color=c, lw=1.0, ms=4.0, label=rf"$N_g={N}$")
    ax.loglog(t, d.ulp, color=ctx.GREY, lw=0.8, ls=":")
    ax.text(t[0] * 1.1, float(d.ulp.iloc[0]) / 8, "round-off", color=ctx.GREY, ha="left", va="top", fontsize=9)
    ax.set_ylim(1e-37, 1e-2)
    ax.set_yticks([1e-30, 1e-20, 1e-10])
    ax.set_yticklabels([r"$10^{-30}$", r"$10^{-20}$", r"$10^{-10}$"])
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$t/T$" if ctx.TIME_T == "t/T" else r"diffusion time $t$")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    ax.legend(loc="upper right", frameon=False)
    ctx.save(fig, "fig_grid_gaussian")
    for N in (101, 201, 401):
        ok = t[d[f"g{N}_med"].to_numpy() <= 100 * d.ulp.to_numpy()]
        print(f"    N_g={N}: within 100 ulp of the exact score from t = {ok.min() if len(ok) else 'never'}")


# ========================================================================================== memorization ==
MEM_NS = [32, 128, 512, 2048]
MEM_SEEDS = {0, 1, 2, 3}
MEM_COLS = ["frac_mem", "frac_mem_held", "med_ratio", "sw2", "dsm_train", "dsm_test"]
# (arm, label, marker, line style, filled, colour key in v2._c)
MEM_KERNELS = (("mixture_em", "mixture (EM)", "s", "-", True, "mix"),
               ("energy_em", "neural kernel (EM)", "p", "-", True, "nk"),
               ("energy_clean", "neural kernel (clean)", "p", "--", False, "nk"))
# (net, label, marker, colour: a key of v2._c or a literal), the colours of fig_networks_dsm
MEM_NETS = (("mlp", "global MLP", "o", "mlp"), ("window", "window CNN", "^", "cnn"), ("unet", "U-Net", ">", "#6b8e23"),
            ("transformer", "transformer", "<", GREYS[0]), ("bigru", "BiGRU", "D", GREYS[1]))


def e92_table(ctx):
    """Seed means of E92's metrics by (data, arm, n), as read_e92 computes them; NaN where a seed is missing."""
    d = v2._cat(ctx, "outputs/hpc_E92_*/memorization.csv")
    d = d.drop_duplicates(["data", "seed", "n_chains", "arm"], keep="last")
    g = d.groupby(["data", "arm", "n_chains"])
    m = g[MEM_COLS].mean()
    full = g["seed"].agg(lambda s: set(s) >= MEM_SEEDS)
    m.loc[~full] = np.nan
    if (~full).any():
        print(f"    E92: {int((~full).sum())} (data, arm, n) cells miss a seed -> NaN")
    return m


def fig_memorization_gen(ctx) -> None:
    """Appendix: E92, do the samples copy the training sequences? Fraction of copies, median-distance ratio and sliced W2
    to new draws against n, Laplace chain and Allen-Cahn field; networks at the last (solid) and the validation-selected
    (dashed) checkpoint."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    col = lambda k: C.get(k, k)  # noqa: E731
    m = e92_table(ctx)
    fig, axes = plt.subplots(3, 2, figsize=(ctx.W["full"], 5.6), constrained_layout=True, sharex=True, sharey="row")
    titles = ("(a) Laplace chain", r"(b) Allen–Cahn, $\Theta=0.3$")
    for j, (data, title) in enumerate(zip(("laplace", FIELD), titles)):
        for i, metric in enumerate(("frac_mem", "med_ratio", "sw2")):
            ax = axes[i, j]

            def series(arm):
                try:
                    return m.loc[(data, arm), metric].reindex(MEM_NS)
                except KeyError:
                    return None

            s = series("exact")
            if s is not None:
                ax.plot(s.index, s.values, color=C["grey"], lw=2.6, alpha=0.35, solid_capstyle="butt")
            s = series("empirical")
            if s is not None:
                ax.plot(s.index, s.values, color=C["ink"], ls=":", marker="x", lw=1.0, ms=4.0)
            for net, _, mk, ck in MEM_NETS:
                for suf, ls, mfc in (("_final", "-", None), ("_sel", "--", "white")):
                    s = series(net + suf)
                    if s is not None:
                        ax.plot(s.index, s.values, color=col(ck), ls=ls, marker=mk, lw=0.8, ms=3.2,
                                mfc=mfc or col(ck), mec=col(ck), mew=0.8)
            for arm, _, mk, ls, filled, ck in MEM_KERNELS:
                s = series(arm)
                if s is not None:
                    ax.plot(s.index, s.values, color=col(ck), ls=ls, marker=mk, lw=1.1, ms=4.6,
                            mfc=col(ck) if filled else "white", mec=col(ck), mew=1.0)
            ax.set_xscale("log")
            v2._log2_n(ctx, ax, MEM_NS)
            if metric == "sw2":
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(title, loc="left")
            if i == 2:
                ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("fraction of samples\ncopied from training")
    axes[1, 0].set_ylabel("distance to training set\n/ distance to new draws")
    axes[1, 0].axhline(1.0, color=C["grey"], lw=0.6, ls="-", zorder=0)
    axes[1, 1].axhline(1.0, color=C["grey"], lw=0.6, ls="-", zorder=0)
    axes[2, 0].set_ylabel("sliced $W_2$\nto new draws")
    handles = [Line2D([], [], color=col(ck), marker=mk, ls=ls, lw=1.1, ms=4.6, mfc=col(ck) if f else "white",
                      mec=col(ck), label=lab) for _, lab, mk, ls, f, ck in MEM_KERNELS]
    handles += [Line2D([], [], color=col(ck), marker=mk, lw=0.8, ms=3.2, label=lab) for _, lab, mk, ck in MEM_NETS]
    handles += [Line2D([], [], color=C["ink"], ls=":", marker="x", lw=1.0, ms=4.0, label="empirical optimum"),
                Line2D([], [], color=C["grey"], lw=2.6, alpha=0.35, label="new draws of the chain"),
                Line2D([], [], color=C["ink"], ls="-", lw=0.8, label="last checkpoint"),
                Line2D([], [], color=C["ink"], ls="--", lw=0.8, label="selected checkpoint")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8, handlelength=2.4,
               columnspacing=1.2)
    ctx.save(fig, "fig_memorization_gen")
    for data in ("laplace", FIELD):
        for metric in ("frac_mem", "med_ratio", "sw2"):
            sub = m.xs(data, level="data")[metric].unstack("n_chains").reindex(columns=MEM_NS)
            print(f"    {data} {metric}:\n" + sub.round(3).to_string())


# ============================================================================================ step efficiency ==
# E94 (23 Nov 2026): the step-efficiency and wall-clock figures in the DSM loss. Every checkpoint of every arm was scored
# on one test bundle per seed against the exact score (E89's formula); the y axis is the excess, DSM loss minus the Bayes
# loss of the same bundle. One update = an EM iteration of the mixture, an Adam step of the neural kernel or of a network.
E94_ARMS = (  # (arm, colour key, label, marker, linestyle, filled, ladder, Adam steps per checkpoint, timing arm, s/checkpoint key)
    ("mixture_em", "mix", "mixture (EM)", "s", "-", True, (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800), 1, "em_bp"),
    ("energy_em", "nk", "neural kernel (EM)", "p", "-", True, (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200), 10, "energy"),
    ("energy_clean", "nk", "neural kernel (clean)", "p", "--", False,
     (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2400, 3000), 10, "clean_energy"),
    ("mlp", "mlp", "global MLP", "o", "-", True, (125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000), 1, "mlp"),
    ("window", "cnn", "window CNN", "^", "-", True, (125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000), 1, "window"),
    ("transformer", None, "transformer", "<", "-", True, (125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000), 1, "transformer"),
)


def _e94(ctx):
    """The 16 frozen per-seed files of E94 (outputs/hpc_E94_s0..s15), failed rows dropped."""
    pd = v2._pd()
    d = pd.concat([pd.read_csv(f) for f in sorted((ctx.REPO / "outputs").glob("hpc_E94_s*/rows.csv"))])
    return d[d.failed == 0]


def _e94_ladder(d, arm: str, ladder):
    """Median over seeds of the excess at each ladder point. A fit that stopped on its tolerance before the last point keeps
    its final parameters, so its last scored value is carried forward (it would not change)."""
    a = d[d.arm == arm]
    cols = []
    for _, g in a.groupby("seed"):
        g = g.sort_values("checkpoint")
        cols.append([g[g.checkpoint <= c].excess.iloc[-1] if (g.checkpoint <= c).any() else np.nan for c in ladder])
    return np.nanmedian(np.array(cols, float), axis=0)


def _step_figure_dsm(ctx, out_name: str, wall: bool) -> None:
    from matplotlib.lines import Line2D
    pd = v2._pd()
    C = v2._c(ctx)
    d = _e94(ctx)
    sec = {}
    if wall:
        t = pd.read_csv(ctx.REPO / "outputs" / "hpc_E63" / "timing.csv")
        t = t[(t.what == "update") & (t.n_chains == 2048)].set_index("arm").seconds
        setup = pd.read_csv(ctx.REPO / "outputs" / "hpc_E63" / "timing.csv")
        setup = setup[(setup.what == "setup") & (setup.n_chains == 2048)].set_index("arm").seconds
    fig, ax = ctx.figure(height=2.75)
    handles = []
    for arm, ck, lab, m, ls, filled, ladder, scale, tarm in E94_ARMS:
        col = GREYS[0] if ck is None else C[ck]
        err = _e94_ladder(d, arm, ladder)
        c = np.array(ladder, float)
        x = c * t[tarm] + float(setup.get(tarm, 0.0)) if wall else c * scale
        ax.loglog(x, err, marker=m, ls=ls, color=col, lw=1.0, ms=3.8, mfc=col if filled else "white", mec=col)
        handles.append(Line2D([], [], color=col, marker=m, ls=ls, lw=1.0, ms=3.8, mfc=col if filled else "white", label=lab))
        print(f"    {out_name} {arm:13s} x {x[0]:.3g}..{x[-1]:.3g}  excess {err[0]:.2e} -> min {np.nanmin(err):.2e} "
              f"at x={x[int(np.nanargmin(err))]:.3g}, last {err[-1]:.2e}")
    ax.set_ylim(8e-6, 0.12)
    pow10_y(ax, -5, -1)
    ax.set_xlabel("wall-clock seconds" if wall else "parameter updates")
    ax.set_ylabel("DSM loss $-$ Bayes loss")
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=8, handlelength=2.2,
               columnspacing=1.0)
    ctx.save(fig, out_name)


def fig_steps_dsm(ctx) -> None:
    _step_figure_dsm(ctx, "fig_steps", wall=False)


def fig_wall_dsm(ctx) -> None:
    _step_figure_dsm(ctx, "fig_wall", wall=True)


# ============================================================================== E93: one protocol, d = 32 ==
E93_ARMS = (("mixture_em", "mixture (EM)", "s", "-", True, "mix"), ("kernel_em", "neural kernel (EM)", "p", "-", True, "nk"),
            ("kernel_clean", "neural kernel (clean)", "p", "--", False, "nk"), ("mlp", "global MLP", "o", "-", True, "mlp"),
            ("window", "window CNN", "^", "-", True, "cnn"), ("transformer", "transformer", "<", "-", True, None))


def _e93_d32(ctx):
    """Seed medians of the excess DSM loss per (chain, arm, n) from E93's frozen d = 32 outputs (every arm on the same 8
    seeds, n and test bundle), with the n = 32768 cells when their outputs are in."""
    import glob
    pd = v2._pd()
    fs = []
    for chain in ("laplace", "field"):
        fs += glob.glob(str(ctx.REPO / "outputs" / f"hpc_E93_{chain}_d32" / "rows.csv"))
        fs += glob.glob(str(ctx.REPO / "outputs" / f"hpc_E93_{chain}_d32_n32768" / "rows.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[(d.d == 32) & (d.failed.fillna(0) == 0)]
    return d.groupby(["dataset", "arm", "n"]).excess.median(), d


def _fig_results_e93(ctx, out_name, keep, arrow, height=2.5) -> None:
    """Excess DSM loss against n from E93's d = 32 slice, both chains; `keep` selects the arms of E93_ARMS; with
    `arrow`, the gap between the clean-data and the EM neural kernel at n = 2048."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    med, d = _e93_d32(ctx)
    arms = [a for a in E93_ARMS if a[0] in keep]
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=height, sharey=True)
    ns = sorted(d.n.unique())
    for ax, chain, title in zip(axes, ("laplace", "field"), ("(a) Laplace chain", r"(b) Allen–Cahn, $\Theta=0.3$")):
        ax.axhline(float(med[chain]["lmmse"].median()), color=C["ink"], lw=0.9, ls=":")
        for arm, _, m, ls, filled, ck in arms:
            s = med[chain][arm]
            col = GREYS[0] if ck is None else C[ck]
            ax.loglog(s.index, s.values, marker=m, ls=ls, color=col, lw=1.0, ms=4.5, mfc=col if filled else "white",
                      mec=col, mew=1.0)
        if arrow:
            lo, hi = float(med[chain]["kernel_clean"][2048]), float(med[chain]["kernel_em"][2048])
            ax.annotate("", xy=(2048 * 1.32, hi), xytext=(2048 * 1.32, lo),
                        arrowprops=dict(arrowstyle="<|-|>", color=C["nk"], lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
        v2._log2_n(ctx, ax, ns)
        ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
        ax.set_title(title, loc="left")
    axes[0].set_ylim(8e-7, 0.25)
    pow10_y(axes[0], -6, -1)
    axes[0].set_ylabel("DSM loss $-$ Bayes loss")
    handles = [Line2D([], [], color=(GREYS[0] if ck is None else C[ck]), marker=m, ls=ls, lw=1.0, ms=4.5,
                      mfc=((GREYS[0] if ck is None else C[ck]) if f else "white"), label=lab)
               for _, lab, m, ls, f, ck in arms]
    handles.append(Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="linear"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8.5, handlelength=2.4,
               columnspacing=1.4)
    ctx.save(fig, out_name)
    for chain in ("laplace", "field"):
        g = d[d.dataset == chain]
        print(f"    {chain}: seeds {sorted(g.seed.unique())} n {ns}; seeds per (arm, n) "
              f"{sorted(set(g.groupby(['arm', 'n']).seed.nunique()))}")
        for arm, *_ in arms:
            print(f"      {arm:13s} " + " ".join(f"{v:.2e}" for v in med[chain][arm].reindex(ns).to_numpy()))


E93_ALL = tuple(a[0] for a in E93_ARMS)


def fig_results_e93(ctx) -> None:
    """Fig. 5 of draft.tex from E93 alone: kernels by EM, MLP, window CNN, transformer, best linear (no clean kernel)."""
    _fig_results_e93(ctx, "fig_results_e93", [a for a in E93_ALL if a != "kernel_clean"], arrow=False)


def fig_results_e93_clean(ctx) -> None:
    """The same with the neural kernel fitted on clean sequences and the arrow (draft-updated's Fig. 4)."""
    _fig_results_e93(ctx, "fig_results_e93_clean", E93_ALL, arrow=True)


def fig_clean_vs_em_e93(ctx) -> None:
    """draft.tex's clean-vs-EM appendix figure from E93: the neural kernel by EM from noisy sequences against the same
    kernel fitted on the clean sequences, both chains, best linear dotted, the arrow at n = 2048."""
    _fig_results_e93(ctx, "fig_clean_vs_em_e93", ("kernel_em", "kernel_clean"), arrow=True, height=2.3)
    med, _ = _e93_d32(ctx)
    for chain in ("laplace", "field"):
        r = med[chain]["kernel_em"] / med[chain]["kernel_clean"]
        print(f"    {chain} EM / clean: " + " ".join(f"{n}:{v:.1f}" for n, v in r.items()))


def fig_length_e93(ctx, n: int = 2048) -> None:
    """E93's sequence-length axis: excess DSM loss against d = 16, 32, 64, 128 at fixed n (2048, the size of P4 and
    P5), both chains, every arm on the same 8 seeds and test bundle per (chain, d); best linear dotted."""
    import glob
    from matplotlib.lines import Line2D
    pd = v2._pd()
    C = v2._c(ctx)
    fs = [f for chain in ("laplace", "field") for f in glob.glob(str(ctx.REPO / "outputs" / f"hpc_E93_{chain}_d*" / "rows.csv"))
          if not f.endswith("_n32768/rows.csv")]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[(d.n == n) & (d.failed.fillna(0) == 0)]
    med = d.groupby(["dataset", "arm", "d"]).excess.median()
    ds = sorted(d.d.unique())
    assert ds == [16, 32, 64, 128], ds
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=2.3, sharey=True)
    for ax, chain, title in zip(axes, ("laplace", "field"), ("(a) Laplace chain", r"(b) Allen–Cahn, $\Theta=0.3$")):
        lin = med[chain]["lmmse"].reindex(ds)
        ax.loglog(ds, lin.values, color=C["ink"], lw=0.9, ls=":")
        for arm, _, m, ls, filled, ck in E93_ARMS:
            s = med[chain][arm].reindex(ds)
            col = GREYS[0] if ck is None else C[ck]
            ax.loglog(ds, s.values, marker=m, ls=ls, color=col, lw=1.0, ms=4.5, mfc=col if filled else "white",
                      mec=col, mew=1.0)
        ax.set_xticks(ds)
        ax.set_xticklabels([str(v) for v in ds])
        ax.xaxis.set_minor_formatter(__import__("matplotlib.ticker", fromlist=["NullFormatter"]).NullFormatter())
        ax.set_xlim(ds[0] / 1.3, ds[-1] * 1.3)
        ax.set_xlabel("sequence length $d$")
        ax.set_title(title, loc="left")
    axes[0].set_ylim(2e-6, 0.2)
    pow10_y(axes[0], -5, -1)
    axes[0].set_ylabel("DSM loss $-$ Bayes loss")
    handles = [Line2D([], [], color=(GREYS[0] if ck is None else C[ck]), marker=m, ls=ls, lw=1.0, ms=4.5,
                      mfc=((GREYS[0] if ck is None else C[ck]) if f else "white"), label=lab)
               for _, lab, m, ls, f, ck in E93_ARMS]
    handles.append(Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="linear"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8.5, handlelength=2.4,
               columnspacing=1.4)
    ctx.save(fig, "fig_length_e93")
    for chain in ("laplace", "field"):
        g = d[d.dataset == chain]
        print(f"    {chain} n={n}: seeds per (arm, d) {sorted(set(g.groupby(['arm', 'd']).seed.nunique()))}")
        for arm, *_ in E93_ARMS + (("lmmse",),):
            print(f"      {arm:13s} " + " ".join(f"{v:.2e}" for v in med[chain][arm].reindex(ds).to_numpy()))


def _e93_field_series(ctx):
    """Panel (d) of the summary from E93 (field, d = 32): seed medians of the excess per n for the four models of the
    panel, the best linear denoiser, and the Bayes loss of each seed's test bundle."""
    med, d = _e93_d32(ctx)
    f = d[d.dataset == "field"]
    spread = float(f.groupby("seed").bayes.agg(lambda x: x.max() - x.min()).max())
    assert spread <= 1e-9, f"E93 field: Bayes loss not constant within a seed ({spread:.2e})"
    out = {k: med["field"][arm] for k, arm in (("mlp", "mlp"), ("transformer", "transformer"), ("cnn", "window"),
                                               ("nk", "kernel_em"), ("lin", "lmmse"))}
    out["bayes"] = f.groupby("seed").bayes.first()
    return out


# ============================================================================== summary v6 (26 Nov 2026) ==
# Jerome's email of 26 Nov 2026: (a) the Markov chain and its noising (the posterior's factor graph without the BP
# messages, and one sequence at t/T = 0 and t/T = 1 below it); (b) a standard denoiser against BP with the kernel learned
# inside it; (c) the former panel (d), DSM loss against n on the field; (d) the same models against parameter updates
# (E94, Laplace chain, n = 2048). T = 3, the largest of the twelve noise levels.
T_FINAL = 3.0
V6_ARMS = (("mlp", "global MLP", "o", "mlp"), ("transformer", "transformer", "<", None),
           ("window", "window CNN", "^", "cnn"), ("energy_em", "neural kernel (EM)", "p", "nk"))


def _factor_graph_v6(ax, C) -> None:
    """The posterior's factor graph without the BP messages: clean a_k (white), noisy x_k (grey), kernel factors K
    between neighbours and noise factors l_t under each site."""
    from matplotlib.patches import Circle, Rectangle
    ax.set_xlim(0, 10); ax.set_ylim(0.0, 6.4); ax.set_aspect("equal"); ax.axis("off")
    xs = (1.2, 4.3, 8.8)
    r, sq, yh, yo = 1.0, 0.5, 4.6, 1.1
    ink = C["ink"]
    for x, la, lx in zip(xs, (r"$a_1$", r"$a_2$", r"$a_d$"), (r"$x_1$", r"$x_2$", r"$x_d$")):
        ax.plot([x, x], [yo + r, yh - r], color=ink, lw=0.8, zorder=1)
        ax.add_patch(Rectangle((x - sq / 2, (yo + yh) / 2 - sq / 2), sq, sq, fc=ink, zorder=2))
        ax.add_patch(Circle((x, yh), r, fc="white", ec=ink, lw=0.9, zorder=3))
        ax.add_patch(Circle((x, yo), r, fc="#d9d9d9", ec=ink, lw=0.9, zorder=3))
        ax.text(x, yh, la, ha="center", va="center", fontsize=8, zorder=4)
        ax.text(x, yo, lx, ha="center", va="center", fontsize=8, zorder=4)
    xm = (xs[0] + xs[1]) / 2
    ax.plot([xs[0] + r, xs[1] - r], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.add_patch(Rectangle((xm - sq / 2, yh - sq / 2), sq, sq, fc=ink, zorder=2))
    ax.plot([xs[1] + r, xs[1] + r + 0.5], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.plot([xs[2] - r - 0.5, xs[2] - r], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.text((xs[1] + xs[2]) / 2, yh - 0.05, r"$\cdots$", ha="center", va="center", fontsize=9)
    ax.text(xm, yh + 0.55, r"$K$", ha="center", va="bottom", fontsize=8)
    ax.text(xs[0] + 0.45, (yo + yh) / 2, r"$\ell_t$", ha="left", va="center", fontsize=8)


def _factor_graph_v8(ax, C) -> None:
    """v6's factor graph with one more site shown (a_1, a_2, a_3, ..., a_d), for the wider panel (a) of v8."""
    from matplotlib.patches import Circle, Rectangle
    xs = (1.2, 4.3, 7.4, 11.9)
    ax.set_xlim(0, 13.1); ax.set_ylim(0.0, 6.4); ax.set_aspect("equal"); ax.axis("off")
    r, sq, yh, yo = 1.0, 0.5, 4.6, 1.1
    ink = C["ink"]
    names = (("1", "1"), ("2", "2"), ("3", "3"), ("d", "d"))
    for x, (i, j) in zip(xs, names):
        ax.plot([x, x], [yo + r, yh - r], color=ink, lw=0.8, zorder=1)
        ax.add_patch(Rectangle((x - sq / 2, (yo + yh) / 2 - sq / 2), sq, sq, fc=ink, zorder=2))
        ax.add_patch(Circle((x, yh), r, fc="white", ec=ink, lw=0.9, zorder=3))
        ax.add_patch(Circle((x, yo), r, fc="#d9d9d9", ec=ink, lw=0.9, zorder=3))
        ax.text(x, yh, rf"$a_{i}$", ha="center", va="center", fontsize=8, zorder=4)
        ax.text(x, yo, rf"$x_{j}$", ha="center", va="center", fontsize=8, zorder=4)
    for xa, xb in zip(xs[:2], xs[1:3]):                       # kernel factors between the shown neighbours
        xm = (xa + xb) / 2
        ax.plot([xa + r, xb - r], [yh, yh], color=ink, lw=0.8, zorder=1)
        ax.add_patch(Rectangle((xm - sq / 2, yh - sq / 2), sq, sq, fc=ink, zorder=2))
    ax.plot([xs[2] + r, xs[2] + r + 0.5], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.plot([xs[3] - r - 0.5, xs[3] - r], [yh, yh], color=ink, lw=0.8, zorder=1)
    ax.text((xs[2] + xs[3]) / 2, yh - 0.05, r"$\cdots$", ha="center", va="center", fontsize=9)
    ax.text((xs[0] + xs[1]) / 2, yh + 0.55, r"$K$", ha="center", va="bottom", fontsize=8)
    ax.text(xs[0] + 0.45, (yo + yh) / 2, r"$\ell_t$", ha="left", va="center", fontsize=8)


def _loop_diagram_v6(ax, C, kern_img, G) -> None:
    """Panel (b): top, a standard denoiser (a network maps x to the score, trained on the DSM loss); bottom, BP maps x to
    the score with the kernel inside it, and only the kernel is learned (by EM)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    ink, blue = C["ink"], C["nk"]
    ax.set_xlim(0, 10); ax.set_ylim(-1.2, 11.6); ax.axis("off")

    def box(xc, yc, w, h, txt=None, fc="white", ec=ink, lw=0.9, fs=8):
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.35",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        if txt:
            ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs, zorder=3)

    def arrow(p, q, rad=0.0, col=ink, lw=0.9):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, zorder=4,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    # top: standard denoiser
    yt = 8.4
    ax.text(0.0, 11.1, "standard denoiser", ha="left", va="center", fontsize=7.5, style="italic")
    box(0.9, yt, 1.5, 1.4, r"$\mathbf{x}$", fc="#d9d9d9")
    box(4.7, yt, 3.4, 1.4, "network")
    box(8.85, yt, 1.9, 1.4, r"$\widehat{\mathbf{S}}_t$")
    arrow((1.65, yt), (3.0, yt)); arrow((6.4, yt), (7.9, yt))
    arrow((8.85, yt + 0.7), (5.2, yt + 0.7), rad=0.55)
    ax.text(7.0, 10.25, r"$L_{\rm DSM}$", ha="center", va="bottom", fontsize=8)

    # bottom: BP with the kernel inside it
    yb, hb = 3.1, 4.9
    ax.text(0.0, 6.55, "kernel inside BP", ha="left", va="center", fontsize=7.5, style="italic")
    box(0.9, yb, 1.5, 1.4, r"$\mathbf{x}$", fc="#d9d9d9")
    box(4.7, yb, 3.4, hb, ec=blue, lw=1.2)
    ax.text(4.7, yb + hb / 2 - 0.55, "BP", ha="center", va="center", fontsize=8, zorder=3)
    box(8.85, yb, 1.9, 1.4, r"$\widehat{\mathbf{S}}_t$")
    arrow((1.65, yb), (3.0, yb)); arrow((6.4, yb), (7.9, yb))
    ins = ax.inset_axes([3.45, yb - hb / 2 + 0.35, 2.5, 3.25], transform=ax.transData, zorder=3)
    ins.imshow(kern_img, origin="lower", extent=(G[0], G[-1], G[0], G[-1]), cmap="Blues", aspect="auto",
               interpolation="nearest", vmin=0, vmax=1)
    ins.set_xticks([]); ins.set_yticks([]); ins.set_xticks([], minor=True); ins.set_yticks([], minor=True)
    for sp in ins.spines.values():
        sp.set_linewidth(0.6)
    ins.text(0.07, 0.93, r"$K$", transform=ins.transAxes, ha="left", va="top", fontsize=8)
    arrow((6.0, yb - hb / 2 - 0.05), (3.4, yb - hb / 2 - 0.05), rad=-0.45, col=blue, lw=1.0)
    ax.text(4.7, -0.15, "EM", ha="center", va="top", fontsize=8, color=blue)


def fig_summary_v6(ctx) -> None:
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    blue = C["nk"]
    kern, c, e58 = _learned_field_kernel(ctx)
    grid = c["grid"]
    a, xi = _summary_example(kern, c, e58)
    d_sites = len(a)
    k = np.arange(1, d_sites + 1)

    fig = ctx.plt.figure(figsize=(ctx.W["full"], 2.75))
    outer = fig.add_gridspec(1, 7, width_ratios=[1.45, 0.16, 1.55, 0.50, 1.18, 0.62, 1.18], wspace=0.0,
                             left=0.012, right=0.995, bottom=0.15, top=0.9)

    # (a) the chain and its noising
    ga = outer[0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.30)
    axg = fig.add_subplot(ga[0])
    _factor_graph_v6(axg, C)
    axg.set_title("(a) data and noise", loc="left", fontsize=9)
    gr = ga[1].subgridspec(1, 3, width_ratios=[1.0, 0.30, 1.0], wspace=0.0)
    for j, (col, t) in enumerate(((0, 0.0), (2, T_FINAL))):
        ax = fig.add_subplot(gr[col])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.7, marker="o", ms=1.2)
        ax.set_xlim(0.3, d_sites + 0.7); ax.set_ylim(-3.0, 3.0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xticks([], minor=True); ax.set_yticks([], minor=True)
        ax.set_xlabel(rf"$t/T={t / T_FINAL:g}$", labelpad=2, fontsize=8)
    axr = fig.add_subplot(gr[1]); axr.axis("off"); axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    from matplotlib.patches import FancyArrowPatch
    axr.add_patch(FancyArrowPatch((0.12, 0.5), (0.88, 0.5), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                  color=C["ink"]))

    # (b) a standard denoiser against BP with the learned kernel inside
    lk = kern.log_transition_matrix(grid)                 # [out, in]
    sel = np.abs(grid) <= 2.6
    G = grid[sel]
    img = np.exp(lk[np.ix_(sel, sel)])
    img = img / img.max(axis=0, keepdims=True)
    axb = fig.add_subplot(outer[2])
    _loop_diagram_v6(axb, C, img, G)
    axb.set_title("(b) two denoisers", loc="left", fontsize=9)

    # (c) the DSM loss against n on the field (the former panel (d))
    axd = fig.add_subplot(outer[4])
    fld = _e93_field_series(ctx)
    bayes = float(fld["bayes"].median())
    lin = float(fld["lin"].median())
    series = (("mlp", "global MLP", "o", C["mlp"]), ("transformer", "transformer", "<", GREYS[0]),
              ("cnn", "window CNN", "^", C["cnn"]), ("nk", "neural kernel (EM)", "p", blue))
    axd.axhline(bayes, color=C["ink"], lw=0.9, ls="-")
    axd.axhline(bayes + lin, color=C["ink"], lw=0.9, ls="--")
    for key, lab, m, col in series:
        s_ = fld[key]
        axd.semilogx(s_.index, bayes + s_.values, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col, mec=col,
                     label=lab)
    v2._log2_n(ctx, axd, [32, 512, 8192])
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
          for key, lab, m, col in series]
    axd.legend(handles=hd, loc="center right", frameon=False, fontsize=6.5, handlelength=1.8, borderaxespad=0.2,
               labelspacing=0.2, bbox_to_anchor=(1.0, 0.56))

    # (d) the excess DSM loss against parameter updates (E94, Laplace chain, n = 2048), the same models
    axs = fig.add_subplot(outer[6])
    d94 = _e94(ctx)
    by_arm = {a_[0]: a_ for a_ in E94_ARMS}
    for arm, lab, m, ck in V6_ARMS:
        _, _, _, _, _, _, ladder, scale, _ = by_arm[arm]
        col = GREYS[0] if ck is None else C[ck]
        err = _e94_ladder(d94, arm, ladder)
        axs.loglog(np.array(ladder, float) * scale, err, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col,
                   mec=col)
        print(f"    summary v6 (d) {arm:12s} first {err[0]:.2e} last {err[-1]:.2e}")
    axs.set_ylim(1e-4, 0.12)
    pow10_y(axs, -4, -1)
    axs.set_xlim(60, 5e4)
    axs.set_xlabel("parameter updates", labelpad=1)
    axs.set_ylabel(r"DSM loss $-$ Bayes", labelpad=1)
    axs.set_title(rf"(d) Laplace chain, ${ctx.NSYM}=2048$", loc="left", fontsize=9)

    ctx.save(fig, "fig_summary_v6")


# ============================================================================== summary v7 (5 Dec 2026) ==
# Panel (b) redrawn at twice the size: the same noisy sequence goes into a network (trained on the DSM loss) or into BP,
# whose forward and backward messages use the kernel K, learned by EM from the posterior of neighbouring pairs. Two rows:
# (a) data and noise | (b) the two denoisers; (c) DSM loss against n | (d) against parameter updates.

V7_GEOM = dict(xlim=22.0, xin=1.6, thumb_w=3.0, xl=4.4, xr=16.6, xout=20.1, out_w=2.6, kx_off=0.55, ks=3.0,
               cx=(9.9, 12.55, 15.2))
V8_GEOM = dict(xlim=18.2, xin=1.35, thumb_w=2.6, xl=3.7, xr=14.8, xout=16.9, out_w=2.4, kx_off=0.45, ks=2.7,
               cx=(8.55, 11.0, 13.45))   # v7's drawing, horizontally tighter, for a panel as wide as (d)


def _loop_diagram_v7(ax, C, kern_img, G, k, x_thumb, geom=None) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
    g = dict(V7_GEOM, **(geom or {}))
    ink, blue, grey = C["ink"], C["nk"], "#d9d9d9"
    ax.set_xlim(0, g["xlim"]); ax.set_ylim(0, 12.0); ax.set_aspect("equal"); ax.axis("off")

    def box(xc, yc, w, h, txt=None, fc="white", ec=ink, lw=0.9, fs=8, r=0.35):
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        if txt:
            ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs, zorder=3)

    def arrow(p, q, rad=0.0, col=ink, lw=0.9, ms=7, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col, zorder=4,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, linestyle=ls))

    def thumb(xc, yc):
        ins = ax.inset_axes([xc - g["thumb_w"] / 2, yc - 1.15, g["thumb_w"], 2.3], transform=ax.transData, zorder=3)
        ins.plot(k, x_thumb, color=ink, lw=0.6, marker="o", ms=1.0)
        ins.set_xlim(0.3, len(k) + 0.7); ins.set_ylim(-3.2, 3.2)
        ins.set_xticks([]); ins.set_yticks([]); ins.set_xticks([], minor=True); ins.set_yticks([], minor=True)
        for sp in ins.spines.values():
            sp.set_linewidth(0.6)
        ax.text(xc, yc + 1.3, r"$\mathbf{x}$", ha="center", va="bottom", fontsize=8)

    xin, xl, xr, xout = g["xin"], g["xl"], g["xr"], g["xout"]   # input, box left/right edges, output
    tin, tout = xin + g["thumb_w"] / 2 + 0.2, xout - g["out_w"] / 2
    # ---- top lane: a network trained on the DSM loss ----------------------------------------------------------
    yt = 8.4
    ax.text(0.0, 11.65, "standard denoiser", ha="left", va="center", fontsize=7.5, style="italic")
    thumb(xin, yt)
    box((xl + xr) / 2, yt, xr - xl, 2.9)
    layers = (4, 5, 5, 4)                              # a small fully connected network
    xs_l = np.linspace(xl + 1.6, xr - 1.6, len(layers))
    pts = [[(xx, yt + (j - (n - 1) / 2) * 0.58) for j in range(n)] for xx, n in zip(xs_l, layers)]
    for A, B in zip(pts[:-1], pts[1:]):
        for p_ in A:
            for q_ in B:
                ax.plot([p_[0], q_[0]], [p_[1], q_[1]], color="#b5b5b5", lw=0.3, zorder=2.5)
    for L in pts:
        for p_ in L:
            ax.add_patch(Circle(p_, 0.17, fc="white", ec=ink, lw=0.5, zorder=3))
    box(xout, yt, g["out_w"], 1.7, r"$\widehat{\mathbf{S}}_t$")
    arrow((tin, yt), (xl, yt)); arrow((xr, yt), (tout, yt))
    arrow((xout, yt + 0.85), ((xl + xr) / 2 + 1.0, yt + 1.45), rad=0.38, lw=0.9)
    ax.text((xl + xr) / 2 + 3.2, 11.65, r"$L_{\rm DSM}$", ha="center", va="center", fontsize=8)

    # ---- bottom lane: BP with the kernel K inside, learned by EM -----------------------------------------------
    yb, hb = 3.45, 4.9
    ax.text(0.0, 6.45, "kernel inside BP", ha="left", va="center", fontsize=7.5, style="italic")
    thumb(xin, yb)
    box((xl + xr) / 2, yb, xr - xl, hb, ec=blue, lw=1.2)
    ax.text(xr - 0.45, yb + hb / 2 - 0.45, "BP", ha="right", va="center", fontsize=8, color=blue, zorder=3)
    # the learned kernel, a heat map
    kx, ky, ks = xl + g["kx_off"], yb - 1.5, g["ks"]
    ins = ax.inset_axes([kx, ky, ks, ks], transform=ax.transData, zorder=3)
    ins.imshow(kern_img, origin="lower", extent=(G[0], G[-1], G[0], G[-1]), cmap="Blues", aspect="auto",
               interpolation="nearest", vmin=0, vmax=1)
    ins.set_xticks([]); ins.set_yticks([]); ins.set_xticks([], minor=True); ins.set_yticks([], minor=True)
    for sp in ins.spines.values():
        sp.set_linewidth(0.6)
    ax.text(kx + ks / 2, ky + ks + 0.15, r"$K$", ha="center", va="bottom", fontsize=8, zorder=3)
    # the chain and its messages
    cx = list(g["cx"])
    cy = yb - 0.15
    for xx, lab in zip(cx, (r"$a_{k-1}$", r"$a_k$", r"$a_{k+1}$")):
        ax.add_patch(Circle((xx, cy), 0.78, fc="white", ec=ink, lw=0.8, zorder=3))
        ax.text(xx, cy, lab, ha="center", va="center", fontsize=6, zorder=4)
    for xa, xb in zip(cx[:-1], cx[1:]):
        xm = (xa + xb) / 2
        ax.plot([xa + 0.78, xb - 0.78], [cy, cy], color=ink, lw=0.7, zorder=2)
        ax.add_patch(Rectangle((xm - 0.22, cy - 0.22), 0.44, 0.44, fc=ink, zorder=3))
        arrow((xa + 0.2, cy + 0.95), (xb - 0.2, cy + 0.95), rad=-0.35, col=ink, lw=0.8, ms=6)
        arrow((xb - 0.2, cy - 0.95), (xa + 0.2, cy - 0.95), rad=-0.35, col=ink, lw=0.8, ms=6)
    ax.text(cx[0] + 1.2, cy + 1.95, r"$f$", ha="center", va="center", fontsize=7.5)
    ax.text(cx[0] + 1.2, cy - 1.95, r"$b$", ha="center", va="center", fontsize=7.5)
    arrow((kx + ks, cy), (cx[0] - 0.82, cy), col=blue, lw=0.9, ms=6)            # K enters the messages
    box(xout, yb, g["out_w"], 1.7, r"$\widehat{\mathbf{S}}_t$")
    arrow((tin, yb), (xl, yb)); arrow((xr, yb), (tout, yb))
    # EM: pair posteriors of the chain go back to K
    arrow((cx[1], yb - hb / 2 - 0.02), (kx + ks / 2, yb - hb / 2 - 0.02), rad=-0.30, col=blue, lw=1.0)
    ax.text((cx[1] + kx + ks / 2) / 2, 0.05, "EM", ha="center", va="top", fontsize=8, color=blue)


def _summary_cd(ctx, C, axd, axs) -> None:
    """Panels (c) E93 field DSM loss against n and (d) E94 Laplace excess against parameter updates (v6, v7, v8)."""
    from matplotlib.lines import Line2D
    blue = C["nk"]
    fld = _e93_field_series(ctx)
    bayes = float(fld["bayes"].median())
    lin = float(fld["lin"].median())
    series = (("mlp", "global MLP", "o", C["mlp"]), ("transformer", "transformer", "<", GREYS[0]),
              ("cnn", "window CNN", "^", C["cnn"]), ("nk", "neural kernel (EM)", "p", blue))
    axd.axhline(bayes, color=C["ink"], lw=0.9, ls="-")
    axd.axhline(bayes + lin, color=C["ink"], lw=0.9, ls="--")
    for key, lab, m, col in series:
        s_ = fld[key]
        axd.semilogx(s_.index, bayes + s_.values, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col, mec=col)
    v2._log2_n(ctx, axd, [32, 512, 8192])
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
          for key, lab, m, col in series]
    axd.legend(handles=hd, loc="center right", frameon=False, fontsize=6.5, handlelength=1.8, borderaxespad=0.2,
               labelspacing=0.2, bbox_to_anchor=(1.0, 0.56))

    d94 = _e94(ctx)
    by_arm = {a_[0]: a_ for a_ in E94_ARMS}
    for arm, lab, m, ck in V6_ARMS:
        _, _, _, _, _, _, ladder, scale, _ = by_arm[arm]
        col = GREYS[0] if ck is None else C[ck]
        err = _e94_ladder(d94, arm, ladder)
        axs.loglog(np.array(ladder, float) * scale, err, marker=m, ls="-", color=col, lw=1.0, ms=3.6, mfc=col,
                   mec=col)
    axs.set_ylim(1e-4, 0.12)
    pow10_y(axs, -4, -1)
    axs.set_xlim(60, 5e4)
    axs.set_xlabel("parameter updates", labelpad=1)
    axs.set_ylabel(r"DSM loss $-$ Bayes", labelpad=1)
    axs.set_title(rf"(d) Laplace chain, ${ctx.NSYM}=2048$", loc="left", fontsize=9)


def fig_summary_v7(ctx) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    C = v2._c(ctx)
    blue = C["nk"]
    kern, c, e58 = _learned_field_kernel(ctx)
    grid = c["grid"]
    a, xi = _summary_example(kern, c, e58)
    d_sites = len(a)
    k = np.arange(1, d_sites + 1)

    fig = ctx.plt.figure(figsize=(ctx.W["full"], 4.55))
    top = fig.add_gridspec(1, 2, width_ratios=[2.15, 4.6], wspace=0.04, left=0.012, right=0.995, bottom=0.535, top=0.945)
    bot = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.36, 1.0], wspace=0.0, left=0.075, right=0.995, bottom=0.075,
                           top=0.43)

    # (a) the chain and its noising
    ga = top[0].subgridspec(2, 1, height_ratios=[1.0, 0.8], hspace=0.22)
    axg = fig.add_subplot(ga[0])
    _factor_graph_v6(axg, C)
    axg.set_title("(a) data and noise", loc="left", fontsize=9)
    gr = ga[1].subgridspec(1, 3, width_ratios=[1.0, 0.30, 1.0], wspace=0.0)
    for col, t in ((0, 0.0), (2, T_FINAL)):
        ax = fig.add_subplot(gr[col])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.7, marker="o", ms=1.2)
        ax.set_xlim(0.3, d_sites + 0.7); ax.set_ylim(-3.0, 3.0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xticks([], minor=True); ax.set_yticks([], minor=True)
        ax.set_xlabel(rf"$t/T={t / T_FINAL:g}$", labelpad=2, fontsize=8)
    axr = fig.add_subplot(gr[1]); axr.axis("off"); axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    axr.add_patch(FancyArrowPatch((0.12, 0.5), (0.88, 0.5), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                  color=C["ink"]))

    # (b) the two denoisers, large
    lk = kern.log_transition_matrix(grid)
    sel = np.abs(grid) <= 2.6
    G = grid[sel]
    img = np.exp(lk[np.ix_(sel, sel)])
    img = img / img.max(axis=0, keepdims=True)
    t_thumb = 0.3 * T_FINAL
    x_thumb = np.exp(-t_thumb) * a + np.sqrt(1.0 - np.exp(-2.0 * t_thumb)) * xi
    axb = fig.add_subplot(top[1])
    _loop_diagram_v7(axb, C, img, G, k, x_thumb)
    axb.set_title("(b) two denoisers", loc="left", fontsize=9)

    # (c) and (d): as in v6
    _summary_cd(ctx, C, fig.add_subplot(bot[0]), fig.add_subplot(bot[2]))

    ctx.save(fig, "fig_summary_v7")


def fig_summary_v8(ctx) -> None:
    """v7 with the two rows in the same two columns: (a) as wide as (c) and left-aligned with it, (b) as wide as (d)."""
    from matplotlib.patches import FancyArrowPatch
    C = v2._c(ctx)
    kern, c, e58 = _learned_field_kernel(ctx)
    grid = c["grid"]
    a, xi = _summary_example(kern, c, e58)
    d_sites = len(a)
    k = np.arange(1, d_sites + 1)

    fig = ctx.plt.figure(figsize=(ctx.W["full"], 4.55))
    bot = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.36, 1.0], wspace=0.0, left=0.075, right=0.995, bottom=0.075,
                           top=0.43)
    axd, axs = fig.add_subplot(bot[0]), fig.add_subplot(bot[2])
    _summary_cd(ctx, C, axd, axs)
    (ca0, _), (ca1, _) = axd.get_position().get_points()      # column of (a) and (c)
    (cb0, _), (cb1, _) = axs.get_position().get_points()      # column of (b) and (d)
    y0, y1 = 0.535, 0.945                                     # the top row, as in v7
    H = 4.55

    # titles on empty axes spanning each column, so they sit exactly as those of (c) and (d)
    for x0, x1, title in ((ca0, ca1, "(a) data and noise"), (cb0, cb1, "(b) two denoisers")):
        h = fig.add_axes([x0, y0, x1 - x0, y1 - y0]); h.axis("off")
        h.set_title(title, loc="left", fontsize=9)

    # (a): the factor graph centred over two wider thumbnails
    th = 0.68 / H                                             # thumbnail height
    axg = fig.add_axes([ca0, y0 + th + 0.17 / H, ca1 - ca0, y1 - y0 - th - 0.17 / H], anchor="N")
    _factor_graph_v8(axg, C)
    gap = 0.30 / ctx.W["full"]                                # room for the arrow between the thumbnails
    tw = (ca1 - ca0 - gap) / 2
    for x0, t in ((ca0, 0.0), (ca1 - tw, T_FINAL)):
        ax = fig.add_axes([x0, y0, tw, th])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.7, marker="o", ms=1.2)
        ax.set_xlim(0.3, d_sites + 0.7); ax.set_ylim(-3.0, 3.0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xticks([], minor=True); ax.set_yticks([], minor=True)
        ax.set_xlabel(rf"$t/T={t / T_FINAL:g}$", labelpad=2, fontsize=8)
    axr = fig.add_axes([ca0 + tw, y0, gap, th]); axr.axis("off"); axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    axr.add_patch(FancyArrowPatch((0.12, 0.5), (0.88, 0.5), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                  color=C["ink"]))

    # (b): v7's diagram, horizontally tighter, as wide as (d)
    lk = kern.log_transition_matrix(grid)
    sel = np.abs(grid) <= 2.6
    G = grid[sel]
    img = np.exp(lk[np.ix_(sel, sel)])
    img = img / img.max(axis=0, keepdims=True)
    t_thumb = 0.3 * T_FINAL
    x_thumb = np.exp(-t_thumb) * a + np.sqrt(1.0 - np.exp(-2.0 * t_thumb)) * xi
    axb = fig.add_axes([cb0, y0, cb1 - cb0, y1 - y0], anchor="N")
    _loop_diagram_v7(axb, C, img, G, k, x_thumb, geom=V8_GEOM)

    ctx.save(fig, "fig_summary_v8")



def fig_summary_v9(ctx) -> None:
    """v8 with readable axes on the two sequences of (a) (the user, 6 Dec 2026: 'why no measure on the y axis'): shared
    y axis with ticks -2, 0, 2 labelled $x_k$ on the left plot, site ticks 1, 16, 32 and 'site k' below both, and the
    noise level t/T as a small title above each plot. The factor graph gives up the height."""
    from matplotlib.patches import FancyArrowPatch
    C = v2._c(ctx)
    kern, c, e58 = _learned_field_kernel(ctx)
    grid = c["grid"]
    a, xi = _summary_example(kern, c, e58)
    d_sites = len(a)
    k = np.arange(1, d_sites + 1)

    H = 4.55
    fig = ctx.plt.figure(figsize=(ctx.W["full"], H))
    bot = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.36, 1.0], wspace=0.0, left=0.075, right=0.995, bottom=0.075,
                           top=0.43)
    axd, axs = fig.add_subplot(bot[0]), fig.add_subplot(bot[2])
    _summary_cd(ctx, C, axd, axs)
    (ca0, _), (ca1, _) = axd.get_position().get_points()
    (cb0, _), (cb1, _) = axs.get_position().get_points()
    y0, y1 = 0.535, 0.945

    for x0, x1, title in ((ca0, ca1, "(a) data and noise"), (cb0, cb1, "(b) two denoisers")):
        h = fig.add_axes([x0, y0, x1 - x0, y1 - y0]); h.axis("off")
        h.set_title(title, loc="left", fontsize=9)

    th = 0.56 / H                                             # plot height
    yb = y0 + 0.17 / H                                        # raised: room for the site ticks and label below
    top_pad = 0.30 / H                                        # room for the t/T titles above
    axg = fig.add_axes([ca0, yb + th + top_pad, ca1 - ca0, y1 - (yb + th + top_pad)], anchor="N")
    _factor_graph_v8(axg, C)
    gap = 0.30 / ctx.W["full"]
    tw = (ca1 - ca0 - gap) / 2
    for i, (x0, t) in enumerate(((ca0, 0.0), (ca1 - tw, T_FINAL))):
        ax = fig.add_axes([x0, yb, tw, th])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.7, marker="o", ms=1.2)
        ax.set_xlim(0.3, d_sites + 0.7); ax.set_ylim(-3.0, 3.0)
        ax.set_xticks([1, 16, 32]); ax.set_xticks([], minor=True)
        ax.set_yticks([-2, 0, 2]); ax.set_yticks([], minor=True)
        ax.tick_params(labelsize=7, length=2, pad=1.5)
        ax.set_xlabel(r"site $k$", labelpad=1, fontsize=8)
        if i == 0:
            ax.set_ylabel(r"$x_k$", labelpad=1, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title((r"clean, $t/T=0$", r"noisy, $t/T=1$")[i], fontsize=8, pad=2)
    axr = fig.add_axes([ca0 + tw, yb, gap, th]); axr.axis("off"); axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    axr.add_patch(FancyArrowPatch((0.12, 0.5), (0.88, 0.5), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                  color=C["ink"]))

    lk = kern.log_transition_matrix(grid)
    sel = np.abs(grid) <= 2.6
    G = grid[sel]
    img = np.exp(lk[np.ix_(sel, sel)])
    img = img / img.max(axis=0, keepdims=True)
    t_thumb = 0.3 * T_FINAL
    x_thumb = np.exp(-t_thumb) * a + np.sqrt(1.0 - np.exp(-2.0 * t_thumb)) * xi
    axb = fig.add_axes([cb0, y0, cb1 - cb0, y1 - y0], anchor="N")
    _loop_diagram_v7(axb, C, img, G, k, x_thumb, geom=V8_GEOM)

    ctx.save(fig, "fig_summary_v9")


NAMES = ("fig_summary_v5", "fig_summary_v6", "fig_summary_v7", "fig_summary_v8", "fig_summary_v9", "fig_results_e93", "fig_results_e93_clean", "fig_clean_vs_em_e93", "fig_length_e93", "fig_grid_check", "fig_closure_cost", "fig_results_dsm", "fig_results_draft", "fig_clean_vs_em", "fig_nonmarkov_dsm", "fig_params_dsm", "fig_networks_dsm",
         "fig_closure_dsm", "fig_families_error_dsm", "fig_nonmarkov_delta_dsm", "fig_nonmarkov_fgn_dsm", "fig_grid_gaussian_dsm",
         "fig_memorization_gen", "fig_steps_dsm", "fig_wall_dsm")
