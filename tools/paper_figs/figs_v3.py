"""Figures added for draft3 (18 Nov 2026), after Jérôme's lunch review of the 10 Nov draft.

    fig_summary         Figure 1: Markov data under diffusion noise, the Gaussian score matrix losing its band, the
                        noisy chain's factor graph (where BP is exact), and the Allen-Cahn result against n
    fig_families_main   the learned noise law of three kernel families (mixture, Fourier, neural kernel), main text
    fig_params          relative score error against the number of parameters, Laplace chain, n = 2048

Same contract as figs_v2: each function takes the base module (make_paper_figures, as `ctx`) for layout, style and
the save gate, and reads only frozen outputs (or closed forms / exact draws).
"""
from __future__ import annotations

import sys

import numpy as np

import figs_v2 as v2

AC_CELL = dict(T=0.3, h=1.0)      # the Allen-Cahn cell of the paper (T0.3_h1_L32): neighbour correlation 0.848
SAMPLE_SEED = 20261118            # exact draws for panel (a); the chain shown is the first with one clean jump
NOISE_SEED = 7


def _ac_sequence(ctx, d: int = 32) -> np.ndarray:
    """One exact stationary Allen-Cahn chain (standardised) with a single jump between the wells."""
    sys.path.insert(0, str(ctx.REPO / "src"))
    from markov_score.field import Phi4Chain
    A = Phi4Chain(**AC_CELL).sample_batch(np.random.default_rng(SAMPLE_SEED), 64, d)
    for a in A:
        s = np.sign(a)
        cuts = np.flatnonzero(np.diff(s) != 0)
        if len(cuts) == 1 and 8 <= cuts[0] <= d - 9:
            return a
    return A[0]


def _factor_graph(ax, C) -> None:
    """The posterior's factor graph, drawn small: clean values a_k (white), noisy x_k (grey), kernel and noise
    factors (black squares), with the forward and backward sweeps of BP above the chain."""
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.set_aspect("equal"); ax.axis("off")
    xs = (0.9, 3.2, 6.8, 9.1)
    labels = (r"$a_1$", r"$a_2$", r"$a_{d-1}$", r"$a_d$")
    obs = (r"$x_1$", r"$x_2$", r"$x_{d-1}$", r"$x_d$")
    r, sq, yh, yo = 0.74, 0.40, 3.9, 1.0
    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, yh), r, fc="white", ec=C["ink"], lw=0.9, zorder=3))
        ax.text(x, yh, labels[i], ha="center", va="center", fontsize=7.5, zorder=4)
        ax.add_patch(Circle((x, yo), r, fc="#d9d9d9", ec=C["ink"], lw=0.9, zorder=3))
        ax.text(x, yo, obs[i], ha="center", va="center", fontsize=7.5, zorder=4)
        ax.plot([x, x], [yo + r, yh - r], color=C["ink"], lw=0.8, zorder=1)
        ax.add_patch(Rectangle((x - sq / 2, (yo + yh) / 2 - sq / 2), sq, sq, fc=C["ink"], zorder=2))
    for x0, x1 in ((xs[0], xs[1]), (xs[2], xs[3])):
        ax.plot([x0 + r, x1 - r], [yh, yh], color=C["ink"], lw=0.8, zorder=1)
        ax.add_patch(Rectangle(((x0 + x1) / 2 - sq / 2, yh - sq / 2), sq, sq, fc=C["ink"], zorder=2))
    ax.plot([xs[1] + r, xs[1] + r + 0.55], [yh, yh], color=C["ink"], lw=0.8)
    ax.plot([xs[2] - r - 0.55, xs[2] - r], [yh, yh], color=C["ink"], lw=0.8)
    ax.text((xs[1] + xs[2]) / 2, yh, r"$\cdots$", ha="center", va="center", fontsize=8)
    ax.text((xs[0] + xs[1]) / 2, yh + 0.55, r"$K$", ha="center", va="bottom", fontsize=7.5)
    ax.text(xs[0] + 0.35, (yo + yh) / 2, r"$\ell_t$", ha="left", va="center", fontsize=7)
    blue = C["ink"]
    for y, (a, b), lab in ((5.55, (xs[0], xs[3]), r"$f_k$"), (6.45, (xs[3], xs[0]), r"$b_k$")):
        ax.add_patch(FancyArrowPatch((a, y), (b, y), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=blue))
        ax.text(xs[3] + 0.35 if a < b else xs[0] - 0.35, y, lab, ha="left" if a < b else "right", va="center",
                fontsize=7, color=blue)


def ctx_blue(C) -> str:
    return C["nk"]


def fig_summary(ctx) -> None:
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    fig = ctx.plt.figure(figsize=(ctx.W["full"], 2.25), constrained_layout=True)
    outer = fig.add_gridspec(1, 4, width_ratios=[1.12, 0.62, 1.2, 1.32])

    # (a) one Allen-Cahn chain, clean and noised by the OU process at two times (same noise draw xi)
    a = _ac_sequence(ctx)
    d = len(a)
    xi = np.random.default_rng(NOISE_SEED).standard_normal(d)
    ga = outer[0].subgridspec(3, 1)
    k = np.arange(1, d + 1)
    for i, t in enumerate((0.0, 0.3, 3.0)):
        ax = fig.add_subplot(ga[i])
        x = np.exp(-t) * a + np.sqrt(1.0 - np.exp(-2.0 * t)) * xi
        ax.plot(k, x, color=C["ink"], lw=0.8, marker="o", ms=1.6)
        ax.set_xlim(0.3, d + 0.7); ax.set_ylim(-2.8, 2.8)
        ax.set_yticks([]); ax.set_yticks([], minor=True)
        ax.set_xticks([1, d] if i == 2 else []); ax.set_xticks([], minor=True)
        ax.set_ylabel(rf"$t={t:g}$", rotation=0, ha="right", va="center", labelpad=2, fontsize=8)
        if i == 0:
            ctx.panel(ax, "a")
        if i == 2:
            ax.set_xticklabels(["1", r"$d$"])
            ax.set_xlabel(r"site $k$", labelpad=1)

    # (b) the Gaussian chain's score matrix Q_t: tridiagonal at t = 0, dense at t*
    c5, S0, _, _, t_star = ctx._precision_snapshots(24, 0.85)
    gb = outer[1].subgridspec(2, 1)
    for i, (t, lab) in enumerate(((0.0, r"$|\mathbf{Q}_0|$"), (t_star, r"$|\mathbf{Q}_{t^*}|$"))):
        ax = fig.add_subplot(gb[i])
        ax.imshow(np.abs(c5.precision_t(S0, t)), norm=LogNorm(vmin=1e-3, vmax=5.0), cmap="Greys",
                  interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xticks([], minor=True); ax.set_yticks([], minor=True)
        ax.set_xlabel(lab, labelpad=1.5, fontsize=8)
        if i == 0:
            ctx.panel(ax, "b")

    # (c) the posterior is a chain: BP is exact, two sweeps of messages
    axc = fig.add_subplot(outer[2])
    _factor_graph(axc, C)
    ctx.panel(axc, "c")

    # (d) Allen-Cahn field, Theta = 0.3: kernels inside BP against networks trained by DSM
    _, fld = v2._results_data(ctx)
    axd = fig.add_subplot(outer[3])
    series = (("nk", "neural kernel (EM)", "p", "-", True), ("nk_clean", "neural kernel (clean)", "p", "--", False),
              ("cnn", "window CNN", "^", "-", True), ("mlp", "global MLP", "o", "-", True))
    axd.axhline(float(fld["lin"].median()), color=C["ink"], lw=0.9, ls=":")
    for key, _, m, ls, filled in series:
        s = fld[key]
        col = C["nk"] if key.startswith("nk") else C[key]
        axd.loglog(s.index, s.values, marker=m, ls=ls, color=col, lw=1.0, ms=3.6, mfc=col if filled else "white",
                   mec=col, mew=0.9)
    ns = [32, 512, 8192]
    axd.set_xscale("log", base=2); axd.set_xticks(ns); axd.set_xticklabels([str(n) for n in ns])
    axd.xaxis.set_minor_locator(ctx.matplotlib.ticker.NullLocator())
    axd.set_xlim(32 / 1.6, 32768 * 1.6)
    axd.set_ylim(1.6e-3, 0.9)
    ctx.plain_log_y(axd, [0.002, 0.01, 0.05, 0.2])
    axd.set_xlabel(rf"training sequences ${ctx.NSYM}$", labelpad=1)
    axd.set_ylabel("relative score error", labelpad=1)
    ctx.panel(axd, "d")
    handles = [Line2D([], [], color=(C["nk"] if k_.startswith("nk") else C[k_]), marker=m, ls=ls, lw=1.0, ms=3.6,
                      mfc=((C["nk"] if k_.startswith("nk") else C[k_]) if f else "white"), label=lab)
               for k_, lab, m, ls, f in series]
    handles.append(Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="best linear"))
    fig.legend(handles=handles, loc="outside upper right", ncol=5, frameon=False, fontsize=7.5, handlelength=2.0,
               columnspacing=1.1)
    ctx.save(fig, "fig_summary")
    print(f"    t* = {t_star:.4f}; field n=2048: nk {fld['nk'].get(2048):.4f} clean {fld['nk_clean'].get(2048):.4f} "
          f"cnn {fld['cnn'].get(2048):.4f} mlp {fld['mlp'].get(2048):.4f} lin {float(fld['lin'].median()):.4f}")


MAIN_FAMILIES = (("mixture", "mixture, $C=8$"), ("fourier", "Fourier"), ("energy", "neural kernel"))


def fig_families_main(ctx) -> None:
    """Three panels of fig_families for the main text: what the mixture, the Fourier family and the neural kernel
    learn from noisy sequences. Each curve is the kernel at the end of EM evaluated on the grid: the noise law
    phi(eps) for the shift families, K(eps | a = 0) for the neural kernel; one seed (0) per n."""
    import fig_ch07 as c7
    import fig_ch08 as c8
    from matplotlib.lines import Line2D
    fs = ctx.fs
    dens = ctx._e56("densities.csv")
    mix = c8.read("exp_18/innovation_density.csv")
    b = c7.laplace_scale(0.85)
    eps = np.linspace(-2.6, 2.6, 400)
    fig, axes = ctx.plt.subplots(1, 3, figsize=(ctx.W["one"], 1.55), sharex=True, sharey=True,
                                 constrained_layout=True)
    sizes = (128, 512, 2048)
    cols = (fs.BLUE_RAMP[1], fs.BLUE_RAMP[3], fs.BLUE_RAMP[4])
    for ax, (arm, label) in zip(axes, MAIN_FAMILIES):
        for n, c in zip(sizes, cols):
            if arm == "mixture":
                pts = sorted((float(r["e"]), float(r["density"])) for r in mix
                             if r["arm"] == "fitted" and int(r["budget"]) == n and int(r["n_components"]) == 8)
                ax.semilogy([p[0] for p in pts], [p[1] for p in pts], color=c, lw=1.0)
            else:
                dd = dens[(dens.arm == arm) & (dens.n_chains == n) & (dens.seed == 0)]
                dd = dd[dd.what == "log_phi"] if arm in ctx.SHIFT else dd[(dd.what == "log_K") & (dd.a.abs() < 1e-9)]
                dd = dd.sort_values("x")
                ax.semilogy(dd.x, np.exp(dd.value), color=c, lw=1.0)
        ax.semilogy(eps, np.exp(-np.abs(eps) / b) / (2 * b), color=ctx.INK, ls="--", lw=0.9)
        ax.set_title(label, fontsize=8)
        ax.set_xlim(eps[0], eps[-1]); ax.set_ylim(1e-4, 6.0)
        ax.set_xticks([-2, 0, 2]); ax.set_xlabel(r"$\varepsilon$", labelpad=1)
        ax.tick_params(labelsize=7.5)
    axes[0].set_ylabel(r"$\varphi(\varepsilon)$")
    handles = [Line2D([], [], color=c, lw=1.0, label=rf"${ctx.NSYM}={n}$") for n, c in zip(sizes, cols)]
    handles.append(Line2D([], [], color=ctx.INK, ls="--", lw=0.9, label="Laplace"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.6,
               columnspacing=0.9)
    ctx.save(fig, "fig_families_main")


NET_NAMES = {"mlp": "global MLP", "window": "window CNN", "tcn": "TCN", "bigru": "BiGRU",
             "transformer": "transformer", "unet": "U-Net (small)"}
LABEL_OFFSETS = {"TCN": (5, 5, "left"), "transformer": (5, -1, "left"), "BiGRU": (5, -7, "left"),
                 "U-Net (small)": (-5, 5, "right"), "log-linear 2-D": (5, -6, "left"), "global MLP": (5, 0, "left"),
                 "window CNN": (5, 0, "left")}
FAM_NAMES = {"spline": "B-spline", "rbf": "RBF", "fourier": "Fourier", "legendre": "Legendre",
             "loglinear2d": "log-linear 2-D", "energy": "neural kernel"}


def fig_params(ctx, n: int = 2048) -> None:
    """Relative score error against the number of parameters, Laplace chain, n = 2048, medians over 16 seeds.
    Kernels learned by EM from noisy sequences (E02a mixture, E56 families), the neural kernel by maximum likelihood
    on clean sequences (E58, open marker), and E03's six networks trained by DSM on clean sequences."""
    pd = v2._pd()
    C = v2._c(ctx)
    lap, _ = v2._results_data(ctx)
    e03 = pd.read_csv(ctx.REPO / "outputs" / "E03" / "confirm.csv")
    e03 = e03[(e03.region == "all") & (e03.n_chains == n)].drop_duplicates(["seed", "arch"])
    nets = e03.groupby("arch").agg(risk=("risk", "median"), p=("n_params", "first"))
    e56 = ctx._e56("kernels.csv")
    e56 = e56[(e56.failed == 0) & (e56.n_chains == n)].drop_duplicates(["seed", "arm"])
    fams = e56.groupby("arm").agg(risk=("risk_pooled", "median"), p=("n_params", "first"))
    fig, ax = ctx.figure(height=2.35)
    ax.axhline(float(lap["lin"].median()), color=C["ink"], lw=0.9, ls=":")
    pts = [("mixture", 25, float(lap["mix"].get(n)), C["mix"], "D", True, None)]
    for arm, row in fams.iterrows():
        col = C["nk"] if arm in ("energy", "loglinear2d") else C["mix"]
        pts.append((FAM_NAMES[arm], int(row.p), float(row.risk), col, "p" if arm == "energy" else "D", True,
                    "log-linear 2-D" if arm == "loglinear2d" else None))
    pts.append(("neural kernel (clean)", 337, float(lap["nk_clean"].get(n)), C["nk"], "p", False, None))
    for arch, row in nets.iterrows():
        pts.append((NET_NAMES[arch], int(row.p), float(row.risk), C["grey"], "o", True, NET_NAMES[arch]))
    for name, p, r, col, m, filled, lab in pts:
        ax.loglog(p, r, marker=m, ls="none", color=col, ms=4.2, mfc=col if filled else "white", mec=col, mew=0.9)
        if lab:
            dx, dy, ha = LABEL_OFFSETS.get(lab, (4, 0, "left"))
            ax.annotate(lab, (p, r), xytext=(dx, dy), textcoords="offset points", fontsize=6, va="center", ha=ha,
                        color=col)
    ax.set_xlabel("parameters")
    ax.set_ylabel("relative score error")
    ax.set_xlim(12, 2e5)
    ax.set_ylim(3e-3, 0.5)
    ctx.plain_log_y(ax, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C["mix"], marker="D", ls="none", ms=4, label="shift families (EM)"),
               Line2D([], [], color=C["nk"], marker="p", ls="none", ms=4.5, label="neural kernel (EM)"),
               Line2D([], [], color=C["nk"], marker="p", ls="none", ms=4.5, mfc="white", label="neural kernel (clean)"),
               Line2D([], [], color=C["grey"], marker="o", ls="none", ms=4, label="networks (DSM, clean)")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.3)
    ctx.save(fig, "fig_params")
    for name, p, r, *_ in sorted(pts, key=lambda q: q[1]):
        print(f"    {name:22s} {p:6d} params  error {r:.4f}")


NAMES = ("fig_summary", "fig_families_main", "fig_params")
