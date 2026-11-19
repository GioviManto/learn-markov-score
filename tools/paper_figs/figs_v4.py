"""Figures for draft4 (19 Nov 2026): draft3's figures with the runs Jérôme asked for at the 18 Nov review.

    fig_results_v4      fig_results + the transformer and the BiGRU (Laplace: E03; field: E85), EM at n = 8192 on the
                        Laplace chain (E86), and one arrow per panel for the price of learning from noisy data
    fig_steps_v4        fig_steps + the transformer and the BiGRU along training (E87, n = 2048)
    fig_memorization    E87: training and test DSM losses along training at n = 32 and n = 2048, and the test DSM
                        excess over the Bayes loss against n, with BP on the clean-data kernel below the networks
    fig_nonmarkov_v4    (a) network / first-order kernel against delta, now with fGn (E83); (b) the same runs in
                        absolute errors (E62 second-order chains, E83 fGn); (c) fGn against H with the closed-form
                        errors of the best first- and second-order chains

Each saves under the name draft4.tex includes (fig_results, fig_steps, fig_memorization, fig_nonmarkov_delta), so the
build directory of draft4 must be its own (figures/draft4/). Same contract as figs_v2/figs_v3: the base module is
passed as `ctx` (layout, style, save gate) and only frozen outputs or closed forms are read.
"""
from __future__ import annotations

import sys

import numpy as np

import figs_v2 as v2

GREYS = ("#3b3b3b", "#8f8f8f")
EXTRA_NETS = (("transformer", "transformer", "<", GREYS[0]), ("bigru", "BiGRU", "D", GREYS[1]))


def _med_by_n(d, col="risk"):
    return d.groupby("n_chains")[col].median()


def _e86(ctx):
    """E86 rows at n = 8192 (and 32768 when frozen): the C = 8 mixture and the width-16 neural kernel by EM."""
    cap = v2._cat(ctx, "outputs/hpc_E86_n*/capacity.csv")
    cap = cap[(cap.region == "all") & (cap.arm == "em_bp")].drop_duplicates(["seed", "n_chains"])
    k = v2._cat(ctx, "outputs/hpc_E86_n*/kernels.csv").drop_duplicates(["seed", "n_chains"])
    k = k[k.failed.fillna(0) == 0]
    return _med_by_n(cap, "risk"), _med_by_n(k, "risk_pooled")


def _e85(ctx):
    sys.path.insert(0, str(ctx.REPO / "tools" / "core"))
    from _jgb_review import one_per_fit
    d = one_per_fit(v2._cat(ctx, "outputs/hpc_E85/nets.csv"), ["cell", "seed", "n_chains", "arm"])
    return {a: _med_by_n(d[d.arm == a]) for a, *_ in EXTRA_NETS}


def _e03_nets(ctx):
    pd = v2._pd()
    risk = ctx._paired_e03()
    return {a: pd.Series({n: float(np.median(list(risk[a][n].values()))) for n in sorted(risk[a])})
            for a, *_ in EXTRA_NETS}


def fig_results_v4(ctx) -> None:
    from matplotlib.lines import Line2D
    pd = v2._pd()
    C = v2._c(ctx)
    lap, fld = v2._results_data(ctx)
    mix86, nk86 = _e86(ctx)
    lap["mix"] = pd.concat([lap["mix"], mix86]).sort_index()
    lap["nk"] = pd.concat([lap["nk"], nk86]).sort_index()
    lap.update(_e03_nets(ctx))
    fld.update(_e85(ctx))
    fig, axes = ctx.figure(2, width=ctx.W["full"], height=2.5, sharey=True)
    ns = [32, 128, 512, 2048, 8192, 32768]
    for ax, data, title in zip(axes, (lap, fld), ("(a) Laplace chain", r"(b) Allen–Cahn, $\Theta=0.3$")):
        ax.axhline(float(data["lin"].median()), color=C["ink"], lw=0.9, ls=":")
        for arch, _, m, col in EXTRA_NETS:
            s = data[arch]
            ax.loglog(s.index, s.values, marker=m, ls="-", color=col, lw=0.9, ms=3.8)
        for key, _, m, ls, filled in v2.SERIES:
            s = data[key]
            col = C["nk"] if key.startswith("nk") else C[key]
            ax.loglog(s.index, s.values, marker=m, ls=ls, color=col, lw=1.0, ms=4.5,
                      mfc=col if filled else "white", mec=col, mew=1.0)
        x = 2048 * 1.32                     # the price of noisy data: EM neural kernel over the clean-data one
        lo, hi = float(data["nk_clean"][2048]), float(data["nk"][2048])
        ax.annotate("", xy=(x, hi), xytext=(x, lo),
                    arrowprops=dict(arrowstyle="<|-|>", color=C["nk"], lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
        v2._log2_n(ctx, ax, ns)
        ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
        ax.set_title(title, loc="left")
    axes[0].set_ylim(1.8e-3, 0.9)
    ctx.plain_log_y(axes[0], [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    axes[0].set_ylabel("relative score error")
    handles = [Line2D([], [], color=(C["nk"] if k.startswith("nk") else C[k]), marker=m, ls=ls, lw=1.0, ms=4.5,
                      mfc=((C["nk"] if k.startswith("nk") else C[k]) if f else "white"), label=lab)
               for k, lab, m, ls, f in v2.SERIES]
    handles += [Line2D([], [], color=col, marker=m, lw=0.9, ms=3.8, label=lab) for _, lab, m, col in EXTRA_NETS]
    handles.append(Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="best linear"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8.5,
               handlelength=2.4, columnspacing=1.4)
    ctx.save(fig, "fig_results")
    keys = [k for k, *_ in v2.SERIES] + [a for a, *_ in EXTRA_NETS]
    for name, data in (("Laplace", lap), ("Allen-Cahn T0.3", fld)):
        print(f"    {name}: " + "  ".join(f"{k} " + " ".join(f"{v:.4f}" for v in data[k].reindex(ns).to_numpy())
                                         for k in keys) + f"  lin {float(data['lin'].median()):.4f}")
        print(f"      arrow at 2048: EM {float(data['nk'][2048]):.4f} / clean {float(data['nk_clean'][2048]):.4f}"
              f" = {float(data['nk'][2048]) / float(data['nk_clean'][2048]):.2f}")


def _e87(ctx):
    c = v2._cat(ctx, "outputs/hpc_E87_s*/curves.csv")
    f = v2._cat(ctx, "outputs/hpc_E87_s*/floors.csv")
    return c, f


def fig_steps_v4(ctx) -> None:
    """fig_steps (E65 refits, 16 seeds) with E87's transformer and BiGRU (8 seeds, same data tags, same recipe)."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    d = v2._curve_table(ctx)
    c, _ = _e87(ctx)
    c = c[c.n_chains == 2048]
    fig, ax = ctx.figure(height=2.9)
    for arch, _, m, col in EXTRA_NETS:
        g = c[c.arch == arch].groupby("step").test_risk.median()
        ax.loglog(g.index, g.values, marker=m, ls="-", color=col, lw=0.9, ms=3.4)
        print(f"    fig_steps {arch:12s} error {g.iloc[0]:.4f} -> min {g.min():.4f} at {g.idxmin()}, last {g.iloc[-1]:.4f}")
    for arm, ck, _, m, ls, filled, scale in v2.STEP_ARMS:
        pts, err = v2._ladder_median(d, arm, "test_all")
        col = C[ck]
        ax.loglog(pts * scale, err, marker=m, ls=ls, color=col, lw=1.0, ms=3.8, mfc=col if filled else "white", mec=col)
    ax.set_ylim(0.005, 0.6)
    ctx.plain_log_y(ax, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xlabel("parameter updates")
    ax.set_ylabel("relative score error")
    handles = [Line2D([], [], color=C[ck], marker=m, ls=ls, lw=1.0, ms=3.8, mfc=(C[ck] if f else "white"),
                      label=lab) for _, ck, lab, m, ls, f, _ in v2.STEP_ARMS]
    handles += [Line2D([], [], color=col, marker=m, lw=0.9, ms=3.4, label=lab) for _, lab, m, col in EXTRA_NETS]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=8,
               handlelength=2.2, columnspacing=1.0)
    ctx.save(fig, "fig_steps")


MEM_NETS = (("mlp", "global MLP", "o", "mlp"), ("window", "window CNN", "^", "cnn"),
            ("transformer", "transformer", "<", None), ("bigru", "BiGRU", "D", None))
ALL6 = ("mlp", "window", "tcn", "bigru", "transformer", "unet")
ALL6_STYLE = {"mlp": ("o", "mlp"), "window": ("^", "cnn"), "tcn": ("v", "#b0b0b0"), "bigru": ("D", GREYS[1]),
              "transformer": ("<", GREYS[0]), "unet": (">", "#6b6b6b")}


def fig_memorization(ctx) -> None:
    """E87. (a, b) Seed medians of the training (dashed, open) and test (solid, filled) DSM loss along training at
    n = 32 and n = 2048; dotted: the Bayes loss, BP with the true kernel, on the test sequences. (c) Test DSM loss minus
    the Bayes loss on the same draws, at each network's selected checkpoint, against n; pentagons: BP with the neural
    kernel fitted on the clean sequences (E87's energy_clean)."""
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    c, f = _e87(ctx)
    col_of = lambda key: C[key] if key in C else key
    fig, axes = ctx.figure(3, width=ctx.W["full"], height=2.45)
    for ax, n, title in zip(axes[:2], (32, 2048), (r"(a) $n=32$", r"(b) $n=2048$")):
        bayes = float(f[(f.arch == "oracle") & (f.n_chains == n)].test_dsm.median())
        ax.axhline(bayes, color=C["ink"], lw=0.9, ls=":")
        for arch, _, m, ck in MEM_NETS:
            col = C[ck] if ck else dict((a, s[1]) for a, s in ALL6_STYLE.items())[arch]
            g = c[(c.arch == arch) & (c.n_chains == n)].groupby("step")[["train_dsm", "test_dsm"]].median()
            ax.semilogx(g.index, g.test_dsm, marker=m, ls="-", color=col, lw=0.9, ms=3.2)
            ax.semilogx(g.index, g.train_dsm, marker=m, ls="--", color=col, lw=0.9, ms=3.2, mfc="white", mec=col)
            print(f"    mem n={n} {arch:12s} train {g.train_dsm.iloc[-1]:.4f} test {g.test_dsm.iloc[-1]:.4f} "
                  f"min test {g.test_dsm.min():.4f} at {g.test_dsm.idxmin()}  (Bayes {bayes:.4f})")
        ax.set_xlabel("training steps")
        ax.set_title(title, loc="left")
        ax.set_xticks([1e3, 1e4])
    axes[0].set_ylim(0.0, 0.8)
    axes[1].set_ylim(0.268, 0.345)
    axes[0].set_ylabel(r"DSM loss $\mathcal{L}_{\mathrm{DSM}}$")
    # (c) test excess at the selected checkpoint, paired with the Bayes loss of the same seed and n
    ns = [32, 128, 512, 2048]
    bayes = f[f.arch == "oracle"].set_index(["seed", "n_chains"]).test_dsm
    sel = c[c.selected == 1].copy()
    sel["excess"] = sel.test_dsm.to_numpy() - bayes.reindex(list(zip(sel.seed, sel.n_chains))).to_numpy()
    ax = axes[2]
    for arch in ALL6:
        m, ck = ALL6_STYLE[arch]
        g = sel[sel.arch == arch].groupby("n_chains").excess.median().reindex(ns)
        ax.loglog(ns, g.values, marker=m, color=col_of(ck), lw=0.9, ms=3.4)
    ec = f[(f.arch == "energy_clean") & (f.failed.fillna(0) == 0)].copy()
    ec["excess"] = ec.test_dsm.to_numpy() - bayes.reindex(list(zip(ec.seed, ec.n_chains))).to_numpy()
    g = ec.groupby("n_chains").excess.median().reindex(ns)
    ax.loglog(ns, g.values, marker="p", ls="--", color=C["nk"], lw=1.0, ms=4.5, mfc="white", mec=C["nk"])
    print("    excess at selected checkpoint (median): " + "; ".join(
        f"{a} " + " ".join(f"{v:.2e}" for v in sel[sel.arch == a].groupby('n_chains').excess.median().reindex(ns))
        for a in ALL6) + "; energy_clean " + " ".join(f"{v:.2e}" for v in g.values))
    v2._log2_n(ctx, ax, ns)
    ax.set_xlabel(rf"training sequences ${ctx.NSYM}$")
    ax.set_ylabel(r"$\mathcal{L}_{\mathrm{DSM}}$ minus Bayes")
    ax.set_title("(c)", loc="left")
    handles = [Line2D([], [], color=col_of(ALL6_STYLE[a][1]), marker=ALL6_STYLE[a][0], lw=0.9, ms=3.4,
                      label=dict(mlp="global MLP", window="window CNN", tcn="TCN", bigru="BiGRU",
                                 transformer="transformer", unet="U-Net")[a]) for a in ALL6]
    handles += [Line2D([], [], color=C["nk"], marker="p", ls="--", lw=1.0, ms=4.5, mfc="white",
                       label="neural kernel (clean)"),
                Line2D([], [], color=C["ink"], ls="-", lw=0.9, label="test"),
                Line2D([], [], color=C["ink"], ls="--", lw=0.9, label="training"),
                Line2D([], [], color=C["ink"], ls=":", lw=0.9, label="Bayes")]
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False, fontsize=8,
               handlelength=2.0, columnspacing=1.0)
    ctx.save(fig, "fig_memorization")


def _e83(ctx):
    sys.path.insert(0, str(ctx.REPO / "tools" / "core"))
    import read_e83 as r83
    return r83, r83.load(), r83.calibration()


def _fgn_floor_curves(ctx, Hs):
    sys.path.insert(0, str(ctx.REPO / "experiments"))
    sys.path.insert(0, str(ctx.REPO / "src"))
    import e83_fgn as e83
    f1, f2 = [], []
    for H in Hs:
        S = e83.fgn_cov(float(H))
        f1.append(e83.closed_form_floor(S, e83.first_order_cov(S)))
        f2.append(e83.closed_form_floor(S, e83.second_order_cov(S)))
    return np.array(f1), np.array(f2)


def fig_nonmarkov_v4(ctx) -> None:
    from matplotlib.lines import Line2D
    C = v2._c(ctx)
    adv, betas, gammas, kl_b, kl_g, r62, arms, cal = v2._nonmarkov_data(ctx)
    r83, d83, cal83 = _e83(ctx)
    sm83 = lambda arm, H: r83.seed_mean(r83.seed_values(d83, r83.SEEDS, hurst=H, arm=arm, n_chains=2048))
    Hs = [h for h in r83.HURST if h != 0.5]
    phis = [p for p in r62.PHI2 if p > 0]
    d62 = [cal[p]["delta_exact"] for p in phis]
    d83v = [cal83[h]["delta1"] for h in Hs]
    fig, axes = ctx.figure(3, width=ctx.W["full"], height=2.25)

    # (a) network error / first-order kernel error against delta: draft3's points, plus fGn (squares)
    ax = axes[0]
    series = ((("gauss", "global"), betas, kl_b), (("laplace", "global"), betas, kl_b),
              (("gauss", "longrange"), gammas, kl_g))
    for net, col, net62 in (("cnn", C["cnn"], "window"), ("mlp", C["mlp"], "mlp")):
        xs, ys = [], []
        for key, strengths, kl in series:
            xs += list(kl)
            ys += [adv[(key[0], key[1], s_)][net] for s_ in strengths]
        xs += d62
        ys += [r62.seed_mean(arms, net62, 2048, p) / r62.seed_mean(arms, "first", 2048, p) for p in phis]
        ax.loglog(xs, ys, "o", color=col, ms=4.0, ls="none")
        yf = [sm83(net62, h) / sm83("first", h) for h in Hs]
        ax.loglog(d83v, yf, "s", color=col, ms=4.2, ls="none", mfc="white", mec=col, mew=1.0)
        print(f"    (a) fGn {net62}/first: " + " ".join(f"H={h} d={d:.1e} {y:.2f}" for h, d, y in zip(Hs, d83v, yf)))
    ax.axhline(1.0, color=C["ink"], lw=0.8, ls="--")
    ax.set_xlim(1.2e-6, 0.6)
    ax.set_ylim(0.3, 60)
    ctx.plain_log_y(ax, [0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xlabel(r"distance $\delta$ (nats per site)")
    ax.set_ylabel("network error / kernel error")
    ax.set_title("(a)", loc="left")

    # (b) absolute errors on the runs measured with the paper's pooled error: E62 (circles), E83 fGn (squares)
    ax = axes[1]
    for arm, arm62, col, m in (("first", "first", C["mix"], None), ("window", "window", C["cnn"], None),
                               ("mlp", "mlp", C["mlp"], None)):
        o62, o83 = np.argsort(d62), np.argsort(d83v)            # one thin line per family, in order of delta
        y62 = np.array([r62.seed_mean(arms, arm62, 2048, p) for p in phis])
        y83 = np.array([sm83(arm, h) for h in Hs])
        ax.loglog(np.array(d62)[o62], y62[o62], "o-", color=col, ms=4.0, lw=0.6)
        ax.loglog(np.array(d83v)[o83], y83[o83], "s-", color=col, ms=4.2, lw=0.6, mfc="white", mec=col, mew=1.0)
        print(f"    (b) {arm:6s} E62 " + " ".join(f"{d:.1e}:{y:.3f}" for d, y in zip(np.array(d62)[o62], y62[o62])))
    ax.set_xlim(1.5e-3, 0.6)
    ax.set_ylim(0.03, 0.5)
    ctx.plain_log_y(ax, [0.05, 0.1, 0.2, 0.5])
    ax.set_xlabel(r"distance $\delta$ (nats per site)")
    ax.set_ylabel("relative score error")
    ax.set_title("(b)", loc="left")

    # (c) fGn against H: first- and second-order EM-BP with the closed-form errors of the best such chains
    ax = axes[2]
    Hf = np.linspace(0.27, 0.93, 45)
    f1, f2 = _fgn_floor_curves(ctx, Hf)
    ax.plot(Hf, f1, "-", color=C["mix"], lw=1.0)
    ax.plot(Hf, f2, "-", color=C["nk"], lw=1.0)
    H_all = list(r83.HURST)
    for arm, col, m in (("first", C["mix"], "o"), ("pair", C["nk"], "s"), ("window", C["cnn"], "^"),
                        ("mlp", C["mlp"], "o")):
        ys = [sm83(arm, h) for h in H_all]
        ax.plot(H_all, ys, m, color=col, ms=4.2, ls="none" if arm in ("first", "pair") else "-", lw=0.9)
        print(f"    (c) {arm:6s} " + " ".join(f"{h}:{y:.4f}" for h, y in zip(H_all, ys)))
    ax.set_xlim(0.25, 0.95)
    ax.set_ylim(0, 0.28)
    ax.set_xlabel(r"Hurst index $H$")
    ax.set_ylabel("relative score error")
    ax.set_title("(c) fGn", loc="left")
    handles = [Line2D([], [], color=C["mix"], marker="o", ls="none", label="first-order kernel"),
               Line2D([], [], color=C["nk"], marker="s", ls="none", label="kernel on pairs"),
               Line2D([], [], color=C["cnn"], marker="^", ls="-", lw=0.9, label="window CNN"),
               Line2D([], [], color=C["mlp"], marker="o", ls="-", lw=0.9, label="global MLP"),
               Line2D([], [], color=C["grey"], ls="-", lw=1.0, label="best chain (exact)"),
               Line2D([], [], color=C["grey"], marker="s", ls="none", mfc="white", label="fGn")]
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False, fontsize=8, columnspacing=1.0,
               handlelength=1.8)
    ctx.save(fig, "fig_nonmarkov_delta")


NAMES = ("fig_results_v4", "fig_steps_v4", "fig_memorization", "fig_nonmarkov_v4")
