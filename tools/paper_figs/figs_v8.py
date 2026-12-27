"""The paper's figures with every network retrained (26 Dec 2026): E147's networks (size, learning rate and checkpoint
chosen on validation data, averaged weights), used by E148 on longer sequences, generation, gaps and forecasts, and timed
by E149. The kernels learned by EM are E152's (figs_kern152), alanine's are E153's, and the kernel's curves and samples on
longer sequences, generation, gaps and forecasts are E154's (figs_kern154). The data, the layout and the statistics are those of figs_v7:
each figure here is a v7 or v6 builder whose rows are swapped, nothing else.

    MSD_NSYM=n MSD_TIME=t/T PYTHONPATH=$PWD/src python tools/paper_figs/make_paper_figures.py \
        --layout twocol --font times fig_results_all_v3

Inputs: the readers' tables outputs/E147_read/chosen.csv (one row per data set, seed, n and network) and
outputs/E149_read/curves.csv, and the frozen outputs/hpc_E148 and outputs/hpc_E150. MSD_V8_ROOT points them all at another
folder (tests).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import figs_app as app
import figs_kern152 as k152
import figs_kern154 as k154
import figs_v5 as v5
import figs_v6 as v6
import figs_v6_gen as g6
import figs_v7 as v7
import numpy as np
import pandas as pd
from figs_v6 import q
from figs_v7 import _patched, _Renamed

NAMES = ("fig_summary_v11", "fig_results_all_v3", "fig_nonmarkov_fgn_v3", "fig_other_laplace_v3", "fig_other_real_v3",
         "fig_d128_v3", "fig_wall_v3", "fig_length_dsm_v3", "fig_generation_v3", "fig_forecast_v8", "fig_applications_v5",
         "fig_memorization_v8", "fig_nn_distributions_v3", "fig_kernel_vs_data_v2", "fig_clean_vs_em_v3", "fig_kernels_v10")
NETS3 = ("mlp", "window", "transformer")
KEY = {"mlp": "mlp", "cnn": "window", "tfm": "transformer", "bigru": "bigru", "tcn": "tcn", "unet": "unet"}


def root(ctx) -> Path:
    return Path(os.environ.get("MSD_V8_ROOT", ctx.REPO / "outputs"))


def em152(build):
    """The builder with every kernel learned by EM taken from E152."""
    @functools.wraps(build)
    def f(ctx):
        with k152.kernels(ctx):
            return build(ctx)
    return f


# ------------------------------------------------------------------------------------------------ E147's networks
def chosen(ctx, family: str) -> pd.DataFrame:
    """The chosen network of every cell: key, seed, n, arm, test (the DSM loss; above the Bayes loss where it is known)."""
    d = pd.read_csv(root(ctx) / "E147_read" / "chosen.csv", dtype={"key": str}, low_memory=False)
    d = d[d.family == family]
    assert len(d) and not d.duplicated(["key", "seed", "n", "arm"]).any(), family
    return d


def swap(frozen: pd.DataFrame, new: pd.DataFrame, arms=NETS3) -> pd.DataFrame:
    """The frozen rows without `arms`, plus the new networks."""
    return pd.concat([frozen[~frozen.arm.isin(arms)], new], ignore_index=True)


def e93_rows(ctx, d: int = 32) -> pd.DataFrame:
    """E93 at window length d with E147's networks. test is already the excess for the synthetic families."""
    old = v6.__dict__["_e93_frozen"](ctx, d)
    c = chosen(ctx, "synth" if d == 32 else "long_synth")
    c = c[c.seed < 8]
    bayes = old[old.arm == "lmmse"].drop_duplicates(["dataset", "seed"]).set_index(["dataset", "seed"]).bayes
    new = pd.DataFrame({"dataset": c.key.values, "d": d, "n": c.n.values, "seed": c.seed.values, "arm": c.arm.values,
                        "excess": c.test.values, "bayes": [bayes[k, s] for k, s in zip(c.key, c.seed)], "failed": 0})
    return swap(old, new)


v6._e93_frozen = v6.e93                                                 # the original, before any patch


def real(ctx, family: str, arms: dict) -> dict:
    """key -> {n: (median, quartiles)}; calcium: the mean over the ten recordings per seed first."""
    c = chosen(ctx, family)
    out = {}
    for key, a in arms.items():
        x = c[c.arm == a]
        if "calcium" in family:
            assert (x.groupby(["n", "seed"]).key.nunique() == 10).all(), (family, a)
            x = x.groupby(["n", "seed"], as_index=False).test.mean()
        assert (x.groupby("n").seed.nunique() == (4 if "calcium" in family else 8)).all(), (family, a)
        out[key] = {int(n): q(v.test.values) for n, v in x.groupby("n")}
    return out


def loader(ctx, family: str, frozen, kernels=("energy", "ours")):
    """A stand-in for v6.hairpin, v7.calcium_seeds and v6.alanine: the kernel from the frozen files, networks from E147."""
    def load(arms: dict | None = None):
        arms = arms or {"nk": "ours" if family == "alanine" else "energy",
                        **({} if family == "alanine" else {"mlp": "mlp", "cnn": "window"}), "tfm": "transformer"}
        keep = {k: a for k, a in arms.items() if a in kernels or (family, a) == ("alanine", "unet")}      # E106's U-Net was averaged
        res, lin = frozen(keep)
        if family == "alanine":
            res = {k: k154.alanine(ctx) if keep[k] == "ours" else r for k, r in res.items()}
        return {**res, **real(ctx, family, {k: a for k, a in arms.items() if k not in keep})}, lin
    return load


def patches(ctx) -> dict:
    return dict(v6=dict(e93=e93_rows, hairpin=loader(ctx, "hairpin", v6.hairpin), alanine=loader(ctx, "alanine", v6.alanine)),
                v7=dict(calcium_seeds=loader(ctx, "calcium", v7.calcium_seeds)))


@em152
def fig_results_all_v3(ctx) -> None:
    p = patches(ctx)
    with _patched(v6, **p["v6"]), _patched(v7, **p["v7"]):
        v7.fig_results_all_v2(_Renamed(ctx, "fig_results_all_v3"))


@em152
def fig_other_real_v3(ctx) -> None:
    """fig_other_real_v2 without the transformer with absolute positions, which was not retrained."""
    p = patches(ctx)
    ala = p["v6"]["alanine"]

    def alanine(arms=None):
        res, lin = ala({k: a for k, a in (arms or {}).items() if a != "tfm_abs"})
        return {**res, "tfm_abs": None}, lin

    def curve_ml(ax, res, key, band=True):
        if res is not None:
            _curve(ax, res, key, band)

    def medians(res):
        return _medians({k: r for k, r in res.items() if r is not None})
    _curve, _medians, _handle = v7.curve_ml, v6.medians, v7.handle_ml

    class NoAbs(_Renamed):
        def save(self, fig, old):
            leg = fig.legends[0]
            hd = [h for h in leg.legend_handles if "abs. positions" not in h.get_label()]
            leg.remove()
            fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.97), handlelength=1.8,
                       columnspacing=1.0, fontsize=8)
            super().save(fig, old)
    with _patched(v6, **{**p["v6"], "alanine": alanine, "medians": medians}), _patched(v7, curve_ml=curve_ml, **p["v7"]):
        v7.fig_other_real_v2(NoAbs(ctx, "fig_other_real_v3"))


# ------------------------------------------------------------------------------------------------ fGn, Laplace, d = 128
def fgn_rows(ctx) -> pd.DataFrame:
    c = chosen(ctx, "fgn")
    new = pd.DataFrame({"source": "E147", "H": c.key.astype(float).values, "arm": c.arm.values, "seed": c.seed.values,
                        "excess": c.test.values})
    return swap(_fgn_frozen(ctx), new)


_fgn_frozen = v7.fgn_rows


def fig_nonmarkov_fgn_v3(ctx) -> None:
    with _patched(v7, fgn_rows=fgn_rows):
        v7.fig_nonmarkov_fgn_v2(_Renamed(ctx, "fig_nonmarkov_fgn_v3"))


class _Pd:
    """pandas with read_csv answering for some files: lets a builder that reads a file itself be fed other rows."""

    def __init__(self, table: dict):
        self._t = table

    def __getattr__(self, k):
        return getattr(pd, k)

    def read_csv(self, f, **kw):
        for end, t in self._t.items():
            if str(f).endswith(end):
                return t(f, **kw) if callable(t) else t
        return pd.read_csv(f, **kw)


def fig_other_laplace_v3(ctx) -> None:
    c = chosen(ctx, "laplace03")
    new = pd.DataFrame({"source": "E87", "cell": "laplace", "arm": c.arm.values, "seed": c.seed.values, "n_chains": c.n.values,
                        "excess": c.test.values})
    d = swap(pd.read_csv(ctx.REPO / "outputs/E89/dsm.csv", low_memory=False), new, tuple(KEY.values()))
    with _patched(v7, pd=_Pd({"E89/dsm.csv": d})):
        v7.fig_other_laplace_v2(_Renamed(ctx, "fig_other_laplace_v3"))


@em152
def fig_d128_v3(ctx) -> None:
    """Every model at the smallest and the largest n of its panel (32 and 2,048; 16 and 256; 16 and 512)."""
    frozen = _e118_frozen(ctx)
    new = {f: {"nk": frozen[f]["nk"], **real(ctx, f"long_{f}", {k: KEY[k] for k in ("cnn", "tfm", "mlp")})} for f in ("hairpin", "calcium")}

    def two(ctx_, d):
        e = e93_rows(ctx_, d)
        return e[e.n.isin(chosen(ctx_, "long_synth").n.unique())]
    src = Path(v6.__file__).read_text()
    body = src[src.index("def fig_d128(ctx)"):]
    body = body[: body.index('ctx.save(fig, "fig_d128")') + len('ctx.save(fig, "fig_d128")')]
    assert body.count("len(gg) == 5") == 1 and body.count('ax.set_xlim(22, 12000)') == 1
    body = body.replace("len(gg) == 5", "len(gg) == 2").replace("ax.set_xlim(22, 12000)", "ax.set_xlim(22, 3000)")
    with v7.em_ml(), _patched(v6, e93=two, e118_real=lambda _c: new, curve=lambda ax, res, key, band=True: v7.curve_ml(ax, res, key, band=True)):
        ns = dict(v6.__dict__)
        exec(body, ns)                                                  # the v6 builder with two numbers changed
        v6.boxed(ns["fig_d128"])(_Renamed(ctx, "fig_d128_v3"))


_e118_frozen = v7.e118_real_seeds


# ------------------------------------------------------------------------------------------------ training curves
def curves(ctx) -> pd.DataFrame:
    """E149_read/curves.csv: arm, step, seconds, seed, excess on the Laplace chain at n = 2,048, 16 seeds."""
    return pd.read_csv(root(ctx) / "E149_read" / "curves.csv")


def _e94(ctx) -> pd.DataFrame:
    c = curves(ctx)
    c = c[c.arm.isin(NETS3)]
    assert (c.groupby("arm").seed.nunique() == 16).all()
    new = pd.DataFrame({"arm": c.arm.values, "seed": c.seed.values, "checkpoint": c.step.values, "excess": c.excess.values, "failed": 0})
    return swap(_e94_frozen(ctx), new)


_e94_frozen = v5._e94


def ladder_arms(ctx, arms) -> tuple:
    """figs_v5.E94_ARMS with the networks' own checkpoints, and E152's for the kernels learned by EM."""
    c = curves(ctx)
    steps = {a: tuple(sorted(int(s) for s in c[c.arm == a].step.unique())) for a in NETS3}
    k = k152.part(ctx, "curves")
    for arm, new in (("mixture_em", "mixture"), ("energy_em", "neural")):
        steps[arm] = tuple(sorted({int(x.split(":")[0]) for t in k[k.arm == new].test_curve for x in t.split(";")}))
    return tuple(a[:6] + (steps[a[0]],) + a[7:] if a[0] in steps else a for a in arms)


@em152
def fig_summary_v11(ctx) -> None:
    def rows(ctx_):
        d = e93_rows(ctx_, 32)
        return d.groupby(["dataset", "arm", "n"]).excess.median(), d

    def draw(ctx_, C, axd, axs):
        v7._summary_cd_bands(ctx_, C, axd, axs)
        axs.set_xlim(50, 1.0 * max(max(a[6]) for a in v5.E94_ARMS if a[0] in NETS3) * 1.25)
    with _patched(v5, _e93_d32=rows, _e94=_e94, E94_ARMS=ladder_arms(ctx, v5.E94_ARMS), _summary_cd=draw):
        v5.fig_summary_v9(_Renamed(ctx, "fig_summary_v11"))


@em152
def fig_wall_v3(ctx) -> None:
    """Seconds per update from E149: the networks at the size drawn, batch 128; the kernels on the same node."""
    s = pd.read_csv(root(ctx) / "E149_read" / "seconds.csv").fillna({"size": ""})
    c = curves(ctx)
    rows = [dict(what=r.what, arm=r.arm, n_chains=2048, seconds=r.seconds) for r in s[~s.arm.isin(KEY.values())].itertuples()]
    for a in NETS3:
        x = c[c.arm == a].iloc[-1]
        rows.append(dict(what="update", arm=a, n_chains=2048, seconds=x.seconds / x.step))
    with _patched(v5, _e94=_e94, E94_ARMS=ladder_arms(ctx, v5.E94_ARMS)), \
            _patched(v7, pd=_Pd({"hpc_E63/timing.csv": pd.DataFrame(rows)})):
        v7.fig_wall_v2(_Renamed(ctx, "fig_wall_v3"))


# ------------------------------------------------------------------------------------------------ E148
def e148(ctx, name: str) -> pd.DataFrame:
    return pd.read_csv(root(ctx) / "hpc_E148" / f"{name}.csv", low_memory=False)


def e148_npz(ctx, folder: str, ds: str, seed: int = 0):
    f = list((root(ctx) / "hpc_E148" / folder).glob(f"{ds}_k*_s{seed}_n{g6.BIG[ds]}.npz"))
    assert len(f) == 1, (folder, ds, seed, f)
    return np.load(f[0])


def fig_length_dsm_v3(ctx) -> None:
    n = e148(ctx, "dsm")
    kern = swap(v6.e110(ctx), k154.loss(ctx), ("kernel",))
    with _patched(v6, e110=lambda _c: swap(kern, n[n.arm == "window"], ("window",)), e119=lambda _c: n):
        v7.fig_length_dsm_v2(_Renamed(ctx, "fig_length_dsm_v3"))


GEN = {"cnn": "window", "tfm": "tfm_slide", "mlp": "mlp_slide"}


def fig_generation_v3(ctx) -> None:
    def samples(ctx_, ds, seed):
        old, z = _e126_frozen(ctx_, ds, seed), e148_npz(ctx_, "samples", ds, seed)
        return {"data": old["data"], "nk": k154.sequences(ctx, ds, seed, old["data"]), **{k: z[v] for k, v in GEN.items() if v in z.files}}

    def first(ctx_, ds, L=g6.LG):
        return samples(ctx_, ds, 0)
    with _patched(v7, e126_samples=samples), _patched(g6, samples=first):
        v7.fig_generation_v2(_Renamed(ctx, "fig_generation_v3"))


_e126_frozen = v7.e126_samples


def fig_forecast_v8(ctx) -> None:
    n = e148(ctx, "cond")
    n = n[(n.kind == "cond") & n.arm.isin(("transformer_replace", "tfm_slide_replace"))].assign(arm="transformer_replace")
    n = n[n.apply(lambda r: r.n == g6.BIG[r.dataset], axis=1)]
    frozen = swap(_crps_frozen(ctx), k154.gaps(ctx), ("kernel_cond",))

    class Np:
        """numpy whose load() puts E148's transformer and E154's kernel samples next to E112's cases."""
        def __getattr__(self, k):
            return getattr(np, k)

        def load(self, f, **kw):
            z = np.load(f, **kw)
            ds = Path(f).name.split("_")[0]
            new, ker = e148_npz(ctx, "cond_samples", ds), k154.npz(ctx, "cond", ds)
            out = {k: z[k] for k in z.files if not k.endswith(("transformer_replace", "kernel_cond"))}
            for t in ("impute", "forecast"):
                m = min(len(z[f"{t}_cases"]), len(new[f"{t}_cases"]))
                assert np.allclose(z[f"{t}_cases"][:m], new[f"{t}_cases"][:m]), (ds, t)
                assert np.allclose(z[f"{t}_cases"][:m], ker[f"{t}_cases"][:m]), (ds, t)
                out[f"{t}_transformer_replace"], out[f"{t}_kernel_cond"] = new[f"{t}_transformer_replace"], ker[f"{t}_kernel_cond"]

            class Z(dict):
                files = list(out)
            return Z(out)
    with _patched(g6, _crps_rows=lambda _c: swap(frozen, n, ("transformer_replace",)), np=Np()):
        g6.fig_forecast_v7(_Renamed(ctx, "fig_forecast_v8"))


_crps_frozen = g6._crps_rows


@em152
def fig_applications_v5(ctx) -> None:
    """The generated rows are E154's kernel and E148's transformer; both have 512 sites, so the calcium column shows 512
    frames in every row (v4: 750)."""
    def long(ctx_, ds, k=0):
        d, z = app._long(ctx_, ds, k), e148_npz(ctx_, "samples", ds)
        G = {"kernel": k154.sequences(ctx_, ds, 0, z["reference"]), "transformer": z["tfm_slide"]}
        T = min(d["kernel"].shape[1], *(x.shape[1] for x in G.values()))
        return {**d, **{a: x[:, :T] for a, x in G.items()}}

    def calcium(ctx_):
        c = _calcium_frozen(ctx_)
        return {**c, **{k: c[k][:512] for k in ("t", "F", "S")}}
    with _patched(app, _long_slid=long, _calcium=calcium):
        app.fig_applications_v4(_Renamed(ctx, "fig_applications_v5"))


_calcium_frozen = app._calcium


# ------------------------------------------------------------------------------------------------ E150
def e150(ctx) -> pd.DataFrame:
    return pd.read_csv(root(ctx) / "hpc_E150" / "memo.csv", low_memory=False)


@v7.boxed
def fig_memorization_v8(ctx) -> None:
    """fig_memorization_v7 with E150's networks (averaged weights) in both rows; the kernel from E117 and E130."""
    n, old = e150(ctx), pd.read_csv(ctx.REPO / "outputs/hpc_E117_hairpin/hairpin.csv", low_memory=False)
    fig = ctx.plt.figure(figsize=(ctx.W["full"], 4.3))
    g1 = fig.add_gridspec(1, 4, left=0.075, right=0.995, top=0.88, bottom=0.63, wspace=0.3)
    with _patched(g6, MEM_ARMS=v7.MEM_ARMS_EM), _patched(v7, e120_dyn_rows=lambda c: swap(_dyn_frozen(c), n)):
        v7._memorization_rows(ctx, fig, g1, swap(old, n[n.dataset == "hairpin"]))
    ctx.save(fig, "fig_memorization_v8")


def fig_nn_distributions_v3(ctx) -> None:
    def pooled(ctx_, ds, n, arm):
        if arm == "kernel":
            return _nn_frozen(ctx_, ds, n, arm)
        z = [np.load(root(ctx) / "hpc_E150/arrays_dyn" / f"{ds}_n{n}_s{s}_{arm}.npz") for s in (0, 1, 2, 3)]
        return {k: np.concatenate([x[f] for x in z]) / np.sqrt(32)
                for k, f in (("selected", "selected_d1"), ("last", "last_d1"), ("held", "selected_h1"))}
    with _patched(v7, _nn_pooled=pooled):
        v7.fig_nn_distributions_v2(_Renamed(ctx, "fig_nn_distributions_v3"))


_dyn_frozen, _nn_frozen = v7.e120_dyn_rows, v7._nn_pooled


# ------------------------------------------------------------------------------------------------ kernel against data
def pair_law_drawn(lks, grid, w, sig, bins) -> np.ndarray:
    """The law of v7._pair_law with two changes. (1) The probability of a cell is the normal law's mass in it, not its
    density at the centre times the width: some calcium neurons have sigma = 0.05, half a cell. (2) Every seed has the
    same weight in the drawn range. One of the four calcium kernels has a second region near -14 that no recording visits
    and a chain cannot leave; how much of its long-run law sits there depends on where the power iteration starts, and
    with it, in v7, the weight of that seed (NEGATIVE_RESULTS N-36). Rows: y_{k+1}."""
    from scipy.special import ndtr
    cells = [np.diff(ndtr((np.asarray(bins)[:, None] - grid[None, :]) / s), axis=0) for s, _ in sig]
    tot = sum(wt for _, wt in sig)
    P = 0.0
    for lk in lks:
        K = app._norm_cols(lk, w)
        J = K * app._stationary(K, w)[None, :] * w[None, :] * w[:, None]
        p = sum(wt / tot * (A @ J @ A.T) for A, (_, wt) in zip(cells, sig))
        P = P + p / p.sum() / len(lks)
    return P


@em152
def fig_kernel_vs_data_v2(ctx) -> None:
    with _patched(v7, _pair_law=pair_law_drawn):
        v7.fig_kernel_vs_data(_Renamed(ctx, "fig_kernel_vs_data_v2"))


# ------------------------------------------------------------------------------------------------ kernels alone (E152)
@em152
def fig_clean_vs_em_v3(ctx) -> None:
    v7.fig_clean_vs_em_v2(_Renamed(ctx, "fig_clean_vs_em_v3"))


def fig_kernels_v10(ctx) -> None:
    """fig_kernels_v9 with E152's kernels (the MDN chosen on validation data, as in the text); the Fourier kernel is E56's.
    The v7 builder reads its curves from E113's files and E56's table: both are answered here."""
    mdn = k152.chosen_mdn(k152.part(ctx, "shapes")).set_index(["n", "seed"]).name
    folder = root(ctx) / "hpc_E152" / "kernels"

    class Np:
        def __getattr__(self, k):
            return getattr(np, k)

        def load(self, f, *a, **kw):
            seed, n, arm = Path(str(f)).stem.split("_", 2)
            z = np.load(folder / f"{seed}_{n}_{'mixture' if arm == 'em_bp' else mdn[int(n), int(seed)]}.npz")
            return dict(grid=z["grid"], log_k_slices=z["log_k"], slice_a=np.array([-1.0, 0.0, 1.0]))

    def densities(f, **kw):
        t = pd_read(f, **kw)
        rows = []
        for n, seed in sorted(set(zip(t.n_chains[t.arm == "energy"], t.seed[t.arm == "energy"]))):
            z = np.load(folder / f"{seed}_{n}_neural.npz")
            rows.append(pd.DataFrame(dict(arm="energy", seed=seed, n_chains=n, what="log_K", a=0.0, x=z["grid"], value=z["log_k"][1])))
        return pd.concat([t[t.arm != "energy"], *rows], ignore_index=True)
    pd_read = pd.read_csv

    def read_csv(f, *a, **kw):
        return densities(f, **kw) if Path(str(f)).name == "densities.csv" else pd_read(f, *a, **kw)
    with _patched(v7, np=Np()), _patched(pd, read_csv=read_csv):
        v7.fig_kernels_v9(_Renamed(ctx, "fig_kernels_v10"))
