"""The applications figure of draft.tex (Sec. 5, fig:applications): the data on top, what the neural kernel learns below.

    MSD_NSYM=n MSD_TIME=t/T PYTHONPATH=$PWD/src .venv/bin/python tools/paper_figs/make_paper_figures.py \
        --layout twocol --font times fig_applications

Columns: (a) the stochastic Allen-Cahn field, (b) the DNA hairpin (E98), (c) calcium imaging (E96, Spikefinder dataset 7),
(d) alanine dipeptide (E106's data). Inputs: frozen outputs only (the kernels.csv thetas of E55, E98, E96) and the raw
data files under $MSD_DATA_EXTERNAL (default: <repo>/../data-external).

(a) top is an ILLUSTRATION, not a result: Euler-Maruyama of d phi = (phi_{i+1} - 2 phi_i + phi_{i-1} - V'(phi_i)) dtau
+ sqrt(2 Theta) dW on a ring of 200 sites, h = 1, Theta = 0.3, dt = 0.01, fixed seed; its stationary law is the field's.
Kernels are averaged over every seed of the frozen fits (E55 n = 2048 seeds 0-7; E98 n = 256 seeds 0-7; E96 dataset 7,
n = 512, splits 0-3), so no seed is chosen by eye. (a, b) bottom: the joint law pi(a) K(a'|a), pi the kernel's own
stationary law, each seed's normalised to unit mass; contours in (a): the same law for the true kernel. (c) bottom: the
conditional K(a'|a), each column scaled to its maximum (the rise is a rare event, invisible in the joint law). All on a
log10 colour scale from -3 to 0.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np

NAMES = ("fig_applications",)

KYMO = dict(L=200, T=300.0, dt=0.01, every=100, theta=0.3, seed=3)
HAIRPIN_SLICE = (2000, 2500)        # points of the training block at 0.4 ms (200 ms)
CALCIUM_DS, CALCIUM_T = 7, 750      # Spikefinder dataset, first 30 s at 25 Hz
ALANINE_FRAMES = (5000, 5200)       # trajectory 0, every 10th frame (10 ps): 2 ns
VMIN = -3.0


def _data_dir(ctx) -> Path:
    return Path(os.environ.get("MSD_DATA_EXTERNAL", str(ctx.REPO.parent / "data-external")))


def _theta(r) -> list[float]:
    return [float(x) for x in str(r.theta).split(";")]


# ------------------------------------------------------------------------------------------------ kernels
def _norm_cols(lk, w):
    K = np.exp(lk - lk.max(axis=0, keepdims=True))
    return K / (K * w[:, None]).sum(0, keepdims=True)


def _stationary(K, w, iters=6000):
    pi = np.ones(K.shape[0]) / w.sum()
    for _ in range(iters):
        pi = K @ (pi * w)
        pi /= (pi * w).sum()
    return pi


def _averaged(lks, grid, w, lo, hi) -> dict:
    """Seed average of the joint law (unit mass per seed) and of the conditional (column densities), cut to [lo, hi]."""
    sel = (grid >= lo) & (grid <= hi)
    Js, Ks = [], []
    for lk in lks:
        K = _norm_cols(lk, w)
        J = K * _stationary(K, w)[None, :] * w[None, :] * w[:, None]
        Js.append(J / J.sum())
        Ks.append(K)
    J = np.mean(Js, 0)[np.ix_(sel, sel)]
    K = np.mean(Ks, 0)[np.ix_(sel, sel)]
    return dict(joint=J / J.max(), cond=K / K.max(axis=0, keepdims=True), G=grid[sel])


def _field(ctx) -> dict:
    import figs_v5 as v5
    import pandas as pd
    from markov_score.energy_kernel import NeuralEnergyKernel
    _, c, _ = v5._learned_field_kernel(ctx)
    grid, w = c["grid"], np.asarray(c["w"])
    k = pd.read_csv(ctx.REPO / "outputs" / "hpc_E55_kern_T0.3_h1_L32" / "kernels.csv")
    lks = []
    for s in range(8):
        r = k[(k.selection == "risk") & (k.seed == s) & (k.n_chains == 2048)].iloc[-1]
        kern = NeuralEnergyKernel.from_theta(_theta(r), int(json.loads(r.hp)["hidden"]), float(np.max(np.abs(grid))))
        lks.append(kern.log_transition_matrix(grid))
    out = _averaged(lks, grid, w, -2.6, 2.6)
    out["true"] = _averaged([c["log_k"]], grid, w, -2.6, 2.6)["joint"]
    out["ext"] = (out["G"][0], out["G"][-1])
    return out


def _kymograph() -> np.ndarray:
    p = KYMO
    rng = np.random.default_rng(p["seed"])
    phi = np.where(rng.random(p["L"]) < 0.5, -1.0, 1.0)
    rows = []
    for i in range(int(p["T"] / p["dt"])):
        lap = np.roll(phi, 1) + np.roll(phi, -1) - 2 * phi
        phi = phi + p["dt"] * (lap - phi ** 3 + phi) + np.sqrt(2 * p["theta"] * p["dt"]) * rng.standard_normal(p["L"])
        if i % p["every"] == 0:
            rows.append(phi.copy())
    return np.array(rows)


def _hairpin(ctx) -> dict:
    import e98_hairpin as e98
    import pandas as pd
    from markov_score.bp_grid import make_grid
    from markov_score.energy_kernel import NeuralEnergyKernel
    d = e98.load(dict(e98.SETTINGS, data_dir=str(_data_dir(ctx) / "pymbar-hairpin-20R55_4T")))
    grid, w = make_grid(e98.SETTINGS["half_width"], e98.SETTINGS["grid_size"])
    k = pd.read_csv(ctx.REPO / "outputs" / "hpc_E98_kern" / "kernels.csv", usecols=lambda c: c != "val_curve")
    lks = [NeuralEnergyKernel.from_theta(_theta(k[(k.arm == "energy") & (k.seed == s) & (k.n_req == 256)].iloc[0]),
                                         e98.SETTINGS["energy_hidden"], e98.SETTINGS["half_width"]
                                         ).log_transition_matrix(grid) for s in range(8)]
    out = _averaged(lks, grid, w, -2.6, 2.6)
    m, s = d["mean_nm"], d["sd_nm"]
    a, b = HAIRPIN_SLICE
    out.update(ext=(m + s * out["G"][0], m + s * out["G"][-1]), y=m + s * d["train"][a:b],
               t=np.arange(b - a) * 0.1 * e98.SETTINGS["step"])     # raw points every 0.1 ms
    return out


def _calcium(ctx) -> dict:
    import e88_spikefinder as e88
    import pandas as pd
    from markov_score.bp_grid import make_grid
    from markov_score.energy_kernel import NeuralEnergyKernel
    cfg = dict(e88.SETTINGS, data_dir=str(_data_dir(ctx) / "spikefinder" / "train" / "spikefinder.train"))
    neurons = e88.load_dataset(cfg, CALCIUM_DS)
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    k = pd.concat([pd.read_csv(ctx.REPO / "outputs" / f"hpc_E96_kern_{x}" / "kernels.csv",
                               usecols=lambda c: c != "val_curve") for x in ("a", "b")], ignore_index=True)
    lks = []
    for s in range(4):
        r = k[(k.arm == "energy") & (k.seed == s) & (k.n_req == 512) & (k.dataset == CALCIUM_DS)].iloc[0]
        lks.append(NeuralEnergyKernel.from_theta(_theta(r), cfg["energy_hidden"], cfg["half_width"]
                                                 ).log_transition_matrix(grid))
    out = _averaged(lks, grid, w, -1.5, 6.0)
    j = int(np.argmax([nn["S"][:CALCIUM_T].sum() for nn in neurons]))   # the neuron with the most spikes in 30 s
    out.update(ext=(out["G"][0], out["G"][-1]), F=neurons[j]["F"][:CALCIUM_T], S=neurons[j]["S"][:CALCIUM_T],
               t=np.arange(CALCIUM_T) / 25.0, neuron=j)
    return out


def _alanine(ctx) -> dict:
    z = np.load(_data_dir(ctx) / "mdshare-alanine-dipeptide" / "alanine-dipeptide-3x250ns-backbone-dihedrals.npz")

    def cut(x):   # E106's cuts: phi in [2.1 - 2 pi, 2.1), psi in [-1.9, 2 pi - 1.9) (radians), so no basin wraps
        x = np.array(x, float)
        x[:, 0] = (x[:, 0] - 2.1) % (2 * np.pi) + 2.1 - 2 * np.pi
        x[:, 1] = (x[:, 1] + 1.9) % (2 * np.pi) - 1.9
        return np.degrees(x)
    a, b = ALANINE_FRAMES
    return dict(all=cut(np.concatenate([z[k][::10] for k in ("arr_0", "arr_1", "arr_2")])),
                clip=cut(z["arr_0"][::10][a:b]),
                R=[[np.degrees(2.1) - 360, np.degrees(2.1)], [np.degrees(-1.9), np.degrees(-1.9) + 360]])


# ------------------------------------------------------------------------------------------------ panels
def _kernel(ax, Kd, view, ink, true=None, ticks=None):
    img = Kd[view]
    ax.imshow(np.log10(np.maximum(img, 10 ** VMIN)), origin="lower", extent=(*Kd["ext"], *Kd["ext"]), cmap="Blues",
              aspect="auto", interpolation="nearest", vmin=VMIN, vmax=0)
    if true is not None:
        g = np.linspace(Kd["ext"][0], Kd["ext"][1], true.shape[0])
        ax.contour(g, g, np.log10(np.maximum(true, 1e-6)), levels=[-0.6, -0.22], colors=ink, linewidths=0.6,
                   linestyles=["--", "-"])
    ax.set_xlabel(r"$a_k$", labelpad=0)
    ax.set_ylabel(r"$a_{k+1}$", labelpad=0)
    if ticks is not None:
        ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.minorticks_off()


def _title(ax, s):
    ax.set_title(s, loc="left", fontsize=9, pad=3)


def fig_applications(ctx) -> None:
    sys.path.insert(0, str(ctx.REPO / "experiments"))
    ink, band = ctx.INK, "0.85"
    AC, H, Ca, Al = _field(ctx), _hairpin(ctx), _calcium(ctx), _alanine(ctx)
    K = _kymograph()

    fig = ctx.plt.figure(figsize=(ctx.W["full"], 3.35))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.25, 1.25, 1.0], height_ratios=[1, 1.05], wspace=0.45, hspace=0.55,
                          left=0.06, right=0.99, top=0.93, bottom=0.11)
    # (a) the field
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(K, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1.6, vmax=1.6, interpolation="nearest",
              extent=(0, K.shape[1], 0, K.shape[0] * KYMO["every"] * KYMO["dt"]))
    ax.set_xlabel(r"site $k$", labelpad=1); ax.set_ylabel(r"time $\tau$", labelpad=1)
    _title(ax, "(a) Allen–Cahn field")
    _kernel(fig.add_subplot(gs[1, 0]), AC, "joint", ink, true=AC["true"], ticks=[-2, 0, 2])
    # (b) the hairpin
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(H["t"], H["y"], color=ink, lw=0.5)
    ax.axvspan(80, 80 + 32 * 0.4, color=band, lw=0, zorder=0)
    ax.set_xlim(0, H["t"][-1])
    ax.set_xlabel("time (ms)", labelpad=1); ax.set_ylabel("extension (nm)", labelpad=1)
    _title(ax, "(b) DNA hairpin")
    _kernel(fig.add_subplot(gs[1, 1]), H, "joint", ink)
    # (c) calcium
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(Ca["t"], Ca["F"], color=ink, lw=0.5)
    lo = Ca["F"].min() - 0.9
    sp = np.flatnonzero(Ca["S"] > 0)
    ax.vlines(Ca["t"][sp], lo, lo + 0.6, color=ink, lw=0.6)
    ax.axvspan(10, 10 + 32 / 25, color=band, lw=0, zorder=0)
    ax.set_xlim(0, Ca["t"][-1]); ax.set_ylim(lo - 0.2, None)
    ax.set_xlabel("time (s)", labelpad=1); ax.set_ylabel("fluorescence", labelpad=1)
    _title(ax, "(c) calcium imaging")
    _kernel(fig.add_subplot(gs[1, 2]), Ca, "cond", ink, ticks=[0, 2, 4, 6])
    # (d) alanine: the data on top (the angle psi against time, as for the hairpin and calcium), the two angles below
    ax = fig.add_subplot(gs[0, 3])
    a, R = Al["all"], Al["R"]
    c = Al["clip"]
    tt = np.arange(len(c)) * 0.01
    ax.plot(tt, c[:, 1], color=ink, lw=0.6)
    ax.axvspan(0.5, 0.5 + 0.32, color=band, lw=0, zorder=0)
    ax.set_xlim(0, tt[-1]); ax.set_ylim(*R[1]); ax.set_yticks([-90, 0, 90, 180]); ax.minorticks_off()
    ax.set_xlabel("time (ns)", labelpad=1); ax.set_ylabel(r"$\psi$ (deg)", labelpad=1)
    _title(ax, "(d) alanine dipeptide")
    ax = fig.add_subplot(gs[1, 3])
    Hh, _, _ = np.histogram2d(a[:, 0], a[:, 1], bins=90, range=R)
    ax.imshow(np.log(Hh.T + 1), origin="lower", extent=(*R[0], *R[1]), cmap="Blues", aspect="auto",
              interpolation="nearest")
    ax.set_xticks([-180, -90, 0, 90]); ax.set_yticks([-90, 0, 90, 180]); ax.minorticks_off()
    ax.set_xlabel(r"$\phi$ (deg)", labelpad=1); ax.set_ylabel(r"$\psi$ (deg)", labelpad=1)
    print(f"fig_applications: calcium dataset {CALCIUM_DS} neuron {Ca['neuron']} ({int(Ca['S'].sum())} spikes in 30 s); "
          f"hairpin {H['ext'][0]:.1f}-{H['ext'][1]:.1f} nm")
    ctx.save(fig, "fig_applications")
