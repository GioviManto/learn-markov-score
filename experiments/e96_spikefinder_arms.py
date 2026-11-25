#!/usr/bin/env python
"""E96 — real calcium imaging (Spikefinder) with the paper's model set, at n = 16 ... 512 training windows.

Everything about the data is E88's (experiments/e88_spikefinder.py, imported, RNG tags kept): preprocessing, neuron splits,
validation and test windows, the test noise, the scaling of the fluorescence, the DSM / NLL / spike metrics. Seeds 0 and 1
are therefore E88's splits, and at n = 256 the energy kernel and the window CNN repeat E88's cells exactly (gate G1).

Arms
----
kernels   free4 (E60's free 2-D Gaussian mixture, C = 4) and energy (E88's neural kernel), EM through grid BP on the scaled
          fluorescence, E56's ladder, selection on the validation DSM loss          -> kernels.csv (dsm, nll, spike_corr)
nets      mlp, window, transformer (E93's configurations) and bigru (E88's), DSM on the fluorescence windows, E88's recipe
          and ladder to 32,000 steps, selection on the validation DSM loss        -> nets.csv (dsm)
ref       lmmse: the linear denoiser of the Gaussian with the empirical mean and covariance of all training-neuron windows
          of the split (independent of n), on the same test windows and noise      -> ref.csv (dsm)

PREDECLARED in experiments/registry/E96.json (G1, G2, P1-P4, D1-D4) before this file was written. Data are NOT in git:
MSD_SPIKEFINDER_DIR (or --set data_dir=...) points at the extracted spikefinder.train/ folder.

    python experiments/e96_spikefinder_arms.py --quick --output-dir outputs/E96_quick --workers 4
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e56_kernel_families as e56  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.free_mixture_kernel import FreeMixtureKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

T_SCHEDULE = e88.T_SCHEDULE
KERNEL_ARMS = ("energy", "free4")                                     # slowest first, for the worker pool's tail
NETS = ("transformer", "bigru", "mlp", "window")
NET_HP = {"mlp": ({"hidden": [128, 128]}, 1e-3),                      # E93's NETS (outputs/E03/winners.json)
          "window": ({"radius": 4, "width": 64}, 1e-3),               # = E88's
          "transformer": ({"d": 32, "heads": 4, "layers": 2}, 3e-3),
          "bigru": ({"hidden": 32}, 1e-3)}                            # = E88's

SETTINGS = dict(e88.SETTINGS, seeds=(0, 1, 2, 3), sizes=(512, 256, 128, 64, 32, 16), arms=KERNEL_ARMS, nets=NETS,
                free_components=4, free_lr=1e-2, free_inner=10, free_ladder=e56.LADDER)
QUICK = dict(e88.QUICK, seeds=(0,), sizes=(32,), arms=KERNEL_ARMS, nets=NETS, free_ladder=(2, 4))


# E88's kernel and network cells are reused unchanged; they look up the initial kernel, the ladder and the network
# hyperparameters in e88's module globals, which are extended here (at import, so every spawned worker sees it too).
# energy, gauss and mixture, window and bigru keep E88's definitions exactly.
_e88_kernel0, _e88_ladder = e88._kernel0, e88._ladder


def _kernel0(cfg, arm, k, seed, n):
    if arm == "free4":
        return FreeMixtureKernel.init(int(cfg["free_components"]), rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                                      lr=cfg["free_lr"], n_inner=int(cfg["free_inner"]))
    return _e88_kernel0(cfg, arm, k, seed, n)


def _ladder(cfg, arm):
    if arm == "free4":
        return tuple(int(c) for c in cfg["free_ladder"])
    return _e88_ladder(cfg, arm)


e88._kernel0, e88._ladder = _kernel0, _ladder
e88.NET_HP = {**e88.NET_HP, **NET_HP}


def _kernel_cell(args):
    return e88._kernel_cell(args)


def _net_cell(args):
    return e88._net_cell(args)


def _ref_cell(args):
    """lmmse on the split's pooled training-neuron windows: E[F | y] = m + a S (a^2 S + D I)^-1 (y - a m)."""
    cfg, k, seed = args
    neurons = e88.load_dataset(cfg, k)
    sp = e88.split(cfg, k, seed, neurons)
    W, _ = sp["rest"]
    m = W.mean(0)
    S = np.cov(W, rowvar=False)
    Wt, St = sp["test"]
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    eye = np.eye(W.shape[1])
    per = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * Wt + np.sqrt(de) * xi_t[t]
        G = al * S @ np.linalg.inv(al * al * S + de * eye)
        mean = m + (Y - al * m) @ G.T
        xh = (Y - al * mean) / np.sqrt(de)
        per[t] = float(((xi_t[t] - xh) ** 2).mean())
    base = dict(dataset=k, seed=seed, n_req=-1, n_train=len(W), arm="lmmse", sigma_med=float(np.median(St)))
    rows = [{**base, "metric": "dsm", "level": t, "neuron": -1, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "neuron": -1, "value": float(np.mean(list(per.values())))})
    return rows


# ------------------------------------------------------------------------------------------- parts

def _cells(cfg, arms):
    return [(cfg, k, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in arms
            for k in cfg["datasets"] for s in cfg["seeds"]]


def part_kernels(cfg, out, workers):
    write_csv(Path(out) / "kernels.csv", run_cells(_cells(cfg, cfg["arms"]), _kernel_cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_nets(cfg, out, workers):
    write_csv(Path(out) / "nets.csv", run_cells(_cells(cfg, cfg["nets"]), _net_cell, workers, out, "nets.csv",
                                                key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_ref(cfg, out, workers):
    cells = [(cfg, k, s) for k in cfg["datasets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "ref.csv", run_cells(cells, _ref_cell, workers, out, "ref.csv", key=lambda c: f"d{c[1]}_s{c[2]}"))


def main() -> None:
    parser = experiment_parser("e96_spikefinder_arms", "Real calcium imaging: the paper's model set at n = 16-512")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"ref": ("lmmse reference", lambda c, o: part_ref(c, o, w)),
             "kernels": ("free4 and energy by EM from fluorescence", lambda c, o: part_kernels(c, o, w)),
             "nets": ("mlp, window, transformer, bigru by DSM on fluorescence", lambda c, o: part_nets(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
