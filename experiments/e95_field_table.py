#!/usr/bin/env python
"""E95 — the Allen-Cahn table in one protocol and in the DSM loss.

Four field cells (E33's T0.3_h1, T0.5_iso, T1_iso, T2_iso, d = 32), n = 2048, the same validation and test bundles for
every arm of a cell. Kernels by EM on one noisy copy per sequence (same ladder and selection for all, the kernel's own
stationary law as the initial law); networks by DSM on the clean sequences (as in the main text); the best linear
denoiser as the reference. Every row carries the DSM loss, the Bayes loss and the excess (E93's metric).

PREDECLARED in experiments/registry/E95.json (P1-P4, D1-D2) before this file was written.

    python experiments/e95_field_table.py --out outputs/E95/T0.3_h1_L32/s0 --cell T0.3_h1_L32 --seeds 0 --quick
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen_config import FROZEN  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.free_mixture_kernel import FreeMixtureKernel  # noqa: E402
from markov_score.kernels import MDNKernel, MixtureInnovationKernel  # noqa: E402
from markov_score.loglinear_kernel import LogLinearKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.pair_energy_kernel import PairEnergyKernel  # noqa: E402
from markov_score.tilted_kernel import TiltedWalkKernel  # noqa: E402
from markov_score.utils import rng_for  # noqa: E402

import e14_regime_baselines as e14  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e55_unet_energy as e55  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402

CELLS = ("T0.3_h1_L32", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32")
KERNELS = ("site_energy", "neural_kernel", "tilted_spline", "free_mixture", "loglinear", "mdn", "shift_mixture")
NETS = ("mlp", "window", "transformer")
ARMS = ("lmmse",) + KERNELS + NETS
RHO0, VAR0 = e33.SETTINGS["em_init_rho"], e33.SETTINGS["em_init_var"]


def field_data(cfg, cell_id, seed, n):
    chain, grid, w, log_k, log_mu, sigma0, A, Av, val, test, base = e55.common(cfg, cell_id, seed, n)
    mu = e33._stationary_mu(grid, w)
    return dict(A=A, Av=Av, val=val, test=test, grid=grid, w=w, cov=sigma0, mu_fn=mu, em_mu=mu, tag=cell_id,
                d=int(base["n_sites"]))


def init_kernel(cfg, arm, data, seed, n):
    grid = data["grid"]
    rng = rng_for("e95-init", arm, data["tag"], seed, n)
    if arm == "site_energy":
        return PairEnergyKernel.init(4, rho=RHO0, var=VAR0, half_width=float(np.max(np.abs(grid))))
    if arm == "neural_kernel":
        return e93._energy_init(cfg, data["tag"], seed, n, "e95")
    if arm == "tilted_spline":
        return TiltedWalkKernel.init("bspline", e33.SETTINGS["spline_basis"], grid, rho=RHO0, var=VAR0)
    if arm == "free_mixture":
        return FreeMixtureKernel.init(4, rho=RHO0, var=VAR0, lr=1e-2, n_inner=10)          # E60's settings
    if arm == "loglinear":
        return LogLinearKernel.init(10, rho=RHO0, var=VAR0, half_width=cfg["half_width"], grid_size=cfg["grid_size"])
    if arm == "mdn":
        return MDNKernel.init(e33.SETTINGS["mdn_components"], e33.SETTINGS["mdn_hidden"], rng)
    if arm == "shift_mixture":
        return MixtureInnovationKernel.init(e33.SETTINGS["components"], rho=RHO0, var=VAR0, rng=rng)
    raise ValueError(arm)


def arm_kernel(cfg, data, base, arm):
    t0 = time.time()
    seed, n, d = base["seed"], base["n"], data["d"]
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e95-em-{data['tag']}-M{n}", seed, d)]
    k0 = init_kernel(cfg, arm, data, seed, n)
    ck = set(e93._ladder(cfg["em_top"]))
    _, trace, saved = fit_em(k0, data["grid"], data["w"], groups, n_iters=max(ck), tol=FROZEN.em_loglik_tol,
                             checkpoints=ck, log_mu=data["em_mu"])
    cand = {it: (lambda k=k: e93._kernel_mean(data, k)) for it, k in saved.items()}
    return e93._pick(cand, data, {**base, "d": d}, arm, t0, n_params=int(np.asarray(k0.theta).size),
                     note=f"iters={len(trace.log_evidence)};{trace.stop_reason}")


COLS = ["cell", "n", "seed", "arm", "dsm", "excess", "bayes", "excess_levels", "val_excess", "checkpoint", "at_cap",
        "n_params", "wall", "failed", "note"]


def _done(path):
    if not path.exists():
        return set()
    with path.open() as fh:
        return {(r["cell"], int(r["seed"]), r["arm"]) for r in csv.DictReader(fh)}


def _append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow({c: row.get(c, "") for c in COLS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", default=CELLS[0], choices=CELLS)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--em-top", type=int, default=800)
    ap.add_argument("--net-steps", type=int, default=32_000)
    ap.add_argument("--quick", action="store_true", help="tiny budgets: a smoke run, never a result")
    args = ap.parse_args()
    q = args.quick
    steps = 200 if q else args.net_steps
    cfg = dict(half_width=FROZEN.half_width, grid_size=101 if q else FROZEN.n_grid, n_val=32 if q else 256,
               n_test=32 if q else 512, energy_lr=e93.e58.SETTINGS["energy_lr"], energy_inner=e93.e58.SETTINGS["energy_inner"],
               em_top=4 if q else args.em_top, torch_threads=1, batch_size=64, grad_clip=1.0,
               net_checkpoints=tuple(sorted({max(1, int(steps * f)) for f in (1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1)})))
    n = 64 if q else args.n
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rows.csv"
    (out / "params.json").write_text(json.dumps({**cfg, "args": vars(args), "nets": e93.NETS}, indent=1, default=str))
    done = _done(path)
    for seed in (int(x) for x in args.seeds.split(",")):
        todo = [a for a in args.arms.split(",") if (args.cell, seed, a) not in done]
        if not todo:
            continue
        data = field_data(cfg, args.cell, seed, n)
        base = dict(cell=args.cell, n=n, seed=seed)
        for arm in todo:
            t0 = time.time()
            try:
                if arm == "lmmse":
                    row = e93.arm_lmmse(cfg, data, {**base, "d": data["d"]})
                elif arm in KERNELS:
                    row = arm_kernel(cfg, data, base, arm)
                else:
                    row = e93.arm_net(cfg, data, {**base, "d": data["d"]}, arm)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                row = {**base, "arm": arm, "failed": 1, "note": f"{type(exc).__name__}: {exc}", "wall": time.time() - t0}
            row = {**row, "cell": args.cell}
            _append(path, row)
            print(f"[E95] {args.cell} seed={seed} {arm:14s} dsm={row.get('dsm', float('nan')):.4f} "
                  f"excess={row.get('excess', float('nan')):.3e} {time.time() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
