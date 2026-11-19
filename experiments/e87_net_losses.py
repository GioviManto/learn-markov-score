#!/usr/bin/env python
"""E87 — the networks' training and test DSM losses along training, against the BP oracle and the clean-data kernel.

Jerome's pen notes (18 Nov): 'memorization: train/test loss, stop loss', 'L_DSM' against n with BP below, and
'+ transformer' on the step-efficiency figure. E03 kept only the validation score error at seven checkpoints. Here E03's
six screened networks are retrained on E03's data (tags exp31-*) and logged at a finer ladder:

    train_dsm   mean over the n training chains, sites and the twelve levels of (xi - eps_hat)^2, one fixed noise draw
    test_dsm    the same on E03's 2048 test chains, the noise recovered from their clean values
    test_risk   E03's relative score error (all sites);  val_risk  E03's selection criterion (bulk sites)

and the floors: the oracle (BP with the true kernel) on the same train and test draws, and energy_clean (E58's clean ML
of the width-16 neural kernel, E56's ladder, selected on validation) on the test draws.

Parts
-----
nets     seeds x sizes x networks -> curves.csv, one row per (seed, n, arch, step)
floors   seeds x sizes -> floors.csv, the oracle and energy_clean rows

PREDECLARED in experiments/registry/E87.json (G1, P1-P4, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e61_chain_panel as e61  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

N_SITES, T_SCHEDULE = e03.N_SITES, e03.T_SCHEDULE
LADDER = (250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000)
WINNERS = {"mlp": ({"hidden": [128, 128]}, 1e-3), "window": ({"radius": 4, "width": 64}, 1e-3),     # outputs/E03/winners.json
           "tcn": ({"channels": 32, "dilations": [1, 2, 4, 8]}, 1e-3), "bigru": ({"hidden": 32}, 1e-3),
           "transformer": ({"d": 32, "heads": 4, "layers": 2}, 3e-3), "unet": ({"channels": 16}, 1e-3)}
ARCHS = ("transformer", "bigru", "tcn", "unet", "mlp", "window")          # slowest first

SETTINGS = dict(e56.SETTINGS, seeds=tuple(range(8)), sizes=(32, 128, 512, 2048), archs=ARCHS, ladder_nets=LADDER,
                batch_size=64, grad_clip=1.0, torch_threads=1, energy_hidden=16, energy_fresh=True, device="cpu")
QUICK = dict(e56.QUICK, seeds=(0,), sizes=(32,), archs=("mlp", "window"), ladder_nets=(20, 40), batch_size=16,
             grad_clip=1.0, torch_threads=1, energy_hidden=8, energy_fresh=True, device="cpu")


def data(cfg, seed, n):
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    prior = LaplaceAR1(FROZEN.rho)
    log_k = prior.log_transition_matrix(grid)
    rng_train = rng_for("exp31-train", seed, n)
    A = np.stack([prior.sample(rng_train, N_SITES) for _ in range(n)])
    _, val = e03._bundle(prior, log_k, grid, w, "exp31-val", seed, cfg["n_val"])
    A_te, test = e03._bundle(prior, log_k, grid, w, "exp31-test", seed, cfg["n_test"])
    noise = rng_for("e87-train-eval", seed, n)
    train = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * noise.standard_normal(A.shape)
        train[t] = (X, grid_bp_batch(grid, w, log_k, X, al, de)[0])
    base = dict(seed=seed, n_chains=n, val_bundle=e03._bundle_hash(val), test_bundle=e03._bundle_hash(test))
    return grid, w, A, val, (A, train), (A_te, test), base


def dsm(mean_fn, clean, bundle):
    """Mean of (xi - eps_hat)^2 over chains, sites and levels, xi recovered from the clean chains."""
    tot = 0.0
    for t in T_SCHEDULE:
        X = bundle[t][0]
        al, de = alpha_delta(t)
        xi = (X - al * clean) / np.sqrt(de)
        eps_hat = (X - al * mean_fn(X, t)) / np.sqrt(de)
        tot += float(((xi - eps_hat) ** 2).mean())
    return tot / len(T_SCHEDULE)


def _net_cell(args):
    cfg, seed, n, arch = args
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg["torch_threads"]))
    grid, w, A, val, (A_tr, train), (A_te, test), base = data(cfg, seed, n)
    hp, lr = WINNERS[arch]
    model = nt.build(arch, N_SITES, **hp)
    ck = tuple(int(c) for c in cfg["ladder_nets"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=cfg["batch_size"], lr=lr, grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE,
                          seed=int(rng_for("e87-net-seed", arch, seed, n).integers(0, 2**31 - 1)))
    t0 = time.time()
    saved = nt.train(model, A, tcfg)
    wall = time.time() - t0
    rows = []
    for step in sorted(saved):
        den = nt.Denoiser(nt.load_checkpoint(model, saved[step]), "eps")
        rows.append({**base, "arch": arch, "step": step, "val_risk": e03._risk(e03._eval(den, val, "bulk")),
                     "test_risk": e03._risk(e03._eval(den, test, "all")),
                     "test_dsm": dsm(den.posterior_mean, A_te, test), "train_dsm": dsm(den.posterior_mean, A_tr, train),
                     "n_params": nt.n_params(model), "wall_train": wall})
    best = min(rows, key=lambda r: r["val_risk"])["step"]
    for r in rows:
        r["selected"] = int(r["step"] == best)
    sel = next(r for r in rows if r["selected"])
    print(f"  [E87] seed={seed} n={n:>5} {arch:11s} step*={best:>5} test_risk={sel['test_risk']:.4f} "
          f"train_dsm={rows[-1]['train_dsm']:.4f} test_dsm={rows[-1]['test_dsm']:.4f} {wall:.0f}s", flush=True)
    return rows


def _floors_cell(args):
    cfg, seed, n = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    grid, w, A, val, (A_tr, train), (A_te, test), base = data(cfg, seed, n)
    oracle = lambda b: (lambda X, t: b[t][1])           # BP with the true kernel on the bundle's own draws
    rows = [{**base, "arch": "oracle", "step": 0, "test_risk": 0.0,
             "test_dsm": dsm(oracle(test), A_te, test), "train_dsm": dsm(oracle(train), A_tr, train), "selected": 1}]
    k0 = replace(e56._init_kernel(cfg, "energy", seed, n, cfg["energy_hidden"]), fresh_on_reject=True)
    try:
        k, info = e61._fit_clean_and_select(cfg, k0, A, grid, w, val)
        lk = k.log_transition_matrix(grid)
        mean_fn = lambda X, t: grid_bp_batch(grid, w, lk, X, *alpha_delta(t))[0]
        rows.append({**base, "arch": "energy_clean", "step": info["checkpoint"],
                     "test_risk": e03._risk(e56._pairs(k, test, grid, w)), "test_dsm": dsm(mean_fn, A_te, test),
                     "train_dsm": dsm(mean_fn, A_tr, train), "selected": 1, "val_risk": info["val_risk"], "failed": 0})
    except FloatingPointError as exc:       # a failed fit is a row, and it counts against
        rows.append({**base, "arch": "energy_clean", "failed": 1, "stop_reason": f"FloatingPointError: {exc}"})
    print(f"  [E87 floors] seed={seed} n={n:>5} oracle test_dsm={rows[0]['test_dsm']:.4f} "
          f"energy_clean test_dsm={rows[-1].get('test_dsm', np.nan):.4f}", flush=True)
    return rows


def part_nets(cfg, out, workers):
    cells = [(cfg, s, n, a) for a in cfg["archs"] for n in sorted(cfg["sizes"], reverse=True) for s in cfg["seeds"]]
    write_csv(Path(out) / "curves.csv", run_cells(cells, _net_cell, workers, out, "curves.csv",
                                                  key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def part_floors(cfg, out, workers):
    cells = [(cfg, s, n) for n in sorted(cfg["sizes"], reverse=True) for s in cfg["seeds"]]
    write_csv(Path(out) / "floors.csv", run_cells(cells, _floors_cell, workers, out, "floors.csv",
                                                  key=lambda c: f"s{c[1]}_n{c[2]}"))


def main() -> None:
    parser = experiment_parser("e87_net_losses", "networks' train and test DSM losses along training, with BP floors")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"floors": ("the oracle and the clean-data neural kernel", lambda c, o: part_floors(c, o, w)),
             "nets": ("E03's six networks, logged along training", lambda c, o: part_nets(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
