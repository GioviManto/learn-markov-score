#!/usr/bin/env python
"""E80 — the networks at their best on the Laplace chain.

The paper's Laplace-chain figure compares the learned kernels with a global MLP and a one-layer window CNN under E03's
recipe (constant learning rate, no weight averaging, 32,000 steps). Two questions from a reviewer's reading:

  1. In E58 every MLP fit at N >= 8192 ended on its last checkpoint. Are the kernels still ahead when the networks are
     trained as well as we can train them, and how much more data does the best network need?
  2. The window CNN's plateau at 0.12 is four times above the exact radius-4 limit (E15: 0.030). Does it move with
     capacity and training?

Every network here trains by standard denoising score matching on the clean sequences under E55's recipe
(markov_score.unet_ddpm.train_dsm: Adam, warm-up, gradient clip, EMA of the weights, batch 128), for 2^17 steps, at two
learning rates; the (learning rate, checkpoint) with the lowest validation error against the exact score is kept, the
selection rule of every arm in the paper. Bundles are E03's (exp31-train/val/test), so rows pair by seed with the
frozen E02a, E03, E56, E58 and E70 rows.

Parts
-----
nets      (seed, n, arm, lr) -> nets.csv, one row per level
kernels   (seed, n, arm) at the sizes E58 does not have -> kernels.csv (E58's code, unchanged)

PREDECLARED in experiments/registry/E80.json (P1-P6, D1-D4) before this file was written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

import e03_baselines as e03  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402

N_SITES = FROZEN.n_sites
T_SCHEDULE = tuple(FROZEN.t_grid)
# arm -> (architecture of markov_score.nn_torch, its hyper-parameters)
ARMS = {
    "mlp_h128": ("mlp", dict(hidden=(128, 128))),             # the paper's global MLP
    "mlp_h512": ("mlp", dict(hidden=(512, 512))),
    "window_r4_w64": ("window", dict(radius=4, width=64)),    # the paper's window CNN
    "window_r4_w256": ("window", dict(radius=4, width=256)),
    "window_r8_w256": ("window", dict(radius=8, width=256)),
    "tcn_c64": ("tcn", dict(channels=64, dilations=(1, 2, 4, 8))),
    "bigru_h32": ("bigru", dict(hidden=32)),                  # E03's best network
    "bigru_h128": ("bigru", dict(hidden=128)),
}
HALF_OCTAVES = tuple(sorted({int(round(2 ** (k / 2))) for k in range(18, 35)}))      # 512 ... 131072

SETTINGS = dict(
    seeds=(0, 1, 2, 3), sizes=(2048, 8192, 32768, 131072), arms=tuple(ARMS), lrs=(1e-3, 3e-4),
    steps=2 ** 17, net_checkpoints=HALF_OCTAVES, batch_size=128, warmup=1000, ema_decay=0.999, grad_clip=1.0,
    n_val=e58.SETTINGS["n_val"], n_test=e58.SETTINGS["n_test"], grid_size=FROZEN.n_grid, half_width=FROZEN.half_width,
    eval_chunk=1024, torch_threads=1,
    kernel_sizes=(131072,), kernel_arms=("energy_h16", "mixture_clean"),
)
QUICK = dict(seeds=(0,), sizes=(32,), arms=("mlp_h128", "window_r4_w64", "bigru_h32"), lrs=(1e-3,), steps=64,
             net_checkpoints=(32, 64), batch_size=16, warmup=8, n_val=32, n_test=32, grid_size=101, kernel_sizes=(32,),
             kernel_arms=("mixture_clean",))


def build(arm: str, seed_init: int):
    """The arm's network; its initial weights depend on `seed_init` only."""
    import torch

    from markov_score import nn_torch as nt
    arch, hp = ARMS[arm]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_init)
        return nt.build(arch, N_SITES, **hp)


def fit_net(cfg, A, val, arm, lr, seed, n):
    """Train one network under E55's recipe and keep the checkpoint with the lowest validation error (all sites)."""
    import torch

    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    torch.set_num_threads(int(cfg["torch_threads"]))
    model = build(arm, int(rng_for("e80-init", arm, seed, n, lr).integers(0, 2 ** 31 - 1)))
    ck = tuple(c for c in cfg["net_checkpoints"] if c <= cfg["steps"])
    dcfg = ud.DSMConfig(steps=int(cfg["steps"]), batch_size=int(cfg["batch_size"]), lr=float(lr), warmup=int(cfg["warmup"]),
                        grad_clip=float(cfg["grad_clip"]), ema_decay=float(cfg["ema_decay"]), checkpoints=ck,
                        seed=int(rng_for("e80-train", arm, seed, n, lr).integers(0, 2 ** 31 - 1)), device="cpu")
    t0 = time.perf_counter()
    clock = {}
    saved = ud.train_dsm(model, A, T_SCHEDULE, dcfg, clock=clock)
    train_seconds = time.perf_counter() - t0

    def mean_fn(X, t):
        return ud.posterior_mean(model, X, t, int(cfg["eval_chunk"]))

    curve = {}
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        curve[step] = e03._risk(e58.score_pairs(mean_fn, val))
    best = min(curve, key=curve.get)
    model.load_state_dict(saved[best])
    info = {"lr": float(lr), "checkpoint": int(best), "at_cap": int(best == max(saved)), "val_risk": float(curve[best]),
            "n_params": int(nt.n_params(model)), "steps": int(cfg["steps"]), "train_seconds": train_seconds,
            "sec_per_step": train_seconds / max(int(cfg["steps"]), 1),
            "val_curve": ";".join(f"{k}:{v:.6f}" for k, v in sorted(curve.items()))}
    return mean_fn, info


def _net_cell(args):
    cfg, seed, n, arm, lr = args
    A, val, test, base = e03._cell_common(cfg, seed, n)
    arch, hp = ARMS[arm]
    mean_fn, info = fit_net(cfg, A, val, arm, lr, seed, n)
    pairs = e58.score_pairs(mean_fn, test)
    pooled = e03._risk(pairs)
    print(f"  [E80] seed={seed} n={n:>6} {arm:15s} lr={lr:g} risk={pooled:.4f} ck={info['checkpoint']} "
          f"{info['train_seconds'] / 60:.0f} min", flush=True)
    return [{**base, "arm": arm, "arch": arch, "hp": json.dumps(hp), "t": t, "sq_err": e, "sq_ref": r,
             "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan, "risk_pooled": pooled, **info, "failed": 0}
            for t, (e, r) in zip(T_SCHEDULE, pairs)]


def _kernel_cfg(cfg):
    """E58's settings with the restart rule of E70 (the neural kernel's fit as the paper's figures use it)."""
    return dict(e58.SETTINGS, n_val=cfg["n_val"], n_test=cfg["n_test"], grid_size=cfg["grid_size"],
                half_width=cfg["half_width"], energy_fresh=True, torch_threads=cfg["torch_threads"],
                **({"ladder": (2, 4), "ideal_ladder": (1, 2)} if cfg.get("_quick") else {}))


def _kernel_cell(args):
    cfg, seed, n, arm = args
    return e58._kernel_cell((_kernel_cfg(cfg), "laplace", seed, n, arm))


def _net_key(cell):
    _, seed, n, arm, lr = cell
    return f"s{seed}_n{n}_{arm}_lr{lr:g}"


def part_nets(cfg, out, workers):
    # the slowest arms first, so the pool's tail is short
    order = sorted(cfg["arms"], key=lambda a: ("bigru" not in a, "tcn" not in a, "window" not in a, a))
    cells = [(cfg, s, n, a, lr) for n in sorted(cfg["sizes"], reverse=True) for a in order for lr in cfg["lrs"]
             for s in cfg["seeds"]]
    print(f"  nets: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "nets.csv", run_cells(cells, _net_cell, workers, out, "nets.csv", key=_net_key))


def part_kernels(cfg, out, workers):
    cells = [(cfg, s, n, a) for n in cfg["kernel_sizes"] for s in cfg["seeds"]
             for a in ("lmmse",) + tuple(cfg["kernel_arms"])]
    print(f"  kernels: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kernel_cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e80_nets_at_best", "the networks at their best on the Laplace chain")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    unknown = [a for a in cfg["arms"] if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; known: {list(ARMS)}")
    run_cfg = dict(cfg, _quick=bool(args.quick))
    w = args.workers
    parts = {"nets": ("networks under E55's recipe", lambda c, o: part_nets(c, o, w)),
             "kernels": ("clean-data kernels at the sizes E58 lacks", lambda c, o: part_kernels(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, "arm_table": {a: [ARMS[a][0], ARMS[a][1]] for a in cfg["arms"]}, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(run_cfg, out)


if __name__ == "__main__":
    main()
