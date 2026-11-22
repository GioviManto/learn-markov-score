#!/usr/bin/env python
"""E94 — the step-efficiency curves in the DSM loss.

The paper's step-efficiency figure (parameter updates against error, Laplace chain, n = 2048) and the wall-clock figure
built on it were drawn in the relative score error, and E63/E65 stored their curves only pooled over levels, so they
cannot be converted. Here every checkpoint of every arm is scored in the DSM loss: E93's metric (E89's formula,
Delta_t sq_err / M averaged over the twelve levels, against the exact score from BP with the true kernel) on one test
bundle. No checkpoint is selected; every one is a row.

Arms (one update = an EM iteration of the mixture, an Adam step of the neural kernel or of a network):
    mixture_em    the mixture of 8 Gaussians by EM on one noisy copy per sequence; updates = EM iterations
    energy_em     the neural kernel (energy_h16) by EM; ten Adam steps per iteration
    energy_clean  the same kernel by maximum likelihood on the clean sequences; ten Adam steps per M-step
    mlp, window, transformer   DSM on the clean sequences, E03's recipe, batch 64

PREDECLARED in experiments/registry/E94.json (P1-P4, D1-D2) before this file was written.

    python experiments/e94_dsm_curves.py --out outputs/E94/s0 --seeds 0 --quick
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
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.kernels import MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import rng_for  # noqa: E402

import e14_regime_baselines as e14  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402

D = 32
N_TRAIN = 2048
ARMS = ("mixture_em", "energy_em", "energy_clean", "mlp", "window", "transformer")
MIX_LADDER = (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800)
EM_LADDER = (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200)
CLEAN_LADDER = (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2400, 3000)
NET_STEPS = (125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000)
COLS = ["seed", "arm", "checkpoint", "updates", "dsm", "excess", "bayes", "n_params", "failed", "note"]


def _rows(base, arm, items, data, n_params, note=""):
    """items: [(checkpoint, updates, factory)]; every checkpoint is scored on the test bundle."""
    out = []
    for ck, upd, factory in items:
        try:
            ex, bay = e93.excess_levels(factory(), data["test"])
        except FloatingPointError:
            out.append({**base, "arm": arm, "checkpoint": ck, "updates": upd, "failed": 1, "note": "FloatingPointError"})
            continue
        out.append({**base, "arm": arm, "checkpoint": ck, "updates": upd, "dsm": float(ex.mean() + bay.mean()),
                    "excess": float(ex.mean()), "bayes": float(bay.mean()), "n_params": n_params, "failed": 0, "note": note})
    return out


def _groups(data, seed):
    return [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e94-em-{data['tag']}", seed, D)]


def arm_mixture_em(cfg, data, base):
    k0 = MixtureInnovationKernel.init(cfg["components"], rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                                      rng=rng_for("e94-mix-init", data["tag"], base["seed"]))
    ck = set(cfg["mix_ladder"])
    _, trace, saved = fit_em(k0, data["grid"], data["w"], _groups(data, base["seed"]), n_iters=max(ck),
                             tol=FROZEN.em_loglik_tol, checkpoints=ck, log_mu=None)
    items = [(c, c, (lambda k=k: e93._kernel_mean(data, k))) for c, k in sorted(saved.items())]
    return _rows(base, "mixture_em", items, data, int(np.asarray(k0.theta).size), f"stop={trace.stop_reason}")


def arm_energy_em(cfg, data, base):
    k0 = e93._energy_init(cfg, data["tag"], base["seed"], N_TRAIN, "e94em")
    ck = set(cfg["em_ladder"])
    _, trace, saved = fit_em(k0, data["grid"], data["w"], _groups(data, base["seed"]), n_iters=max(ck),
                             tol=FROZEN.em_loglik_tol, checkpoints=ck, log_mu=None)
    inner = cfg["energy_inner"]
    items = [(c, c * inner, (lambda k=k: e93._kernel_mean(data, k))) for c, k in sorted(saved.items())]
    return _rows(base, "energy_em", items, data, int(np.asarray(k0.theta).size), f"stop={trace.stop_reason}")


def arm_energy_clean(cfg, data, base):
    k0 = e93._energy_init(cfg, data["tag"], base["seed"], N_TRAIN, "e94clean")
    stats = clean_statistics(data["grid"], data["A"])
    saved, _ = e58.fit_clean_ladder(k0, data["grid"], stats, set(cfg["clean_ladder"]))
    inner = cfg["energy_inner"]
    items = [(c, c * inner, (lambda k=k: e93._kernel_mean(data, k))) for c, k in sorted(saved.items())]
    return _rows(base, "energy_clean", items, data, int(np.asarray(k0.theta).size))


def arm_net(cfg, data, base, arch):
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(1)
    conf = e93.NETS[arch]
    ck = tuple(cfg["net_steps"])
    torch.manual_seed(int(rng_for("e94-net-init", arch, base["seed"]).integers(0, 2**31 - 1)))
    model = nt.build(arch, D, **conf["hp"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=64, lr=conf["lr"], grad_clip=1.0, parameterization="eps", loss="dsm",
                          checkpoints=ck, t_levels=tuple(FROZEN.t_grid),
                          seed=int(rng_for("e94-net-train", arch, base["seed"]).integers(0, 2**31 - 1)),
                          hutchinson=(arch != "window"))
    saved = nt.train(model, data["A"], tcfg)
    items = [(s, s, (lambda st=s: nt.Denoiser(nt.load_checkpoint(model, saved[st]), "eps").posterior_mean))
             for s in sorted(saved)]
    return _rows(base, arch, items, data, int(nt.n_params(model)))


ARM_FN = {"mixture_em": arm_mixture_em, "energy_em": arm_energy_em, "energy_clean": arm_energy_clean}


def _done(path: Path):
    if not path.exists():
        return set()
    with path.open() as fh:
        return {(int(r["seed"]), r["arm"]) for r in csv.DictReader(fh)}


def _append(path: Path, rows):
    new = not path.exists()
    with path.open("a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in COLS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(16)))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n-test", type=int, default=512)
    ap.add_argument("--quick", action="store_true", help="tiny budgets: a smoke run, never a result")
    args = ap.parse_args()
    q = args.quick
    cfg = dict(half_width=FROZEN.half_width, grid_size=101 if q else FROZEN.n_grid, n_val=16 if q else 64,
               n_test=24 if q else args.n_test, energy_lr=e58.SETTINGS["energy_lr"], energy_inner=e58.SETTINGS["energy_inner"],
               components=e58.SETTINGS["components"], em_init_rho=e58.SETTINGS["em_init_rho"],
               em_init_var=e58.SETTINGS["em_init_var"],
               mix_ladder=(2, 4) if q else MIX_LADDER, em_ladder=(2, 4) if q else EM_LADDER,
               clean_ladder=(2, 4) if q else CLEAN_LADDER, net_steps=(20, 40) if q else NET_STEPS)
    n_train = 64 if q else N_TRAIN
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rows.csv"
    (out / "params.json").write_text(json.dumps({**cfg, "args": vars(args), "nets": e93.NETS, "d": D, "n_train": n_train}, indent=1, default=str))
    done = _done(path)
    for seed in (int(x) for x in args.seeds.split(",")):
        todo = [a for a in args.arms.split(",") if (seed, a) not in done]
        if not todo:
            continue
        data = e93.make_data(cfg, "laplace", D, seed, n_train)
        for arm in todo:
            t0 = time.time()
            base = dict(seed=seed)
            rows = ARM_FN[arm](cfg, data, base) if arm in ARM_FN else arm_net(cfg, data, base, arm)
            _append(path, rows)
            ok = [r for r in rows if not r.get("failed")]
            last = ok[-1] if ok else {}
            print(f"[E94] seed={seed} {arm:13s} {len(rows)} checkpoints, last updates={last.get('updates', '')} "
                  f"excess={last.get('excess', float('nan')):.3e} {time.time() - t0:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
