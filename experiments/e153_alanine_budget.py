#!/usr/bin/env python
"""E153 — the training budget of the paper's neural kernel on alanine dipeptide.

E106's kernel (arm `ours`, 4,000 Adam steps, a cosine to zero at the last step) with budgets of 4,000, 16,000 and 64,000 steps,
each with its own cosine. Data, initial weights, grid, bundles and the selection rule are E106's own functions. The fit and
the BP of the scoring run on a GPU; budget 4,000 repeats E106 and is the gate for that.

PREDECLARED in experiments/registry/E153.json before this file was written.

    PYTHONPATH=src python experiments/e153_alanine_budget.py --quick --output-dir outputs/E153_quick
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells  # noqa: E402
from markov_score import grid_nd as gn  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

import e106_real_chains as e106  # noqa: E402

DS = "alanine"
CHECKPOINTS = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
SETTINGS = dict(e106.SETTINGS, device="cuda", budgets=(4000, 16000, 64000), checkpoints=CHECKPOINTS, fine_rows=128)
QUICK = dict(device="cpu", budgets=(20, 40), checkpoints=(10, 20, 40), sizes=(16,), seeds=(0,), n_val=8, n_test=8, n_test_long=4,
             rep_test=1, grid2=16, grid2_check=20, hidden=8, fine_rows=4)


def scorer(cfg, U, logK, log_pi):
    return lambda Y, t: gn.posterior_mean(Y, t, U, logK, log_pi, dtype=e106._dtype(cfg), device=cfg["device"])


def mean_loss(cfg, U, logK, log_pi, W, xi) -> float:
    return float(np.mean(list(e106.dsm(scorer(cfg, U, logK, log_pi), W, xi).values())))


def rare_share(U, logK) -> float:
    """The share of the kernel's stationary law with standardised phi above 2 (phi > 0 in the raw angle)."""
    p = np.exp(gn.stationary_log_pi(logK))
    return float(p[U[:, 0] > 2].sum() / p.sum())


def _cell(args):
    cfg, n, seed, budget = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0, dev = time.time(), cfg["device"]
    A = e106.train_set(cfg, DS, seed, n)
    U, axes = e106.kernel_grid(cfg, DS)
    log_pi = gn.soft_marginal(A, U, axes)
    s = int(rng_for("e106-kernel-init", DS, seed, n, "ours").integers(0, 2**31 - 1))                    # E106's weights
    fc = gn.FitConfig(hidden=int(cfg["hidden"]), lr=float(cfg["k_lr"]), batch=int(cfg["k_batch"]), seed=s,
                      checkpoints=tuple(c for c in cfg["checkpoints"] if c <= budget))
    ker, saved = gn.fit_clean(A, U, fc, device=dev)
    fit_wall = time.time() - t0
    base = dict(dataset=DS, n=n, seed=seed, budget=budget, n_train=len(A), n_params=gn.n_params(ker))
    Wv, xi_v = e106.bundle(cfg, DS, "val", int(cfg["d"]))
    curve = {}
    for step in sorted(saved):                                                                          # E106's rule
        try:
            curve[step] = mean_loss(cfg, U, gn.log_matrix_of(ker, saved[step][0]), log_pi, Wv, xi_v)
        except FloatingPointError:
            curve[step] = np.inf
    best = min(curve, key=curve.get)
    if not np.isfinite(curve[best]):
        return [dict(base, failed=1, note="every checkpoint lost mass on the validation clips", wall=time.time() - t0)]
    state = saved[best][0]
    logK = gn.log_matrix_of(ker, state)
    row = dict(base, checkpoint=best, val=curve[best], val_curve=";".join(f"{a}:{b:.7f}" for a, b in curve.items()),
               train_loss=saved[best][1]["loss"], rare=rare_share(U, logK), rare_train=float((A[..., 0] > 2).mean()), failed=0, note="")
    for L in e106.lengths(cfg):
        W, xi = e106.bundle(cfg, DS, "test", L)
        per = e106.dsm(scorer(cfg, U, logK, log_pi), W, xi)
        row[f"dsm_{L}"] = float(np.mean(list(per.values())))
        row.update({f"dsm_{L}_t{i}": v for i, v in enumerate(per.values())})
    row["grid_check"] = np.nan
    if seed == int(cfg["check_seed"]):
        W, xi = e106.bundle(cfg, DS, "test", int(cfg["d"]))
        r = int(cfg["fine_rows"])
        W, xi = W[:r], {t: x[:r] for t, x in xi.items()}
        U2, axes2 = e106.kernel_grid(cfg, DS, fine=True)
        ker2 = gn.EnergyKernel(U2, int(cfg["hidden"]))
        lo = mean_loss(cfg, U, logK, log_pi, W, xi)
        hi = mean_loss(cfg, U2, gn.log_matrix_of(ker2, {**state, "U": ker2.U}), gn.soft_marginal(A, U2, axes2), W, xi)
        row["grid_check"] = abs(lo - hi) / hi
    np.savez_compressed(ensure_dir(Path(cfg["_out"]) / "kernels") / f"n{n}_s{seed}_b{budget}.npz", logK=logK.astype(np.float32),
                        U=U, log_pi=log_pi, checkpoint=best, **{f"w_{k}": v.numpy() for k, v in state.items() if k != "U"})
    row.update(fit_wall=fit_wall, wall=time.time() - t0, device=torch.cuda.get_device_name() if dev.startswith("cuda") else dev)
    print(f"  [E153] n {n} seed {seed} budget {budget}: chosen {best}, {row['wall']:.0f} s", flush=True)
    return [row]


def cells(cfg) -> list[tuple]:
    return [(cfg, int(n), int(s), int(b)) for b in sorted(cfg["budgets"], reverse=True) for n in cfg["sizes"] for s in cfg["seeds"]]


def _key(args):
    return "n{}_s{}_b{}".format(*args[1:])


def main() -> None:
    parser = experiment_parser("e153_alanine_budget", "the training budget of the alanine kernel")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = apply_overrides({**SETTINGS, **(QUICK if args.quick else {})}, args.set)
    if args.list_parts:
        print("fits")
        return
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU: pass --set \"device='cpu'\" to run on the CPU")
    out = ensure_dir(args.output_dir)
    cfg["_out"] = str(out)
    if e106._sha(Path(cfg["data_dir"]) / e106.FILES[DS]) != e106.SHA[DS]:
        raise SystemExit("the alanine file is not the registered one")
    resolved = {"quick": args.quick, "parts": ["fits"], "overrides": args.set, **cfg}
    write_json(out / "params_all.json", {**resolved, **provenance(resolved)})
    write_csv(out / "fits.csv", run_cells(cells(cfg), _cell, args.workers, out, "fits.csv", key=_key))


if __name__ == "__main__":
    main()
