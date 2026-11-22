#!/usr/bin/env python
"""E93 — does the neural kernel's advantage depend on the sequence length d?  (alpha = n/d)

Every earlier run of the paper has d = 32. Here d is a parameter (16, 32, 64, 128) on two chains, the Allen-Cahn field
(E33's chain T0.3_h1, through E55's cell machinery, which already carries length cells) and the Laplace chain. Per
(dataset, d, seed, n) the arms are

    lmmse          the best linear denoiser from the exact covariance (reference)
    kernel_clean   neural kernel (energy_h16), maximum likelihood on the clean sequences (E58's path), BP for the score
    mixture_em     the mixture of 8 Gaussians, EM on one noisy copy per sequence (same ladder as kernel_em)
    kernel_em      the same kernel, EM on one noisy copy per sequence (E55/E56's path)
    mlp, window, transformer   networks trained by DSM on the clean sequences (E03's recipe and screened hyperparameters)

Every row carries the excess DSM loss L_DSM - L_Bayes (E89's formula: Delta_t sq_err / M, M = chains x sites, averaged over
the twelve levels) and the Bayes loss, against the exact score from BP with the true kernel; the checkpoint of every arm is
the one with the lowest validation excess (E58's rule). d = 32 is the consistency check against E58/E85/E55.

PREDECLARED in experiments/registry/E93.json (P1-P5, D1-D4) before this file was written.

    python experiments/e93_alpha_scaling.py --out outputs/E93_pilot --datasets field --ds 16,32 --ns 128 --seeds 0 \\
        --arms lmmse,kernel_clean --quick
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
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.kernels import MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import rng_for  # noqa: E402

import e03_baselines as e03  # noqa: E402
import e14_regime_baselines as e14  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e55_unet_energy as e55  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402

T_SCHEDULE = tuple(FROZEN.t_grid)
ARMS = ("lmmse", "mixture_em", "kernel_clean", "kernel_em", "mlp", "window", "transformer")
NETS = {"mlp": {"hp": {"hidden": [128, 128]}, "lr": 1e-3},
        "window": {"hp": {"radius": 4, "width": 64}, "lr": 1e-3},
        "transformer": {"hp": {"d": 32, "heads": 4, "layers": 2}, "lr": 3e-3}}      # outputs/E03/winners.json
FIELD_T, FIELD_H = 0.3, 1.0
COLS = ["dataset", "d", "n", "alpha", "seed", "arm", "dsm", "excess", "bayes", "excess_levels", "val_excess", "checkpoint",
        "at_cap", "n_params", "wall", "failed", "note"]


# ----------------------------------------------------------------------------------------------- data

def _ensure_field_cell(d: int) -> str:
    cid = f"T{FIELD_T:g}_h{FIELD_H:g}_L{d}"
    if not any(c["id"] == cid for c in tuple(e55.E32_CELLS) + tuple(e55.NEW_CELLS)):
        e55.NEW_CELLS = tuple(e55.NEW_CELLS) + (dict(id=cid, T=FIELD_T, h=FIELD_H, L=d, role="length"),)
    return cid


def make_data(cfg, dataset: str, d: int, seed: int, n: int) -> dict:
    """Train/validation chains, the test and validation bundles (exact reference means by BP with the true kernel) and
    the exact covariance, at length d."""
    if dataset == "field":
        cid = _ensure_field_cell(d)
        chain, grid, w, log_k, log_mu, sigma0, A, Av, val, test, base = e55.common(cfg, cid, seed, n)
        return dict(A=A, Av=Av, val=val, test=test, grid=grid, w=w, cov=sigma0, mu_fn=e33._stationary_mu(grid, w),
                    em_mu=e33._stationary_mu(grid, w), tag=cid)
    assert dataset == "laplace"
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    prior = LaplaceAR1(FROZEN.rho)
    log_k = prior.log_transition_matrix(grid)
    rng = rng_for("e93-train", "laplace", d, seed, n)
    A = np.stack([prior.sample(rng, d) for _ in range(n)])
    rv = rng_for("e93-valchains", "laplace", d, seed)
    Av = np.stack([prior.sample(rv, d) for _ in range(cfg["n_val"])])
    _, val = e03._bundle(prior, log_k, grid, w, f"e93-val-laplace-d{d}", seed, cfg["n_val"], n_sites=d)
    _, test = e03._bundle(prior, log_k, grid, w, f"e93-test-laplace-d{d}", seed, cfg["n_test"], n_sites=d)
    i = np.arange(d)
    cov = FROZEN.rho ** np.abs(i[:, None] - i[None, :]).astype(float)
    return dict(A=A, Av=Av, val=val, test=test, grid=grid, w=w, cov=cov, mu_fn=None, em_mu=None, tag=f"laplace_d{d}")


# ----------------------------------------------------------------------------------------------- the metric

def excess_levels(mean_fn, bundle):
    """Per level: excess DSM loss Delta_t sq_err / M and the Bayes loss 1 - Delta_t sq_ref / M (E89's formulas), with
    S_hat - S = alpha (m_hat - m_ref) / Delta_t."""
    ex, bay = [], []
    for t in T_SCHEDULE:
        X, m_ref = bundle[t]
        al, de = alpha_delta(t)
        m_hat = mean_fn(X, t)
        sq_err = (al / de) ** 2 * float(((m_hat - m_ref) ** 2).sum())
        s_ref = -(X - al * m_ref) / de
        ex.append(de * sq_err / X.size)
        bay.append(1.0 - de * float((s_ref**2).sum()) / X.size)
    return np.array(ex), np.array(bay)


def _row(base, arm, ex, bay, val_ex, **info):
    # the paper's metric is the DSM loss itself, L_DSM = L_Bayes + excess; the Bayes loss is the same for every arm of a cell
    return {**base, "arm": arm, "dsm": float(ex.mean() + bay.mean()), "excess": float(ex.mean()), "bayes": float(bay.mean()),
            "excess_levels": ";".join(f"{v:.6g}" for v in ex), "val_excess": val_ex, "failed": 0, **info}


def _kernel_mean(data, kernel):
    lk = kernel.log_transition_matrix(data["grid"])
    mu = data["mu_fn"](kernel) if data["mu_fn"] is not None else None
    return lambda X, t: grid_bp_batch(data["grid"], data["w"], lk, X, *alpha_delta(t), log_mu=mu)[0]


def _pick(candidates, data, base, arm, wall0, **extra):
    """candidates: {checkpoint: factory}; a factory loads the checkpoint and returns its mean function (so that networks
    sharing one module object never evaluate each other's weights). Keep the lowest validation excess (E58's rule) and
    score that checkpoint on the test bundle."""
    best, best_v = None, np.inf
    for ck, factory in candidates.items():
        try:
            v = float(excess_levels(factory(), data["val"])[0].mean())
        except FloatingPointError:
            v = np.inf
        if v < best_v:
            best, best_v = ck, v
    if best is None:
        raise FloatingPointError("no checkpoint could be scored")
    ex, bay = excess_levels(candidates[best](), data["test"])
    return _row(base, arm, ex, bay, best_v, checkpoint=best, at_cap=int(best == max(candidates)),
                wall=time.time() - wall0, **extra)


# ----------------------------------------------------------------------------------------------- arms

def _ladder(top: int, first: int = 10):
    out, v = [], first
    while v < top:
        out.append(v)
        v *= 2
    return tuple(out) + (top,)


def _energy_init(cfg, tag, seed, n, arm):
    s = int(rng_for("e93-energy-init", tag, seed, n, arm).integers(0, 2**31 - 1))
    return NeuralEnergyKernel.init(hidden=16, seed=s, half_width=cfg["half_width"], lr=cfg["energy_lr"],
                                   n_inner=cfg["energy_inner"], fresh_on_reject=False)


def arm_lmmse(cfg, data, base):
    t0 = time.time()
    ex, bay = excess_levels(e58.lmmse_mean_fn(data["cov"]), data["test"])
    return _row(base, "lmmse", ex, bay, np.nan, checkpoint=-1, at_cap=0, n_params=0, wall=time.time() - t0)


def arm_kernel_clean(cfg, data, base):
    t0 = time.time()
    grid = data["grid"]
    stats = clean_statistics(grid, data["A"])
    k0 = _energy_init(cfg, data["tag"], base["seed"], base["n"], "clean")
    saved, sec = e58.fit_clean_ladder(k0, grid, stats, set(_ladder(cfg["clean_top"])))
    cand = {it: (lambda k=k: _kernel_mean(data, k)) for it, k in saved.items()}
    return _pick(cand, data, base, "kernel_clean", t0, n_params=int(np.asarray(k0.theta).size),
                 note=f"sec_per_step={sec:.3f}")


def arm_kernel_em(cfg, data, base):
    t0 = time.time()
    grid, w = data["grid"], data["w"]
    d, seed, n = base["d"], base["seed"], base["n"]
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, d)]
    ck = set(_ladder(cfg["em_top"]))
    k0 = _energy_init(cfg, data["tag"], seed, n, "em")
    _, trace, saved = fit_em(k0, grid, w, groups, n_iters=max(ck), tol=FROZEN.em_loglik_tol, checkpoints=ck,
                             log_mu=data["em_mu"])
    cand = {it: (lambda k=k: _kernel_mean(data, k)) for it, k in saved.items()}
    return _pick(cand, data, base, "kernel_em", t0, n_params=int(np.asarray(k0.theta).size),
                 note=f"iters={len(trace.log_evidence)};{trace.stop_reason}")


def arm_mixture_em(cfg, data, base):
    """The mixture of 8 Gaussians by EM, on the same noisy views, ladder and selection as kernel_em."""
    t0 = time.time()
    grid, w = data["grid"], data["w"]
    d, seed, n = base["d"], base["seed"], base["n"]
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, d)]
    ck = set(_ladder(cfg["em_top"]))
    k0 = MixtureInnovationKernel.init(8, rho=e58.SETTINGS["em_init_rho"], var=e58.SETTINGS["em_init_var"],
                                      rng=rng_for("e93-mix-init", data["tag"], seed, n))
    _, trace, saved = fit_em(k0, grid, w, groups, n_iters=max(ck), tol=FROZEN.em_loglik_tol, checkpoints=ck,
                             log_mu=data["em_mu"])
    cand = {it: (lambda k=k: _kernel_mean(data, k)) for it, k in saved.items()}
    return _pick(cand, data, base, "mixture_em", t0, n_params=int(np.asarray(k0.theta).size),
                 note=f"iters={len(trace.log_evidence)};{trace.stop_reason}")


def arm_net(cfg, data, base, arch):
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    conf = NETS[arch]
    ck = tuple(int(c) for c in cfg["net_checkpoints"])
    torch.manual_seed(int(rng_for("e93-net-init", arch, data["tag"], base["seed"], base["n"]).integers(0, 2**31 - 1)))
    model = nt.build(arch, base["d"], **conf["hp"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=cfg["batch_size"], lr=conf["lr"], grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE,
                          seed=int(rng_for("e93-net-train", arch, data["tag"], base["seed"], base["n"]).integers(0, 2**31 - 1)),
                          hutchinson=(arch != "window"))
    saved = nt.train(model, data["A"], tcfg)
    cand = {step: (lambda st=step: nt.Denoiser(nt.load_checkpoint(model, saved[st]), "eps").posterior_mean)
            for step in sorted(saved)}
    return _pick(cand, data, base, arch, t0, n_params=int(nt.n_params(model)))


ARM_FN = {"lmmse": arm_lmmse, "mixture_em": arm_mixture_em, "kernel_clean": arm_kernel_clean, "kernel_em": arm_kernel_em}


# ----------------------------------------------------------------------------------------------- driver

def _done(path: Path):
    if not path.exists():
        return set()
    with path.open() as fh:
        return {(r["dataset"], int(r["d"]), int(r["n"]), int(r["seed"]), r["arm"]) for r in csv.DictReader(fh)}


def _append(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow({c: row.get(c, "") for c in COLS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="field,laplace")
    ap.add_argument("--ds", default="16,32,64,128")
    ap.add_argument("--ns", default="32,128,512,2048,8192")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--n-test", type=int, default=512)
    ap.add_argument("--clean-top", type=int, default=2400, help="last rung of the clean-data kernel ladder")
    ap.add_argument("--em-top", type=int, default=800, help="last rung of the EM ladder")
    ap.add_argument("--net-steps", type=int, default=32_000)
    ap.add_argument("--quick", action="store_true", help="tiny budgets: a smoke run, never a result")
    args = ap.parse_args()

    steps = 200 if args.quick else args.net_steps
    cfg = dict(half_width=FROZEN.half_width, grid_size=101 if args.quick else FROZEN.n_grid, n_val=32 if args.quick else args.n_val,
               n_test=32 if args.quick else args.n_test, energy_lr=e58.SETTINGS["energy_lr"], energy_inner=e58.SETTINGS["energy_inner"],
               clean_top=10 if args.quick else args.clean_top, em_top=4 if args.quick else args.em_top, torch_threads=1,
               batch_size=64, grad_clip=1.0, net_checkpoints=tuple(sorted({max(1, int(steps * f)) for f in (1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1)})))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "rows.csv"
    (out / "params.json").write_text(json.dumps({**cfg, "args": vars(args), "nets": NETS}, indent=1, default=str))
    done = _done(csv_path)
    arms = args.arms.split(",")
    for dataset in args.datasets.split(","):
        for d in (int(x) for x in args.ds.split(",")):
            for seed in (int(x) for x in args.seeds.split(",")):
                for n in (int(x) for x in args.ns.split(",")):
                    todo = [a for a in arms if (dataset, d, n, seed, a) not in done]
                    if not todo:
                        continue
                    data = make_data(cfg, dataset, d, seed, n)
                    base = dict(dataset=dataset, d=d, n=n, alpha=n / d, seed=seed)
                    for arm in todo:
                        t0 = time.time()
                        try:
                            row = ARM_FN[arm](cfg, data, base) if arm in ARM_FN else arm_net(cfg, data, base, arm)
                        except FloatingPointError as exc:
                            row = {**base, "arm": arm, "failed": 1, "note": f"FloatingPointError: {exc}", "wall": time.time() - t0}
                        _append(csv_path, row)
                        ls = row.get("dsm", float("nan"))
                        print(f"[E93] {dataset:7s} d={d:<4d} n={n:<6d} seed={seed} {arm:13s} dsm={ls:.4f} "
                              f"ck={row.get('checkpoint', '')} {time.time() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
