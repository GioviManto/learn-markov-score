"""E101's amendment of 28 Dec 2026: how many training windows did float32 lose in the synthetic two-number fits?

The synthetic fits ran before the guard of 0354642. For every latmix and latenergy fit this rebuilds the training windows
(seeded), the start kernel and the selected kernel (its saved `theta`), runs the unguarded float32 forward pass and counts
the windows it loses (a rescaling that is zero or not finite) and those near the limit (below FLOAT32_LOW, so the guard would
have moved them to float64). It opens only the columns that name the fit, `theta`, `stalled_at` and `rejected`: no loss, no
score error. EM's intermediate kernels were not saved, so the count covers the first and the selected kernel only.

    PYTHONPATH=src python tools/core/e101_float32_count.py --dir outputs/hpc_E101 [--workers 4]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import e101_latent_two_state as e101

from markov_score.energy_kernel import NeuralEnergyKernel
from markov_score.kernels import MixtureInnovationKernel
from markov_score.latent2_bp import FLOAT32_LOW, _forward
from markov_score.latent2_kernel import Latent2Kernel

ARMS = ("latmix", "latenergy")
COLS = ["setting", "seed", "n_chains", "arm", "t", "failed", "theta", "stalled_at", "rejected"]


def parse_theta(s: str) -> np.ndarray:
    return np.array([float(v) for v in s.split(";")])


def mixture_of(rest: np.ndarray) -> MixtureInnovationKernel:
    """theta = (rho, pi_1..C, mu_1..C, s2_1..C)."""
    pi, mu, s2 = np.split(np.asarray(rest[1:], float), 3)
    return MixtureInnovationKernel(rho=float(rest[0]), pi=pi, mu=mu, s2=s2)


def kernel_of(cfg, arm: str, theta: np.ndarray) -> Latent2Kernel:
    rest = np.asarray(theta[2:], float)
    kc = (mixture_of(rest) if arm == "latmix" else
          NeuralEnergyKernel.from_theta(rest, hidden=int(cfg["energy_hidden"]), half_width=cfg["half_width"]))
    k = Latent2Kernel(kc=kc, d=float(theta[0]), s2=float(theta[1]))
    if k.theta.shape != np.shape(theta) or not np.allclose(k.theta, theta, rtol=1e-6, atol=1e-9):
        raise ValueError(f"{arm}: the rebuilt kernel does not reproduce its saved parameters")
    return k


def count(kernel, grids, groups) -> dict:
    """windows lost and near the limit in the unguarded float32 forward pass."""
    K = kernel.grid_kernel(*grids, dtype=torch.float32)
    log_mu = np.log(np.maximum(K.stationary(), 1e-300))
    lost = near = total = 0
    for X, al, de in groups:
        n = _forward(K, X, al, de, log_mu)[1].numpy()
        bad = ~(np.isfinite(n) & (n > 0)).all(axis=0)
        lost += int(bad.sum())
        near += int((~bad & (n < FLOAT32_LOW).any(axis=0)).sum())
        total += n.shape[1]
    return {"lost": lost, "near": near, "windows": total}


def groups_of(cfg, setting: str, seed: int, n: int):
    """the training windows of one synthetic cell, drawn as `_syn_cell_body` draws them."""
    A = e101.syn_sample(cfg, setting, e101.rng_for(f"e101-{setting}-train", seed, n), n)
    return e101._one_view_groups(setting, A, seed, n)


def one_fit(args) -> dict:
    cfg, r = args
    torch.set_num_threads(1)
    setting, seed, n, arm = r["setting"], int(r["seed"]), int(r["n_chains"]), r["arm"]
    out = {"setting": setting, "seed": seed, "n_chains": n, "arm": arm, "stalled_at": r["stalled_at"], "rejected": r["rejected"]}
    groups = groups_of(cfg, setting, seed, n)
    grids = e101._grids(cfg["arm_grid"], cfg["half_width"])
    start = e101.lat_init(cfg, arm, cfg["syn_init_rho"], cfg["syn_init_var"], (setting, seed, n))
    for name, k in (("start", start), ("selected", kernel_of(cfg, arm, parse_theta(r["theta"])))):
        out.update({f"{name}_{a}": b for a, b in count(k, grids, groups).items()})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    d = pd.read_csv(Path(a.dir) / "synth.csv", usecols=COLS, low_memory=False)
    d = d[d.arm.isin(ARMS)].drop_duplicates(["setting", "seed", "n_chains", "arm"])
    failed = d[d.failed == 1]
    fits = d[d.failed == 0].to_dict("records")
    cfg = dict(e101.SETTINGS)
    with ProcessPoolExecutor(a.workers) as ex:
        t = pd.DataFrame(ex.map(one_fit, [(cfg, r) for r in fits]))
    out = Path(a.out) if a.out else Path(a.dir) / "float32_count.csv"
    t.to_csv(out, index=False)
    for name in ("start", "selected"):
        print(f"{name} kernel: {int(t[f'{name}_lost'].sum())} of {int(t[f'{name}_windows'].sum())} training windows lost in float32, "
              f"{int(t[f'{name}_near'].sum())} near the limit, in {int((t[f'{name}_lost'] > 0).sum())} of {len(t)} fits")
    print(f"fits FAILED: {len(failed)}; written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
