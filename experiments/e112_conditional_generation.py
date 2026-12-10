#!/usr/bin/env python
"""E112 — conditional generation: forecasting and gap-filling with the paper's kernel and transformer.

E109's datasets, kernels and transformers (experiments/e109_generation_paper.py is imported): laplace, field, hairpin,
calcium (dataset 7). Tasks on test windows: forecast (L = 32, sites 0-15 observed), impute (L = 32, sites 12-19
missing), forecast_long (L = 128, sites 0-31 observed). 128 cases per cell, 16 conditional samples each.

Arms:
    kernel_cond          E64's sampler on the missing sites, the kernel's BP posterior mean given the noisy missing sites
                         AND the observed sites as evidence (markov_score.grid_condition)
    kernel_exact         the learned kernel's conditional law sampled directly (forward filtering, backward sampling)
    kernel_replace       the kernel's unconditional denoiser with replacement (observed sites reset to alpha y + sqrt(D) z)
    transformer_replace  the transformer with replacement (Song et al. 2021)
    oracle, oracle_cond  synthetic only: the TRUE kernel's exact conditional (FFBS) and through the sampler (G2)

Observed sites are the hidden state on synthetic data (a tent on the two neighbouring grid points) and the measured value
y = a + sigma z on hairpin and calcium (Gaussian evidence of variance sigma^2; generated values are y). Metrics per case
over the samples, averaged: CRPS, energy score, in-range coverage (truth strictly inside the samples' range; (S-1)/(S+1)
under calibration).

PREDECLARED in experiments/registry/E112.json (G1-G2, P1-P5, D1-D3) before this file was written.

    python experiments/e112_conditional_generation.py --quick --output-dir outputs/E112_quick --workers 4
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score import grid_condition as gc  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

SYNTH = ("laplace", "field")
TASKS = {"forecast": (32, "observed", (0, 16)), "impute": (32, "missing", (12, 20)),
         "forecast_long": (128, "observed", (0, 32))}
SETTINGS = dict(
    e109.SETTINGS, datasets=("laplace", "field", "hairpin", "calcium"), calcium_sets=(7,), tasks=tuple(TASKS),
    n_cases=128, n_samples=16, n_keep=8, bp_chunk=512,
)
QUICK = dict(e109.QUICK, calcium_sets=(7,), n_cases=8, n_samples=4, n_keep=2, tasks=("forecast", "impute"))


def masks(task):
    L, kind, (a, b) = TASKS[task]
    obs = np.zeros(L, bool)
    obs[a:b] = True
    return L, (obs if kind == "observed" else ~obs)


# ============================================================================================ kernels

def kernel_of(cfg, ds, k, seed, n, fit):
    """The selected kernel of E109's setup, rebuilt from its theta, with its grid: (grid, w, log_K, log_mu)."""
    if ds in SYNTH:
        import e93_alpha_scaling as e93
        data = e93.make_data(dict(cfg["e93"]), ds, 32, seed, 2)
        grid, w, half, hidden = data["grid"], data["w"], float(cfg["e93"]["half_width"]), 16
    else:
        r = e109.frozen_kernel(ds, k, seed, n)
        half, hidden = float(r["half_width"]), int(r["hidden"])
        grid, w = make_grid(half, int(r["grid_size"]))
        data = None
    kern = NeuralEnergyKernel.from_theta([float(x) for x in fit["theta"].split(";")], hidden, half)
    return grid, w, kern.log_transition_matrix(grid), e109.stationary_log_density(kern, grid, w), data


def true_kernel(ds, grid, w, data):
    if ds == "laplace":
        from markov_score.priors import LaplaceAR1
        prior = LaplaceAR1(FROZEN.rho)
        return prior.log_transition_matrix(grid), e109.stationary_log_density(prior, grid, w)
    import e55_unet_energy as e55
    chain, _ = e55.resolve_cell(e55.find_cell(data["tag"]))
    return chain.log_transition_matrix(grid), chain.log_stationary(grid)


class KernelDenoiser:
    """E[y | x at the unobserved sites, y at the observed sites] under a grid chain with emission y = a + sigma z
    (sigma = 0: y = a, observed sites as a tent). obs: (L,) bool or None (unconditional); Y: (B, L) observed values;
    S: (B,) sigma per row."""

    def __init__(self, grid, w, log_K, log_mu, S, obs=None, Y=None, chunk=512):
        self.grid, self.P, self.p0 = grid, gc.transition(log_K, w), gc.first_site(log_mu, w)
        self.S, self.obs, self.Y, self.chunk = np.asarray(S, float), obs, Y, int(chunk)
        self.E_obs = None
        if obs is not None:
            yo = Y[:, obs]
            self.E_obs = (gc.tent_evidence(grid, yo) if not np.any(self.S > 0)
                          else gc.gaussian_evidence(grid, yo, 1.0, (self.S ** 2)[:, None]))

    def _evidence(self, X, al, de, rows):
        v = (al * al * self.S[rows] ** 2 + de)[:, None]
        E = gc.gaussian_evidence(self.grid, X, al, v)
        if self.obs is not None:
            E[:, self.obs] = self.E_obs[rows]
        return E, v

    def __call__(self, X, t):
        al, de = alpha_delta(t)
        out = np.empty_like(X)
        for s in range(0, len(X), self.chunk):
            rows = np.arange(s, min(len(X), s + self.chunk))
            E, v = self._evidence(X[rows], al, de, rows)
            m = gc.posterior_means(self.grid, self.P, E, self.p0)
            out[rows] = (X[rows] - de * (X[rows] - al * m) / v) / al
        return out

    def sample(self, rng):
        """Exact draws of y given the observed sites (no diffusion)."""
        B, L = self.Y.shape
        E = np.ones((B, L, len(self.grid)))
        E[:, self.obs] = self.E_obs
        a = np.concatenate([gc.sample(self.grid, self.P, E[s:s + self.chunk], self.p0, rng)
                            for s in range(0, B, self.chunk)])
        return a + self.S[:, None] * rng.standard_normal(a.shape)


# ============================================================================================ samplers

def conditional_sampler(pm, Y, obs, ladder, rng):
    """E64's sampler on the missing sites only; the observed sites enter the denoiser as evidence."""
    lv = sorted((float(t) for t in ladder), reverse=True)
    x = Y.copy()
    miss = ~obs
    x[:, miss] = rng.standard_normal((len(Y), int(miss.sum())))
    for hi, lo in zip(lv[:-1], lv[1:]):
        x[:, miss] = an.bridge_step(x[:, miss], pm(x, hi)[:, miss], hi, lo, rng)
    return pm(x, lv[-1])[:, miss]


def replacement_sampler(pm, Y, obs, ladder, rng):
    """An unconditional denoiser steered by replacement: after every step the observed sites are reset to
    alpha_t y + sqrt(Delta_t) z (fresh z)."""
    lv = sorted((float(t) for t in ladder), reverse=True)
    x = rng.standard_normal(Y.shape)

    def reset(x, t):
        al, de = alpha_delta(t)
        x[:, obs] = al * Y[:, obs] + np.sqrt(de) * rng.standard_normal((len(Y), int(obs.sum())))
    reset(x, lv[0])
    for hi, lo in zip(lv[:-1], lv[1:]):
        x = an.bridge_step(x, pm(x, hi), hi, lo, rng)
        reset(x, lo)
    return pm(x, lv[-1])[:, ~obs]


# ============================================================================================ metrics

def scores(Xs: np.ndarray, y: np.ndarray) -> dict:
    """Xs (C, S, M) samples of the missing block, y (C, M) truth: CRPS (per site, averaged), energy score (per block),
    in-range coverage."""
    S = Xs.shape[1]
    crps = np.abs(Xs - y[:, None]).mean(1) - 0.5 * np.abs(Xs[:, :, None] - Xs[:, None, :]).mean((1, 2))
    d_obs = np.linalg.norm(Xs - y[:, None], axis=2).mean(1)
    d_ss = np.linalg.norm(Xs[:, :, None] - Xs[:, None, :], axis=3).mean((1, 2))
    inside = (Xs.min(1) < y) & (y < Xs.max(1))
    return dict(crps=float(crps.mean()), energy_score=float((d_obs - 0.5 * d_ss).mean()), coverage=float(inside.mean()),
                coverage_expected=(S - 1) / (S + 1), n_cases=len(y), n_samples=S, n_missing=Xs.shape[2])


# ============================================================================================ cases

def calcium_cases(cfg, k, seed, L):
    import e88_spikefinder as e88
    import e96_spikefinder_arms as e96
    c96 = dict(e96.SETTINGS, data_dir=cfg["spikefinder_dir"])
    neurons = e88.load_dataset(c96, k)
    sp = e88.split(c96, k, seed, neurons)
    if L == 32:
        return sp["test"]
    clip = e88.clip_level(c96)
    W = [np.clip(e88.windows(neurons[i]["F"], L), -clip, clip) for i in sp["test_ids"]]
    S = [np.full(len(x), neurons[i]["sigma"]) for i, x in zip(sp["test_ids"], W)]
    return np.concatenate(W), np.concatenate(S)


def cases(cfg, ds, k, seed, n, L, D, sigma):
    C = int(cfg["n_cases"])
    if ds in SYNTH:
        return D["reference"](L, C, rng_for("e112-cases", ds, seed, n, L)), np.zeros(C)
    if ds == "calcium":
        W, S = calcium_cases(cfg, k, seed, L)
    else:
        W = D["reference"](L, C, None)
        S = np.full(len(W), sigma)
    pick = rng_for("e112-pick", ds, k, L).permutation(len(W))[:C]
    return W[pick], S[pick]


# ============================================================================================ one cell

def _cell(args):
    cfg, ds, k, seed, n, out = args
    t_cell = time.time()
    out = Path(out)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = e109.SETUP[ds](cfg, ds, k, seed, n)
    fit = D.pop("fit")
    grid, w, lk, mu, data = kernel_of(cfg, ds, k, seed, n, fit)
    rows = [{**base, "kind": "fit", "arm": "kernel", "task": "", **{a: b for a, b in fit.items() if a != "theta"}}]
    # the rebuilt kernel is the setup's: same posterior mean on a test input (unconditional, sigma of the dataset)
    sigma = float(fit.get("sigma", 0.0) or 0.0) if ds == "hairpin" else 0.0
    probe = np.random.default_rng(0).standard_normal((4, 32))
    ref_pm = D["kernel_pm"](4) if ds != "calcium" else None
    if ref_pm is not None:
        mine = KernelDenoiser(grid, w, lk, mu, np.full(4, sigma))(probe, 0.3)
        rows[0]["kernel_check"] = float(np.max(np.abs(mine - ref_pm(probe, 0.3))))
    _, state, info = e109.train_transformer(cfg, ds, k, seed, n, D["A"], D["val_score"])
    rows.append({**base, "kind": "fit", "arm": "transformer", "task": "", **info})
    model = e110.transformer_of(cfg, ds, state)
    truth = true_kernel(ds, grid, w, data) if ds in SYNTH else None
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    keep = {}
    Sn = int(cfg["n_samples"])
    for task in cfg["tasks"]:
        L, obs = masks(task)
        Y, S = cases(cfg, ds, k, seed, n, L, D, sigma)
        C = len(Y)
        Yb, Sb = np.repeat(Y, Sn, axis=0), np.repeat(S, Sn)
        y_miss = Y[:, ~obs]
        chunk = int(cfg["bp_chunk"])
        cond = KernelDenoiser(grid, w, lk, mu, Sb, obs, Yb, chunk)
        uncond = KernelDenoiser(grid, w, lk, mu, Sb, None, None, chunk)
        noise = lambda arm: rng_for("e112-noise", ds, k, seed, n, task, arm)  # noqa: E731
        arms = {"kernel_cond": lambda: conditional_sampler(cond, Yb, obs, ladder, noise("cond")),
                "kernel_exact": lambda: cond.sample(noise("exact"))[:, ~obs],
                "kernel_replace": lambda: replacement_sampler(uncond, Yb, obs, ladder, noise("replace")),
                "transformer_replace": lambda: replacement_sampler(e110.chunked(model, L, cfg["attn_budget"]), Yb, obs,
                                                                   ladder, noise("replace"))}
        if truth is not None:
            tcond = KernelDenoiser(grid, w, truth[0], truth[1], Sb, obs, Yb, chunk)
            arms["oracle"] = lambda: tcond.sample(noise("oracle"))[:, ~obs]
            arms["oracle_cond"] = lambda: conditional_sampler(tcond, Yb, obs, ladder, noise("cond"))
        for arm, fn in arms.items():
            t0 = time.time()
            Xs = fn().reshape(C, Sn, -1)
            r = {**base, "kind": "cond", "arm": arm, "task": task, "L": L, **scores(Xs, y_miss), "wall": time.time() - t0}
            rows.append(r)
            keep[f"{task}_{arm}"] = Xs[: int(cfg["n_keep"])]
            print(f"  [E112] {ds}{k or ''} s={seed} n={n} {task:13s} {arm:19s} crps={r['crps']:.4f} "
                  f"cov={r['coverage']:.3f}/{r['coverage_expected']:.3f} ({r['wall']:.0f}s)", flush=True)
        keep[f"{task}_cases"] = Y[: int(cfg["n_keep"])]
    if seed == int(cfg["image_seed"]):
        np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E112] {ds}{k or ''} seed={seed} n={n} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


def _cells(cfg, out):
    cells = []
    for ds in cfg["datasets"]:
        ks = tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        for n in sorted(cfg["sizes"][ds], reverse=True):
            for k in ks:
                for s in cfg["seeds"][ds]:
                    cells.append((cfg, ds, int(k), int(s), int(n), str(out)))
    return cells


def part_all(cfg, out, workers):
    rows = run_cells(_cells(cfg, out), _cell, workers, out, "e112.csv", key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "e112.csv", rows)


def main() -> None:
    parser = experiment_parser("e112_conditional_generation", "conditional generation: forecasting and gap-filling")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS, attn_budget=16e6)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("conditional generation on every task", lambda c, o: part_all(c, o, args.workers))}
    if args.list_parts:
        print("\n".join(parts))
        return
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
