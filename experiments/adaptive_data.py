"""The chains of the adaptive-kernel experiments (E139 on) as gridbp problems.

Every dataset of the paper in one form: 32-site noisy training sequences with their noise level, and validation and test
sequences at the twelve levels with their noise known. Nothing is redrawn: splits, windows, noise and network starts come
from the paper's own loaders (E98 hairpin, E88/E96 calcium, E55 Allen-Cahn, E03 Laplace), so rows join the frozen runs.
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "experiments", ROOT / "src", ROOT / "packages" / "gridbp" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from gridbp.em import Problem, ScoreSet  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import GaussianAR1, LaplaceAR1  # noqa: E402
from markov_score.utils import rng_for  # noqa: E402

import e03_baselines as e03  # noqa: E402
import e14_regime_baselines as e14  # noqa: E402
import e55_unet_energy as e55  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402
import e98_hairpin as e98  # noqa: E402

T = tuple(e03.T_SCHEDULE)
LEVELS = [tuple(map(float, alpha_delta(t))) for t in T]
D = 32
RHO = 0.85
FIELD = {"field_T0.3": "T0.3_h1_L32", "field_T1": "T1_iso_L32"}
SYNTHETIC = ("gauss", "laplace") + tuple(FIELD)


def reference_grid(dataset: str) -> tuple[float, int]:
    """The half-width and number of points the paper uses."""
    return (14.0, 561) if dataset.startswith("calcium") else (8.0, 401)


def true_kernel(dataset: str):
    """An object with log_transition_matrix(grid) (and log_stationary for the field), or None on real data."""
    if dataset in ("gauss", "laplace"):
        return (GaussianAR1 if dataset == "gauss" else LaplaceAR1)(RHO)
    return e55.resolve_cell(e55.find_cell(FIELD[dataset]))[0] if dataset in FIELD else None


def _bundle_draws(rng, A):
    """The bundles' order of draws: chains first, then one noise array per level."""
    return ScoreSet.build(A, 0.0, LEVELS, [rng.standard_normal(A.shape) for _ in T])


def _one_view(A, split_rng, noise_rng):
    ix = np.array_split(split_rng.permutation(len(A)), len(T))
    X, al, va = np.empty_like(A), np.empty(len(A)), np.empty(len(A))
    for (a, d), ii in zip(LEVELS, ix):
        X[ii], al[ii], va[ii] = a * A[ii] + np.sqrt(d) * noise_rng.standard_normal((len(ii), A.shape[1])), a, d
    return X, al, va


@functools.lru_cache(maxsize=64)
def _scores(dataset: str, seed: int, n_val: int, n_test: int):
    if dataset in FIELD:
        cid, chain = FIELD[dataset], true_kernel(dataset)
        out = []
        for tag, n in (("e33-val", n_val), ("e33-test", n_test)):
            rng = rng_for(tag, seed, cid)
            out.append(_bundle_draws(rng, chain.sample_batch(rng, n, D)))
        return tuple(out)
    if dataset in ("gauss", "laplace"):
        prior, pre = true_kernel(dataset), "exp31" if dataset == "laplace" else "e139-gauss"
        out = []
        for tag, n in ((f"{pre}-val", n_val), (f"{pre}-test", n_test)):
            rng = rng_for(tag, seed)
            out.append(_bundle_draws(rng, np.stack([prior.sample(rng, D) for _ in range(n)])))
        return tuple(out)
    if dataset == "hairpin":
        cfg = e98.SETTINGS
        data = e98.load(cfg)
        out = []
        for part in ("val", "test"):
            W, xi = e98.scored(cfg, data, part, seed)
            out.append(ScoreSet.build(W, data["sigma"], LEVELS, [xi[t] for t in e88.T_SCHEDULE]))
        return tuple(out)
    k, cfg = int(dataset[len("calcium"):]), e96.SETTINGS
    sp = _calcium_split(k, seed)
    out = []
    for part in ("val", "test"):
        W, S = sp[part]
        xi = e88.noises(f"e88-{part}-noise", k, seed, W.shape)
        out.append(ScoreSet.build(W, S, LEVELS, [xi[t] for t in e88.T_SCHEDULE]))
    return tuple(out)


@functools.lru_cache(maxsize=64)
def _calcium_split(k: int, seed: int):
    return e88.split(e96.SETTINGS, k, seed, e88.load_dataset(e96.SETTINGS, k))


def _start(tag, *key) -> int:
    return int(rng_for(tag, *key).integers(0, 2 ** 31 - 1))


def problem(dataset: str, seed: int, n: int, *, n_val=256, n_test=512) -> Problem:
    val, test = _scores(dataset, seed, n_val, n_test)
    key = (dataset, seed, n)
    if dataset in FIELD:
        cid = FIELD[dataset]
        A = true_kernel(dataset).sample_batch(rng_for("e33-train", seed, cid, n), n, D)
        tag = f"e95-em-{cid}-M{n}"
        X, al, va = _one_view(A, rng_for(tag + "-split", seed, D), rng_for(tag + "-noise", seed, D))
        return Problem(key, X, al, va, val, test, _start("e139-init", *key), stationary=True)
    if dataset in ("gauss", "laplace"):
        prior, pre = true_kernel(dataset), "exp31" if dataset == "laplace" else "e139-gauss"
        rng = rng_for(f"{pre}-train", seed, n)
        A = np.stack([prior.sample(rng, D) for _ in range(n)])
        X, al, va = _one_view(A, rng_for(f"{pre}-em-split", seed), rng_for(f"{pre}-em-noise", seed))
        return Problem(key, X, al, va, val, test, _start("e56-energy-init", seed, n) if dataset == "laplace" else _start("e139-init", *key))
    if dataset == "hairpin":
        data = e98.load(e98.SETTINGS)
        W, S, s0 = e98.train_set(e98.SETTINGS, data, seed, n), None, _start("e98-energy-init", seed, n)
        S = np.full(len(W), data["sigma"])
    else:
        k = int(dataset[len("calcium"):])
        W, S = e88.train_set(e96.SETTINGS, k, seed, n, _calcium_split(k, seed))
        s0 = _start("e88-energy-init", k, seed, n)
    a0 = 1.0 / np.sqrt(1.0 + S * S)
    return Problem(key, a0[:, None] * W, a0, 1.0 - a0 ** 2, val, test, s0, rho0=0.9, var0=0.19)


# the loaders above must agree with the frozen runs' own functions; tests/test_adaptive_data.py checks each of them
__all__ = ["problem", "true_kernel", "reference_grid", "LEVELS", "T", "SYNTHETIC", "FIELD", "e14"]
