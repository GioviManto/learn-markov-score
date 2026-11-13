"""markov_score.hybrid (E81): BP's predicted noise with a level per row equals the per-level calls of the one grid
recursion; an untrained correction leaves BP untouched; training lowers the error when the base kernel is wrong; and
the E81 reader's gates and verdicts follow the registered wording."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools" / "core"))
pytest.importorskip("torch")
from markov_score import hybrid  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.kernels import GaussianAR1Kernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402

import read_e81  # noqa: E402

L = 32


def _setup(n=24, seed=0, size=101):
    grid, w = make_grid(8.0, size)
    prior = LaplaceAR1(0.85)
    rng = np.random.default_rng(seed)
    A = np.stack([prior.sample(rng, L) for _ in range(n)])
    return grid, w, prior.log_transition_matrix(grid), A, rng


def test_a_level_per_row_equals_the_per_level_calls():
    grid, w, lk, A, rng = _setup()
    levels = np.array([0.05, 0.3215, 3.0])
    t = levels[rng.integers(0, 3, size=len(A))]
    X = np.exp(-t)[:, None] * A + np.sqrt(1 - np.exp(-2 * t))[:, None] * rng.standard_normal(A.shape)
    mixed = hybrid.bp_eps(grid, w, lk, None, X, t)
    for lev in levels:
        rows = t == lev
        al, de = alpha_delta(float(lev))
        m = grid_bp_batch(grid, w, lk, X[rows], al, de)[0]
        np.testing.assert_allclose(mixed[rows], (X[rows] - al * m) / np.sqrt(de), rtol=1e-11, atol=1e-11)
    # a scalar level is the same call
    np.testing.assert_allclose(hybrid.bp_eps(grid, w, lk, None, X[t == 0.05], 0.05), mixed[t == 0.05], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("arch,hp", [("bigru", {"hidden": 8}), ("window", {"radius": 2, "width": 8})])
def test_the_untrained_hybrid_is_bp(arch, hp):
    grid, w, lk, A, rng = _setup()
    t = 0.3215
    al, de = alpha_delta(t)
    X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
    eps = hybrid.bp_eps(grid, w, lk, None, X, t)
    model = hybrid.build(arch, 3, **hp)
    m_bp = grid_bp_batch(grid, w, lk, X, al, de)[0]
    np.testing.assert_allclose(hybrid.posterior_mean(model, X, t, eps), m_bp, rtol=0, atol=1e-12)


def test_the_same_seed_gives_the_same_training_run_and_checkpoint_zero_is_untrained():
    grid, w, lk, A, _ = _setup()
    cfg = hybrid.HybridConfig(steps=6, batch_size=8, checkpoints=(0, 3, 6), seed=5, t_levels=(0.05, 1.0))
    base = lambda X, t: hybrid.bp_eps(grid, w, lk, None, X, t)  # noqa: E731
    a = hybrid.train(hybrid.build("window", 1, radius=2, width=8), A, base, cfg)
    b = hybrid.train(hybrid.build("window", 1, radius=2, width=8), A, base, cfg)
    assert sorted(a) == [0, 3, 6]
    for k in a[6]:
        assert bool((a[6][k] == b[6][k]).all())
    fresh = hybrid.build("window", 1, radius=2, width=8).state_dict()
    for k in fresh:
        assert bool((a[0][k] == fresh[k]).all())
    assert any(bool((a[6][k] != a[0][k]).any()) for k in a[6])            # training moved the weights


def test_the_correction_repairs_a_wrong_base_kernel():
    """Base = a Gaussian kernel with the wrong correlation on Laplace data: the trained hybrid is closer to the exact
    score than the base it starts from."""
    grid, w, lk_true, A, rng = _setup(n=256, seed=1)
    wrong = GaussianAR1Kernel(rho=0.3, q=1 - 0.3 ** 2).log_transition_matrix(grid)
    levels = (0.1053, 0.4665)
    cfg = hybrid.HybridConfig(steps=400, batch_size=32, lr=3e-3, checkpoints=(0, 400), seed=0, t_levels=levels)
    model = hybrid.build("window", 0, radius=4, width=32)
    saved = hybrid.train(model, A, lambda X, t: hybrid.bp_eps(grid, w, wrong, None, X, t), cfg)
    prior = LaplaceAR1(0.85)
    At = np.stack([prior.sample(rng, L) for _ in range(256)])
    err = {}
    for step in (0, 400):
        model.load_state_dict(saved[step])
        num = den = 0.0
        for t in levels:
            al, de = alpha_delta(t)
            X = al * At + np.sqrt(de) * np.random.default_rng(9).standard_normal(At.shape)
            m_ref = grid_bp_batch(grid, w, lk_true, X, al, de)[0]
            m = hybrid.posterior_mean(model, X, t, hybrid.bp_eps(grid, w, wrong, None, X, t))
            num += float(((m - m_ref) ** 2).sum() * (al / de) ** 2)
            den += float((((X - al * m_ref) / de) ** 2).sum())
        err[step] = np.sqrt(num / den)
    assert err[400] < 0.8 * err[0], err


# ---------------------------------------------------------------------------------------- the reader

def _frame(value, missing=(), ckpt0=None):
    rows = []
    for c in read_e81.CELLS:
        for s in read_e81.SEEDS:
            for n in read_e81.SIZES:
                for a in read_e81.ARMS:
                    if (c, s, n, a) in missing:
                        continue
                    r = value(c, s, n, a)
                    row = {"cell": c, "seed": s, "n_chains": n, "arm": a, "risk": r, "risk_pooled": r, "failed": 0,
                           "test_bundle": f"{c}-{s}", "risk_ckpt0": np.nan, "checkpoint": 1000}
                    if a.startswith("hybrid"):
                        row["risk_ckpt0"] = value(c, s, n, "first_clean") if ckpt0 is None else ckpt0
                    rows.append(row)
    return pd.DataFrame(rows)


def _good(c, s, n, a):
    """A world where every prediction holds."""
    far = 0.0 if c == "phi2=0" else (0.5 if c == "regime" else float(c.split("=")[1]))
    first = 0.02 + 0.5 * far
    net = 0.06
    hyb = min(first, net) * (1.0 if far == 0 else 0.8)
    return {"first_clean": first, "bigru": net, "window": 0.12, "hybrid_bigru": hyb, "hybrid_window": hyb * 1.2}[a]


def test_the_gates_pass_on_a_consistent_table_and_fail_when_broken():
    frozen = {(c, s): f"{c}-{s}" for c in read_e81.CELLS for s in read_e81.SEEDS}
    df = _frame(_good)
    g = read_e81.gates(df, frozen)
    assert g["G1"] and g["G2"] and g["G1_checked"] == len(read_e81.CELLS) * 2 * 4 * 2
    assert not read_e81.gates(_frame(_good, ckpt0=0.5), frozen)["G1"]            # checkpoint 0 is not BP
    bad = dict(frozen)
    bad[("regime", 2)] = "something else"
    assert not read_e81.gates(df, bad)["G2"]
    del bad[("regime", 2)]
    assert not read_e81.gates(df, bad)["G2"]                                      # a cell with no frozen row to pair with
    assert not read_e81.gates(_frame(_good, missing={("phi2=0.4", 1, 512, "hybrid_window")}), frozen)["G1"]


def test_the_verdicts_follow_the_registered_wording():
    v = read_e81.verdicts(_frame(_good))
    assert all(v[k] for k in ("P1", "P2", "P3", "P4", "P5")) and v["between_wins"] == {"phi2=0.1": 4, "phi2=0.2": 4}

    def harm(c, s, n, a):                                   # the correction hurts on Markov data by 20%
        return 1.2 * _good(c, s, n, "first_clean") if (c == "phi2=0" and a == "hybrid_bigru") else _good(c, s, n, a)
    assert not read_e81.verdicts(_frame(harm))["P1"]

    def one_seed_fails(c, s, n, a):                         # one seed of one repair cell not below the kernel
        if c == "phi2=0.4" and s == 3 and n == 512 and a == "hybrid_bigru":
            return 1.01 * _good(c, s, n, "first_clean")
        return _good(c, s, n, a)
    assert not read_e81.verdicts(_frame(one_seed_fails))["P2"]

    def worse_than_net(c, s, n, a):
        return 0.07 if (c == "regime" and a == "hybrid_bigru") else _good(c, s, n, a)
    assert not read_e81.verdicts(_frame(worse_than_net))["P3"]

    def two_wins(c, s, n, a):                               # only 2 of 4 seeds below both at phi2 = 0.1
        if c == "phi2=0.1" and n == 2048 and a == "hybrid_bigru" and s >= 2:
            return 0.065
        return _good(c, s, n, a)
    v2 = read_e81.verdicts(_frame(two_wins))
    assert v2["between_wins"]["phi2=0.1"] == 2 and not v2["P4"]

    def window_no_gain(c, s, n, a):
        return 0.13 if (c == "phi2=0.2" and a == "hybrid_window") else _good(c, s, n, a)
    assert not read_e81.verdicts(_frame(window_no_gain))["P5"]
    # a missing row counts against
    assert not read_e81.verdicts(_frame(_good, missing={("phi2=0.6", 0, 2048, "hybrid_bigru")}))["P2"]


def test_the_frozen_e62_bundles_cover_the_registered_cells():
    frozen = read_e81.frozen_bundles()
    for p in read_e81.PHI2:
        for s in read_e81.SEEDS:
            assert (f"phi2={p:g}", s) in frozen


# ---------------------------------------------------------------------------------------- the E81 driver

def test_the_base_kernel_cache_returns_what_the_fit_returned_and_fits_once(tmp_path, monkeypatch):
    import e81_bp_residual as e81
    cfg = dict(e81.SETTINGS, **e81.QUICK)
    rng = np.random.default_rng(0)
    A = np.stack([LaplaceAR1(0.85).sample(rng, L) for _ in range(32)])
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    lk_true = LaplaceAR1(0.85).log_transition_matrix(grid)
    val = {}
    for t in e81.T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        val[t] = (X, grid_bp_batch(grid, w, lk_true, X, al, de)[0])
    key = ("ar2", 0.4, 0, 32)
    first = e81.base_kernel(cfg, A, val, key, tmp_path)
    assert (tmp_path / "ar2_0.4_0_32.npz").exists() and not list(tmp_path.glob("*.tmp.npz"))
    plain = e81.base_kernel(cfg, A, val, key)                       # no cache: the fit itself
    np.testing.assert_array_equal(first[2], plain[2])
    np.testing.assert_array_equal(first[3], plain[3])

    def boom(*a, **k):
        raise AssertionError("the cached kernel must be loaded, not refitted")
    monkeypatch.setattr(e81.e62, "fit_first", boom)
    again = e81.base_kernel(cfg, A, val, key, tmp_path)
    np.testing.assert_array_equal(again[2], first[2])
    np.testing.assert_array_equal(again[3], first[3])
    assert again[4]["checkpoint"] == first[4]["checkpoint"] and again[4]["val_risk"] == first[4]["val_risk"]
    with pytest.raises(AssertionError):
        e81.base_kernel(cfg, A, val, ("ar2", 0.4, 1, 32), tmp_path)     # another data set is not served from the cache


def test_the_e81_arms_match_the_registry_and_the_reader():
    import json

    import e81_bp_residual as e81
    reg = json.loads((ROOT / "experiments/registry/E81.json").read_text())
    for arm in e81.ARMS:
        assert arm in reg["design"] and arm in read_e81.ARMS
    assert tuple(e81.SETTINGS["phi2"]) == read_e81.PHI2 and tuple(e81.SETTINGS["seeds"]) == read_e81.SEEDS
    assert tuple(e81.SETTINGS["sizes"]) == tuple(e81.SETTINGS["regime_sizes"]) == read_e81.SIZES
    assert e81.SETTINGS["hybrid_checkpoints"][0] == 0 and max(e81.SETTINGS["hybrid_checkpoints"]) == 32_000
    assert e81.SETTINGS["nets"]["bigru"] == {"hp": {"hidden": 32}, "lr": 1e-3, "mode": "eps"}
    assert e81.SETTINGS["nets"]["window"] == {"hp": {"radius": 4, "width": 64}, "lr": 1e-3, "mode": "eps"}
    assert e81.SETTINGS["grid_size"] == 401 and e81.SETTINGS["ref_grid"] == 151
