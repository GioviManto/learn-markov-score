"""Unit tests for the E135 and E136 drivers' pieces (no cluster output needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import e83_fgn as e83  # noqa: E402
import e133_fit_targets as e133  # noqa: E402
import e135_three_fits as e135  # noqa: E402
import e136_least_squares_correction as e136  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.priors import GaussianAR1  # noqa: E402


# ------------------------------------------------------------------------------------------------ E135

def test_instrument_group_is_e88_convention():
    A = np.random.default_rng(0).standard_normal((50, 32))
    (Y, a0, de), = e135.instrument_groups(A, 0.6, 0, 0.3)
    assert a0 == pytest.approx(1 / np.sqrt(1.3)) and de == pytest.approx(1 - 1 / 1.3)
    assert np.std(Y / a0 - A) == pytest.approx(np.sqrt(0.3), rel=0.05)


def test_chain_correlations_of_a_gaussian_ar1_kernel():
    grid, w = make_grid(8.0, 401)
    c1, c2 = e135.chain_correlations(GaussianAR1(0.3), grid, w)
    assert c1 == pytest.approx(0.3, abs=1e-6) and c2 == pytest.approx(0.09, abs=1e-6)


def test_instrument_target_tends_to_direct_and_is_exact_at_half():
    S = e83.fgn_cov(0.6)
    r, s = e135.instrument_target(S, 1e-8, S[0, 1], np.sqrt(1 - S[0, 1] ** 2))
    assert r == pytest.approx(S[0, 1], abs=1e-4)
    row = e135.exact_row(0.5)
    for f in e135.FITS + ("diffusion",):
        assert abs(row[f"rho_{f}"]) < 1e-6 and row[f"floor_{f}"] < 1e-8


# ------------------------------------------------------------------------------------------------ E136

def test_filter_is_the_sum_of_shift_matrices_and_least_squares_recovers_it():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4000, 32))
    w0 = rng.standard_normal(7)
    T = sum(wi * B for wi, B in zip(w0, e136.shifts(32, 3)))
    assert np.allclose(e136.apply_filter(X, w0), X @ T.T)
    assert np.allclose(e136.fit_filter(X, e136.apply_filter(X, w0), 3), w0)
    W0 = rng.standard_normal((32, 32))
    assert np.allclose(e136.fit_matrix(X, X @ W0.T), W0)


def test_level_weights_interpolate_in_log_t_and_clamp():
    lv = e136.T_SCHEDULE
    assert e136.level_weights(lv[3])[2] in (0.0, 1.0)
    i, j, f = e136.level_weights(np.sqrt(lv[3] * lv[4]))
    assert (i, j) == (3, 4) and f == pytest.approx(0.5)
    assert e136.level_weights(1e-4) == (0, 1, 0.0) and e136.level_weights(10.0)[2] == 1.0


def test_exact_floors_kernel_matches_e133_matrix_is_zero_filter_in_between():
    S = e83.fgn_cov(0.4)
    P = e133.chain_cov(S[0, 1], np.sqrt(1 - S[0, 1] ** 2))
    k, f, m = (e136.corrected_floor(S, P, a) for a in ("kernel", "filter", "matrix"))
    assert k == pytest.approx(e133.floor(S, P), rel=1e-12)
    assert m < 1e-10 and 0 < f < 0.1 * k


def test_bp_plus_least_squares_gives_the_plug_in_gaussian_correction(monkeypatch):
    """Whole pipeline on a Gaussian chain kernel, where eps_BP = sqrt(Delta) P^-1 x: the matrix must equal
    sqrt(Delta) (S^-1 - P^-1) with S the sample covariance of the noised windows (up to grid error), and the shared
    filter must remove most of the exact misfit sqrt(Delta) (Q^-1 - P^-1)."""
    from markov_score.noising import alpha_delta
    from markov_score.utils import rng_for
    levels = (0.1053, 0.4665, 1.425)
    monkeypatch.setattr(e136, "T_SCHEDULE", levels)
    H, K = 0.7, 4
    rho = float(e83.fgn_cov(H)[0, 1])
    A = e83.sample(H, np.random.default_rng(2), 1500)
    grid, w = make_grid(7.0, 241)
    lk = GaussianAR1(rho).log_transition_matrix(grid)
    filt, mats = e136.fit_corrections(dict(n_draws=K, radius=31), lk, grid, w, A, H, 0, "test")
    S, P = e83.fgn_cov(H), e133.chain_cov(rho, np.sqrt(1 - rho * rho))
    for t, W, wf in zip(levels, mats, filt):
        al, de = alpha_delta(t)
        Z = rng_for("e136-ls", H, 0, "test", t).standard_normal((K,) + A.shape).reshape(-1, A.shape[1])
        X = al * np.tile(A, (K, 1)) + np.sqrt(de) * Z
        Pi = np.linalg.inv(e133.noised(P, t))
        W_plug = np.sqrt(de) * (np.linalg.inv(X.T @ X / len(X)) - Pi)
        assert np.linalg.norm(W - W_plug) < 0.02 * np.linalg.norm(W_plug) + 1e-3
        Q = e133.noised(S, t)
        D = np.sqrt(de) * (np.linalg.inv(Q) - Pi)
        T = sum(wi * B for wi, B in zip(wf, e136.shifts(32, 31)))
        if t < 1:                                    # at t = 1.4 the misfit itself is tiny (sampling error dominates)
            assert np.trace((T - D) @ Q @ (T - D).T) / np.trace(D @ Q @ D.T) < 0.3
