"""E102's true order-p grid kernels: the axis layout each BP expects, checked through the conditional mean."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e102_order_scaling as e  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402


@pytest.mark.parametrize("p", [1, 2, 3])
def test_conditional_mean_is_the_autoregression(p):
    grid, w = make_grid(5.0, {1: 41, 2: 101, 3: 41}[p])
    tol = {1: 1e-6, 2: 1e-3, 3: 5e-2}[p]               # quadrature error of a narrow kernel; a wrong layout is off by ~1
    lk = e.true_log_kernel(grid, w, p)
    phi, s = e.ar_coefs(p)
    K = np.exp(lk)
    mid = np.abs(grid) < 1.2                                        # away from the edges, the mean is phi . lags
    if p == 1:
        m = (grid * w) @ K                                           # m[in] = sum_out u_out K[out, in] w
        np.testing.assert_allclose(m[mid], phi[0] * grid[mid], atol=tol)
        np.testing.assert_allclose(w @ K, 1.0, atol=1e-12)
    elif p == 2:
        m = np.einsum("k,kji->ji", grid * w, K)                      # E[a_t | a_{t-1} = u_j, a_{t-2} = u_i]
        J, I = np.meshgrid(grid, grid, indexing="ij")
        sel = np.outer(mid, mid)
        np.testing.assert_allclose(m[sel], (phi[0] * J + phi[1] * I)[sel], atol=tol)
    else:
        m = np.einsum("ijkl,l->ijk", K, grid * w)                    # E[a_t | a_{t-3} = u_i, a_{t-2} = u_j, a_{t-1} = u_k]
        I, J, Kk = np.meshgrid(grid, grid, grid, indexing="ij")
        sel = mid[:, None, None] & mid[None, :, None] & mid[None, None, :]
        np.testing.assert_allclose(m[sel], (phi[0] * Kk + phi[1] * J + phi[2] * I)[sel], atol=tol)
        assert np.abs(m[sel] - (phi[0] * I + phi[1] * J + phi[2] * Kk)[sel]).max() > 0.5


def test_unit_stationary_variance():
    for p in (1, 2, 3):
        a = e.simulate(np.random.default_rng(p).choice([-0.8, 0.8], size=(2000, 2232)) +
                       0.6 * np.random.default_rng(p + 9).standard_normal((2000, 2232)), p, 200)
        assert abs(a.var() - 1.0) < 0.03
