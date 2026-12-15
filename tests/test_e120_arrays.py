"""E120 keeps the arrays behind E117's memorization metrics; the metrics recomputed from them must be E117's."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools" / "core"))

import e117_memorization_dynamics as e117  # noqa: E402
import e120_nn_distributions as e120  # noqa: E402
import read_e120  # noqa: E402


def _data(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((16, 32))
    G = np.concatenate([A[:3] + 0.01 * rng.standard_normal((3, 32)), rng.standard_normal((29, 32))])
    H = rng.standard_normal((20, 32))
    return G, A, H


def test_arrays_reproduce_e117_metrics():
    G, A, H = _data()
    row = e117.mem_metrics(G, A, H)
    z = e120.nn_arrays(G, A, H)
    assert abs(np.mean(z["d1"] < z["d2"] / 3) - row["f_mem"]) < 1e-12
    assert abs(np.median(z["d1"]) / np.median(z["h1"]) - row["med_ratio"]) < 1e-12
    assert abs(read_e120.kl_rule(z["d1"], z["h1"]) - row["nn_kl"]) < 1e-12


def test_nearest_window_is_the_nearest():
    G, A, H = _data(1)
    z = e120.nn_arrays(G, A, H)
    assert np.allclose(np.linalg.norm(G - z["N1"], axis=1), z["d1"], atol=1e-9)
    assert (z["i1"][:3] == np.arange(3)).all()          # the three planted near-copies find their sources
    assert (np.mean(z["d1"] < z["d2"] / 3) >= 3 / 32)


def test_wrapper_restores_e117_metrics():
    assert e117.mem_metrics is e120._E117_METRICS
