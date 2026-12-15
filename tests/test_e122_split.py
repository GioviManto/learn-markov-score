"""E122 helpers: B's hairpin windows share no site with A's; the paired cosine and the U-turn shape."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
e122 = pytest.importorskip("e122_sample_split")
e117 = e122.e117
e98 = e122.e98


@pytest.mark.parametrize("n", [16, 64])
def test_hairpin_b_disjoint_from_a(n):
    cfg = dict(e122.SETTINGS)
    try:
        D = e117.data_of(cfg, "hairpin", 0, n)
    except (FileNotFoundError, OSError):
        pytest.skip("hairpin data not on this machine")
    B = e122.disjoint_windows(cfg, "hairpin", D, 0, n)
    z = np.asarray(D["data"]["train"])
    P = e98.train_pool(D["c98"], D["data"])
    st = int(D["c98"]["stride"])
    start = {tuple(np.round(w, 12)): i * st for i, w in enumerate(P)}
    sa = np.array([start[tuple(np.round(w, 12))] for w in D["A"]])
    sb = np.array([start[tuple(np.round(w, 12))] for w in B])
    assert len(B) == n and len(z) > 0
    assert (np.abs(sa[:, None] - sb[None, :]) >= P.shape[1]).all()


def test_cos_rows_and_uturn_shape():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 32))
    assert np.allclose(e122.cos_rows(a, a), 1.0)
    assert np.allclose(e122.cos_rows(a, -a), -1.0)
    ident = lambda X, t: X * 0.0                       # noqa: E731  posterior mean 0
    d = e122.uturn(ident, a, 0.3, np.geomspace(3.0, 0.005, 41), rng, 3)
    assert d.shape == (5,) and np.allclose(d, (a ** 2).mean(1))
