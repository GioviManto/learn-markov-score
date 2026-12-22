"""The E139 data layer against the paper's own loaders, array for array."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "packages" / "gridbp" / "src")]
import adaptive_data as ad  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402


def _same_views(p, groups):
    """groups: [(X, t)] of the per-level interface; the same rows, whatever their order."""
    ref = np.concatenate([np.column_stack([X, np.full(len(X), alpha_delta(t)[0])]) for X, t in groups])
    got = np.column_stack([p.X, p.alpha])
    np.testing.assert_array_equal(got[np.lexsort(got.T)], ref[np.lexsort(ref.T)])


def test_laplace_matches_e03():
    cfg = dict(half_width=8.0, grid_size=41, n_val=6, n_test=5)
    A, val, test, _ = ad.e03._cell_common(cfg, 3, 30)
    p = ad.problem("laplace", 3, 30, n_val=6, n_test=5)
    _same_views(p, ad.e03._one_view_groups(A, 3))
    for i, t in enumerate(ad.T):
        np.testing.assert_array_equal(p.val.Y[p.val.level == i], val[t][0])
        np.testing.assert_array_equal(p.test.Y[p.test.level == i], test[t][0])


def test_field_matches_e55():
    cid = ad.FIELD["field_T0.3"]
    cfg = dict(half_width=8.0, grid_size=101, n_val=6, n_test=5)
    A, val, test = (lambda c: (c[6], c[8], c[9]))(ad.e55.common(cfg, cid, 1, 24))
    p = ad.problem("field_T0.3", 1, 24, n_val=6, n_test=5)
    _same_views(p, ad.e14._one_view_groups(A, f"e95-em-{cid}-M24", 1, 32))
    for i, t in enumerate(ad.T):
        np.testing.assert_array_equal(p.val.Y[p.val.level == i], val[t][0])
        np.testing.assert_array_equal(p.test.Y[p.test.level == i], test[t][0])


@pytest.mark.skipif(not os.path.isdir(ad.e98.DEFAULT_DIR), reason="hairpin data not on this machine")
def test_hairpin_matches_e98():
    p = ad.problem("hairpin", 2, 16)
    data = ad.e98.load(ad.e98.SETTINGS)
    (X, a, v), = ad.e88.em_groups(ad.e98.train_set(ad.e98.SETTINGS, data, 2, 16), np.full(16, data["sigma"]))
    np.testing.assert_allclose(p.X, X, rtol=1e-15)
    np.testing.assert_allclose([p.alpha[0], p.var[0]], [a, v], rtol=1e-14)
    assert (p.val.level == 0).sum() == 39 * 8 and (p.test.level == 0).sum() == 117 * 8
