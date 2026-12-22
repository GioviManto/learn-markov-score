import numpy as np

from gridbp import select


def test_stacking_finds_the_right_kernel_and_beats_every_single_one_on_a_mixture():
    r = np.random.default_rng(0)
    y = np.concatenate([r.normal(-2, 1, 600), r.normal(2, 1, 400)])
    lp = np.stack([-0.5 * (y - m) ** 2 for m in (-2.0, 2.0, 9.0)])
    w = select.stacking_weights(lp)
    assert abs(w.sum() - 1) < 1e-12 and abs(w[0] - 0.6) < 0.05 and w[2] < 1e-6
    assert np.log((w[:, None] * np.exp(lp)).sum(0)).mean() > lp.mean(1).max()


def test_combine_is_the_bayes_average():
    lp = np.log(np.array([[0.2], [0.6]]))
    pred = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    np.testing.assert_allclose(select.combine(lp, pred, [0.5, 0.5]), [[0.25, 0.75]])
    np.testing.assert_allclose(select.combine(lp, pred, [1.0, 0.0]), [[1.0, 0.0]])
