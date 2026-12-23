import numpy as np
import pytest
import torch

import gridbp
from gridbp.checkpoint import Checkpoint, OutOfTime


def test_values_survive_the_process_and_are_written_at_most_every_so_often(tmp_path):
    now = [0.0]
    c = Checkpoint(tmp_path / "c.pt", every=10, clock=lambda: now[0])
    c.put("a", {"x": torch.arange(3.0)})
    c.put("b", lambda: 1, now=False)                                  # too soon after the last write
    assert Checkpoint(tmp_path / "c.pt").get("b") is None
    now[0] = 11.0
    c.put("b", lambda: 2, now=False)
    d = Checkpoint(tmp_path / "c.pt", clock=lambda: 100.0)
    assert d.get("b") == 2 and torch.equal(d.get("a")["x"], torch.arange(3.0)) and d.spent() == 11.0
    d.clear()
    assert not list(tmp_path.iterdir())


def test_past_the_deadline_it_saves_and_stops(tmp_path):
    c = Checkpoint(tmp_path / "c.pt", every=1e9, deadline=5, clock=lambda: 6.0)
    with pytest.raises(OutOfTime):
        c.put("a", lambda: 3, now=False)
    assert Checkpoint(tmp_path / "c.pt").get("a") == 3


def test_without_a_file_nothing_is_kept():
    c = Checkpoint()
    c.put("a", lambda: 1 / 0, now=False)
    assert c.get("a") is None


def test_an_interrupted_automatic_fit_ends_as_the_uninterrupted_one(tmp_path):
    r = np.random.default_rng(0)
    a = np.zeros((40, 12))
    a[:, 0] = r.standard_normal(40)
    for i in range(1, 12):
        a[:, i] = 0.8 * a[:, i - 1] + 0.6 * r.standard_normal(40)
    X = a + 0.4 * r.standard_normal(a.shape)
    kw = dict(candidates=("mixture1", "energy8"), ladder=(5, 10), folds=2, grid=gridbp.grids.uniform(6.0, 41), max_order=2, device="cpu")
    whole = gridbp.fit_auto(X, 1.0, 0.16, **kw)
    path, stops = tmp_path / "c.pt", 0
    while True:                                                       # every process is out of time at its first chance to stop
        try:
            part = gridbp.fit_auto(X, 1.0, 0.16, **kw, checkpoint=Checkpoint(path, deadline=0) if stops < 4 else path)
            break
        except OutOfTime:
            stops += 1
    assert stops == 4
    assert part.report["order"]["gain_per_site"] == whole.report["order"]["gain_per_site"]
    assert part.report["chosen"]["family"] == whole.report["chosen"]["family"]
    np.testing.assert_array_equal(part.denoise(X[:3], 1.0, 0.16), whole.denoise(X[:3], 1.0, 0.16))
    with pytest.raises(ValueError, match="other data"):
        gridbp.fit_auto(X + 1e-3, 1.0, 0.16, **kw, checkpoint=path)
