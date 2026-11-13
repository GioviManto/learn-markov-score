"""E73's failure handling (amendment of 12 Nov 2026): lost-mass BP never crashes the job."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e73_real_and_hidden as e73  # noqa: E402


class _K:
    def __init__(self, v):
        self.v, self.theta = v, np.zeros(3)


def _score(k):
    if k.v is None:
        raise FloatingPointError("Batched belief 0 lost mass.")
    return k.v


def test_select_skips_a_checkpoint_whose_bp_fails():
    k, info = e73._select({10: _K(None), 20: _K(0.3), 40: _K(0.2)}, _score)
    assert info["checkpoint"] == 40 and k.v == 0.2


def test_select_raises_when_every_checkpoint_fails():
    with pytest.raises(FloatingPointError):
        e73._select({10: _K(None), 20: _K(None)}, _score)


def test_cells_turn_a_failure_into_failed_rows(monkeypatch):
    def boom(args):
        raise FloatingPointError("lost mass")
    monkeypatch.setattr(e73, "_real_cell_unguarded", boom)
    monkeypatch.setattr(e73, "_regime_cell_unguarded", boom)
    rows = e73._real_cell(({}, "dtb3", 1, 398, "energy"))
    assert len(rows) == len(e73.T_SCHEDULE) and all(r["failed"] == 1 and np.isnan(r["risk_pooled"]) for r in rows)
    assert rows[0]["series"] == "dtb3" and rows[0]["arm"] == "energy"
    rows = e73._regime_cell(({}, 0, 128, "energy"))
    assert all(r["failed"] == 1 and r["part"] == "regime" for r in rows)
