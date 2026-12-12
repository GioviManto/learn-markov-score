"""read_e113's verdict logic on synthetic frames (written with the reader, before any E113 output)."""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("read_e113", ROOT / "tools/core/read_e113.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def _frame(arm_err):
    rows = [{"seed": s, "n_chains": n, "arm": a, "t": t, "kernel_hellinger": f(s, n), "risk_pooled": 0.1, "failed": 0}
            for a, f in arm_err.items() for s in r.SEEDS for n in r.SIZES for t in (0.05, 0.1)]
    return pd.DataFrame(rows)


def test_predictions_confirmed_when_mdn_is_worse():
    mine = _frame({"em_bp": lambda s, n: 0.05 / (n / 128) ** 0.2, "mdn": lambda s, n: 0.09 / (n / 128) ** 0.1})
    e56 = _frame({"energy": lambda s, n: 0.048 / (n / 128) ** 0.2})
    v = {name: ok for name, ok, _ in r.predictions(mine, e56)}
    assert v == {"P1": True, "P2": True, "P3": True, "P4": True}


def test_missing_seed_counts_against_p1():
    mine = _frame({"em_bp": lambda s, n: 0.05, "mdn": lambda s, n: 0.09})
    mine = mine[~((mine.arm == "mdn") & (mine.seed >= 5))]
    e56 = _frame({"energy": lambda s, n: 0.048})
    v = {name: ok for name, ok, _ in r.predictions(mine, e56)}
    assert v["P1"] is False


def test_g2_counts_cells():
    mine = _frame({"em_bp": lambda s, n: 0.05, "mdn": lambda s, n: 0.09})
    assert r.g2(mine)[0]
    assert not r.g2(mine[mine.seed != 3])[0]


def test_g1_needs_risk_match():
    mine = _frame({"em_bp": lambda s, n: 0.05, "mdn": lambda s, n: 0.09})
    e30 = mine.copy()
    ok, _ = r.g1(mine, e30, {"worst_rel_sq_ref_diff": 0.0, "rtol": 1e-12})
    assert ok
    e30.loc[e30.seed < 4, "risk_pooled"] = 0.2
    assert not r.g1(mine, e30, {"worst_rel_sq_ref_diff": 0.0, "rtol": 1e-12})[0]
    assert not r.g1(mine, None, None)[0]
