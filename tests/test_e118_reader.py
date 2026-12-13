"""E118's reader: Table 1's aggregates, the seed counts and P5's 'better training length' rule."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e118 as r  # noqa: E402


def test_aggregates_follow_table_1():
    assert r.agg(lambda k, s: float(s), "hairpin", 16) == np.median(range(8))
    # calcium: mean over seeds per dataset, then the mean over the 10 datasets
    assert np.isclose(r.agg(lambda k, s: float(k + s), "calcium", 16), np.mean([k + 1.5 for k in range(1, 11)]))
    assert np.isnan(r.agg(lambda k, s: np.nan if (k, s) == (3, 2) else 1.0, "calcium", 16))


def test_count_ok_thresholds():
    w, need, tot = r.count_ok(None, "laplace", 32, lambda k, s: s, lambda k, s: 5.5)
    assert (w, need, tot) == (6, 6, 8)
    w, need, tot = r.count_ok(None, "calcium", 16, lambda k, s: 0.0, lambda k, s: 1.0 if k > 2 else -1.0)
    assert (w, need, tot) == (32, 30, 40)


def test_p5_takes_every_model_at_its_better_length():
    rows = []
    for ds in r.COLS:
        for n in r.SIZES[ds]:
            rows.append(dict(column=ds, n=n, kernel_32to128=0.275, kernel_128=0.272, mlp_32to128=0.40, mlp_128=0.52,
                             window_32to128=0.276, window_128=0.2745, transformer_32to128=0.28, transformer_128=0.277))
    ok, msg = r.p5(None, pd.DataFrame(rows))
    assert ok and "kernel 0.2720" in msg                              # the kernel trained at 128 beats the window's 0.2745
    B = pd.DataFrame(rows)
    B["kernel_128"] = np.nan                                           # a missing aggregate counts against
    assert not r.p5(None, B)[0]
