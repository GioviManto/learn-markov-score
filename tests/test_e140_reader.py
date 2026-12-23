"""E140's reader on a made-up table: every gate and prediction must be able to pass and to fail."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments"), str(ROOT / "packages" / "gridbp" / "src")]
import e140_local_grid as e140  # noqa: E402
import read_e140 as rd  # noqa: E402


def table():
    rows = []
    for dev, times in (("cuda", e140.TIMES), ("cpu", (1e-4,))):
        for k in e140.KERNELS:
            for t in times:
                for m, sizes in (("global", e140.GLOBAL), ("local", e140.LOCAL)):
                    for n in sizes:
                        err = (1e-6 if t >= 1e-3 else 0.3) if m == "global" else (1e-6 if t <= 1e-2 else 4e-3)
                        rows.append(dict(kernel=k, t=t, method=m, points=n, error=err, ref_error=1e-9, ms_per_seq=1.0 if m == "local" else 2.0, dev=dev))
    return pd.DataFrame(rows)


def test_a_good_table_passes():
    v = rd.judge(table())
    v.pop("_tables")
    assert all(ok for ok, _ in v.values()), v


LOC = lambda d: (d.method == "local") & (d.points == 65)  # noqa: E731
LRN = lambda d: d.kernel.str.startswith("learned")  # noqa: E731


@pytest.mark.parametrize("key,change", [
    ("G1", lambda d: d[d.kernel != "gauss"]),
    ("G1", lambda d: d.assign(ref_error=1e-3)),
    ("P1", lambda d: d.assign(error=d.error.mask(LOC(d) & ~LRN(d), 5e-4))),
    ("P1", lambda d: d.assign(error=d.error.mask(LOC(d) & ~LRN(d), np.nan))),
    ("P2", lambda d: d.assign(error=d.error.mask(LOC(d) & LRN(d), 5e-3))),
    ("P3", lambda d: d.assign(error=d.error.mask((d.method == "global") & (d.t == 0.5), 5e-3))),
    ("P4", lambda d: d.assign(ms_per_seq=d.ms_per_seq.mask(LOC(d) & (d.dev == "cpu"), 3.0))),
])
def test_each_can_fail(key, change):
    assert not rd.judge(change(table()))[key][0]
