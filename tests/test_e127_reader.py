"""E127's reader: every gate tested by its exit status, both ways, on a fixture built from E83's and E108's frozen rows.

The fixture relabels E83's rows at H = 0.3, 0.6, 0.7, 0.8, 0.9 (n = 2048) as the five new H, with E108's transformer rows
likewise, and uses E83's and E108's own rows at H = 0.6, seed 0 as the check cells: a faithful E127 output in format,
so the reader must exit 0 on it, and 1 after each planted defect.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "tools" / "core"))

pytestmark = pytest.mark.skipif(not (OUT / "hpc_E83_h1" / "arms.csv").is_file() or not (OUT / "hpc_E108").is_dir(),
                                reason="needs the frozen E83/E108 outputs (not in the deploy tarball)")

RELABEL = {0.3: 0.35, 0.6: 0.4, 0.7: 0.45, 0.8: 0.55, 0.9: 0.65}


def _fixture(tmp: Path) -> Path:
    import read_e127 as r
    out = tmp / "outputs"
    out.mkdir()
    for d in sorted(OUT.glob("hpc_E83_h*")) + [OUT / "hpc_E108", OUT / "E89"]:
        (out / d.name).symlink_to(d)
    e83 = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("hpc_E83_h*/arms.csv"))], ignore_index=True)
    e108 = pd.read_csv(OUT / "hpc_E108" / "arms.csv")
    rows = pd.concat([e83[e83.n_chains == 2048], e108], ignore_index=True)
    for old, new in RELABEL.items():
        x = rows[(rows.hurst - old).abs() < 1e-9].copy()
        x["hurst"] = new
        (out / r.DIRS[new]).mkdir()
        x.to_csv(out / r.DIRS[new] / "arms.csv", index=False)
    chk = rows[((rows.hurst - 0.6).abs() < 1e-9) & (rows.seed == 0) & rows.arm.isin(["first", "window", "mlp", "transformer"])]
    (out / r.CHECK).mkdir()
    chk.to_csv(out / r.CHECK / "arms.csv", index=False)
    return out


def _edit(path: Path, fn) -> None:
    d = pd.read_csv(path)
    fn(d).to_csv(path, index=False)


def test_reader_passes_on_a_faithful_fixture(tmp_path):
    import read_e127 as r
    assert r.main(["--outputs", str(_fixture(tmp_path))]) == 0


def test_reader_fails_without_outputs(tmp_path):
    import read_e127 as r
    (tmp_path / "empty").mkdir()
    assert r.main(["--outputs", str(tmp_path / "empty")]) == 1


def test_g1_fails_on_a_changed_check_risk(tmp_path):
    import read_e127 as r
    out = _fixture(tmp_path)

    def bump(d):
        d.loc[d.arm == "window", "risk_pooled"] *= 1 + 1e-4
        return d
    _edit(out / r.CHECK / "arms.csv", bump)
    assert r.main(["--outputs", str(out)]) == 1


def test_g1_fails_on_other_bundles(tmp_path):
    import read_e127 as r
    out = _fixture(tmp_path)

    def other(d):
        d["test_bundle"] = "000000000000"
        return d
    _edit(out / r.CHECK / "arms.csv", other)
    assert r.main(["--outputs", str(out)]) == 1


def test_g3_fails_on_a_missing_cell(tmp_path):
    import read_e127 as r
    out = _fixture(tmp_path)
    _edit(out / r.DIRS[0.45] / "arms.csv", lambda d: d[~((d.seed == 3) & (d.arm == "pair"))])
    assert r.main(["--outputs", str(out)]) == 1


def test_g3_fails_on_a_floor_off_its_closed_form(tmp_path):
    import read_e127 as r
    out = _fixture(tmp_path)

    def off(d):
        d.loc[(d.arm == "floor1") & (d.seed == 0), "risk_pooled"] *= 1.03
        return d
    _edit(out / r.DIRS[0.55] / "arms.csv", off)
    assert r.main(["--outputs", str(out)]) == 1


def test_g2_fails_when_e89_differs(tmp_path):
    import read_e127 as r
    out = _fixture(tmp_path)
    (out / "E89").unlink()
    (out / "E89").mkdir()
    shutil.copy(OUT / "E89" / "dsm.csv", out / "E89" / "dsm.csv")

    def nudge(d):
        d.loc[(d.source == "E83") & (d.arm == "window"), "excess"] *= 1 + 1e-9
        return d
    _edit(out / "E89" / "dsm.csv", nudge)
    assert r.main(["--outputs", str(out)]) == 1
