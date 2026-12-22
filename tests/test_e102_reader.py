"""tools/core/read_e102.py: G1 by its exit code both ways, predictions on fixtures with known answers, a missing cell and
a missing input, before any E102 output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e102 as r  # noqa: E402


def _lv(base, risk, dsm, **x):
    return [dict(base, t=t, risk_pooled=risk, dsm_pooled=dsm, failed=0, **x) for t in (0.1, 0.5)]


def build(tmp: Path, *, g1=0.005, dsm_ratio=1.01, hmm_err=1e-3, hmm_wall=1e-6, order_gap=3.0, wall_pow=None,
          drop=None) -> Path:
    out = tmp / "outputs" / "hpc_E102"
    out.mkdir(parents=True)
    ref, arms = [], []
    for p in r.ORDERS:
        k = (p + 1) if wall_pow is None else wall_pow
        for s in r.SEEDS:
            b = dict(p=p, seed=s, test_bundle=f"b{p}{s}")
            G0 = r.REF_GRID[p]
            ref += _lv(dict(b, part="ref", arm="ref", grid=G0), 0.0, 0.5, wall_per_site=1e-9 * G0 ** k)
            for G in r.LADDER[p]:
                if G == G0:
                    continue
                arms += _lv(dict(b, part="arms", arm="dense", grid=G), 1e-3 * (61 / G) ** 3, 0.5 * dsm_ratio,
                            wall_per_site=1e-9 * G ** k)
            for q in r.qs(p):
                for C in r.CS:
                    for n in r.SIZES:
                        e = hmm_err * (order_gap if q < p else 1.0)
                        arms += _lv(dict(b, part="arms", arm="hmm", q=q, C=C, n_chains=n), e, 0.6,
                                    wall_per_site=hmm_wall, checkpoint=100)
    for p, hi in ((2, 201), (3, 151)):
        arms += _lv(dict(part="g1", arm="g1", p=p, seed=0, grid=r.REF_GRID[p], grid_hi=hi, test_bundle="g"), g1, None)
    if drop:
        arms = [x for x in arms if not (x["arm"] == drop[0] and x["p"] == drop[1] and x.get("q") == drop[2]
                                        and x.get("C") == drop[3] and x["seed"] == drop[4] and x.get("n_chains") == drop[5])]
    pd.DataFrame(ref).to_csv(out / "ref.csv", index=False)
    pd.DataFrame(arms).to_csv(out / "arms.csv", index=False)
    return tmp / "outputs"


def run(out, capsys):
    code = r.main(["--outputs", str(out)])
    return code, capsys.readouterr().out


def test_clean_fixture_confirms_all(tmp_path, capsys):
    code, text = run(build(tmp_path), capsys)
    assert code == 0, text
    for p in ("P1", "P2", "P4", "P5"):
        assert f"{p}: CONFIRMED" in text, text
    assert "P3: WITHDRAWN" in text
    assert "G3 coverage: 216/216" in text and "consistency: every arm on one test bundle in 12/12" in text, text


def test_g1_fails_by_exit_code(tmp_path, capsys):
    code, text = run(build(tmp_path, g1=0.02), capsys)
    assert code == 1 and "FAIL" in text


@pytest.mark.parametrize("kw,name", [(dict(dsm_ratio=1.08), "P1"), (dict(hmm_wall=1e-2), "P2"),
                                     (dict(hmm_err=1.0), "P2"), (dict(order_gap=1.5), "P4"), (dict(wall_pow=8), "P5")])
def test_each_prediction_can_fail(tmp_path, capsys, kw, name):
    _, text = run(build(tmp_path, **kw), capsys)
    assert f"{name}: FALSIFIED" in text, text


def test_missing_cell_counts_against(tmp_path, capsys):
    """A missing cell fails coverage and P4 (which needs every C); in P2 ('some C') it cannot be the qualifying C,
    so P2 then rests on the other C alone."""
    code, text = run(build(tmp_path, drop=("hmm", 3, 3, 32, 1, 2048)), capsys)
    assert code == 0 and "G3 coverage: 215/216" in text and "P4: FALSIFIED" in text, text
    assert "C=32: err nan" in text and "P2: CONFIRMED" in text, text


def test_missing_cell_cannot_carry_p2(tmp_path, capsys):
    code, text = run(build(tmp_path, hmm_wall=1e-2, drop=("hmm", 3, 3, 32, 1, 2048)), capsys)
    assert "P2: FALSIFIED" in text, text


def test_missing_input_exits(tmp_path):
    (tmp_path / "outputs" / "hpc_E102").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        r.main(["--outputs", str(tmp_path / "outputs")])
    assert e.value.code == 1
