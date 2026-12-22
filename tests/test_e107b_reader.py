"""tools/core/read_e107b.py (E107 part B): G4 by its exit code both ways, P7 and P8 on fixtures with known answers, and
a missing input, before any part B output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e107b as r  # noqa: E402

F3 = r.floors(ROOT)[3]


def _rows(arm, risk_fn, sizes=r.SIZES, extra=None):
    out = []
    for H in r.H_B:
        for s in r.SEEDS:
            for n in sizes:
                for t in (0.1, 0.5):
                    out.append(dict(d=32, hurst=H, seed=s, n_chains=n, arm=arm, t=t, risk_pooled=risk_fn(H, s, n),
                                    failed=0, test_bundle=f"b{H}{s}", **(extra or {})))
    return out


def build(tmp: Path, *, g4=0.01, nk3=lambda H, s, n: 1.2 * F3[H], drop=None) -> Path:
    out = tmp / "outputs"
    for d in ("hpc_E107_nk3", "hpc_E105_nk2_a", "hpc_E83_h03"):
        (out / d).mkdir(parents=True)
    rows = _rows("nk3_h32", nk3, extra=dict(coef1=0.4, coef2=0.1, coef3=0.1, yw1=0.43, yw2=0.09, yw3=0.1))
    if drop:
        rows = [x for x in rows if (x["hurst"], x["seed"], x["n_chains"]) != drop]
    pd.DataFrame(rows).to_csv(out / "hpc_E107_nk3" / "arms.csv", index=False)
    pd.DataFrame([dict(part="g4", hurst=H, rel_diff=g4) for H in r.H_B]).to_csv(out / "hpc_E107_nk3" / "g4.csv",
                                                                               index=False)
    pd.DataFrame(_rows("nk2_h32", lambda H, s, n: 1.5 * F3[H])).to_csv(out / "hpc_E105_nk2_a" / "arms.csv", index=False)
    pd.DataFrame(_rows("window", lambda H, s, n: 1.6 * F3[H])).to_csv(out / "hpc_E83_h03" / "arms.csv", index=False)
    return out


def run(out, capsys):
    code = r.main(["--outputs", str(out)])
    return code, capsys.readouterr().out


def test_clean_fixture_confirms_both(tmp_path, capsys):
    code, text = run(build(tmp_path), capsys)
    assert code == 0, text
    assert "P7: CONFIRMED" in text and "P8: CONFIRMED" in text, text
    assert "consistency: nk3 and nk2_h32 on the same test bundle in 80/80" in text


def test_g4_fails_above_tolerance(tmp_path, capsys):
    code, text = run(build(tmp_path, g4=0.03), capsys)
    assert code == 1 and "G4 grid check" in text and "FAIL" in text


def test_p7_falsified_when_far_above_the_floor(tmp_path, capsys):
    _, text = run(build(tmp_path, nk3=lambda H, s, n: (1.9 if H == 0.7 else 1.2) * F3[H]), capsys)
    assert "P7: FALSIFIED" in text


def test_a_missing_seed_is_a_loss(tmp_path, capsys):
    _, text = run(build(tmp_path, drop=(0.8, 3, 2048)), capsys)
    assert "P7: FALSIFIED" in text and "coverage: nk3 fits with a finite pooled risk 79/80" in text


def test_p8_counts_wins_against_the_window(tmp_path, capsys):
    _, text = run(build(tmp_path, nk3=lambda H, s, n: (1.7 if (H == 0.9 and s < 3) else 1.2) * F3[H]), capsys)
    assert "H=0.9 5/8" in text and "P8: FALSIFIED" in text


def test_missing_input_exits_1(tmp_path, capsys):
    out = build(tmp_path)
    (out / "hpc_E107_nk3" / "g4.csv").unlink()
    with pytest.raises(SystemExit) as e:
        r.main(["--outputs", str(out)])
    assert e.value.code == 1
