"""tools/core/read_e103.py: gates by their exit code both ways, predictions on fixtures with known answers, a missing cell
and a missing input, before any E103 output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e103 as r  # noqa: E402

PT = {0.0: 1e-3, 0.2: 0.01, 0.5: 0.01 * 2.5 ** 2}          # slope exactly 2


def _level_rows(base, risk, **extra):
    return [dict(base, t=t, risk_pooled=risk, failed=0, **extra) for t in (0.1, 0.5)]


def build(tmp: Path, *, g1=(0.005, 0.01), g2=0.01, tree=0.02, prod=0.1, pf=(0.09, 0.045, 0.03), wall_pow=1.0,
          drop=None) -> Path:
    out = tmp / "outputs" / "hpc_E103"
    (out / "pmeans").mkdir(parents=True)
    ref, arms = [], []
    for d in r.DIMS:
        for lam in r.lams(d):
            for s in r.SEEDS:
                b = dict(part="ref", d=d, lam=lam, seed=s, test_bundle=f"b{d}{lam}{s}")
                ref += _level_rows(dict(b, arm="ref"), np.nan, wall_per_site=1e-3 * d, ops_per_site=d * 31 ** (d + 2))
                ref += _level_rows(dict(b, arm="prod_true"), PT[lam], wall_per_site=1e-5)
                for n in r.SIZES:
                    a = dict(b, part="arms", n_chains=n)
                    arms += _level_rows(dict(a, arm="prod"), prod, wall_per_site=1e-5, at_cap="0;0")
                    if d >= 2:
                        arms += _level_rows(dict(a, arm="tree"), tree, wall_per_site=1e-4, at_cap="0;1")
    for d in r.PF_DIMS:
        for lam in r.lams(d):
            for s in r.SEEDS:
                for M, v in zip(r.MS, pf):
                    a = dict(part="arms", arm="particle", d=d, lam=lam, seed=s, M=M, test_bundle=f"b{d}{lam}{s}")
                    arms += _level_rows(a, v if d <= 3 else np.nan, wall_per_site=0.01 * d ** wall_pow * M / 4096)
                    np.savez(out / "pmeans" / f"d{d}_lam{lam:.1f}_s{s}_M{M}.npz", m0=np.ones(4) * (1 + v))
    arms += _level_rows(dict(part="g1", arm="g1", d=2, lam=0.5, seed=0, test_bundle="g"), g1[0])
    arms += _level_rows(dict(part="g1", arm="g1", d=3, lam=0.5, seed=0, test_bundle="g"), g1[1])
    arms += _level_rows(dict(part="g2", arm="g2", d=1, lam=0.0, seed=0, M=16384, test_bundle="b10.00"), g2)
    if drop:
        arms = [x for x in arms if (x["arm"], x["d"], x["lam"], x["seed"], x.get("n_chains")) != drop]
    pd.DataFrame(ref).to_csv(out / "ref.csv", index=False)
    pd.DataFrame(arms).to_csv(out / "arms.csv", index=False)
    return tmp / "outputs"


def run(out, capsys):
    code = r.main(["--outputs", str(out)])
    return code, capsys.readouterr().out


def test_clean_fixture_confirms_all(tmp_path, capsys):
    code, text = run(build(tmp_path), capsys)
    assert code == 0, text
    for p in ("P1", "P2", "P3", "P4"):
        assert f"{p}: CONFIRMED" in text, text
    assert "G3 coverage: 252/252" in text and "-> PASS" in text, text
    assert "consistency: every arm on one test bundle in 28/28" in text, text


@pytest.mark.parametrize("kw", [dict(g1=(0.005, 0.03)), dict(g1=(0.02, 0.01)), dict(g2=0.05)])
def test_gates_fail_by_exit_code(tmp_path, capsys, kw):
    code, text = run(build(tmp_path, **kw), capsys)
    assert code == 1 and "FAIL" in text


def test_p2_falsified_when_tree_not_three_times_better(tmp_path, capsys):
    _, text = run(build(tmp_path, tree=0.05), capsys)
    assert "P2: FALSIFIED" in text and "P3: CONFIRMED" in text


def test_p3_falsified_on_slow_particle_convergence(tmp_path, capsys):
    _, text = run(build(tmp_path, pf=(0.2, 0.1, 0.03)), capsys)
    assert "P3: FALSIFIED" in text


def test_p4_falsified_on_quadratic_cost(tmp_path, capsys):
    _, text = run(build(tmp_path, wall_pow=2.0), capsys)
    assert "P4: FALSIFIED" in text and "slope 2.00" in text


def test_missing_cell_counts_against(tmp_path, capsys):
    code, text = run(build(tmp_path, drop=("tree", 3, 0.5, 2, 2048)), capsys)
    assert code == 0
    assert "P2: FALSIFIED" in text and "G3 coverage: 251/252" in text and "FAIL" in text


def test_missing_input_exits(tmp_path):
    (tmp_path / "outputs" / "hpc_E103").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        r.main(["--outputs", str(tmp_path / "outputs")])
    assert e.value.code == 1
