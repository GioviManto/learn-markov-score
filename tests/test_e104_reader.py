"""tools/core/read_e104.py: every gate is tested by its exit code, both ways (a clean fixture passes; one planted defect per
gate fails), and the predictions on a fixture whose answers are known, before any E104 output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e104 as r  # noqa: E402

G2_VALUE = 0.3001792


def _syn_value(rung, sd, est):
    if est == "E0" and rung in ("R2", "R3", "R5") and sd in (0.05, 0.15):
        return 0.0                                   # E0 fails on second-order rungs at low noise
    if est == "E1":
        return sd * 1.05
    return sd


def _refit(k, est):
    if est == "E0":
        return 0.2
    if est == "E1":
        return 0.2 * (1.05 if k in (1, 2, 3) else 1.005 if k in (6, 7, 8, 10) else 1.02)
    return 0.21


def build(tmp: Path, *, g1=G2_VALUE, drop_syn=False, e88_scale=1.0, e1_k7=None, e1_off=False) -> Path:
    out = tmp / "outputs"
    for d in ("hpc_E104", "hpc_E88_check2", "hpc_E88_kern_a2", "hpc_E88_kern_b2"):
        (out / d).mkdir(parents=True)
    rows = [dict(part="g1", estimator=e, value=g1 if e == "E0" else 0.31, failed=0) for e in r.ESTIMATORS]
    for rung in r.RUNGS:
        for sd in r.SIGMAS:
            for s in r.SEEDS:
                for e in r.ESTIMATORS:
                    if drop_syn and (rung, sd, s, e) == ("R4", 0.3, 2, "E2"):
                        continue
                    v = _syn_value(rung, sd, e)
                    if e1_off and e == "E1" and rung == "R3" and sd == 0.05 and s in (0, 1):
                        v = sd * 1.5
                    rows.append(dict(part="syn", rung=rung, sigma=sd, seed=s, estimator=e, value=v, failed=0))
    for k in r.DATASETS:
        for j in range(3):
            for e, v in (("E0", 0.05), ("E1", 0.12 if k != 9 else 0.05), ("E2", 0.3)):
                rows.append(dict(part="real", dataset=k, neuron=j, estimator=e, value=v, value_clipped=v, failed=0))
        for e in r.ESTIMATORS:
            v = _refit(k, e)
            if e1_k7 is not None and k == 7 and e == "E1":
                v = e1_k7
            for lev in (-1, 0.3):
                rows.append(dict(part="refit", dataset=k, estimator=e, metric="dsm", level=lev, value=v, failed=0))
    pd.DataFrame(rows).to_csv(out / "hpc_E104" / "e104.csv", index=False)
    pd.DataFrame([dict(gate="G1", sigma_med=0.05), dict(gate="G2", sigma_med=G2_VALUE)]).to_csv(
        out / "hpc_E88_check2" / "check.csv", index=False)
    for name, ks in (("hpc_E88_kern_a2", range(1, 6)), ("hpc_E88_kern_b2", range(6, 11))):
        e88 = [dict(dataset=k, arm=a, n_req=n, seed=s, metric="dsm", level=-1, value=0.2 * e88_scale if a == "energy" else 0.5)
               for k in ks for a in ("energy", "gauss") for n in (256, 2048) for s in (0, 1)]
        pd.DataFrame(e88).to_csv(out / name / "kernels.csv", index=False)
    return out


def run(out, capsys):
    code = r.main(["--outputs", str(out)])
    return code, capsys.readouterr().out


def test_clean_fixture_passes_and_confirms(tmp_path, capsys):
    code, text = run(build(tmp_path), capsys)
    assert code == 0, text
    for p in ("P1", "P2", "P3", "P4"):
        assert f"{p}: CONFIRMED" in text, text


@pytest.mark.parametrize("kw", [dict(g1=0.3002), dict(drop_syn=True), dict(e88_scale=1.02)])
def test_each_gate_fails_on_its_defect(tmp_path, capsys, kw):
    code, text = run(build(tmp_path, **kw), capsys)
    assert code == 1, text
    assert "FAIL" in text


def test_g3_tolerates_small_differences(tmp_path, capsys):
    code, text = run(build(tmp_path, e88_scale=1.005), capsys)
    assert code == 0, text


def test_p4_falsified_when_a_first_order_dataset_moves(tmp_path, capsys):
    _, text = run(build(tmp_path, e1_k7=0.2 * 1.02), capsys)
    assert "P4: FALSIFIED" in text


def test_p2_falsified_when_e1_is_off_in_two_seeds(tmp_path, capsys):
    _, text = run(build(tmp_path, e1_off=True), capsys)
    assert "P2: FALSIFIED" in text and "R3 0.05: E0 off 4/4, E1 within 2/4" in text


def test_p3_counts(tmp_path, capsys):
    _, text = run(build(tmp_path), capsys)
    assert "E1 9/10 (need 7), E0 0/10" in text


def test_missing_input_exits_1(tmp_path, capsys):
    out = build(tmp_path)
    (out / "hpc_E88_check2" / "check.csv").unlink()
    with pytest.raises(SystemExit) as e:
        r.main(["--outputs", str(out)])
    assert e.value.code == 1
