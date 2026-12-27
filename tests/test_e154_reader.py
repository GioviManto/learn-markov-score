"""The reader of E154 on made-up outputs built from the frozen rows: every gate and prediction works both ways."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/core")]
import read_e154 as rd  # noqa: E402

pytestmark = pytest.mark.skipif(not list((ROOT / "outputs").glob("hpc_E110_*/e110.csv")), reason="frozen outputs not on this machine")


def _fake(old, **k):
    f = {"alanine": .995, "loss": 1.001, "rare": .02, "long": 1.0, "crps": 1.002, "dwell": 1.0, "source": 1.0, "check": 1.0, **k}
    d = old["dsm"][old["dsm"].apply(lambda r: r.n in (rd.SMALL[r.dataset], rd.BIG[r.dataset]), axis=1)].copy()
    d = d[(d.dataset != "calcium") | (d.k == 7)]
    d["dsm"] *= d.dataset.map(lambda x: f["alanine"] if x == "alanine" else f["loss"])
    d.loc[d.L == 2048, "dsm"] *= f["long"]
    d["source_loss"] = d.merge(d[d.L == 32][["dataset", "n", "seed", "dsm"]], on=rd.KEY, suffixes=("", "_s")).dsm_s.to_numpy() * f["source"]
    g = old["gen"].copy()
    g["rare"], g["task"] = f["rare"], ""
    g.loc[g.dataset == "hairpin", "dwell_ratio"] = f["dwell"]
    c = old["cond"][old["cond"].apply(lambda r: r.n == rd.BIG[r.dataset], axis=1)].copy()
    c["crps"] *= f["crps"]
    q = [old["dsm"][(old["dsm"].seed == 0) & old["dsm"].L.isin((32, 128, 512)) & (old["dsm"].n == old["dsm"].dataset.map(rd.BIG))],
         old["gen"][(old["gen"].seed == 0) & old["gen"].dataset.isin(("laplace", "hairpin")) & (old["gen"].arm == "kernel")],
         old["cond"][(old["cond"].seed == 0) & (old["cond"].dataset == "hairpin") & (old["cond"].n == 256) & (old["cond"].arm == "kernel_cond")
                     & old["cond"].task.isin(("impute", "forecast"))]]
    chk = pd.concat(q)
    chk = chk[(chk.dataset != "calcium") | (chk.k == 7)].copy()
    chk["dsm"] *= f["check"]
    return dict(check=chk, dsm=d, gen=g, cond=c)


OLD = rd.old_tables(ROOT / "outputs") if list((ROOT / "outputs").glob("hpc_E110_*/e110.csv")) else None


def _run(tmp_path, t):
    for p, d in t.items():
        d.to_csv(tmp_path / f"{p}.csv", index=False)
    return subprocess.run([sys.executable, str(ROOT / "tools/core/read_e154.py"), "--new", str(tmp_path)], capture_output=True, text=True)


def test_good_outputs_pass(tmp_path):
    r = _run(tmp_path, _fake(OLD))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
        assert f"{p} CONFIRMED" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("k,bad", [(dict(check=1.00001), "G1"), (dict(source=1.001), "G2")])
def test_a_failed_gate_exits_1(tmp_path, k, bad):
    r = _run(tmp_path, _fake(OLD, **k))
    assert r.returncode == 1 and f"{bad} FAIL" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]


def test_a_missing_cell_or_file(tmp_path):
    t = _fake(OLD)
    t["gen"] = t["gen"].iloc[1:]
    r = _run(tmp_path, t)
    assert r.returncode == 1 and "G3 FAIL" in r.stdout
    (tmp_path / "cond.csv").unlink()
    assert _run(tmp_path, {k: v for k, v in t.items() if k != "cond"}).returncode == 2


def test_the_predictions_can_fail():
    assert not rd.p1(_fake(OLD, alanine=1.001), OLD)[0] and not rd.p2(_fake(OLD, rare=.0001))[0]
    assert not rd.p3(_fake(OLD, loss=1.006), OLD)[0] and not rd.p4(_fake(OLD, long=1.02))[0]
    assert not rd.p5(_fake(OLD, crps=1.02), OLD)[0] and not rd.p6(_fake(OLD, dwell=.8))[0]
