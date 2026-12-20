"""tools/core/read_e130.py, tested by exit code on a fabricated tree before any E130 output exists (20 Dec 2026)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

READER = Path(__file__).resolve().parents[1] / "tools" / "core" / "read_e130.py"
sys.path.insert(0, str(READER.parent))
from read_e130 import CELLS93, STALLED  # noqa: E402


def _w(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def build(root: Path) -> None:
    """A tree on which every gate passes and every prediction holds."""
    e93 = {}
    for ds, d, n in CELLS93:
        sub = f"hpc_E93_{ds}_d{d}" + ("_n32768" if n == 32768 else "")
        for s in range(8):
            bad = (ds, d, n, s) in STALLED
            e93.setdefault(sub, []).append(dict(dataset=ds, d=d, n=n, seed=s, arm="kernel_clean", failed=0,
                                                excess=0.02 if bad else 1e-4 * (1 + 0.01 * s), checkpoint=10 if bad else 400))
            e93[sub].append(dict(dataset=ds, d=d, n=n, seed=s, arm="kernel_em", failed=0, excess=3e-4, checkpoint=400))
    for sub, rows in e93.items():
        _w(root / "outputs" / sub / "rows.csv", rows)
    for ds in ("laplace", "field"):
        rows = []
        for r in (r for rs in e93.values() for r in rs if r["dataset"] == ds and r["arm"] == "kernel_clean"):
            key = (r["dataset"], r["d"], r["n"], r["seed"])
            if key in STALLED:
                rows.append({**r, "excess": 1.01e-4, "checkpoint": 800, "n_retry": 5, "n_reject": 2, "lr_min": 1e-15})
                rows.append({**r, "arm": "kernel_clean_e93", "n_retry": 9, "n_reject": 8, "lr_min": 1e-15})
            else:
                rows.append({**r, "n_retry": 0, "n_reject": 0, "lr_min": 1e-2})
        _w(root / "outputs" / "hpc_E130" / f"clean_{ds}.csv", rows)

    for ds, n, src in (("laplace", 32, "hpc_E120_dyn_laplace/laplace_dyn.csv"),
                       ("hairpin", 16, "hpc_E120_dyn_hairpin_k/hairpin_dyn.csv")):
        old, new = [], []
        for s in range(4):
            base = dict(dataset=ds, n=n, seed=s, arm="kernel", failed=0)
            for st in (2, 4, 8):
                c = dict(base, kind="curve", step=st, train_dsm=0.3 + st / 100, test_dsm=0.31 + st / 100, val=0.2 + s / 100)
                old.append(c)
                new.append(c)
            f = dict(base, kind="fit", selected=4, last=8)
            old.append(f)
            new.append(f)
            for which, st in (("ck2", 2), ("selected", 4), ("last", 8)):
                old.append(dict(base, kind="mem", which=which, step=st, nn_kl=4.0 if (s == 2 and which == "last") else 0.1))
                new.append(dict(base, kind="mem", which=which, step=st, nn_kl=0.1, edge_frac=0.0))
            if ds == "laplace":
                for k in range(4):
                    fl = dict(base, kind="floor", which=f"floor{k}", nn_kl=0.05)
                    old.append(fl)
                    new.append(fl)
        _w(root / "outputs" / src, old)
        _w(root / "outputs" / "hpc_E130" / f"mem_{ds}.csv", new)

    old, new = [], []
    for ds, ks, seeds in (("laplace", 0, 8), ("field", 0, 8), ("hairpin", 0, 8), ("calcium", 7, 4)):
        for s in range(seeds):
            for arm in ("kernel", "kernel_chain"):
                r = dict(dataset=ds, k=ks, seed=s, n=512, arm=arm, kind="gen", var_gen=1.0, acf1_gen=0.9,
                         var_ref=1.0, acf1_ref=0.9)
                old.append(r)
                new.append({**r, "edge_frac": 0.0})
    _w(root / "outputs" / "hpc_E126" / "e126.csv", old)
    _w(root / "outputs" / "hpc_E130" / "gen.csv", new)


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(READER), "--root", str(root)], capture_output=True, text=True)


def setv(mask, col, val):
    """An edit that sets column `col` to `val` on the rows where mask(d) holds."""
    def fn(d):
        d.loc[mask(d), col] = val
    return fn


def _edit(path: Path, fn) -> None:
    d = pd.read_csv(path)
    fn(d)
    d.to_csv(path, index=False)


def test_all_pass(tmp_path):
    build(tmp_path)
    r = run(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FALSIFIED" not in r.stdout, r.stdout


def test_g1_fails(tmp_path):
    build(tmp_path)
    _edit(tmp_path / "outputs/hpc_E130/clean_field.csv",
          setv(lambda d: d.arm == "kernel_clean_e93", "excess", 1.0))
    assert run(tmp_path).returncode == 1


def test_g2_fails(tmp_path):
    build(tmp_path)
    _edit(tmp_path / "outputs/hpc_E130/clean_laplace.csv",
          setv(lambda d: (d.n_retry == 0) & (d.seed == 0), "excess", 5e-4))
    assert run(tmp_path).returncode == 1


def test_g3_fails(tmp_path):
    build(tmp_path)
    _edit(tmp_path / "outputs/hpc_E130/mem_hairpin.csv",
          setv(lambda d: (d.kind == "curve") & (d.seed == 3) & (d.step == 8), "test_dsm", 0.5))
    assert run(tmp_path).returncode == 1


def test_g4_fails(tmp_path):
    build(tmp_path)
    _edit(tmp_path / "outputs/hpc_E130/gen.csv",
          setv(lambda d: (d.dataset == "field") & (d.seed == 5), "var_gen", 1.3))
    assert run(tmp_path).returncode == 1


def test_missing_part_exits_3(tmp_path):
    build(tmp_path)
    (tmp_path / "outputs/hpc_E130/gen.csv").unlink()
    assert run(tmp_path).returncode == 3


@pytest.mark.parametrize("pred,edit", [
    ("P1", ("outputs/hpc_E130/clean_field.csv",
            setv(lambda d: (d.arm == "kernel_clean") & (d.n_retry == 5) & (d.d == 64), "excess", 0.02))),
    ("P8", ("outputs/hpc_E130/gen.csv",
            setv(lambda d: (d.dataset == "calcium") & (d.seed == 1), "edge_frac", 0.5))),
])
def test_prediction_falsified_is_reported(tmp_path, pred, edit):
    build(tmp_path)
    _edit(tmp_path / edit[0], edit[1])
    r = run(tmp_path)
    line = next(x for x in r.stdout.splitlines() if x.startswith(pred))
    assert line.endswith("FALSIFIED"), line
