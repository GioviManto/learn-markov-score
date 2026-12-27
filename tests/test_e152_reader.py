"""The reader of E152 on made-up outputs: passes when the made-up kernels are good, fails (exit 1) when one is stalled."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "experiments"), str(REPO / "tools/core")]
import e152_em_kernels as e152  # noqa: E402
import read_e152 as rd  # noqa: E402

OLD = REPO / "outputs"
pytestmark = pytest.mark.skipif(not (OLD / "hpc_E93_laplace_d32/rows.csv").exists(), reason="frozen outputs not on this machine")


def _fake(root: Path, spoil=None):
    cfg = {**e152.SETTINGS, "_quick": False}
    r, em = np.random.default_rng(0), rd.old_main(OLD)
    hp, ca = rd.old_loss(OLD, "hairpin").groupby("n").dsm.median(), rd.old_loss(OLD, "calcium").groupby(["dataset", "n", "seed"]).dsm.first()
    med = em.groupby(["dataset", "d", "n", "arm"]).excess.median()
    sh, e95 = rd.old_shapes(OLD), pd.read_csv(OLD / "hpc_E95_T1_iso_L32/rows.csv")
    for p in rd.PARTS:
        rows = []
        for c in e152.cells(cfg, p):
            jit, ex, dsm, hell = float(np.exp(0.02 * r.standard_normal())), np.nan, np.nan, np.nan
            if p == "check":
                if c["kind"] == "main":
                    ex = em[(em.dataset == c["dataset"]) & (em.d == 32) & (em.n == c["n"]) & (em.seed == c["seed"]) & (em.arm == c["arm"])].excess.iloc[0]
                elif c["kind"] == "shapes":
                    ex = sh[c["name"]]
                elif c["kind"] == "temps":
                    ex = e95[(e95.arm == "mdn") & (e95.seed == 0)].excess.iloc[0]
                elif c["kind"] == "hairpin":
                    o = rd.old_loss(OLD, "hairpin"); dsm = o[(o.n == 64) & (o.seed == 0)].dsm.iloc[0]
                else:
                    dsm = ca[(7, 128, 0)]
            elif c["kind"] in ("main", "curves", "clean"):
                ex = (0.1 if c["kind"] == "clean" else 0.8) * med.get((c["dataset"], c["d"], c["n"], c["arm"]), 1e-3) * jit
            elif c["kind"] == "shapes":
                hell = {"neural": 0.040, "mixture": 0.041}.get(c["arm"], 0.05) * jit
                ex = hell ** 2
            elif c["kind"] == "temps":
                ex = 1e-4 * jit * (1.5 if c["arm"] == "mdn" else 1.0)
            else:
                dsm = (hp[c["n"]] if c["kind"] == "hairpin" else ca[(int(c["dataset"]), c["n"], c["seed"])]) * (1 + 2e-5 * r.standard_normal() + 2e-4 * (c["arm"] == "mdn"))
            dsm = 0.2 + ex if np.isnan(dsm) else dsm
            rows.append({**{k: c.get(k, "") for k in e152.KEYS}, "excess": ex, "dsm": dsm, "val": dsm, "hellinger": hell, "checkpoint": 400,
                         "checkpoint_dsm": 400, "excess_dsm_choice": 1.1 * ex, "last": max(c["ladder"]), "top": max(c["ladder"]), "at_cap": 0, "final_lr": 1e-2, "failed": 0, "stop": "censored"})
        d = pd.DataFrame(rows)
        if spoil == "stall" and p == "main":
            d.loc[3, ["final_lr", "val"]] = [1e-12, 9.0]
        if spoil == "missing" and p == "temps":
            d = d.iloc[1:]
        if spoil == "check" and p == "check":
            d.loc[[0, 1], "excess"] *= 1.5
        d.to_csv(root / f"{p}.csv", index=False)


def _run(root):
    return subprocess.run([sys.executable, str(REPO / "tools/core/read_e152.py"), "--new", str(root)], capture_output=True, text=True,
                          env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"})


@pytest.mark.parametrize("spoil,code", [(None, 0), ("stall", 1), ("missing", 1), ("check", 1)])
def test_exit_code(tmp_path, spoil, code):
    _fake(tmp_path, spoil)
    r = _run(tmp_path)
    assert r.returncode == code, r.stdout[-3000:] + r.stderr[-3000:]
    if spoil is None:
        for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"):
            assert f"{p} CONFIRMED" in r.stdout, r.stdout[-3000:]


def test_missing_files_exit_2(tmp_path):
    assert _run(tmp_path).returncode == 2


def test_the_choice_takes_the_lowest_validation_loss():
    d = pd.DataFrame(dict(arm=["mdn"] * 4, failed=[0, 0, 0, 1], dataset="x", n=1, seed=[0, 0, 1, 1], C=[4, 2, 1, 8], version=["own", "shared", "own", "own"],
                          val=[0.2, 0.1, 0.3, 0.0]))
    assert rd.choose_mdn(d).C.tolist() == [2, 1]
