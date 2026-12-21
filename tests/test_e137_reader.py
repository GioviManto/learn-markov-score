"""read_e137 on a synthetic, complete output (no E137 output needed): the gates pass and every prediction is
CONFIRMED when the rows are built to satisfy them, and a missing cell fails the gates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core")]

import read_e137 as r7  # noqa: E402

needs_frozen = pytest.mark.skipif(not (r7.E136 / "e136.csv").exists() or not r7.E129.exists(),
                                  reason="frozen E129/E136 outputs not present")


def test_rules():
    assert r7.count([1, 2, np.nan], [2, 2, 2], lambda a, b: a < b) == 1
    assert np.isnan(r7.full_median([1.0] * 7)) and r7.full_median(np.arange(8.0)) == 3.5


def _synthetic(tmp: Path) -> Path:
    e136 = pd.read_csv(r7.E136 / "e136.csv", low_memory=False)
    e136["hurst"] = e136.hurst.round(2)
    ex136 = pd.read_csv(r7.E136 / "exact.csv")
    ex136["hurst"] = ex136.hurst.round(2)
    lv = ";".join(["0.01"] * 12)
    rows, ex_rows = [], []
    for H in r7.HS:
        acf = ";".join(f"{v:.6f}" for v in r7.exact_acf(H, 16))
        for f in r7.FITS:
            y = ex136[(ex136.hurst == H) & (ex136.fit == f)].iloc[0]
            k0 = float(y.floor_kernel)
            ex_rows.append(dict(hurst=H, fit=f, rho=y.rho, s=y.s, floor_kernel=k0, floor_r2=0.7 * k0,
                                floor_r4=0.5 * k0, floor_r8=0.3 * k0, floor_r16=0.15 * k0,
                                floor_filter=float(y.floor_filter), floor_power=float(y.floor_filter) * 1.5,
                                floor_gauss=0.3 * k0 + float(y.floor_filter)))
            for s in r7.SEEDS:
                e = e136[(e136.hurst == H) & (e136.fit == f) & (e136.seed == s)].set_index("arm").test_risk
                k, w = float(e["kernel"]), float(e["filter"])
                risk = dict(kernel=k, filter=w, r2=0.03 + 0.7 * k, r4=0.02 + 0.5 * k, r8=0.02 + 0.3 * k,
                            r16=0.017 + 0.1 * k, power=min(0.4 * w, 0.25 * k) if k > 0.02 else 0.4 * w,
                            gauss=0.9 * w, poly=1.4 * w)
                for a in r7.ARMS:
                    rows.append(dict(family="fgn", hurst=H, seed=s, n=2048, fit=f, arm=a, failed=0,
                                     test_risk=risk[a], risk_levels=lv,
                                     shape_param=";".join(["1.2"] * 12) if a in ("power", "gauss") else "",
                                     lin_norm=";".join(["0.1"] * 12) if a == "poly" else "",
                                     prod_norm=";".join(["0.01"] * 12) if a == "poly" else "",
                                     gen_acf=acf if a in r7.GEN_ARMS else ""))
    pd.DataFrame(rows).to_csv(tmp / "e137.csv", index=False)
    pd.DataFrame(ex_rows).to_csv(tmp / "exact.csv", index=False)
    return tmp


@needs_frozen
def test_reader_confirms_a_complete_synthetic_output(tmp_path, capsys):
    out = _synthetic(tmp_path)
    assert r7.main([str(out)]) == 0
    text = capsys.readouterr().out
    assert text.count("-> PASS") == 4
    for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
        assert f"{p}: CONFIRMED" in text


@needs_frozen
def test_reader_fails_gates_on_a_missing_cell(tmp_path, capsys):
    out = _synthetic(tmp_path)
    d = pd.read_csv(out / "e137.csv")
    d[~((d.hurst == 0.4) & (d.seed == 3) & (d.fit == "direct"))].to_csv(out / "e137.csv", index=False)
    assert r7.main([str(out)]) == 1
    text = capsys.readouterr().out
    assert "G1 kernel arm = E129: 79/80" in text and "G3 coverage: 711/720" in text
