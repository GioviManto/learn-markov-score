"""E155's driver: old kernels through it give their frozen losses, the arms are what they say, and nothing of a test set is printed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]
import e109_generation_paper as e109  # noqa: E402
import e155_autocorr_correction as e155  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402

E129 = ROOT / "outputs/E132_inputs/e129_fgn_direct.csv"
CFG = dict(e155.SETTINGS, gen=(8, 32), ls_rows=256, ls_draws=1)


def _fake152(root: Path, quick=False) -> dict:
    """E152's tables with old kernels (or random small ones of the quick shapes)."""
    base, rows = dict(d=32, arm="neural", failed=0, checkpoint=7, excess=0.1, dsm=0.5, seed=0), {}
    small = lambda h: ";".join(f"{x:.8g}" for x in np.asarray(NeuralEnergyKernel.init(hidden=h, seed=1, half_width=8.0).theta).ravel())  # noqa: E731
    main = [{**base, "dataset": ds, "n": 32, "theta": small(16)} for ds in ("laplace", "field")]
    pd.DataFrame(main + [{**main[0], "arm": "mixture", "theta": "0"}]).to_csv(root / "main.csv", index=False)
    for ds, k, n, qn in (("hairpin", 0, 256, 32), ("calcium", 7, 16, 16)):
        r = e109.frozen_kernel(ds, k, 0, n)
        rows[ds] = r
        pd.DataFrame([{**base, "dataset": str(k) if k else ds, "n": qn if quick else n, "dsm": r["frozen_dsm"],
                       "theta": small(8) if quick else r["theta"]}]).to_csv(root / f"{ds}.csv", index=False)
    return rows


@pytest.mark.parametrize("fam,key,n", [("hairpin", 13.24, 256), ("calcium", 7, 16)])
def test_the_kernel_arm_gives_the_frozen_loss(tmp_path, fam, key, n):
    try:
        rows = _fake152(tmp_path)
        D, _, test = e155.FAMILY[fam](dict(CFG, e152=str(tmp_path)), key, 0, n)
    except (FileNotFoundError, SystemExit, OSError):
        pytest.skip("recordings not on this machine")
    assert e155.Bundle(D, test).loss().mean() == pytest.approx(float(rows[fam]["frozen_dsm"]), rel=1e-7)


@pytest.mark.skipif(not E129.exists(), reason="E129's kernels not on this machine")
def test_fgn_uses_the_frozen_kernel_and_the_stored_risk():
    D, val, _ = e155.fgn(CFG, 0.6, 0, 2048)
    assert D["info"]["source"] == "E129" and D["info"]["replay"] == pytest.approx(D["info"]["frozen"], rel=1e-7)
    V = e155.Bundle(D, val)
    arms, chosen = e155.corrections(CFG, D, V, ("fgn", 0.6, 0, 2048))
    curve = [float(x) for x in chosen["val_by_reach"].split(";")]
    assert tuple(arms) == e155.ARMS and len(curve) == 8 and chosen["reach"] == int(np.argmin(curve))
    assert curve[0] == pytest.approx(V.loss().mean(), rel=1e-6) and curve[7] == pytest.approx(V.loss(arms["corr_all"]).mean(), rel=1e-6)
    assert V.loss(arms["corr"]).mean() < 0.5 * curve[0]                                 # the validation set, on data the pilot has seen
    t, X, e, z, S = V.items[4]
    lam = [float(x) for x in chosen["strength"].split(";")]
    assert np.allclose(arms["corr_fit"](X, t, S), lam[4] * arms["corr_all"](X, t, S), rtol=1e-6)


def test_quick_runs_every_family(tmp_path, monkeypatch):
    (tmp_path / "k").mkdir()
    try:
        _fake152(tmp_path / "k", quick=True)
        monkeypatch.setattr(sys, "argv", ["e155", "--quick", "--only", "rest", "--set", f"e152='{tmp_path / 'k'}'", "--output-dir", str(tmp_path / "o")])
        e155.main()
    except (FileNotFoundError, SystemExit, OSError) as exc:
        pytest.skip(f"recordings not on this machine: {exc}")
    d = pd.read_csv(tmp_path / "o" / "rest.csv")
    assert set(d.family) == {"laplace", "field", "hairpin", "calcium"} and (d.groupby("family").arm.nunique() == 6).all() and np.isfinite(d.value).all()


def test_the_cells_are_the_registered_ones():
    f, r = e155.cells(e155.SETTINGS, "fgn"), e155.cells(e155.SETTINGS, "rest")
    assert len(f) == len(set(f)) == 88 and len(r) == len(set(r)) == 96 + 40 + 240
