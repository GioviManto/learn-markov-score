"""E152's cells, on the old settings and a short ladder, against the source experiments' own cells."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e30_joint_ladder as e30  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e95_field_table as e95  # noqa: E402
import e152_em_kernels as e152  # noqa: E402
from markov_score import em, em_torch  # noqa: E402

TOP = 20
LADDER = e93._ladder(TOP)


def _cfg(tmp_path):
    return {**e152.SETTINGS, **e152.QUICK, "_quick": True, "_out": str(tmp_path)}


def _c(kind, ds, d, n, arm, C="", version="", **k):
    return dict(part="t", kind=kind, dataset=ds, d=d, n=n, seed=1, arm=arm, C=C, version=version, name=arm, ladder=LADDER, **k)


@pytest.mark.parametrize("ds,arm", [("laplace", "neural"), ("field", "neural"), ("laplace", "mixture")])
def test_main_is_e93(tmp_path, ds, arm):
    cfg = _cfg(tmp_path)
    c93 = dict(cfg["cells93"], em_top=TOP)
    new = e152.cell_main(cfg, "cpu", _c("main", ds, 8, 24, arm, fresh=False))
    fn = e93.arm_kernel_em if arm == "neural" else e93.arm_mixture_em
    old = fn(c93, e93.make_data(c93, ds, 8, 1, 24), dict(dataset=ds, d=8, n=24, seed=1))
    assert new["checkpoint"] == old["checkpoint"] and new["at_cap"] == old["at_cap"]
    for a, b in (("excess", "excess"), ("dsm", "dsm"), ("val", "val_excess")):
        assert new[a] == pytest.approx(old[b], rel=1e-6)


@pytest.mark.parametrize("ds", ["laplace", "field"])
def test_clean_is_e130(tmp_path, ds):
    import e130_reruns as e130
    cfg = _cfg(tmp_path)
    c = _c("clean", ds, 8, 24, "neural")
    new = e152.cell_clean(cfg, "cpu", c)
    old = e130._clean_cell((dict(cfg["cells93"], clean_top=TOP, torch_threads=1), ds, 8, 24, 1, "kernel_clean"))[0]
    assert new["checkpoint"] == old["checkpoint"] and new["excess"] == pytest.approx(old["excess"], rel=1e-9)
    assert new["final_lr"] > 0 and new["n_reject"] == old["n_reject"]


def test_temps_is_e95(tmp_path):
    cfg = _cfg(tmp_path)
    c95 = dict(cfg["cells93"], em_top=TOP)
    new = e152.cell_temps(cfg, "cpu", _c("temps", "T1_iso_L32", 32, 24, "mdn", 4, "own"))
    data = e95.field_data(c95, "T1_iso_L32", 1, 24)
    old = e95.arm_kernel(c95, data, dict(cell="T1_iso_L32", n=24, seed=1), "mdn")
    assert new["checkpoint"] == old["checkpoint"] and new["excess"] == pytest.approx(old["excess"], rel=1e-6)


@pytest.mark.parametrize("arm", ["mdn", "mixture"])
def test_shapes_is_e30(tmp_path, arm):
    import e115_mdn_components as e115
    import e113_kernel_shapes as e113
    cfg = _cfg(tmp_path)
    new = e152.cell_shapes(cfg, "cpu", _c("shapes", "laplace", 32, 32, arm, 4 if arm == "mdn" else "", "own", rule="risk"))
    q = e152.e56.QUICK
    base = {**e30.SETTINGS, "n_val": q["n_val"], "n_test": q["n_test"], "grid_size": q["grid_size"], "slice_a": (0.0,), "mdn_hidden": 32,
            "mdn_checkpoints": LADDER, "em_checkpoints": LADDER, "_out": str(tmp_path / "old")}
    old = (e115._laplace_cell((base, 1, 32, 4)) if arm == "mdn" else e113._cell((base, 1, 32, "em_bp")))[0]
    assert new["checkpoint"] == old["checkpoint"]
    assert new["risk"] == pytest.approx(old["risk_pooled"], rel=1e-6)
    assert new["hellinger"] == pytest.approx(old["kernel_hellinger"], rel=1e-6)


@pytest.mark.parametrize("arm", ["neural", "mdn"])
def test_recordings_are_e98_and_e88(tmp_path, arm):
    import e115_mdn_components  # noqa: F401                           # puts the MDN arms into e98 and e88
    cfg = _cfg(tmp_path)
    C, v, old_arm = ("", "", "energy") if arm == "neural" else (2, "own", "mdn2")
    c98 = {**e152.e98.SETTINGS, **e152.e98.QUICK, "energy_ladder": LADDER, "free_ladder": LADDER, "mdn_hidden": 32, "check_n": -1}
    c96 = {**e152.e96.SETTINGS, **e152.e96.QUICK, "energy_ladder": LADDER, "free_ladder": LADDER, "mdn_hidden": 32}
    if not Path(c98["data_dir"]).is_dir() or not Path(c96["data_dir"]).is_dir():
        pytest.skip("recordings not on this machine")
    bp = e152.e88.grid_bp_batch
    old = [next(r["value"] for r in rows if r["metric"] == "dsm" and r["level"] == -1) for rows in
           (e152.e98._kernel_cell((c98, 1, 16, old_arm)), e152.e88._kernel_cell((c96, 7, 1, 16, old_arm)))]
    try:
        new = [e152.cell_hairpin(cfg, "cpu", _c("hairpin", "hairpin", 32, 16, arm, C, v))["dsm"],
               e152.cell_calcium(cfg, "cpu", _c("calcium", 7, 32, 16, arm, C, v))["dsm"]]
    finally:
        e152.e88.grid_bp_batch = bp
    np.testing.assert_allclose(new, old, rtol=1e-6)


def test_the_list_of_cells_and_the_e_step_is_put_back():
    cfg = {**e152.SETTINGS, "_quick": False}
    n = {p: len(e152.cells(cfg, p)) for p in e152.PARTS}
    assert n == dict(check=8, main=352, clean=96, curves=32, shapes=768, temps=96, hairpin=280, calcium=360)
    for p in e152.PARTS:
        keys = [e152._key((cfg, c)) for c in e152.cells(cfg, p)]
        assert len(set(keys)) == len(keys)
    old = dict(main=e93._ladder(800), curves=e152.e94.EM_LADDER, shapes=e152.e56.LADDER, temps=e93._ladder(800), recordings=e152.e56.LADDER, own=e152.e56.LADDER)
    assert all(set(old[k]) <= set(v) and list(v) == sorted(set(v)) for k, v in cfg["ladders"].items())
    assert em.e_step_multi is em_torch._ORIGINAL


@pytest.mark.parametrize("ds", ["laplace", "field"])
def test_the_plain_validation_loss(tmp_path, ds):
    """The bundle keeps its own clean sequences, and the DSM loss is the exact loss plus the Bayes loss, up to the noise."""
    cfg = _cfg(tmp_path)
    c93, before = dict(cfg["cells93"], n_val=256), (e93.e03._bundle, e93.e55._bundle)
    with e152.clean_kept():
        data = e93.make_data(c93, ds, 8, 1, 16)
    plain = e93.make_data(c93, ds, 8, 1, 16)
    assert (e93.e03._bundle, e93.e55._bundle) == before
    val = data["val"]
    for t, (X, m) in val.items():
        assert np.array_equal(X, plain["val"][t][0]) and np.array_equal(m, plain["val"][t][1])
        al, de = e152.alpha_delta(t)
        xi = (X - al * val.clean) / np.sqrt(de)
        assert abs(xi.mean()) < 0.1 and abs(xi.std() - 1) < 0.05
    k = e93._energy_init(cfg["cells93"], data["tag"], 1, 16, "em")
    exact, dsm = e152._synthetic(data, val, "cpu")(k)
    ex, bay = e93.excess_levels(e152._mean(data, k, "cpu"), val)
    assert exact == pytest.approx(ex.mean(), rel=1e-9) and dsm == pytest.approx(exact + bay.mean(), rel=0.05)


def test_the_other_choice_is_recorded(tmp_path):
    cfg = _cfg(tmp_path)
    for row in (e152.cell_main(cfg, "cpu", _c("main", "laplace", 8, 24, "neural")),
                e152.cell_shapes(cfg, "cpu", _c("shapes", "laplace", 32, 32, "mixture"))):
        assert "_other" not in row and row["excess_dsm_choice"] > 0 and row["checkpoint_dsm"] in LADDER
        assert row["checkpoint_dsm"] != row["checkpoint"] or row["excess_dsm_choice"] == row["excess"]
