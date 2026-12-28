"""E147's reader: the choice on validation, the sequence ratio, the gates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments")]
import read_e147 as r  # noqa: E402


def _nets(**extra):
    rows = [dict(family="synth", key="laplace", seed=0, n=32, arm="mlp", size=s, lr=lr, val=v, test=t, at_cap=0, chosen_lr=c,
                 init_hash=f"{s}{lr}", **extra)
            for s, lr, v, t, c in (("S", 1e-3, 3.0, 0.1, 1), ("S", 3e-4, 4.0, 0.2, 0), ("M", 1e-3, 1.0, 5.0, 1), ("M", 3e-4, 2.0, 0.3, 0))]
    return pd.DataFrame(rows)


def test_the_choice_uses_validation_only():
    best = r.choose(_nets())
    assert len(best) == 1 and best.iloc[0]["size"] == "M" and best.iloc[0].test == 5.0       # the lowest test loss is not taken


def test_sequence_ratio():
    curve = pd.Series({32: 1.0, 128: 0.25, 512: 0.0625})
    assert r.ratio_at(0.25, curve, 32) == (pytest.approx(4.0), True)
    assert r.ratio_at(0.5, curve, 32) == (pytest.approx(2.0), True)
    assert r.ratio_at(2.0, curve, 32) == (pytest.approx(1.0), True)
    assert r.ratio_at(1e-3, curve, 32) == (r.N_MAX / 32, False)


def test_g1_fails_on_other_data_and_on_a_missing_value():
    ref = pd.DataFrame([dict(kind="eval", family="synth", key="laplace", seed=0, ref="bayes", value=0.3),
                        dict(kind="eval", family="long_hairpin", key="13.24", seed=0, ref="none", value=np.nan)])
    old = pd.DataFrame([dict(family="synth", key="laplace", seed=0, old=0.3)])
    assert r.gate_g1(ref, old)[0]
    assert not r.gate_g1(ref, old.assign(old=0.3001))[0]
    assert not r.gate_g1(ref, old.assign(seed=1))[0]


def test_g1_accepts_the_known_change_of_formula_and_nothing_else():
    """laplace03: E87 stored the measured loss of the exact denoiser, E147 the formula 1 - mean Z^2 on the same sequences."""
    ref = pd.DataFrame([dict(kind="eval", family="laplace03", key="laplace", seed=0, ref="bayes", value=0.2743)])
    old = pd.DataFrame([dict(family="laplace03", key="laplace", seed=0, old=0.2724)])
    both = pd.DataFrame([dict(seed=0, measured=0.2724, formula=0.2743)])
    assert not r.gate_g1(ref, old)[0]
    assert r.gate_g1(ref, r.same_formula(old, both))[0]
    assert not r.gate_g1(ref, r.same_formula(old.assign(old=0.2725), both))[0]             # other sequences: still a failure
    assert not r.gate_g1(ref.assign(value=0.2744), r.same_formula(old, both))[0]


def test_hurst_labels_survive_a_round_trip_through_csv(tmp_path):
    """A csv of fgn rows alone turns the key 0.30 into the number 0.3."""
    d = pd.DataFrame(dict(family=["fgn", "fgn", "hairpin", "calcium"], key=["0.30", "0.35", "13.24", "7"], test=1.0))
    d[d.family == "fgn"].to_csv(tmp_path / "a.csv", index=False)
    back = pd.concat([pd.read_csv(tmp_path / "a.csv").assign(key=lambda t: t.key.astype(str)), d[d.family != "fgn"]])
    assert back.key.tolist() == ["0.3", "0.35", "13.24", "7"]
    assert r.labels(back).key.tolist() == ["0.30", "0.35", "13.24", "7"]


def test_g2_needs_every_chosen_network():
    nets = _nets()
    re = nets[nets.chosen_lr == 1][["family", "key", "seed", "n", "arm", "size", "test"]]
    assert r.gate_g2(nets, re)[0]
    assert not r.gate_g2(nets, re.iloc[:1])[0]
    assert not r.gate_g2(nets, re.assign(test=re.test * 1.01))[0]


def test_g3_wants_the_registered_grid():
    ok, text = r.gate_g3(_nets())
    assert not ok and "/22392" in text


def test_g5_lists_points_on_the_last_checkpoint():
    d = pd.concat([_nets().assign(seed=s, at_cap=int(s < 3)) for s in range(8)])
    assert len(r.g5(r.choose(d))) == 1
    assert len(r.g5(r.choose(d.assign(at_cap=0)))) == 0


def test_the_longer_runs_join_the_choice():
    nets = pd.DataFrame(dict(family="synth", key="laplace", seed=[0, 0, 1], n=32768, arm="mlp", size=["M", "L", "M"], lr=1e-3,
                             val=[0.5, 0.6, 0.5], test=[1.0, 2.0, 1.0], at_cap=1))
    longer = nets.iloc[[0]].assign(val=0.4, test=0.7, at_cap=0)
    both = r.pool(nets, longer)
    best = r.choose(both)
    assert best.set_index("seed").test.to_dict() == {0: 0.7, 1: 1.0}
    assert both.at_cap.tolist() == [0, 1, 0, 0]                     # size L was not trained longer


def test_g4_compares_the_paper_size_with_the_cpu_runs():
    seeds = range(8)
    paper = pd.DataFrame([dict(family=f, key=k, n=n, arm="mlp", seed=s, test=1.0 + 0.01 * s) for s in seeds
                          for f, k, n in (("fgn", "0.45", 2048), ("hairpin", "13.24", 32), ("calcium", "7", 16))])
    e145 = pd.DataFrame([dict(family="fgn:0.45", n_chains=2048, arm="mlp", seed=s, excess=1.01 + 0.01 * s) for s in seeds])
    e146 = pd.DataFrame([dict(family=f, key=k, n=n, arm="mlp", seed=s, test=v + 0.01 * s) for s in seeds
                         for f, k, n, v in (("hairpin", 13.24, 32, 1.0), ("hairpin", 12.35, 32, 9.0), ("calcium", 7.0, 16, 1.0))])
    ok, text, off = r.gate_g4(paper, e145, e146)
    assert ok and text.startswith("3/3") and off.empty
    ok, text, off = r.gate_g4(paper, e145, e146.assign(test=e146.test * 1.2))
    assert not ok and text.startswith("1/3") and len(off) == 2


def _refit_tree(tmp_path, drop=False):
    """One paper cell per family that E152 or E153 refits, and the refitted fits."""
    old = pd.DataFrame([dict(family=f, key=k, seed=0, n=32, arm="kernel", test=9.0)
                        for f, k in (("synth", "laplace"), ("long_synth", "laplace"), ("hairpin", "13.24"), ("calcium", "7"), ("alanine", "alanine"),
                                     ("fgn", "0.50"))])
    base = dict(seed=0, n=32, arm="neural", failed=0)
    (tmp_path / "hpc_E152").mkdir()
    main = [dict(base, dataset="laplace", d=32, excess=1.0, excess_dsm_choice=1.5), dict(base, dataset="laplace", d=128, excess=2.0, excess_dsm_choice=2.5),
            dict(base, dataset="laplace", d=32, excess=7.0, excess_dsm_choice=7.0, arm="mixture")]
    pd.DataFrame(main[:1] if drop else main).to_csv(tmp_path / "hpc_E152/main.csv", index=False)
    pd.DataFrame([dict(base, dataset="hairpin", d=32, dsm=3.0)]).to_csv(tmp_path / "hpc_E152/hairpin.csv", index=False)
    pd.DataFrame([dict(base, dataset=7, d=32, dsm=4.0)]).to_csv(tmp_path / "hpc_E152/calcium.csv", index=False)
    (tmp_path / "E153_read").mkdir()
    pd.DataFrame([dict(seed=0, n=32, dsm_32=5.0)]).to_csv(tmp_path / "E153_read/chosen.csv", index=False)
    return old


def test_refitted_kernels_replace_the_papers_cell_by_cell(tmp_path):
    new = r.refitted(_refit_tree(tmp_path), tmp_path).set_index("family").test
    assert new.to_dict() == {"synth": 1.0, "long_synth": 2.0, "hairpin": 3.0, "calcium": 4.0, "alanine": 5.0, "fgn": 9.0}
    plain = r.refitted(_refit_tree(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None), tmp_path / "b", dsm_choice=True).set_index("family").test
    assert plain["synth"] == 1.5 and plain["long_synth"] == 2.5 and plain["hairpin"] == 3.0             # recordings have one rule only


def test_refitted_kernels_must_cover_every_cell(tmp_path):
    with pytest.raises(SystemExit, match="long_synth"):
        r.refitted(_refit_tree(tmp_path, drop=True), tmp_path)
