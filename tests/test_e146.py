"""E146: the averaging does not change the training, the driver runs end to end, and the reader's gates by exit status."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments")]
frozen = pytest.mark.skipif(not (OUT / "hpc_E128" / "e128.csv").is_file() or not (OUT / "hpc_E121_laplace").is_dir(),
                            reason="needs the frozen outputs (not in the deploy tarball)")


def _same(a: dict, b: dict) -> bool:
    return sorted(a) == sorted(b) and all(np.array_equal(a[s][k].numpy(), b[s][k].numpy()) for s in a for k in a[s])


@pytest.mark.parametrize("arm, hp", [("window", {"radius": 4, "width": 64}), ("transformer", {"d": 32, "heads": 4, "layers": 2})])
def test_network_training_is_unchanged_by_the_average(arm, hp):
    import e146_nets_averaged as d
    from markov_score import nn_torch as nt
    import torch
    A = np.random.default_rng(0).standard_normal((20, 32))
    cfg = nt.TrainConfig(steps=12, batch_size=8, lr=1e-3, checkpoints=(5, 12), t_levels=d.T_SCHEDULE, seed=3)

    def run(train):
        torch.manual_seed(1)
        return train(nt.build(arm, 32, **hp), A, cfg)
    raw = run(nt.train)
    assert _same(raw, run(d.train_net_averaged(0.0)))
    assert not _same(raw, run(d.train_net_averaged(0.999)))


def test_hybrid_training_is_unchanged_by_the_average():
    import e100_calcium_residual as e100
    import e146_nets_averaged as d
    from markov_score import hybrid
    cfg = dict(e100.SETTINGS, hybrid_checkpoints=(0, 5, 12), batch_size=8)
    A, S = np.random.default_rng(0).standard_normal((20, 32)), np.zeros(20)
    hp = cfg["nets"]["bigru"]["hp"]

    def run(train):
        return train(hybrid.build("bigru", 1, **hp), A, S, lambda X, t, s: 0.5 * X, cfg, ("hybrid_bigru", "calcium", 1, 0, 20))
    raw = run(e100.train)
    assert _same(raw, run(d.train_hybrid_averaged(0.0)))
    assert not _same(raw, run(d.train_hybrid_averaged(0.999)))


def test_the_average_is_e80s():
    """Average.update is unet_ddpm.train_dsm's running average: the same ramp, the same arithmetic."""
    import torch
    import e146_nets_averaged as d
    m = torch.nn.Linear(2, 2)
    avg, want = d.Average(m, 0.999), m.weight.detach().clone()
    for step in range(1, 30):
        with torch.no_grad():
            m.weight.add_(0.1)
        avg.update(m, step)
        want = want + (m.weight.detach() - want) * (1 - min(0.999, (1 + step) / (10 + step)))
    assert torch.allclose(avg.copy()["weight"], want, atol=1e-5)


# ------------------------------------------------------------------------------------------------ the reader

def _fixture(tmp: Path) -> Path:
    """The frozen rows of E128, E96, E100, E120 and E121 dressed as E146's outputs: every gate must pass on them."""
    import read_e146 as r
    out = tmp / "outputs"
    out.mkdir()
    for d in ("hpc_E128", "hpc_E96_nets", "hpc_E96_kern_a", "hpc_E96_kern_b", "hpc_E96_ref", "hpc_E100", "hpc_E120_laplace"):
        (out / d).symlink_to(OUT / d)

    def read(name):
        return pd.read_csv(OUT / name, low_memory=False)
    e128, e96 = r.pooled(read("hpc_E128/e128.csv"), "force"), r.pooled(read("hpc_E96_nets/nets.csv"), "dataset")
    old = pd.concat([e128.assign(family="hairpin"), e96.assign(family="calcium")], ignore_index=True)
    old = old[[n in r.SIZES[f] and a in r.NETS[f] for f, n, a in zip(old.family, old.n, old.arm)]]
    nets = pd.concat([old[["family", "key", "n", "seed", "arm", "test", "at_cap"]].assign(lr=lr, val=lr, failed=0, init_hash="i",
                      weights_hash="w") for lr in r.LRS], ignore_index=True)
    ref = pd.concat([d[(d.arm == "lmmse") & (d.level == -1)].assign(family=f, key=lambda x, k=k: x[k], test=lambda x: x.value)
                     for f, k, d in (("hairpin", "force", read("hpc_E128/e128.csv")), ("calcium", "dataset", read("hpc_E96_ref/ref.csv")))])
    e100 = read("hpc_E100/e100.csv")
    hybrid = e100[(e100.family == "calcium") | ((e100.family == "fgn") & (e100.n == 2048))]
    memo, arrays = [], out / "hpc_E146_memo" / "averaged" / "arrays"
    arrays.mkdir(parents=True)
    for name, sub in (("E120_laplace/laplace", "arrays"), ("E120_hairpin/hairpin", "arrays"), ("E121_laplace/laplace_dyn", "arrays_dyn"),
                      ("E121_hairpin_nets/hairpin_dyn", "arrays_dyn")):
        d = read(f"hpc_{name}.csv")
        memo.append(d[(d.arm != "kernel") & ((d.kind != "mem") | d.which.isin(["selected", "last"]))].assign(weights="averaged"))
        for p in (OUT / f"hpc_{name.split('/')[0]}" / sub).glob("*.npz"):
            (arrays / p.name).symlink_to(p)
    memo = pd.concat(memo, ignore_index=True)
    memo = pd.concat([memo, memo[(memo.dataset == "laplace") & (memo.n == 32) & (memo.seed == 0)].assign(weights="raw")])
    small = nets[(nets.seed == 0) & (nets.lr == 1e-3) & (((nets.key == 13.24) & (nets.n == 32)) | ((nets.key == 7) & (nets.n == 16)))]
    for d, files in (("nets", {"nets": nets, "ref": ref[["family", "key", "seed", "test"]]}), ("hybrid", {"hybrid": hybrid}),
                     ("memo", {"memo": memo}), ("check", {"check": small})):
        (out / f"hpc_E146_{d}").mkdir(exist_ok=True)
        for f, x in files.items():
            x.to_csv(out / f"hpc_E146_{d}" / f"{f}.csv", index=False)
    return out


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    return _fixture(tmp_path_factory.mktemp("e146"))


def _fast(monkeypatch):
    import read_e146 as r
    monkeypatch.setattr(r, "memo_rows", lambda folder, cells: pd.DataFrame(
        [dict(ds=ds, n=n, seed=s, arm=a, which=w, check=0.0, sd=1.0, f_mem=0.0, nn_train=0.0, nn_fresh=0.0, ratio_train=1.0,
              ratio_fresh=1.0, pull=1.0) for ds, n, s in cells for a in r.NETS["hairpin"] for w in ("selected", "last")]))
    return r


def test_reader_fails_without_outputs(tmp_path):
    import read_e146 as r
    assert r.main(["--outputs", str(tmp_path)]) == 1


@frozen
def test_reader_passes_on_a_faithful_fixture_and_selects_by_validation(fixture, monkeypatch, capsys):
    r = _fast(monkeypatch)
    assert r.main(["--outputs", str(fixture)]) == 0
    chosen = pd.read_csv(fixture / "E146_read" / "nets.csv")
    assert len(chosen) == 16 * 2 * 8 * 3 + 10 * 2 * 4 * 4 and set(chosen.lr) == {3e-4}      # the fixture's lowest validation loss
    text = capsys.readouterr().out                                   # the old networks give the old verdicts
    assert "forces of 16: 15 -> CONFIRMED" in text and "below every network: 10 -> CONFIRMED" in text


@frozen
def test_the_control_finds_the_pull_of_the_old_mlp():
    import nn_control as nc
    z = np.load(OUT / "hpc_E120_laplace" / "arrays" / "laplace_n32_s0_mlp.npz")
    s = nc.score(z["last_G"], z["last_d1"], nc.cell_data("laplace", 32, 0, r=6))
    assert s["check"] < 1e-5 and s["pull"] < 0.7


@frozen
@pytest.mark.parametrize("csv, defect", [
    ("nets/ref", lambda d: d.assign(test=d.test * (1 + 1e-8))),                                                     # G1
    ("check/check", lambda d: d.assign(init_hash=d.init_hash.where(d.arm != "bigru", "other"))),                    # G2, start
    ("check/check", lambda d: d.assign(test=d.test * (1 + 1e-5))),                                                  # G2, loss
    ("nets/nets", lambda d: d[~((d.seed == 3) & (d.arm == "bigru") & (d.key == 4) & (d.lr == 3e-3))]),              # G3, network
    ("hybrid/hybrid", lambda d: d[~((d.seed == 5) & (d.arm == "hybrid_bigru") & (d.key == 0.8))]),                  # G3, hybrid
    ("memo/memo", lambda d: d[~((d.n == 512) & (d.arm == "mlp") & (d.seed == 1) & (d.which == "last"))]),           # G3, memorization
    ("hybrid/hybrid", lambda d: d.assign(test=d.test.where(d.arm != "base", d.test * (1 + 1e-7)))),                 # G4, base
    ("memo/memo", lambda d: d.assign(test_dsm=d.test_dsm.where(d.weights != "raw", d.test_dsm * 1.001))),           # G4, raw
])
def test_each_planted_defect_fails_its_gate(fixture, monkeypatch, csv, defect):
    r = _fast(monkeypatch)
    p = fixture / f"hpc_E146_{csv}.csv"
    good = p.read_bytes()
    try:
        defect(pd.read_csv(p, low_memory=False)).to_csv(p, index=False)
        assert r.main(["--outputs", str(fixture)]) == 1
    finally:
        p.write_bytes(good)
