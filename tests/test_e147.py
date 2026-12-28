"""E147's driver: the cells of the paper, the loss of a stack, the choice on validation, and the data of the sources."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e147_paper_nets as e147  # noqa: E402
from markov_score import nn_torch as nt  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402


def test_the_cells_cover_the_registered_grid_once():
    n = {f: len(e147.cells_of(e147.SETTINGS, f)) for f in e147.FAMILIES}
    assert n == {"synth": 104, "laplace03": 32, "fgn": 88, "hairpin": 40, "calcium": 240, "alanine": 40, "long_synth": 32,
                 "long_hairpin": 16, "long_calcium": 80, "gen_synth": 32, "gen_hairpin": 16, "gen_calcium": 8, "gen_alanine": 8}
    stacks = e147.stacks_of(e147.SETTINGS)
    assert len({s[0] for s in stacks}) == len(stacks)
    for fam in e147.FAMILIES:
        per = [(s[1], s[2], c) for s in stacks if s[3][0][0] == fam for c in s[3]]
        assert len(per) == len(set(per)) == n[fam] * 3 * len(e147.ARCHS[fam])
    assert all(len({e147.cap_of(e147.SETTINGS, s[1], c[3]) for c in s[3]}) == 1 for s in stacks)


def _with_e87(code: str) -> str:
    """Run code that needs E87's driver in its own process: importing it (through E61) replaces functions of E57."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    head = f"import sys, json; sys.path[:0] = [{str(root / 'experiments')!r}, {str(root / 'src')!r}]; import e87_net_losses as e87; "
    return subprocess.run([sys.executable, "-c", head + code], check=True, capture_output=True, text=True).stdout


def test_the_middle_size_is_the_papers():
    import json

    import e93_alpha_scaling as e93
    for arch, (hp, _) in json.loads(_with_e87("print(json.dumps(e87.WINNERS))")).items():
        assert e147.SIZES[arch]["M"] == hp
    for arch, conf in e93.NETS.items():
        assert e147.SIZES[arch]["M"] == conf["hp"]


def test_the_loss_of_a_stack_ignores_padding_and_equals_one_network_at_a_time():
    rng = np.random.default_rng(0)
    L, T = 8, len(e147.T_SCHEDULE)
    X = [rng.standard_normal((T, n, L)).astype(np.float32) for n in (11, 7)]
    Z = [rng.standard_normal((T, n, L)).astype(np.float32) for n in (11, 7)]
    models = [e147.build("mlp", "S", L, 1, s) for s in range(3)]
    params, buffers = torch.func.stack_module_state(models)
    which = [0, 1, 1]
    got = e147.Evaluator(models[0], X, Z, which, 4 * 3 * L, "cpu")({**params, **buffers})
    for m, model in enumerate(models):
        for i, t in enumerate(e147.T_SCHEDULE):
            with torch.no_grad():
                out = model(torch.as_tensor(X[which[m]][i]), torch.full((X[which[m]].shape[1],), float(t))).numpy()
            assert got[m, i] == pytest.approx(((out - Z[which[m]][i]) ** 2).mean(), rel=1e-5)


def test_known_targets_give_the_excess_dsm_loss():
    """mean (eps_hat - Z)^2 with Z the exact noise prediction is E93's excess loss."""
    import e93_alpha_scaling as e93
    rng = np.random.default_rng(1)
    bundle = {t: (rng.standard_normal((5, 8)), rng.standard_normal((5, 8))) for t in e147.T_SCHEDULE}
    X, Z = e147._known(bundle)
    guess = lambda x, t: 0.3 * x  # noqa: E731
    ex, bay = e93.excess_levels(guess, bundle)
    mine = []
    for i, t in enumerate(e147.T_SCHEDULE):
        al, de = alpha_delta(t)
        mine.append((((X[i] - al * guess(X[i], t)) / np.sqrt(de) - Z[i]) ** 2).mean())
    assert np.allclose(mine, ex, rtol=1e-12)
    assert e147._bayes(Z) == pytest.approx(bay.mean(), rel=1e-12)


def test_a_stack_end_to_end(tmp_path):
    cfg = {**e147.SETTINGS, **e147.QUICK, "families": ("synth",), "max_keys": 1, "sizes": ("S",)}
    e147.part_prep(cfg, tmp_path, 1)
    e147.part_train(cfg, tmp_path, 1)
    e147.part_rescore(cfg, tmp_path, 1)
    import pandas as pd
    rows = pd.concat([pd.read_csv(f) for f in sorted((tmp_path / "stacks").glob("*.csv"))])
    assert len(rows) == 2 * 2 * 3 and rows.init_hash.nunique() == len(rows) and np.isfinite(rows.test).all()
    chosen = rows[rows.chosen_lr == 1]
    assert (chosen.val.values == rows.groupby(["arm", "seed"]).val.min().reindex(list(zip(chosen.arm, chosen.seed))).values).all()
    re = pd.read_csv(tmp_path / "rescore.csv").merge(chosen, on=["family", "key", "seed", "n", "arm", "size"])
    assert len(re) == 6 and np.allclose(re.test_x, re.test_y, rtol=1e-4)
    for r in rows.itertuples():
        curve = {int(a): float(b) for a, b in (x.split(":") for x in r.val_curve.split(";"))}
        assert min(curve, key=curve.get) == r.checkpoint and r.at_cap == int(r.checkpoint == max(curve))
    assert not list((tmp_path / "locks").iterdir())
    before = {f.name: f.stat().st_mtime for f in (tmp_path / "stacks").iterdir()}
    e147.part_train(cfg, tmp_path, 1)                                      # finished stacks are not trained again
    assert before == {f.name: f.stat().st_mtime for f in (tmp_path / "stacks").iterdir()}


def test_a_stack_is_claimed_once_and_an_old_lock_expires(tmp_path):
    import os
    f = tmp_path / "a.lock"
    assert e147._claim(f, 1.0) and not e147._claim(f, 1.0)
    os.utime(f, (0, 0))
    assert e147._claim(f, 1.0)


def test_training_sequences_are_the_sources():
    import e93_alpha_scaling as e93
    import e109_generation_paper as e109
    c = dict(e109.SETTINGS["e93"], n_val=2, n_test=2, grid_size=101)
    for ds in ("laplace", "field"):
        assert np.array_equal(e147.load_train(e147.SETTINGS, ("synth", ds, 3, 32)), e93.make_data(c, ds, 32, 3, 32)["A"])
    first = _with_e87("print(repr(e87.data({**e87.SETTINGS, 'n_val': 2, 'n_test': 2, 'grid_size': 101}, 1, 32)[2].ravel().tolist()))")
    assert e147.load_train(e147.SETTINGS, ("laplace03", "laplace", 1, 32)).ravel().tolist() == eval(first)
    assert nt.build("mlp", 32, **e147.SIZES["mlp"]["M"]) is not None


def test_a_stack_that_was_interrupted_gives_the_same_networks(tmp_path, monkeypatch):
    cfg = {**e147.SETTINGS, **e147.QUICK, "families": ("synth",), "max_keys": 1, "max_seed": 1, "ladder": (4, 8, 16)}
    e147.part_prep(cfg, tmp_path, 1)
    name, arch, size, cells = e147.stacks_of(cfg)[0]
    rows, pack = e147.run_stack(cfg, tmp_path, name, arch, size, cells, "cpu")

    class Stop(Exception):
        pass
    save = e147.Snapshot.save

    def save_and_stop(self, held):
        save(self, held)
        raise Stop
    monkeypatch.setattr(e147.Snapshot, "due", lambda self: True)
    monkeypatch.setattr(e147.Snapshot, "save", save_and_stop)
    for _ in range(9):                                                      # one step per attempt
        with pytest.raises(Stop):
            e147.run_stack(cfg, tmp_path, name, arch, size, cells, "cpu")
    monkeypatch.setattr(e147.Snapshot, "due", lambda self: False)
    rows2, pack2 = e147.run_stack(cfg, tmp_path, name, arch, size, cells, "cpu")
    assert [(r["test"], r["val"], r["checkpoint"], r["val_curve"]) for r in rows] == [
        (r["test"], r["val"], r["checkpoint"], r["val_curve"]) for r in rows2]
    assert all(torch.equal(pack["state"][k], pack2["state"][k]) for k in pack["state"])


def test_a_failed_stack_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    """One stack that raises is reported and left without lock or rows; the worker finishes the rest, then exits non-zero."""
    import pytest
    cfg = dict(e147.SETTINGS, device="cpu", compile=False)
    todo = [("a", "mlp", "S", [0]), ("bad", "mlp", "S", [0]), ("c", "mlp", "S", [0])]

    def fake(cfg, out, name, arch, size, cells, device):
        if name == "bad":
            raise RuntimeError("boom")
        return [dict(at_cap=0, chosen_lr=1, stack_wall=1.0)], {}
    monkeypatch.setattr(e147, "stacks_of", lambda cfg: todo)
    monkeypatch.setattr(e147, "run_stack", fake)
    with pytest.raises(SystemExit, match="1 stacks failed"):
        e147._train_loop(cfg, str(tmp_path))
    assert sorted(p.stem for p in (tmp_path / "stacks").glob("*.csv")) == ["a", "c"]
    assert not list((tmp_path / "locks").glob("*.lock"))
    assert "FAILED bad" in capsys.readouterr().out


def test_an_extension_trains_only_its_points_for_longer(tmp_path):
    """The budget rule: listed points only, factor times the steps, the same starting weights, a name of their own."""
    import json
    cfg = {**e147.SETTINGS, **e147.QUICK, "families": ("synth",), "max_keys": 1, "max_seed": 1, "cap": 8}
    e147.part_prep(cfg, tmp_path, 1)
    e147.part_train(cfg, tmp_path, 1)
    f = tmp_path / "ext.json"
    f.write_text(json.dumps({"factor": 2, "points": [["synth", "laplace", 32, "mlp", "S"]]}))
    ext = {**cfg, "extend": str(f), "cap": 16}
    assert [(s[0], s[3]) for s in e147.stacks_of(ext)] == [("synth__mlp__S__c16__0__x2", [("synth", "laplace", 0, 32)])]
    assert e147.ladder_of(ext, 16) == (4, 8, 11, 16)
    rows, _ = e147.run_stack(ext, tmp_path, *e147.stacks_of(ext)[0], "cpu")
    import pandas as pd
    first = pd.read_csv(next((tmp_path / "stacks").glob("synth__mlp__S__c8*.csv")))
    assert [r["init_hash"] for r in rows] == list(first.init_hash)
    assert all(int(r["val_curve"].split(";")[-1].split(":")[0]) == 16 for r in rows)
    f.write_text(json.dumps({"factor": 2, "points": [["synth", "laplace", 33, "mlp", "S"]]}))
    with pytest.raises(SystemExit, match="not in the grid"):
        e147.stacks_of(ext)


def test_an_extension_of_the_full_grid_continues_the_ladder(tmp_path):
    import json
    f = tmp_path / "ext.json"
    f.write_text(json.dumps({"factor": 4, "points": [["synth", "laplace", 32768, "mlp", "L"], ["synth", "field", 128, "mlp", "L"]]}))
    cfg = {**e147.SETTINGS, "extend": str(f)}
    assert [(s[0], len(s[3])) for s in e147.stacks_of(cfg)] == [("synth__mlp__L__c262144__0__x4", 8), ("synth__mlp__L__c2097152__0__x4", 8)]
    assert e147.ladder_of(cfg, 2097152)[-5:] == (524288, 741455, 1048576, 1482910, 2097152)
    assert e147.ladder_of(e147.SETTINGS, 2097152) == e147.LADDER


def test_the_submitted_extension_is_found_from_any_folder(monkeypatch, tmp_path):
    """The jobs start in experiments/, not in the project folder: on 28 December E147x failed there at once."""
    text = (Path(e147.__file__).resolve().parents[1] / "hpc" / "icml_submit.sh").read_text()
    path = re.search(r"e147x-train\).*?extend='([^']+)'", text).group(1)
    monkeypatch.chdir(tmp_path)
    cfg = {**e147.SETTINGS, "extend": path}
    factor, points = e147.extension_of(cfg)
    stacks = e147.stacks_of(cfg)
    assert factor == 4 and len(points) == 33
    assert {(c[0], str(c[1]), c[3], a, s) for _, a, s, cells in stacks for c in cells} == points


def test_e156_adds_three_networks_on_the_two_chains():
    """Its points come from architectures that E147 did not train there; without its file E147's grid is unchanged."""
    cfg = {**e147.SETTINGS, "extend": "experiments/e156_points.json"}
    stacks = e147.stacks_of(cfg)
    assert {a for _, a, _, _ in stacks} == {"bigru", "tcn", "unet"} and len({s[0] for s in stacks}) == len(stacks)
    cells = [(a, z, *c) for _, a, z, cs in stacks for c in cs]
    assert len(cells) == len(set(cells)) == 9 * (12 * 8 + 8) and {c[2] for c in cells} == {"synth"}
    assert e147.cap_of(cfg, "bigru", 32768) == 1048576 and e147.ladder_of(cfg, 1048576)[-1] == 1048576
    assert e147.archs_of(e147.SETTINGS, "synth") == e147.THREE
    text = (Path(e147.__file__).resolve().parents[1] / "hpc" / "icml_submit.sh").read_text()
    assert len(re.findall(r"e156-(?:train|end)\).*?extend='experiments/e156_points.json'", text)) == 2
