"""A stack of networks trains exactly as the same networks one by one (same draws, same recipe)."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from markov_score import nn_torch as nt  # noqa: E402
from markov_score import stacked_nets as sn  # noqa: E402

LEVELS = (0.05, 0.3, 1.0)
ARCHS = {"transformer": {"d": 16, "heads": 2, "layers": 1}, "window": {"radius": 2, "width": 16}, "mlp": {"hidden": [16, 16]}}


def _setup(arch, m=3, L=8):
    rng = np.random.default_rng(0)
    data = [rng.standard_normal((20, L)), 2.0 * rng.standard_normal((7, L))]
    models = []
    for i in range(m):
        torch.manual_seed(i)
        models.append(nt.build(arch, L, **ARCHS[arch]))
    return data, [0, 1, 0], [3e-3, 1e-3, 3e-4], models


@pytest.mark.parametrize("arch", list(ARCHS))
def test_stack_equals_one_by_one(arch):
    data, index, lrs, models = _setup(arch)
    cfg = sn.StackConfig(steps=30, checkpoints=(10, 30), batch_size=8, warmup=5, seed=3, dtype=torch.float64)
    stacked = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg)
    batches = sn.Batches(data, index, LEVELS, cfg)
    draws = [batches.draw() for _ in range(cfg.steps)]
    for m, model in enumerate(copy.deepcopy(models)):
        model = model.double()
        ema = copy.deepcopy(model)
        opt = torch.optim.Adam(model.parameters(), lr=lrs[m])
        for step, (x, t, z) in enumerate(draws, 1):
            loss = ((model(x[m], t[m]) - z[m]) ** 2).mean()
            for g in opt.param_groups:
                g["lr"] = lrs[m] * min(1.0, step / cfg.warmup)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            keep = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.lerp_(p, 1.0 - keep)
        got = sn.member(stacked[30], m, copy.deepcopy(models[0]).double())
        for (name, a), b in zip(got.named_parameters(), ema.parameters()):
            assert torch.allclose(a, b, atol=1e-9, rtol=1e-9), (arch, m, name)


def test_batches_stay_in_each_data_set_and_noise_is_consistent():
    data = [np.full((5, 4), 1.0), np.full((2, 4), 2.0)]
    cfg = sn.StackConfig(steps=1, checkpoints=(1,), batch_size=64, seed=0)
    x, t, z = sn.Batches(data, [0, 1, 1], LEVELS, cfg).draw()
    a = (x - torch.sqrt(1.0 - torch.exp(-2.0 * t))[..., None] * z) / torch.exp(-t)[..., None]
    assert torch.allclose(a[0], torch.ones(64, 4), atol=1e-4)            # never a padded row of zeros
    assert torch.allclose(a[1:], torch.full((2, 64, 4), 2.0), atol=1e-4)
    assert set(np.round(t.unique().tolist(), 4)) <= set(LEVELS)


def test_checkpoints_do_not_change_the_run_and_lengths_are_checked():
    data, index, lrs, models = _setup("mlp")
    a = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, sn.StackConfig(steps=12, checkpoints=(12,), batch_size=4))
    b = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, sn.StackConfig(steps=12, checkpoints=(3, 12), batch_size=4))
    assert set(b) == {3, 12}
    assert all(torch.equal(a[12][k], b[12][k]) for k in a[12])
    with pytest.raises(ValueError):
        sn.train_stack(models, data, [0], lrs, LEVELS, sn.StackConfig(steps=1, checkpoints=(1,)))


def test_the_written_out_gru_is_nn_gru():
    torch.manual_seed(0)
    models = [nt.build("bigru", 8, hidden=6).double() for _ in range(2)]
    x, t = torch.randn(2, 5, 8, dtype=torch.float64), torch.rand(2, 5, dtype=torch.float64) + 0.1
    params, buffers = torch.func.stack_module_state(models)
    out = sn.stacked_forward(models[0])({**params, **buffers}, x, t)
    for m in range(2):
        assert torch.allclose(out[m], models[m](x[m], t[m]), atol=1e-12)


def test_continuous_levels_and_the_callback():
    data, index, lrs, models = _setup("window")
    cfg = sn.StackConfig(steps=6, checkpoints=(3, 6), batch_size=400, t_range=(0.005, 3.0))
    _, t, _ = sn.Batches(data, index, LEVELS, cfg).draw()
    assert 0.005 <= float(t.min()) < 0.01 and 2.0 < float(t.max()) <= 3.0
    seen = {}
    out = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg,
                         on_checkpoint=lambda s, state: seen.update({s: {k: v.clone() for k, v in state.items()}}))
    kept = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg)
    assert out == {} and set(seen) == {3, 6}
    assert all(torch.equal(seen[6][k], v) for k, v in kept[6].items())


@pytest.mark.parametrize("arch,hp", [("tcn", {"channels": 8, "dilations": [1, 2]}), ("unet", {"channels": 4}), ("bigru", {"hidden": 6})])
def test_the_other_architectures_train_in_a_stack(arch, hp):
    data, index, lrs, _ = _setup("mlp")
    models = [nt.build(arch, 8, **hp) for _ in range(3)]
    out = sn.train_stack(models, data, index, lrs, LEVELS, sn.StackConfig(steps=3, checkpoints=(3,), batch_size=4))
    model = sn.member(out[3], 1, nt.build(arch, 8, **hp))
    assert torch.isfinite(model(torch.zeros(2, 8), torch.ones(2))).all()


def test_an_interrupted_run_continues_bit_for_bit():
    class Snap:
        held, calls, stop = None, 0, True

        def load(self):
            return self.held

        def due(self):
            self.calls += 1
            return self.calls == 7

        def save(self, d):
            self.held = d
            if self.stop:
                raise KeyboardInterrupt

    data, index, lrs, models = _setup("mlp")
    cfg = sn.StackConfig(steps=20, checkpoints=(5, 20), batch_size=4)
    whole = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg)
    snap = Snap()
    with pytest.raises(KeyboardInterrupt):
        sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg, snapshot=snap)
    assert snap.held["step"] == 7
    again = sn.train_stack(copy.deepcopy(models), data, index, lrs, LEVELS, cfg, snapshot=snap)
    assert set(again) == {5, 20} and all(torch.equal(whole[c][k], again[c][k]) for c in (5, 20) for k in whole[c])
