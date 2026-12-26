"""The weights a network starts from are reproducible when a seed is given, and every driver from E147 on gives one."""
import re
from pathlib import Path

import pytest
import torch

from markov_score import nn_torch as nt

ROOT = Path(__file__).resolve().parents[1]
HP = {"mlp": {"hidden": (8, 8)}, "window": {"radius": 1, "width": 4}, "tcn": {"channels": 4}, "bigru": {"hidden": 4},
      "transformer": {"d": 8, "heads": 2, "layers": 1}, "unet": {"channels": 4}}


def flat(m):
    return torch.cat([p.detach().ravel() for p in m.parameters()])


@pytest.mark.parametrize("arch", sorted(HP))
def test_a_seed_fixes_the_start_and_leaves_the_global_state_alone(arch):
    torch.manual_seed(1)
    before = torch.random.get_rng_state()
    a = nt.build(arch, 8, init_seed=7, **HP[arch])
    assert torch.equal(before, torch.random.get_rng_state())
    torch.manual_seed(2)
    assert torch.equal(flat(a), flat(nt.build(arch, 8, init_seed=7, **HP[arch])))
    assert not torch.equal(flat(a), flat(nt.build(arch, 8, init_seed=8, **HP[arch])))


def test_without_a_seed_it_draws_from_the_global_state_as_before():
    torch.manual_seed(3)
    a = nt.build("mlp", 8, **HP["mlp"])
    torch.manual_seed(3)
    assert torch.equal(flat(a), flat(nt.MLP(8, **HP["mlp"])))


def test_every_new_driver_seeds_its_networks():
    bad = []
    for f in sorted((ROOT / "experiments").glob("e*.py")):
        m = re.match(r"e(\d+)", f.name)
        if not m or int(m.group(1)) < 147:
            continue
        src = f.read_text()
        for k in re.finditer(r"nt\.build\(", src):
            before = src[max(0, k.start() - 400): k.start()]
            call = src[k.start(): k.start() + 200]
            if "init_seed=" not in call and "manual_seed(" not in before:
                bad.append(f"{f.name}: {call.splitlines()[0]}")
    assert not bad, bad
