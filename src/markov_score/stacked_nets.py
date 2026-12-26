"""Train many small networks at once on one device (E147).

The paper's networks have 20,000 to 40,000 parameters: alone, each leaves a GPU idle. Here M networks of one architecture
are stacked along a leading axis and trained together, each on its own data, with its own initial weights and learning
rate. The recipe is `unet_ddpm.train_dsm`'s, applied to every network separately: Adam, a linear warm-up, gradients
clipped to norm 1 per network, and a running average of the weights, which is what is kept.
`tests/test_stacked_nets.py` checks a stack against networks trained one by one on the same draws.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap


@dataclass(frozen=True)
class StackConfig:
    steps: int
    checkpoints: tuple
    batch_size: int = 128
    warmup: int = 1000
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    seed: int = 0
    device: str = "cpu"
    t_range: tuple | None = None            # (t_min, t_max): continuous levels, uniform in log t; None = the given levels
    compile: bool = False
    dtype: torch.dtype = torch.float32


class Batches:
    """The training batches: for every network, sequences of its own data set drawn with replacement, a noise level and
    fresh noise. All draws come from one generator on the device."""

    def __init__(self, data, data_index, t_levels, cfg: StackConfig):
        self.dev = torch.device(cfg.device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(cfg.seed))
        site = data[0].shape[1:]
        n_max = max(len(a) for a in data)
        pad = np.zeros((len(data), n_max, *site))
        for i, a in enumerate(data):
            pad[i, :len(a)] = a
        self.data = torch.as_tensor(pad, dtype=cfg.dtype).to(self.dev)
        self.dtype = cfg.dtype
        self.which = torch.as_tensor(np.asarray(data_index), device=self.dev)[:, None]
        self.sizes = torch.as_tensor([len(a) for a in data], device=self.dev)[self.which]
        self.levels = torch.as_tensor(tuple(t_levels), dtype=cfg.dtype, device=self.dev)
        self.t_range = None if cfg.t_range is None else tuple(np.log(np.asarray(cfg.t_range, float)))
        self.shape = (len(data_index), cfg.batch_size)
        self.site = tuple(site)

    def draw(self):
        g, dev, shape = self.gen, self.dev, self.shape
        idx = (torch.rand(shape, generator=g, device=dev, dtype=torch.float32) * self.sizes).long()
        a = self.data[self.which, torch.minimum(idx, self.sizes - 1)]
        if self.t_range is None:
            t = self.levels[torch.randint(0, len(self.levels), shape, generator=g, device=dev)]
        else:
            lo, hi = self.t_range
            t = torch.exp(lo + (hi - lo) * torch.rand(shape, generator=g, device=dev, dtype=self.dtype))
        z = torch.randn((*shape, *self.site), generator=g, device=dev, dtype=self.dtype)
        b = t.view(*shape, *([1] * len(self.site)))
        return torch.exp(-b) * a + torch.sqrt(1.0 - torch.exp(-2.0 * b)) * z, t, z


class LoopGRU(nn.Module):
    """nn.GRU's bidirectional single layer written out, with the same parameter names: vmap has no rule for the fused one.
    Both directions advance in one loop, the reverse one on the flipped sequence."""

    def __init__(self, gru: nn.GRU):
        super().__init__()
        if not (gru.bidirectional and gru.batch_first and gru.num_layers == 1 and gru.bias):
            raise ValueError("only nn.GRU(batch_first=True, bidirectional=True) with one layer")
        self.hidden = gru.hidden_size
        for name, p in gru.named_parameters():
            self.register_parameter(name, p)

    def forward(self, x):
        pair = lambda name: torch.stack([getattr(self, name), getattr(self, name + "_reverse")])  # noqa: E731
        w_ih, w_hh = pair("weight_ih_l0"), pair("weight_hh_l0").transpose(1, 2)                   # (2, 3h, in), (2, h, 3h)
        b_ih, b_hh = pair("bias_ih_l0")[:, None], pair("bias_hh_l0")[:, None]
        seq = torch.stack([x, x.flip(1)])                                                         # (2, B, L, in)
        r_x, z_x, n_x = (seq @ w_ih.transpose(1, 2)[:, None] + b_ih[:, None]).chunk(3, dim=-1)
        h, out = torch.zeros_like(r_x[:, :, 0]), []
        for i in range(x.shape[1]):
            r_h, z_h, n_h = (h @ w_hh + b_hh).chunk(3, dim=-1)
            z = torch.sigmoid(z_x[:, :, i] + z_h)
            h = (1.0 - z) * torch.tanh(n_x[:, :, i] + torch.sigmoid(r_x[:, :, i] + r_h) * n_h) + z * h
            out.append(h)
        out = torch.stack(out, 2)                                                                 # (2, B, L, h)
        return torch.cat([out[0], out[1].flip(1)], dim=-1), None


def _skeleton(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model)
    for name, child in list(model.named_children()):
        if isinstance(child, nn.GRU):
            setattr(model, name, LoopGRU(child))
    return model.to("meta")


def stacked_forward(model: nn.Module):
    """f(state, x, t): network m of the stacked `state` (parameters and buffers) on x[m], t[m]."""
    skeleton = _skeleton(model)
    return vmap(lambda state, x, t: functional_call(skeleton, state, (x, t)))


def train_stack(models, data, data_index, lrs, t_levels, cfg: StackConfig, clock: dict | None = None,
                on_checkpoint=None, snapshot=None) -> dict:
    """Train `models` (one architecture) together; network m sees data[data_index[m]] at learning rate lrs[m].

    Returns {step: state} at cfg.checkpoints, the state being the averaged weights stacked along axis 0, on the CPU;
    `member(state, m, model)` loads network m. With `on_checkpoint(step, state)` the state (parameters and buffers, on
    the device) is handed over instead and nothing is returned. `snapshot`, an object with `load() -> dict | None`,
    `due() -> bool` and `save(dict)`, lets an interrupted run continue: on the CPU the result is bit for bit the same."""
    dev = torch.device(cfg.device)
    if not len(models) == len(data_index) == len(lrs):
        raise ValueError("one data set index and one learning rate per network")
    params, buffers = stack_module_state([m.to("cpu") for m in models])
    names = list(params)
    theta = [params[k].detach().to(dev, cfg.dtype).clone().requires_grad_() for k in names]
    buffers = {k: v.to(dev, cfg.dtype) if v.is_floating_point() else v.to(dev) for k, v in buffers.items()}
    forward = stacked_forward(models[0])

    def loss_fn(theta, x, t, z):
        return ((forward({**dict(zip(names, theta)), **buffers}, x, t) - z) ** 2).flatten(1).mean(1)

    if cfg.compile:
        import torch._inductor.config as inductor
        inductor.compile_threads = 1                # compile in this process: its helper processes crash when several workers share a node
        torch._dynamo.reset()                       # a second stack of another size otherwise recompiles as dynamic and fails
    fwd = torch.compile(loss_fn, dynamic=False) if cfg.compile else loss_fn
    batches = Batches(data, data_index, t_levels, cfg)
    ema = [p.detach().clone() for p in theta]
    m1, m2 = [torch.zeros_like(p) for p in theta], [torch.zeros_like(p) for p in theta]
    lr = torch.as_tensor(np.asarray(lrs), dtype=cfg.dtype).to(dev)
    lr_of = [lr.view(-1, *([1] * (p.dim() - 1))) for p in theta]
    b1, b2 = cfg.betas
    wanted, saved, t0 = set(int(c) for c in cfg.checkpoints), {}, time.time()
    first = 1
    held = snapshot.load() if snapshot is not None else None
    if held is not None:
        with torch.no_grad():
            for mine, old in zip((theta, ema, m1, m2), held["tensors"]):
                for a, b in zip(mine, old):
                    a.copy_(b.to(dev))
        batches.gen.set_state(held["generator"])
        first, saved = held["step"] + 1, held["saved"]
    for step in range(first, cfg.steps + 1):
        loss = fwd(theta, *batches.draw())
        grads = torch.autograd.grad(loss.sum(), theta)
        with torch.no_grad():
            if cfg.grad_clip:
                norm = torch.sqrt(sum((g.flatten(1) ** 2).sum(1) for g in grads))
                scale = torch.clamp(cfg.grad_clip / (norm + 1e-6), max=1.0)
                grads = [g * scale.view(-1, *([1] * (g.dim() - 1))) for g in grads]
            torch._foreach_lerp_(m1, list(grads), 1.0 - b1)
            torch._foreach_mul_(m2, b2)
            torch._foreach_addcmul_(m2, list(grads), list(grads), 1.0 - b2)
            denom = torch._foreach_sqrt(m2)
            torch._foreach_div_(denom, (1.0 - b2 ** step) ** 0.5)
            torch._foreach_add_(denom, cfg.eps)
            warm = min(1.0, step / max(cfg.warmup, 1)) / (1.0 - b1 ** step)
            update = torch._foreach_div(m1, denom)
            torch._foreach_mul_(update, lr_of)
            torch._foreach_add_(theta, update, alpha=-warm)
            keep = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            torch._foreach_lerp_(ema, [p.detach() for p in theta], 1.0 - keep)
        if step in wanted:
            if on_checkpoint is None:
                saved[step] = {k: e.detach().cpu().clone() for k, e in zip(names, ema)}
            else:
                on_checkpoint(step, {**dict(zip(names, ema)), **buffers})
            if clock is not None:
                clock[step] = time.time() - t0
        if snapshot is not None and step < cfg.steps and snapshot.due():
            snapshot.save(dict(step=step, saved=saved, generator=batches.gen.get_state().cpu(),
                               tensors=[[p.detach().cpu().clone() for p in group] for group in (theta, ema, m1, m2)]))
    return saved


def member(state: dict, m: int, model: nn.Module) -> nn.Module:
    """Load network m of a stacked state into `model` (its buffers are constants of the architecture)."""
    model.load_state_dict({**{k: v for k, v in model.state_dict().items() if k not in state},
                           **{k: v[m] for k, v in state.items()}})
    return model.eval()
