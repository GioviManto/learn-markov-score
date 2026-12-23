"""Transition-kernel families, each evaluated for F fits at once.

A family is stateless: parameters live in a dict of tensors whose first axis is the fit. Every family gives

    log_k(p, g_out, g_in, w_out) -> (F, K, J)   log K(g_out[k] | g_in[j]), normalised over the OUT grid,

so the learned object is always a proper density of the discretised model, and the same parameters can be read on any
other grid (that is what lets the grid change during or after a fit).

    mixture(C)   sum_c pi_c N(a' - rho a; mu_c, s_c^2)         closed-form ECM update; C = 1 is the Gaussian AR(1)
    energy(H)    exp(-E(a, a')) / Z(a), E a 2-H-H-1 SiLU MLP   the paper's neural kernel at H = 16
    mdn(C)       C Gaussians whose weights, means, widths are read from a by a 1-32-32-3C SiLU MLP
    fourier(M)   phi(a' - rho a): quadratic envelope + M cosines and M sines in log phi
    spline(M)    phi(a' - rho a): quadratic envelope + M cubic B-splines in log phi
    tilt(C, H)   mixture(C) times exp(-E): starts as the fitted mixture and bends away from it if the data ask
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

LOG_2PI = math.log(2.0 * math.pi)
VAR_FLOOR = 1e-6                                     # markov_score.kernels._VAR_FLOOR


def _normalise(s: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    return s - torch.logsumexp(s + torch.log(w_out)[:, :, None], dim=1, keepdim=True)


def _mlp_init(sizes, seed: int) -> list[torch.Tensor]:
    """[W1, b1, W2, b2, ...] with torch's default Linear init, last layer zero (energy_kernel.init's rule)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        layers = [torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
    out = []
    for i, layer in enumerate(layers):
        last = i == len(layers) - 1
        out += [torch.zeros_like(p) if last else p.detach().clone() for p in (layer.weight, layer.bias)]
    return [p.double() for p in out]


def _stack_init(sizes, seeds, names, device):
    per = [_mlp_init(sizes, s) for s in seeds]
    return {k: torch.stack([p[i] for p in per]).to(device) for i, k in enumerate(names)}


def _col(v, F: int, device) -> torch.Tensor:
    """A scalar or one value per fit, as an (F, 1) column."""
    return torch.as_tensor(v, dtype=torch.float64, device=device).reshape(-1, 1).expand(F, 1).clone()


_MLP = ("W1", "b1", "W2", "b2", "W3", "b3")


@dataclass(frozen=True)
class Energy:
    hidden: int
    half_width: float = 8.0                          # sets the input scale only: inputs are a * 2 / half_width
    closed_form = False

    @property
    def name(self):
        return f"energy{self.hidden}"

    @property
    def n_params(self):
        h = self.hidden
        return 3 * h + h * (h + 1) + h + 1

    def init(self, seeds, device="cpu", rho=0.3, var=0.8):
        return _stack_init((2, self.hidden, self.hidden, 1), seeds, _MLP, device)

    def score(self, p, g_out, g_in):
        s = 2.0 / self.half_width
        W1 = p["W1"]
        h = (g_in * s)[:, None, :, None] * W1[:, None, None, :, 0] + (g_out * s)[:, :, None, None] * W1[:, None, None, :, 1]
        h = torch.nn.functional.silu(h + p["b1"][:, None, None, :])
        F, K, J, H = h.shape
        h = torch.baddbmm(p["b2"][:, None, :], h.reshape(F, K * J, H), p["W2"].transpose(1, 2))
        e = torch.baddbmm(p["b3"][:, None, :], torch.nn.functional.silu(h), p["W3"].transpose(1, 2))
        return -e.reshape(F, K, J)

    def log_k(self, p, g_out, g_in, w_out):
        return _normalise(self.score(p, g_out, g_in), w_out)


@dataclass(frozen=True)
class MDN:
    components: int
    hidden: int = 32
    half_width: float = 8.0
    closed_form = False

    @property
    def name(self):
        return f"mdn{self.components}"

    @property
    def n_params(self):
        h, o = self.hidden, 3 * self.components
        return 2 * h + h * (h + 1) + o * (h + 1)

    def init(self, seeds, device="cpu", rho=0.3, var=0.8):
        p = _stack_init((1, self.hidden, self.hidden, 3 * self.components), seeds, _MLP, device)
        C, var = self.components, _col(var, len(seeds), device)      # heads start as the mixture's spread, for every a
        if C > 1:
            p["b3"][:, C:2 * C] = torch.linspace(-1.0, 1.0, C, dtype=torch.float64, device=device) * torch.sqrt(var)
        p["b3"][:, 2 * C:] = torch.log(var)
        return p

    def log_k(self, p, g_out, g_in, w_out):
        C = self.components
        h = torch.nn.functional.silu((g_in * 2.0 / self.half_width)[:, :, None] * p["W1"][:, None, :, 0] + p["b1"][:, None, :])
        h = torch.nn.functional.silu(torch.baddbmm(p["b2"][:, None, :], h, p["W2"].transpose(1, 2)))
        o = torch.baddbmm(p["b3"][:, None, :], h, p["W3"].transpose(1, 2))                         # (F, J, 3C)
        lpi, m, ls2 = torch.log_softmax(o[..., :C], -1), o[..., C:2 * C], o[..., 2 * C:].clamp(-12.0, 6.0)
        d = g_out[:, :, None, None] - m[:, None]                                                   # (F, K, J, C)
        s = torch.logsumexp(lpi[:, None] - 0.5 * (LOG_2PI + ls2[:, None]) - 0.5 * d ** 2 * torch.exp(-ls2)[:, None], -1)
        return _normalise(s, w_out)


@dataclass(frozen=True)
class Shift:
    """K(a'|a) = phi(a' - rho a) / Z(a), log phi = -lam eps^2 / 2 + a basis on [-W, W], held constant beyond."""
    basis: str
    m: int
    width: float = 4.0
    closed_form = False

    @property
    def name(self):
        return f"{self.basis}{self.m}"

    @property
    def n_params(self):
        return 2 + (2 * self.m if self.basis == "fourier" else self.m)

    def init(self, seeds, device="cpu", rho=0.3, var=0.8):
        F, n = len(seeds), self.n_params - 2
        return {"rho": _col(rho, F, device), "loglam": -torch.log(_col(var, F, device)),
                "c": torch.zeros(F, n, dtype=torch.float64, device=device)}

    def log_k(self, p, g_out, g_in, w_out):
        eps = g_out[:, :, None] - p["rho"][:, :, None] * g_in[:, None, :]
        z = eps.clamp(-self.width, self.width)
        if self.basis == "fourier":
            k = torch.arange(1, self.m + 1, dtype=eps.dtype, device=eps.device) * math.pi / self.width
            a = z[..., None] * k
            tilt = (torch.cos(a) * p["c"][:, None, None, :self.m] + torch.sin(a) * p["c"][:, None, None, self.m:]).sum(-1)
        else:                                        # cardinal cubic B-splines: four are non-zero at any point
            step = 2 * self.width / (self.m - 1)
            u = (z + self.width) / step
            i0 = torch.floor(u).clamp(0, self.m - 2)
            r = u - i0
            b = (torch.stack([(1 - r) ** 3, 3 * r ** 3 - 6 * r ** 2 + 4, -3 * r ** 3 + 3 * r ** 2 + 3 * r + 1, r ** 3], -1)) / 6
            idx = (i0.long()[..., None] + torch.arange(-1, 3, device=eps.device)).clamp(0, self.m - 1)
            F = eps.shape[0]
            tilt = (b * torch.gather(p["c"], 1, idx.reshape(F, -1)).reshape(idx.shape)).sum(-1)
        return _normalise(-0.5 * torch.exp(p["loglam"])[:, :, None] * eps ** 2 + tilt, w_out)


def _cell(g):
    """The squared spacing of a uniform grid, (F, 1). A component of that variance has mass one on the grid to 5e-9; a narrower one is
    counted several times over, and EM exploits it: components collapse to spikes, with an evidence that no density has."""
    return (g[:, 1:2] - g[:, :1]) ** 2


def _mix_comp(p, g_out, g_in):
    """(F, C, K, J) log pi_c N(a' - rho a; mu_c, s2_c), no component narrower than the spacing of `g_out`."""
    e = g_out[:, :, None] - p["rho"][:, :, None] * g_in[:, None, :]
    s2 = torch.maximum(p["s2"], _cell(g_out))[:, :, None, None]
    return torch.log(p["pi"])[:, :, None, None] - 0.5 * (LOG_2PI + torch.log(s2)) - 0.5 * (e[:, None] - p["mu"][:, :, None, None]) ** 2 / s2


@dataclass(frozen=True)
class Mixture:
    components: int
    n_inner: int = 16
    inner_tol: float = 1e-8
    closed_form = True

    @property
    def name(self):
        return f"mixture{self.components}"

    @property
    def n_params(self):
        return 1 + 3 * self.components

    def init(self, seeds, device="cpu", rho=0.3, var=0.8, s2=None):
        import numpy as np
        F, C = len(seeds), self.components
        rho, var = _col(rho, F, device), _col(var, F, device)
        spread = torch.zeros(1) if C == 1 else torch.linspace(-1.0, 1.0, C, dtype=torch.float64)
        mu = spread.to(var)[None, :] * torch.sqrt(var)
        jitter = np.stack([0.5 + np.random.default_rng(int(s)).random(C) for s in seeds])
        s2 = var * torch.as_tensor(jitter, device=device) if s2 is None else torch.as_tensor(np.asarray(s2, float), device=device)
        return {"rho": rho, "pi": torch.full((F, C), 1.0 / C, dtype=torch.float64, device=device), "mu": mu, "s2": s2}

    def log_k(self, p, g_out, g_in, w_out):
        """NOT renormalised on the grid (as MixtureInnovationKernel): the density is analytic, and every component is resolved."""
        return torch.logsumexp(_mix_comp(p, g_out, g_in), dim=1)

    def m_step(self, p, xi, g):
        """markov_score's ECM, batched: mixture block, then rho by weighted least squares, until Q per edge stalls."""
        w_tot = xi.sum((1, 2))
        q = lambda pp: (xi * self.log_k(pp, g, g, None)).sum((1, 2)) / w_tot                    # noqa: E731
        p = dict(p)
        q_prev, live = q(p), torch.ones_like(w_tot, dtype=torch.bool)
        gi, go = g[:, None, None, :], g[:, None, :, None]
        for _ in range(self.n_inner):
            new = dict(p)
            comp = _mix_comp(new, g, g)
            wr = torch.softmax(comp, 1) * xi[:, None]
            mass = wr.sum((2, 3)).clamp_min(1e-300)
            e = go - new["rho"][:, :, None, None] * gi
            new["pi"] = mass / w_tot[:, None]
            new["mu"] = (wr * e).sum((2, 3)) / mass
            new["s2"] = ((wr * (e - new["mu"][:, :, None, None]) ** 2).sum((2, 3)) / mass)
            new["s2"] = torch.maximum(new["s2"], _cell(g).clamp_min(VAR_FLOOR))
            wi = torch.softmax(_mix_comp(new, g, g), 1) * xi[:, None] / new["s2"][:, :, None, None]
            num = (wi * gi * (go - new["mu"][:, :, None, None])).sum((1, 2, 3))
            new["rho"] = (num / (wi * gi ** 2).sum((1, 2, 3)))[:, None]
            q_new = q(new)
            p = {k: torch.where(live.view(-1, *[1] * (v.dim() - 1)), new[k], v) for k, v in p.items()}
            live = live & ((q_new - q_prev) > self.inner_tol)
            q_prev = torch.where(live, q_new, q_prev)
            if not bool(live.any()):
                break
        return p


@dataclass(frozen=True)
class Tilt:
    """The fitted mixture times exp(-E(a, a')): one family that contains both the mixture and the neural kernel."""
    components: int
    hidden: int
    half_width: float = 8.0
    closed_form = False

    @property
    def name(self):
        return f"tilt{self.components}x{self.hidden}"

    @property
    def n_params(self):
        return Mixture(self.components).n_params + Energy(self.hidden).n_params

    def init(self, seeds, device="cpu", rho=0.3, var=0.8, mixture=None):
        p = Energy(self.hidden, self.half_width).init(seeds, device)
        m = Mixture(self.components).init(seeds, device, rho, var) if mixture is None else mixture
        return {**p, "rho": m["rho"].clone(), "logit": torch.log(m["pi"].clamp_min(1e-12)), "mu": m["mu"].clone(),
                "logs2": torch.log(m["s2"])}

    def log_k(self, p, g_out, g_in, w_out):
        mix = {"rho": p["rho"], "pi": torch.softmax(p["logit"], 1), "mu": p["mu"], "s2": torch.exp(p["logs2"])}
        base = torch.logsumexp(_mix_comp(mix, g_out, g_in), dim=1)
        return _normalise(base + Energy(self.hidden, self.half_width).score(p, g_out, g_in), w_out)


def make(name: str, half_width: float = 8.0):
    """'energy16', 'mixture8', 'mdn4', 'fourier12', 'spline23', 'tilt4x16' -> the family object."""
    import re
    m = re.fullmatch(r"([a-z]+)(\d+)(?:x(\d+))?", name)
    if not m:
        raise ValueError(f"unknown family {name!r}")
    kind, a, b = m.group(1), int(m.group(2)), m.group(3)
    if kind == "energy":
        return Energy(a, half_width)
    if kind == "mixture":
        return Mixture(a)
    if kind == "mdn":
        return MDN(a, half_width=half_width)
    if kind in ("fourier", "spline"):
        return Shift(kind, a)
    if kind == "tilt" and b:
        return Tilt(a, int(b), half_width)
    raise ValueError(f"unknown family {name!r}")
