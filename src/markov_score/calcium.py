"""The calcium-imaging chain of E84: a decaying concentration with sparse non-negative jumps (spikes).

Raw model (one frame per site):

    c' = gamma c + sigma0 z + J B,      z ~ N(0, 1),  B ~ Bernoulli(p),  J ~ Exp(mean 1).

The chain is standardised to zero mean and unit stationary variance, a = (c - m) / s, so that it sits on the package's
grid like every other chain. In standardised units

    a' = gamma a + u,      u = s0 z + (J / s) B - p / s,

with s0 = sigma0 / s fixed by the caller (`s0_std`). The law of u is a two-component mixture,

    (1 - p) N(u + p/s; 0, s0^2)  +  p EMG(u + p/s; s0, rate = s),

where EMG is the exponentially modified Gaussian (a Gaussian of sd s0 plus an exponential of rate s), in closed form.
The small Gaussian part smooths the delta(c' - gamma c) of the noiseless model, so the grid resolves the kernel; the
noiseless limit needs cell-integrated transitions instead.

Like every prior of the package, `sample` starts from a_1 ~ N(0, 1), so BP with the default initial law is exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr


@dataclass(frozen=True)
class CalciumChain:
    gamma: float
    p: float
    s0_std: float = 0.1

    @property
    def name(self) -> str:
        return f"calcium_g{self.gamma:g}_p{self.p:g}"

    @property
    def rho(self) -> float:
        """Lag-one correlation of the stationary chain (a linear recursion with i.i.d. noise)."""
        return float(self.gamma)

    @property
    def raw(self) -> dict:
        """Raw-unit constants: sigma0, the stationary mean m and sd s (jump mean 1)."""
        g2 = 1.0 - self.gamma ** 2
        if g2 <= self.s0_std ** 2:
            raise ValueError("s0_std too large for this gamma")
        var_jumps = 2.0 * self.p - self.p ** 2                     # Var(J B) with J ~ Exp(1)
        sigma0_sq = self.s0_std ** 2 * var_jumps / (g2 - self.s0_std ** 2)
        var_c = (sigma0_sq + var_jumps) / g2
        return {"sigma0": float(np.sqrt(sigma0_sq)), "m": self.p / (1.0 - self.gamma), "s": float(np.sqrt(var_c))}

    def log_noise_density(self, u: np.ndarray) -> np.ndarray:
        """log density of u = a' - gamma a."""
        r = self.raw
        s0, lam = self.s0_std, r["s"]
        v = np.asarray(u, dtype=float) + self.p / r["s"]
        log_gauss = -0.5 * (v / s0) ** 2 - np.log(s0 * np.sqrt(2 * np.pi))
        log_emg = np.log(lam) + 0.5 * (lam * s0) ** 2 - lam * v + log_ndtr((v - lam * s0 ** 2) / s0)
        return np.logaddexp(np.log1p(-self.p) + log_gauss, np.log(self.p) + log_emg)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        r = self.raw
        a = np.empty(n)
        a[0] = rng.standard_normal()
        z = rng.standard_normal(n - 1)
        b = rng.random(n - 1) < self.p
        j = rng.exponential(1.0, size=n - 1)
        u = self.s0_std * z + np.where(b, j / r["s"], 0.0) - self.p / r["s"]
        for i in range(1, n):
            a[i] = self.gamma * a[i - 1] + u[i - 1]
        return a

    def log_transition_matrix(self, grid: np.ndarray) -> np.ndarray:
        """log K(g_i | g_j): rows the next value, columns the current one (the package's convention)."""
        return self.log_noise_density(grid[:, None] - self.gamma * grid[None, :])
