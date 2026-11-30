"""The synthetic-calcium ladder of E99: six chains that add one real-calcium mechanism at a time, each with an exact oracle.

Every chain is a standardised series with E84's spike innovation (a Gaussian part of sd s0 plus a sparse exponential jump),
u = s0 z + (J B - p) / s,  J ~ Exp(1), B ~ Bernoulli(p), the scale s fixed so the stationary variance of the series is 1.

    R0  calcium_a        a_t = 0.90 a_{t-1} + u_t, p = 0.05                         (E84; first order)
    R1  slow decay       gamma 0.98                                                  (first order)
    R2  rise time        a_t = 1.45 a_{t-1} - 0.495 a_{t-2} + u_t  (roots 0.90, 0.55)  (second order)
    R3  both             roots 0.98 and 0.55                                         (second order)
    R4  saturation       the latent c of R0, observed through h(c) = c / (1 + c / K)   (first order latent, nonlinear emission)
    R5  bursting         R0 with the spike probability 0.40 after a large increment  (second order; amendment A1 of E99)

Oracles: first-order rungs by grid BP (markov_score.bp_grid), second-order rungs by pair-state BP (markov_score.pair_bp) on the
exact kernel K(a_t | a_{t-1}, a_{t-2}), R4 by grid BP on the latent with the emission mean alpha F(c) (the grid handed to the BP
is F(c-grid): the BP uses it only for the emission and the posterior mean, so the mean returned is E[F | x]).

PREDECLARED in experiments/registry/E99.json (design, amendment A1) before this file was written.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp

from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.calcium import CalciumChain
from markov_score.pair_bp import pair_bp_batch

S0_MAX = 0.10            # E84's Gaussian part, standardised
S0_FRACTION = 0.25       # ... never more than this fraction of the innovation variance (amendment A1, point 2)


def ar2_gain(phi1: float, phi2: float) -> float:
    """Stationary variance of the AR(2) recursion with unit-variance white input: Var(a) = G Var(u)."""
    return (1.0 - phi2) / ((1.0 + phi2) * ((1.0 - phi2) ** 2 - phi1 ** 2))


def spike_log_density(u, p, s0: float, s: float):
    """log density of u = s0 z + (J B - p) / s (E84's innovation); p may be an array broadcastable against u."""
    v = np.asarray(u, dtype=float) + np.asarray(p, dtype=float) / s
    log_gauss = -0.5 * (v / s0) ** 2 - np.log(s0 * np.sqrt(2 * np.pi))
    log_emg = np.log(s) + 0.5 * (s * s0) ** 2 - s * v + log_ndtr((v - s * s0 ** 2) / s0)
    return np.logaddexp(np.log1p(-p) + log_gauss, np.log(p) + log_emg)


@dataclass(frozen=True)
class SpikeAr2:
    """a_t = phi1 a_{t-1} + phi2 a_{t-2} + u_t with E84's spike innovation; with `burst` = (p_hi, theta) the spike probability
    is p_hi when the previous increment r = a_{t-1} - phi1 a_{t-2} exceeds theta and p otherwise (phi2 = 0 then)."""
    phi1: float
    phi2: float
    p: float = 0.05
    burst: tuple[float, float] | None = None

    @property
    def gain(self) -> float:
        return ar2_gain(self.phi1, self.phi2)

    @property
    def s0(self) -> float:
        return float(min(S0_MAX, np.sqrt(S0_FRACTION / self.gain)))

    @property
    def s(self) -> float:
        var_u = 1.0 / self.gain
        return float(np.sqrt((2.0 * self.p - self.p ** 2) / (var_u - self.s0 ** 2)))

    def _p_next(self, prev, prev2):
        """spike probability of the step after (a_{t-2} = prev2, a_{t-1} = prev); arrays or floats."""
        if self.burst is None:
            return np.full(np.broadcast(prev, prev2).shape, self.p)
        p_hi, theta = self.burst
        return np.where(prev - self.phi1 * prev2 > theta, p_hi, self.p)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        a = np.empty(n)
        a[:2] = rng.standard_normal(2)
        s0, s = self.s0, self.s
        for t in range(2, n):
            p_t = float(self._p_next(a[t - 1], a[t - 2]))
            spike = rng.random() < p_t
            u = s0 * rng.standard_normal() + (rng.exponential(1.0) / s if spike else 0.0) - self.p / s
            a[t] = self.phi1 * a[t - 1] + self.phi2 * a[t - 2] + u
        return a

    def log_k2(self, grid: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """log K(u_k | a_{t-1} = u_j, a_{t-2} = u_i), normalised over k with the trapezoid weights (pair_bp's convention)."""
        gk, gj, gi = grid[:, None, None], grid[None, :, None], grid[None, None, :]
        p_ji = self._p_next(gj, gi)                                            # (1, n, n) broadcast
        lk = spike_log_density(gk - self.phi1 * gj - self.phi2 * gi, p_ji, self.s0, self.s)
        z = logsumexp(lk + np.log(weights)[:, None, None], axis=0)             # (n, n)
        bad = ~np.isfinite(z)                                                  # a pair whose mean is off the grid: unreachable
        out = lk - np.where(bad, 0.0, z)[None]
        if bad.any():
            out[:, bad] = -np.log(np.sum(weights))
        return out

    def log_mu2(self, grid: np.ndarray) -> np.ndarray:
        """initial law of (a_2 = u_j, a_1 = u_i): independent N(0, 1), the law `sample` draws from."""
        lg = -0.5 * grid ** 2
        return lg[:, None] + lg[None, :]

    def oracle(self, X, alpha: float, delta: float, grid, weights) -> np.ndarray:
        """posterior mean E[a_t | x] by pair-state BP, shape (B, L)."""
        m, _ = pair_bp_batch(grid, weights, self.log_k2(grid, weights), X, alpha, delta, self.log_mu2(grid))
        return m


@dataclass(frozen=True)
class FirstOrder:
    """R0 and R1: E84's calcium chain, exact by grid BP."""
    chain: CalciumChain

    def sample(self, rng, n):
        return self.chain.sample(rng, n)

    def oracle(self, X, alpha, delta, grid, weights):
        return grid_bp_batch(grid, weights, self.chain.log_transition_matrix(grid), X, alpha, delta)[0]


@dataclass(frozen=True)
class Saturated:
    """R4: the latent chain of R0 observed through h(c) = c / (1 + c / K), c = m + s a >= 0 (clipped), standardised.

    K, the observation's mean and sd come from one fixed-seed simulation (`calibrate`): h(c95) = 0.7 c95 and the standardisation
    of F = h(c) over 10^6 sites."""
    chain: CalciumChain
    K: float
    mean: float
    sd: float

    @classmethod
    def calibrate(cls, chain: CalciumChain, sites: int = 10 ** 6, seed: int = 99) -> "Saturated":
        rng = np.random.default_rng(seed)
        a = _long_sample(chain, rng, sites)
        raw = chain.raw
        c = np.maximum(raw["m"] + raw["s"] * a, 0.0)
        c95 = float(np.quantile(c, 0.95))
        K = c95 * 0.7 / 0.3
        f = c / (1.0 + c / K)
        return cls(chain, float(K), float(f.mean()), float(f.std()))

    def F(self, a):
        raw = self.chain.raw
        c = np.maximum(raw["m"] + raw["s"] * np.asarray(a, dtype=float), 0.0)
        return (c / (1.0 + c / self.K) - self.mean) / self.sd

    def sample(self, rng, n):
        return self.F(self.chain.sample(rng, n))

    def oracle(self, X, alpha, delta, grid, weights):
        log_mu = -0.5 * grid ** 2
        return grid_bp_batch(self.F(grid), weights, self.chain.log_transition_matrix(grid), X, alpha, delta, log_mu)[0]


def _long_sample(chain: CalciumChain, rng, sites: int) -> np.ndarray:
    """a long stationary-ish path of a first-order calcium chain, vectorised innovations."""
    r = chain.raw
    z = rng.standard_normal(sites)
    b = rng.random(sites) < chain.p
    j = rng.exponential(1.0, size=sites)
    u = chain.s0_std * z + np.where(b, j / r["s"], 0.0) - chain.p / r["s"]
    a = np.empty(sites)
    a[0] = 0.0
    for i in range(1, sites):
        a[i] = chain.gamma * a[i - 1] + u[i]
    return a


def measured_variance(chain: SpikeAr2, sites: int = 10 ** 6, seed: int = 98) -> float:
    """stationary variance of a (possibly burst) chain from one long fixed-seed path (written to E99's params)."""
    a = chain.sample(np.random.default_rng(seed), sites)
    return float(np.var(a[1000:]))


def _roots(r1: float, r2: float) -> tuple[float, float]:
    return r1 + r2, -r1 * r2


def make_rungs() -> dict[str, object]:
    """The six rungs by name. R4's constants come from `Saturated.calibrate` (fixed seed)."""
    r0 = CalciumChain(0.90, 0.05)
    p1, p2 = _roots(0.90, 0.55)
    q1, q2 = _roots(0.98, 0.55)
    return {"R0": FirstOrder(r0), "R1": FirstOrder(CalciumChain(0.98, 0.05)), "R2": SpikeAr2(p1, p2),
            "R3": SpikeAr2(q1, q2), "R4": Saturated.calibrate(r0), "R5": SpikeAr2(0.90, 0.0, 0.05, burst=(0.40, 1.0))}


KIND = {"R0": "first", "R1": "first", "R2": "pair", "R3": "pair", "R4": "sat", "R5": "pair"}
ORACLE_GRID = {"first": 701, "sat": 701, "pair": 201}
CHECK_GRID = {"first": 1401, "sat": 1401, "pair": 401}
HALF_WIDTH = 14.0


def oracle_means(rung, kind: str, X, alpha: float, delta: float, size: int | None = None) -> np.ndarray:
    grid, weights = make_grid(HALF_WIDTH, size or ORACLE_GRID[kind])
    return rung.oracle(X, alpha, delta, grid, weights)
