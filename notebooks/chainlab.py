"""Shared code for the notebooks: the two chains, the noise, grid BP and the score error.

Notation follows the paper.
- A clean sequence a = (a_1, ..., a_L) is a Markov chain with kernel K(a' | a); here a_1 ~ N(0, 1) and
  a_{k+1} = alpha a_k + innovation, with unit variance at every site.
- Noise is the Ornstein-Uhlenbeck channel x = e^{-t} a + sqrt(Delta_t) xi, Delta_t = 1 - e^{-2t}.
- The score is S_t(x) = (e^{-t} E[a | x] - x) / Delta_t (Tweedie), so a denoiser and a score model are the same.

Grid convention (the paper's, Appendix A): every density lives on n equally spaced points u_1..u_n with trapezoid
weights w, and a kernel is the matrix K[i, j] = K(u_i | u_j): column j is the current value, row i the next one, and
every column is a density over the next value.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

REPO = Path(__file__).resolve().parents[1]
ALPHA = 0.85                                     # the chain's coefficient (the paper's alpha)
L = 32                                           # sites per sequence
T_LEVELS = np.array([0.05, 0.0725, 0.1053, 0.1527, 0.2216, 0.3215,
                     0.4665, 0.6769, 0.9821, 1.425, 2.0676, 3.0])   # the paper's twelve noise levels


# ----------------------------------------------------------------------------------------------- noise --
def noise_scales(t):
    """(e^{-t}, Delta_t) for a scalar t or an array of levels."""
    t = np.asarray(t, dtype=float)
    return np.exp(-t), 1.0 - np.exp(-2.0 * t)


def add_noise(rng, a, t):
    """x = e^{-t} a + sqrt(Delta_t) xi, for one level t or one level per sequence (t of shape [N])."""
    c, d = noise_scales(t)
    if np.ndim(t):
        c, d = c[:, None], d[:, None]
    return c * a + np.sqrt(d) * rng.standard_normal(a.shape)


# ------------------------------------------------------------------------------------------------ grid --
def make_grid(n=201, half=8.0):
    """n equally spaced points on [-half, half] and their trapezoid weights."""
    u = np.linspace(-half, half, n)
    w = np.full(n, u[1] - u[0])
    w[[0, -1]] /= 2
    return u, w


def log_normal_law(u, var=1.0):
    """log N(u; 0, var): the law of the first site."""
    return -0.5 * u**2 / var - 0.5 * math.log(2 * math.pi * var)


def normalise_columns(log_k, w):
    """Make every column of a log-kernel a density on the grid: sum_i w_i K[i, j] = 1."""
    return log_k - logsumexp(log_k + np.log(w)[:, None], axis=0, keepdims=True)


# ---------------------------------------------------------------------------------------------- chains --
def laplace_scale(alpha=ALPHA):
    """b with 2 b^2 = 1 - alpha^2, so the Laplace innovation has the Gaussian chain's variance."""
    return math.sqrt((1.0 - alpha**2) / 2.0)


def sample_chain(rng, N, kind="laplace", alpha=ALPHA, n_sites=L):
    """N clean sequences [N, n_sites]: a_1 ~ N(0, 1), then a_{k+1} = alpha a_k + innovation (variance 1 - alpha^2)."""
    a = np.empty((N, n_sites))
    a[:, 0] = rng.standard_normal(N)
    if kind == "laplace":
        eps = rng.laplace(0.0, laplace_scale(alpha), size=(N, n_sites - 1))
    elif kind == "gaussian":
        eps = math.sqrt(1.0 - alpha**2) * rng.standard_normal((N, n_sites - 1))
    else:
        raise ValueError(kind)
    for k in range(1, n_sites):
        a[:, k] = alpha * a[:, k - 1] + eps[:, k - 1]
    return a


def log_kernel(u, kind="laplace", alpha=ALPHA):
    """log K(u_i | u_j) of the true kernel, as the analytic density (the experiments do not renormalise it)."""
    e = u[:, None] - alpha * u[None, :]          # innovation needed to go from u_j to u_i
    if kind == "laplace":
        b = laplace_scale(alpha)
        return -np.abs(e) / b - math.log(2 * b)
    if kind == "gaussian":
        q = 1.0 - alpha**2
        return -0.5 * e**2 / q - 0.5 * math.log(2 * math.pi * q)
    raise ValueError(kind)


def ar1_cov(n_sites=L, alpha=ALPHA):
    """Covariance of the chain, alpha^|i-j| (the same for the Gaussian and the Laplace chain)."""
    d = np.abs(np.subtract.outer(np.arange(n_sites), np.arange(n_sites)))
    return alpha**d


# --------------------------------------------------------------------------------------------- grid BP --
def grid_bp(x, t, log_K, log_mu, u, w, pairs=False, chunk=512):
    """Exact posterior of noisy chains, up to the grid: BP (forward-backward) with normalised messages.

    x       [B, L] noisy sequences
    t       one noise level, or one per sequence ([B])
    log_K   [n, n] log kernel, log_K[i, j] = log K(u_i | u_j)
    log_mu  [n] log density of the first site
    Returns a dict with the posterior mean and variance of every site ([B, L]), log p(x) ([B]) and, with
    pairs=True, Xi [n, n]: the expected number of transitions u_j -> u_i, summed over sequences and links.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    t = np.broadcast_to(np.asarray(t, dtype=float), (x.shape[0],))
    out = {"mean": [], "var": [], "logZ": []}
    Xi = np.zeros((len(u), len(u))) if pairs else None
    K, mu = np.exp(log_K), np.exp(log_mu)
    for s in range(0, x.shape[0], chunk):
        r = _bp_block(x[s:s + chunk], t[s:s + chunk], K, mu, u, w, pairs)
        for key, parts in out.items():
            parts.append(r[key])
        if pairs:
            Xi += r["Xi"]
    out = {key: np.concatenate(v) for key, v in out.items()}
    if pairs:
        out["Xi"] = Xi
    return out


def _bp_block(x, t, K, mu, u, w, pairs):
    n_sites = x.shape[1]
    c, d = noise_scales(t)
    ll = (-0.5 * (x[:, :, None] - c[:, None, None] * u) ** 2 / d[:, None, None]
          - 0.5 * np.log(2 * np.pi * d)[:, None, None])                 # log l_t(x_k | u), [B, L, n]
    llmax = ll.max(axis=2, keepdims=True)
    lik = np.exp(ll - llmax)                                            # rescaled; the scale goes into logZ
    logZ = llmax.sum(axis=(1, 2))

    F = np.empty_like(lik)                                              # forward: law of a_k given x_1..x_k
    f = mu[None, :] * lik[:, 0]
    for k in range(n_sites):
        if k:
            f = ((F[:, k - 1] * w) @ K.T) * lik[:, k]
        z = f @ w
        F[:, k] = f / z[:, None]
        logZ += np.log(z)
    G = np.ones_like(lik)                                               # backward: what x_{k+1}..x_L say
    for k in range(n_sites - 2, -1, -1):
        g = (lik[:, k + 1] * G[:, k + 1] * w) @ K
        G[:, k] = g / g.max(axis=1, keepdims=True)

    P = F * G
    P /= (P @ w)[:, :, None]                                            # posterior density of every site
    mean = P @ (w * u)
    r = {"mean": mean, "var": P @ (w * u**2) - mean**2, "logZ": logZ}
    if pairs:
        Xi = np.zeros((len(u), len(u)))
        for k in range(n_sites - 1):
            left = F[:, k] * w                                          # a_k = u_j
            right = lik[:, k + 1] * G[:, k + 1] * w                     # a_{k+1} = u_i
            z = ((left @ K.T) * right).sum(axis=1)
            Xi += K * ((right / z[:, None]).T @ left)
        r["Xi"] = Xi
    return r


def tweedie(x, t, mean):
    """Score from the posterior mean: S = (e^{-t} E[a | x] - x) / Delta_t."""
    c, d = noise_scales(t)
    if np.ndim(t):
        c, d = c[:, None], d[:, None]
    return (c * mean - x) / d


def bp_score(x, t, log_K, log_mu, u, w):
    """The score of noisy chains under the kernel log_K: grid BP, then Tweedie."""
    return tweedie(x, t, grid_bp(x, t, log_K, log_mu, u, w)["mean"])


def linear_score(x, t, cov):
    """Score of the Gaussian law with clean covariance `cov`: -(e^{-2t} cov + Delta_t I)^{-1} x.

    For the Gaussian chain this is the exact score. For any other chain with the same covariance it is the score of
    the best linear denoiser (the Gaussian closure), the Kalman smoother matched to the covariance.
    """
    c, d = noise_scales(t)
    S_t = c**2 * cov + d * np.eye(len(cov))
    return -np.linalg.solve(S_t, np.atleast_2d(x).T).T


# ---------------------------------------------------------------------------------------------- errors --
def rel_error(est, ref):
    """The paper's relative score error, pooled over everything passed in: ||est - ref|| / ||ref||."""
    est, ref = np.asarray(est), np.asarray(ref)
    return float(np.sqrt(((est - ref) ** 2).sum() / (ref**2).sum()))


def score_errors(methods, reference, A_test, rng, levels=T_LEVELS):
    """Relative score error of every method at every level, and pooled over the levels as in the paper.

    methods    {name: f(x, t) -> score}
    reference  f(x, t) -> the exact score
    Fresh noise is drawn once per level and shared by every method.
    """
    num = {m: np.zeros(len(levels)) for m in methods}
    den = np.zeros(len(levels))
    for i, t in enumerate(levels):
        x = add_noise(rng, A_test, t)
        ref = reference(x, t)
        den[i] = (ref**2).sum()
        for m, f in methods.items():
            num[m][i] = ((f(x, t) - ref) ** 2).sum()
    per_level = {m: np.sqrt(num[m] / den) for m in methods}
    pooled = {m: float(np.sqrt(num[m].sum() / den.sum())) for m in methods}
    return per_level, pooled


# ----------------------------------------------------------------------------------------------- style --
def _load_figstyle():
    spec = importlib.util.spec_from_file_location("paper_figstyle", REPO / "tools" / "figstyle.py")
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)
    return fs


fs = _load_figstyle()
FULL_W, COL_W = fs.FULL_W, fs.COL_W
BLUE, ORANGE, GREEN, YELLOW, PINK = fs.CAT[:5]
GREY = "#6b6b6b"


def style():
    """The paper's figure style: Times text, Computer Modern math, box axes, minor ticks, no grid."""
    import matplotlib.pyplot as plt
    fs.apply()
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.grid": False, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.handlelength": 2.0, "legend.labelspacing": 0.3,
        "figure.dpi": 110, "figure.constrained_layout.use": True,
    })


def panel(ax, letter):
    """Panel letter above the top-left corner, outside the data."""
    ax.set_title(f"({letter})", loc="left")
