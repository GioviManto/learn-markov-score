"""Notebook 1: the Gaussian chain and the Laplace chain (paper Sections 2-3, and the known-kernel part of Section 4).

    .venv/bin/python tools/notebooks/nb01_gaussian_laplace.py
"""
from engine import Notebook

nb = Notebook()

nb.md(r"""
# 1 · The Gaussian chain and the Laplace chain

This notebook covers Sections 2 and 3 of the paper and the known-kernel part of Section 4. It asks one question: **once Markov data are noised, where does their structure go?**

- **The Gaussian chain.**
  - The score is linear, $S_t(x)=-Q_tx$.
  - At $t=0$ the matrix $Q_t$ is tridiagonal: that is the Markov property.
  - Diffusion fills $Q_t$ in. A denoiser that only looks at nearby sites therefore has an error floor that no amount of data removes.
- **The Laplace chain.**
  - It has the same covariance, so every linear denoiser treats the two chains identically.
  - But its score is not linear, and the best linear denoiser is off by about 24% at small noise.
- **What follows.** The structure is not in the score but in the posterior $p(a\mid x)$, which is again a chain. Notebook 2 computes that posterior exactly with belief propagation (BP).

The notation is the paper's:
- $\alpha=0.85$ is the chain's coefficient, and there are $L=32$ sites;
- the noise is $x=e^{-t}a+\sqrt{\Delta_t}\,\xi$, with $\Delta_t=1-e^{-2t}$;
- the score is $S_t(x)=\big(e^{-t}\,\mathbb E[a\mid x]-x\big)/\Delta_t$ (Tweedie).

The shared code (chains, noise, grid BP, error) is in `chainlab.py`, next to this notebook.
""")

nb.code(r"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import chainlab as cl

cl.style()
rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True, linewidth=110)
""")

nb.md(r"""
## 1. The two chains

Both chains are $a_{k+1}=\alpha a_k+\varepsilon_k$, started at $a_1\sim\mathcal N(0,1)$.
- **Gaussian chain:** $\varepsilon_k\sim\mathcal N(0,1-\alpha^2)$.
- **Laplace chain:** $\varepsilon_k\sim\mathrm{Laplace}(0,b)$ with $2b^2=1-\alpha^2$, so the variance is the same.

Both have unit variance at every site and the same covariance, $\mathrm{Cov}(a_i,a_j)=\alpha^{|i-j|}$. They differ only in the shape of the innovation. The Laplace law has a kink at zero and exponential tails, so the Laplace chain moves in small steps with occasional large jumps.

In the figure, (a) and (b) show two sample paths of each chain. (c) shows the law of the innovation $a_{k+1}-\alpha a_k$: the dots are histograms of the sampled chains, the lines the two densities.
""")

nb.code(r"""
A_gauss = cl.sample_chain(rng, 20000, "gaussian")
A_lap = cl.sample_chain(rng, 20000, "laplace")

fig, ax = plt.subplots(1, 3, figsize=(cl.FULL_W, 2.3))
k = np.arange(1, cl.L + 1)
for a_, A, color, letter in ((ax[0], A_gauss, cl.BLUE, "a"), (ax[1], A_lap, cl.ORANGE, "b")):
    a_.plot(k, A[0], color=color, lw=1.1)
    a_.plot(k, A[1], color=color, lw=1.1, ls="--")
    a_.set_xlim(1, cl.L); a_.set_ylim(-3.2, 3.2); a_.set_xlabel("site $k$")
    cl.panel(a_, letter)
ax[0].set_ylabel("$a_k$")
ax[1].set_yticklabels([])

b, q = cl.laplace_scale(), 1 - cl.ALPHA**2
e = np.linspace(-2.6, 2.6, 600)
bins = np.linspace(-2.6, 2.6, 53)
mid = 0.5 * (bins[1:] + bins[:-1])
for A, color in ((A_gauss, cl.BLUE), (A_lap, cl.ORANGE)):
    hist, _ = np.histogram((A[:, 1:] - cl.ALPHA * A[:, :-1]).ravel(), bins=bins, density=True)
    ax[2].semilogy(mid[hist > 0], hist[hist > 0], "o", color=color, ms=2.5)
ax[2].semilogy(e, np.exp(-np.abs(e) / b) / (2 * b), color=cl.ORANGE, label="Laplace")
ax[2].semilogy(e, np.exp(-e**2 / (2 * q)) / np.sqrt(2 * np.pi * q), color=cl.BLUE, ls="--", label="Gaussian")
ax[2].set_xlim(-2.6, 2.6); ax[2].set_ylim(1e-4, 5)
ax[2].set_xlabel(r"$\varepsilon=a_{k+1}-\alpha a_k$"); ax[2].set_ylabel("density")
ax[2].legend(loc="lower center", frameon=False, handlelength=1.6)
cl.panel(ax[2], "c")
""")

nb.md(r"""
The two chains really do have the same covariance. Here is the lag-$r$ correlation of each, measured on the 20,000 sampled sequences, against $\alpha^r$:
""")

nb.code(r"""
print(" r   Gaussian   Laplace    alpha^r")
for r in (1, 2, 4, 8):
    cg = np.mean(A_gauss[:, 10] * A_gauss[:, 10 + r])
    cL = np.mean(A_lap[:, 10] * A_lap[:, 10 + r])
    print(f"{r:2d}   {cg:8.3f}  {cL:8.3f}  {cl.ALPHA**r:9.3f}")
""")

nb.md(r"""
## 2. The Gaussian chain: the score is linear

For the Gaussian chain the noisy data are Gaussian too, with covariance
$$\Sigma_t=e^{-2t}\Sigma_0+\Delta_t I,\qquad (\Sigma_0)_{ij}=\alpha^{|i-j|},$$
so the score is linear: $S_t(x)=-Q_tx$ with $Q_t=\Sigma_t^{-1}$.

At $t=0$, $Q_0=\Sigma_0^{-1}$ is **tridiagonal**: each site only talks to its two neighbours. This is the Markov property, written as a statement about the score.

The cell below prints the corner of $Q_0$ and of $Q_t$ at $t=0.075$. It then checks that $-Q_tx$ is Tweedie's formula with the exact posterior mean $\mathbb E[a\mid x]=e^{-t}\Sigma_0\Sigma_t^{-1}x$.
""")

nb.code(r"""
S0 = cl.ar1_cov()
print("Q_0, top-left corner (tridiagonal):")
print(np.linalg.inv(S0)[:6, :6])

t = 0.075
c, d = cl.noise_scales(t)
Q_t = np.linalg.inv(c**2 * S0 + d * np.eye(cl.L))
print(f"\nQ_t at t = {t}, top-left corner (no longer banded):")
print(Q_t[:6, :6])

x = cl.add_noise(rng, A_gauss[:5], t)
post_mean = c * (S0 @ np.linalg.solve(c**2 * S0 + d * np.eye(cl.L), x.T)).T
print("\nmax |(-Q_t x) - Tweedie(E[a|x])| =", np.abs(-x @ Q_t.T - cl.tweedie(x, t, post_mean)).max())
""")

nb.md(r"""
## 3. Diffusion breaks locality

$\Sigma_t$ is a dense matrix plus a diagonal, and its inverse is not banded. The figure shows $|Q_t|$ for $L=24$ at five noise levels, on a log colour scale (Figure 1 of the paper).

To find where locality is most broken we measure the **coupling beyond nearest neighbours**: the Frobenius norm of the entries of $Q_t$ with $|i-j|\ge2$, relative to the nearest-neighbour entries of $Q_0$. Its maximum, $t^\star$, is the framed panel.
""")

nb.code(r"""
def precision(t, n_sites=24):
    c, d = cl.noise_scales(t)
    return np.linalg.inv(c**2 * cl.ar1_cov(n_sites) + d * np.eye(n_sites))

def coupling(M, lo, hi):
    dist = np.abs(np.subtract.outer(np.arange(len(M)), np.arange(len(M))))
    return np.sqrt((M[(dist >= lo) & (dist <= hi)] ** 2).sum())

ts = np.logspace(-3, 0.62, 4000)
beyond = np.array([coupling(precision(t), 2, 24) for t in ts]) / coupling(precision(0.0), 1, 1)
t_star = ts[beyond.argmax()]
print(f"t* = {t_star:.4f}")

fig, axes = plt.subplots(1, 5, figsize=(cl.FULL_W, 1.55))
for ax, t in zip(axes, [0.0, 0.01, t_star, 0.3, 1.8]):
    im = ax.imshow(np.abs(precision(t)), norm=LogNorm(1e-3, 5.0), cmap="Greys", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xticks([], minor=True); ax.set_yticks([], minor=True)
    ax.set_title(rf"$t^\star={t:.3f}$" if t == t_star else rf"$t={t:g}$")
axes[2].add_patch(Rectangle((-0.5, -0.5), 24, 24, fill=False, ec=cl.BLUE, lw=1.6, clip_on=False, zorder=5))
axes[0].set_ylabel(r"$|Q_t|$")
fig.colorbar(im, ax=list(axes), shrink=0.92, pad=0.015).ax.minorticks_off()

fig, ax = plt.subplots(figsize=(4.2, 2.4))
ax.semilogx(ts, beyond, color="black")
ax.axvline(t_star, color=cl.BLUE, ls="--", lw=1.0)
ax.text(t_star * 1.15, 0.004, r"$t^\star$", color=cl.BLUE)
ax.set_xlim(ts[0], ts[-1]); ax.set_ylim(0, beyond.max() * 1.08)
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel(r"coupling beyond $|i-j|=1$")
""")

nb.md(r"""
- The coupling is zero at $t=0$ (the chain is Markov).
- It is largest at $t^\star\simeq0.075$.
- It falls back to zero as $t\to\infty$, where $Q_t\to I$: at large noise each site is explained by its own observation.

In between, the score at site $k$ depends on sites far away, with a weight that decays geometrically in the distance.

## 4. A local denoiser has an error floor

Suppose a denoiser may only use the window $x_{k-r},\dots,x_{k+r}$ to estimate the score at site $k$. A tridiagonal fit is $r=1$; a CNN with a small receptive field is also a window.

For the Gaussian chain the best such estimator has a closed form: the posterior mean of $a_k$ given the window only, $\mathbb E[a_k\mid x_{k-r..k+r}]=e^{-t}\,\Sigma_0[k,W]\,\Sigma_t[W,W]^{-1}x_W$. Its relative score error can then be computed exactly, with no data. It is a floor that no amount of data removes. Like every error in the paper, it is pooled over the twelve noise levels and the $L=32$ sites:
$$e=\Big(\sum\lVert\hat S_t(x)-S_t(x)\rVert^2\Big/\sum\lVert S_t(x)\rVert^2\Big)^{1/2}.$$
""")

nb.code(r"""
def window_floor(r, levels=cl.T_LEVELS, n_sites=cl.L):
    # exact relative score error of the best radius-r estimator: per level, and pooled over the levels
    S0 = cl.ar1_cov(n_sites)
    num, den = [], []
    for t in levels:
        c, d = cl.noise_scales(t)
        S_t = c**2 * S0 + d * np.eye(n_sites)
        Q_t = np.linalg.inv(S_t)
        M = np.zeros((n_sites, n_sites))                       # E[a_k | window] = M[k] @ x
        for k in range(n_sites):
            lo, hi = max(0, k - r), min(n_sites, k + r + 1)
            M[k, lo:hi] = np.linalg.solve(S_t[lo:hi, lo:hi], c * S0[lo:hi, k])
        D = (c * M - np.eye(n_sites)) / d + Q_t                # window score minus exact score, acting on x
        num.append(np.trace(D @ S_t @ D.T))                    # E |D x|^2
        den.append(np.trace(Q_t))                              # E |Q_t x|^2
    num, den = np.array(num), np.array(den)
    return np.sqrt(num / den), float(np.sqrt(num.sum() / den.sum()))

fig, ax = plt.subplots(figsize=(4.2, 2.6))
for r, color in zip((1, 2, 4, 8), cl.fs.BLUE_RAMP[1:]):
    per_level, pooled = window_floor(r)
    print(f"radius r = {r}: pooled relative score error {pooled:.4f}")
    ax.loglog(cl.T_LEVELS, per_level, "o-", color=color, ms=3.5, lw=1.0, label=f"$r={r}$")
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("relative score error")
ax.legend(loc="lower right", frameon=False, ncol=2)
""")

nb.md(r"""
These are the paper's numbers: 0.20 for $r=1$, 0.089 for $r=2$, and still 0.029 for $r=4$.

The floor is not largest at $t^\star$; for $r\ge2$ it peaks around $t\approx0.5$–$1$. The two measure different things. $t^\star$ is where the long-range part of $Q_t$ is largest in absolute terms, compared with the entries of $Q_0$. The relative error compares the part a window misses with the score itself, which shrinks as $t$ grows. The floor is above $10^{-3}$ for $r\le4$ at every level up to $t=2$.

So locality cannot be imposed on the denoiser itself. It has to be imposed on the **model of the data**. The posterior
$$p(a\mid x)\ \propto\ p_0(a)\prod_k\ell_t(x_k\mid a_k),\qquad \ell_t(x_k\mid a_k)=\mathcal N(x_k;e^{-t}a_k,\Delta_t),$$
is again a chain: the noise adds one factor per site and no new link. For the Gaussian chain, inference on it is the Kalman smoother. That returns $-Q_tx$ exactly in $O(L)$ operations, without ever forming $Q_t$. Notebook 2 does the same for any kernel.

## 5. The Laplace chain: the score is not linear

The Laplace chain has the same covariance. So the best *linear* denoiser is the same for both chains, $-Q_tx$, which is the Gaussian chain's exact score. The Laplace chain's own score has no closed form. We compute it by running BP on a grid with the true kernel, which is exact up to the grid. Notebook 2 explains how; here `cl.bp_score` is a black box.

The figure repeats Figure 4 of the paper. It shows the score of the middle site of a chain of nine sites, as a function of its own noisy value $x_k$, with every other site at zero.
""")

nb.code(r"""
u, w = cl.make_grid(401)                          # the paper's grid: 401 points on [-8, 8]
logK_lap, log_mu = cl.log_kernel(u, "laplace"), cl.log_normal_law(u)

n9, mid = 9, 4
xk = np.linspace(-4, 4, 161)
X = np.zeros((len(xk), n9)); X[:, mid] = xk

fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.75, 2.4), sharey=True)
for a_, t, letter in ((ax[0], 0.05, "a"), (ax[1], 1.0, "b")):
    a_.plot(xk, cl.bp_score(X, t, logK_lap, log_mu, u, w)[:, mid], color=cl.ORANGE, label="Laplace chain")
    a_.plot(xk, cl.linear_score(X, t, cl.ar1_cov(n9))[:, mid], color=cl.BLUE, ls="--", label="Gaussian chain")
    a_.set_xlim(-4, 4); a_.set_ylim(-16, 16); a_.set_xlabel("$x_k$"); a_.set_title(rf"$t={t:g}$")
    cl.panel(a_, letter)
ax[0].set_ylabel(r"score $S_k(x)$")
ax[1].legend(loc="upper right", frameon=False)

for t in (0.05, 1.0):
    s = cl.bp_score(np.array([[0, 0, 0, 0, v, 0, 0, 0, 0] for v in (1.0, 2.0, 4.0)]), t, logK_lap, log_mu, u, w)
    print(f"t = {t}: Laplace score at x_k = 1, 2, 4:", s[:, mid].round(2),
          "  Gaussian:", cl.linear_score(np.array([[0, 0, 0, 0, v, 0, 0, 0, 0] for v in (1.0, 2.0, 4.0)]), t,
                                          cl.ar1_cov(n9))[:, mid].round(2))
""")

nb.md(r"""
How to read it:
- **At large noise** ($t=1$) the two scores are almost linear and almost equal: the noise dominates and the prior matters little.
- **At small noise** ($t=0.05$) the Laplace score is steeper than the Gaussian one near $x_k=0$, and it **saturates** for large $|x_k|$ (about $\pm5.2$ against $\pm14$ at $x_k=\pm4$). The score is minus the estimated noise divided by $\sqrt{\Delta_t}$, so this reads as follows:
  - a small deviation from the neighbours is treated as noise and shrunk, more strongly than by the Gaussian chain;
  - a large deviation is believed: the Laplace prior allows jumps, so it is followed as a jump of the chain, and only a bounded part is attributed to the noise.

No linear denoiser can bend like this.

## 6. How wrong is the best linear denoiser?

So far we have looked at one slice; now we look at typical data. For 256 test sequences of the Laplace chain at each of the twelve noise levels:
- **exact score:** grid BP with the true kernel, on 801 points;
- **best linear denoiser:** $-Q_tx$, the Kalman smoother matched to the chain's covariance (the paper calls it the *Gaussian closure*);
- **grid error:** the same BP on the paper's 401 points, compared with 801.

The figure shows the relative score error of each sequence (median, and the 10–90% band), as in Figure 5 of the paper.
""")

nb.code(r"""
A_test = cl.sample_chain(rng, 256, "laplace")
grids = {n: cl.make_grid(n) for n in (401, 801)}
lin_err, grid_err, num, den = [], [], 0.0, 0.0
for t in cl.T_LEVELS:
    x = cl.add_noise(rng, A_test, t)
    s = {n: cl.bp_score(x, t, cl.log_kernel(u_), cl.log_normal_law(u_), u_, w_) for n, (u_, w_) in grids.items()}
    lin = cl.linear_score(x, t, cl.ar1_cov())
    norm = np.linalg.norm(s[801], axis=1)
    lin_err.append(np.linalg.norm(lin - s[801], axis=1) / norm)
    grid_err.append(np.linalg.norm(s[401] - s[801], axis=1) / norm)
    num += ((lin - s[801]) ** 2).sum(); den += (s[801] ** 2).sum()
lin_err, grid_err = np.array(lin_err), np.array(grid_err)

fig, ax = plt.subplots(figsize=(4.2, 2.7))
ax.fill_between(cl.T_LEVELS, *np.quantile(lin_err, [0.1, 0.9], axis=1), color=cl.ORANGE, alpha=0.18, lw=0)
ax.loglog(cl.T_LEVELS, np.median(lin_err, axis=1), "o-", color=cl.ORANGE, ms=3.5, lw=1.0, label="best linear")
ax.loglog(cl.T_LEVELS, np.median(grid_err, axis=1), "s--", color=cl.BLUE, ms=3.5, lw=1.0, label="grid BP")
ax.set_xlim(0.045, 3.3); ax.set_ylim(1e-9, 3)
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("relative score error")
ax.legend(loc="lower left", frameon=False)

print(f"t = 0.05: median relative score error, best linear {np.median(lin_err[0]):.3f}, grid BP {np.median(grid_err[0]):.1e}")
print(f"t = 3:    median relative score error, best linear {np.median(lin_err[-1]):.1e}, grid BP {np.median(grid_err[-1]):.1e}")
print(f"best linear denoiser, pooled over the twelve levels: {np.sqrt(num / den):.4f}")
""")

nb.md(r"""
- At $t=0.05$ the best linear denoiser has a median error of about 24%.
  - The paper's draft says 0.27. That is the median of the thesis's sweep, which used 60 sequences per level.
  - The thesis's own code (`tools/paper_figs/thesis/fig_ch07.py`) with 2,000 sequences gives 0.238.
  - The spread between sequences is wide, 0.19 to 0.38 for the 10–90% range.
- The grid error there is about $10^{-5}$. The gap is four orders of magnitude, and it is all non-Gaussian structure.
- The gap closes as $t$ grows, because both scores become linear.
- Pooled over the twelve levels, the best linear denoiser's error is about 0.165. That is the "linear floor" of every Laplace experiment: E58's frozen value on its 2,048 test sequences is 0.1672 (the `lmmse` row of `tools/core/read_e58.py`).

## Summary

| | Gaussian chain | Laplace chain |
|---|---|---|
| covariance | $\alpha^{\lvert i-j\rvert}$ | the same |
| exact score | $-Q_tx$, linear | not linear, no closed form; grid BP |
| best linear denoiser | exact | 24% median error at $t=0.05$; 0.165 pooled |
| denoiser limited to a window of radius $r$ | floor 0.20, 0.089, 0.029 for $r=1,2,4$ | |

- The Markov structure is **not** in the score. Diffusion makes $Q_t$ dense, and most of all at $t^\star\simeq0.075$.
- A denoiser restricted to a window has an error floor.
- Non-Gaussian data need a nonlinear denoiser.
- The structure **is** in the posterior, which is a chain. Notebook 2 computes it exactly, for any kernel.
""")

if __name__ == "__main__":
    nb.build("01_gaussian_and_laplace.ipynb")
