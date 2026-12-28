"""Notebook 2: belief propagation and grid BP (paper Section 4 and Appendix A).

    .venv/bin/python tools/notebooks/nb02_belief_propagation.py
"""
from engine import Notebook

nb = Notebook()

nb.md(r"""
# 2 · Belief propagation: the exact score of a noisy chain

This notebook covers Section 4 of the paper and Appendix A.
- **Why it works.** The posterior $p(a\mid x)$ of a noisy Markov chain is a chain with one extra factor per site, so it is a tree. On a tree, belief propagation (BP) is exact.
- **How it is computed.**
  - For a Gaussian kernel, BP is the Kalman smoother.
  - For any other kernel we run BP on a grid. The grid is the only approximation, and we measure it.
- **What it gives.**
  - The posterior mean of every site, at any noise level, from one kernel. Tweedie's formula turns it into the score.
  - The posterior of every pair of neighbouring sites. Learning the kernel needs exactly this (notebook 3).
""")

nb.code(r"""
import itertools, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle
import chainlab as cl

cl.style()
rng = np.random.default_rng(1)
""")

nb.md(r"""
## 1. The posterior is a tree

By Bayes' rule, with $\ell_t(x_k\mid a_k)=\mathcal N(x_k;e^{-t}a_k,\Delta_t)$,
$$p(a\mid x)\ \propto\ \mu(a_1)\prod_{k=1}^{L-1}K(a_{k+1}\mid a_k)\prod_{k=1}^{L}\ell_t(x_k\mid a_k).$$
Each factor touches one site or two neighbouring sites. Drawn as a factor graph (Figure 2 of the paper), it is a chain with one pendant factor per site, so it has no loop.
""")

nb.code(r"""
fig, ax = plt.subplots(figsize=(cl.FULL_W * 0.8, 1.9))
n_show = 5
for k in range(1, n_show + 1):
    X = 2.0 * k
    ax.add_patch(Circle((X, 1.0), 0.36, fc="white", ec="black", lw=1.0, zorder=3))
    ax.text(X, 1.0, f"$a_{k}$", ha="center", va="center", zorder=4)
    ax.add_patch(Rectangle((X - 0.13, 0.27), 0.26, 0.26, fc="black", zorder=3))
    ax.text(X + 0.24, 0.40, r"$\ell_t$", ha="left", va="center")
    ax.add_patch(Circle((X, -0.35), 0.36, fc="#d9d9d9", ec="black", lw=1.0, zorder=3))
    ax.text(X, -0.35, f"$x_{k}$", ha="center", va="center", zorder=4)
    ax.plot([X, X], [-0.35, 1.0], color="black", lw=1.0, zorder=1)
    if k < n_show:
        ax.add_patch(Rectangle((X + 1 - 0.13, 0.87), 0.26, 0.26, fc="black", zorder=3))
        ax.text(X + 1, 1.32, "$K$", ha="center", va="bottom")
        ax.plot([X, X + 2], [1.0, 1.0], color="black", lw=1.0, zorder=1)
ax.add_patch(Rectangle((0.87, 0.87), 0.26, 0.26, fc="black", zorder=3))
ax.plot([1.0, 2.0], [1.0, 1.0], color="black", lw=1.0, zorder=1)
ax.text(1.0, 1.32, r"$\mu$", ha="center", va="bottom")
ax.annotate("", xy=(5.3, 1.75), xytext=(2.7, 1.75), arrowprops=dict(arrowstyle="->", lw=1.0))
ax.text(4.0, 1.85, r"$\mu_{\to}$", ha="center", va="bottom")
ax.annotate("", xy=(6.7, 1.75), xytext=(9.3, 1.75), arrowprops=dict(arrowstyle="->", lw=1.0))
ax.text(8.0, 1.85, r"$\mu_{\leftarrow}$", ha="center", va="bottom")
ax.set_xlim(0.5, 2.0 * n_show + 0.6); ax.set_ylim(-0.85, 2.3); ax.set_aspect("equal"); ax.axis("off")
""")

nb.md(r"""
BP passes two messages along the chain:
- the **forward** message $\mu_{\to}^k$ carries what $x_1,\dots,x_k$ say about $a_k$;
- the **backward** message $\mu_{\leftarrow}^k$ carries what $x_{k+1},\dots,x_L$ say about it.

They satisfy
$$\mu_{\to}^{k}(a)\ \propto\ \ell_t(x_k\mid a)\int K(a\mid a')\,\mu_{\to}^{k-1}(a')\,da',\qquad
\mu_{\leftarrow}^{k}(a)\ \propto\ \int K(a'\mid a)\,\ell_t(x_{k+1}\mid a')\,\mu_{\leftarrow}^{k+1}(a')\,da'.$$
The posterior of $a_k$ is proportional to $\mu_{\to}^k\,\mu_{\leftarrow}^k$. Its mean is $\mathbb E[a_k\mid x]$, and Tweedie's formula turns that into the score.

Two properties make this the right tool:
- it holds for **any kernel**;
- the noise level enters **only through** $\ell_t$, so one kernel gives the score at every $t$.

## 2. On a tree, BP is exact: a check by brute force

Take a chain with three states, $\{-1,0,1\}$, a random transition matrix and $L=6$ sites. There are $3^6=729$ sequences, so the posterior marginals can be computed by summing over all of them. BP uses the same recursion as above, with sums in place of integrals.
""")

nb.code(r"""
states = np.array([-1.0, 0.0, 1.0])
P = rng.dirichlet(2 * np.ones(3), size=3).T          # P[i, j] = P(next = i | now = j); columns sum to 1
p1 = np.array([0.3, 0.4, 0.3])
n_sites, t = 6, 0.4
c, d = cl.noise_scales(t)
s = [rng.choice(3, p=p1)]
for _ in range(n_sites - 1):
    s.append(rng.choice(3, p=P[:, s[-1]]))
x = c * states[s] + np.sqrt(d) * rng.standard_normal(n_sites)
lik = np.exp(-(x[:, None] - c * states) ** 2 / (2 * d))          # l_t(x_k | state), [L, 3]

fwd, bwd = np.zeros((n_sites, 3)), np.ones((n_sites, 3))           # BP
fwd[0] = p1 * lik[0]
for k in range(1, n_sites):
    fwd[k] = lik[k] * (P @ fwd[k - 1]); fwd[k] /= fwd[k].sum()
for k in range(n_sites - 2, -1, -1):
    bwd[k] = P.T @ (lik[k + 1] * bwd[k + 1]); bwd[k] /= bwd[k].sum()
bp = fwd * bwd / (fwd * bwd).sum(axis=1, keepdims=True)

brute = np.zeros((n_sites, 3))                                     # brute force over the 729 sequences
for seq in itertools.product(range(3), repeat=n_sites):
    p = p1[seq[0]] * np.prod([P[seq[k + 1], seq[k]] for k in range(n_sites - 1)])
    p *= np.prod([lik[k, seq[k]] for k in range(n_sites)])
    brute[np.arange(n_sites), seq] += p
brute /= brute.sum(axis=1, keepdims=True)

print("posterior marginals by BP:"); print(bp.round(4))
print("max |BP - brute force| =", np.abs(bp - brute).max())
""")

nb.md(r"""
They agree to round-off. The brute force costs $3^L$ terms; BP costs $L\times3^2$.

## 3. Gaussian kernel: BP is the Kalman smoother

When the kernel and $\mu$ are Gaussian, every message stays Gaussian, so BP only needs to pass a mean and a variance.
- The forward pass is the **Kalman filter**.
- The backward pass is the **Rauch–Tung–Striebel smoother**.

The cost is $O(L)$. Below, the smoother is checked against the closed form $\mathbb E[a\mid x]=e^{-t}\Sigma_0\Sigma_t^{-1}x$ from notebook 1. That closed form costs $O(L^3)$ and forms the dense matrix.
""")

nb.code(r"""
def kalman_smoother(x, t, alpha=cl.ALPHA):
    # E[a | x] for a batch of noisy Gaussian AR(1) chains, by the Kalman filter and the RTS smoother
    c, d = cl.noise_scales(t)
    q = 1 - alpha**2
    B, n = x.shape
    m, P = np.zeros((B, n)), np.zeros(n)                       # filtered mean and variance
    m_pred, P_pred = np.zeros((B, n)), np.ones(n)              # predicted (prior) mean and variance
    for k in range(n):
        if k:
            m_pred[:, k], P_pred[k] = alpha * m[:, k - 1], alpha**2 * P[k - 1] + q
        gain = P_pred[k] * c / (c**2 * P_pred[k] + d)
        m[:, k] = m_pred[:, k] + gain * (x[:, k] - c * m_pred[:, k])
        P[k] = (1 - gain * c) * P_pred[k]
    ms = m.copy()                                              # smoothed mean, backward
    for k in range(n - 2, -1, -1):
        J = P[k] * alpha / P_pred[k + 1]
        ms[:, k] = m[:, k] + J * (ms[:, k + 1] - m_pred[:, k + 1])
    return ms

A = cl.sample_chain(rng, 8, "gaussian")
t = 0.3
c, d = cl.noise_scales(t)
x = cl.add_noise(rng, A, t)
S0 = cl.ar1_cov()
closed = c * (S0 @ np.linalg.solve(c**2 * S0 + d * np.eye(cl.L), x.T)).T
print("max |Kalman smoother - closed form| =", np.abs(kalman_smoother(x, t) - closed).max())
""")

nb.md(r"""
## 4. Any kernel: BP on a grid

For a non-Gaussian kernel the messages have no closed form, so we store each one by its values on a grid.
- **The grid:** $n$ equally spaced points $u_1,\dots,u_n$ on $[-8,8]$, with trapezoid weights $w_i$, so that $\int f\approx\sum_iw_if(u_i)$.
- **The kernel** becomes the matrix $K_{ij}=K(u_i\mid u_j)$: column $j$ is the current value, row $i$ the next one.
- **Each BP step** becomes a matrix–vector product, so one sequence costs $O(L\,n^2)$.

Here is the recursion exactly as written above, one sequence at a time. Each message is divided by its total mass after every step. That keeps the numbers finite (a product of 32 densities underflows fast) and changes nothing else, because the posterior is normalised at the end.
""")

nb.code(r"""
def bp_posterior_mean(x, t, log_K, log_mu, u, w):
    # E[a_k | x] for every site of ONE noisy sequence x, by BP on the grid u (weights w)
    c, d = cl.noise_scales(t)
    K = np.exp(log_K)                                  # K[i, j] = K(u_i | u_j)
    lik = np.exp(-(x[:, None] - c * u) ** 2 / (2 * d))  # l_t(x_k | u_i), up to a constant
    n_sites = len(x)
    fwd, bwd = np.zeros((n_sites, len(u))), np.ones((n_sites, len(u)))
    fwd[0] = np.exp(log_mu) * lik[0]
    fwd[0] /= fwd[0] @ w
    for k in range(1, n_sites):                        # forward: l(x_k | u_i) sum_j K(u_i | u_j) fwd(u_j) w_j
        fwd[k] = lik[k] * (K @ (fwd[k - 1] * w))
        fwd[k] /= fwd[k] @ w
    for k in range(n_sites - 2, -1, -1):               # backward: sum_i K(u_i | u_j) l(x_{k+1} | u_i) bwd(u_i) w_i
        bwd[k] = K.T @ (lik[k + 1] * bwd[k + 1] * w)
        bwd[k] /= bwd[k] @ w
    belief = fwd * bwd
    belief /= (belief @ w)[:, None]                    # posterior density of every site
    return belief @ (u * w)

u, w = cl.make_grid(401)
log_K, log_mu = cl.log_kernel(u, "laplace"), cl.log_normal_law(u)
A = cl.sample_chain(rng, 4, "laplace")
t = 0.2
x = cl.add_noise(rng, A, t)
mine = np.array([bp_posterior_mean(xi, t, log_K, log_mu, u, w) for xi in x])
print("this function vs the batched one in chainlab:  ", np.abs(mine - cl.grid_bp(x, t, log_K, log_mu, u, w)["mean"]).max())

from markov_score import bp_minimal, bp_grid                       # the code behind the paper's experiments
pkg_min = np.array([bp_minimal.posterior_mean(xi, t, np.exp(log_K), np.exp(log_mu), u, w) for xi in x])
pkg_batch, _ = bp_grid.grid_bp_batch(u, w, log_K, x, *map(float, cl.noise_scales(t)), log_mu=log_mu)
print("this function vs markov_score.bp_minimal:       ", np.abs(mine - pkg_min).max())
print("this function vs markov_score.bp_grid (batched):", np.abs(mine - pkg_batch).max())
""")

nb.md(r"""
The textbook loop, the batched version in `chainlab.py` and the two implementations behind the paper's experiments agree to round-off.

## 5. How accurate is the grid? (1) The Gaussian chain, against Kalman

On the Gaussian chain grid BP can be compared with the exact score. We do this on 64 sequences, at noise levels down to $t=0.002$, with 101, 201 and 401 grid points.
""")

nb.code(r"""
levels = np.geomspace(0.002, 3.0, 16)
A = cl.sample_chain(rng, 64, "gaussian")
fig, ax = plt.subplots(figsize=(4.2, 2.7))
for n, color, marker in zip((101, 201, 401), cl.fs.BLUE_RAMP[0::2], "o^s"):
    u_, w_ = cl.make_grid(n)
    err = []
    for t in levels:
        x = cl.add_noise(rng, A, t)
        s = cl.bp_score(x, t, cl.log_kernel(u_, "gaussian"), cl.log_normal_law(u_), u_, w_)
        err.append(max(cl.rel_error(s, cl.linear_score(x, t, cl.ar1_cov())), 1e-17))
    ax.loglog(levels, err, marker=marker, color=color, ms=3.5, lw=1.0, label=f"$n={n}$")
ax.axvline(0.05, color=cl.GREY, ls=":", lw=0.8)
ax.set_ylim(1e-17, 1.0)
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("relative score error")
ax.legend(loc="upper right", frameon=False)
""")

nb.md(r"""
- Above a threshold the grid is exact to double precision. The trapezoid rule on a smooth, fast-decaying integrand converges faster than any power of the spacing.
- Below the threshold the likelihood $\ell_t$ becomes narrower than the grid spacing, and BP breaks down. Its width is $\sqrt{\Delta_t}/e^{-t}$ in $a$ units.
- With 401 points the threshold is well below the smallest level the paper uses, $t=0.05$ (dotted line).

## 6. How accurate is the grid? (2) The Laplace chain, by refinement

The Laplace chain has no closed form, so we refine the grid instead: every grid against a reference with 1601 points. The Laplace kernel has a kink, so the convergence is not spectral as it was for the Gaussian kernel. This is the check that limits the grid.
""")

nb.code(r"""
A = cl.sample_chain(rng, 64, "laplace")
grids = {n: cl.make_grid(n) for n in (101, 201, 401, 801, 1601)}
err = {n: [] for n in (101, 201, 401, 801)}
for t in cl.T_LEVELS:
    x = cl.add_noise(rng, A, t)
    s = {n: cl.bp_score(x, t, cl.log_kernel(u_), cl.log_normal_law(u_), u_, w_) for n, (u_, w_) in grids.items()}
    for n in err:
        err[n].append(cl.rel_error(s[n], s[1601]))

fig, ax = plt.subplots(figsize=(4.2, 2.7))
for n, color, marker in zip(err, cl.fs.BLUE_RAMP[1:], "o^sD"):
    ax.loglog(cl.T_LEVELS, err[n], marker=marker, color=color, ms=3.5, lw=1.0, label=f"$n={n}$")
ax.set_ylim(1e-10, 3e-2)
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("change of the score")
ax.legend(loc="lower left", frameon=False, ncol=2)
print("relative change of the score at t = 0.05:", {n: f"{e[0]:.1e}" for n, e in err.items()})
""")

nb.md(r"""
- Each doubling of $n$ divides the change by 25 to 40 at $t=0.05$ (from $8\times10^{-3}$ at $n=101$ to $3\times10^{-7}$ at $n=801$). The kink does not make the grid slow in practice.
- The paper's grid ($n=401$) is within about $10^{-5}$ of the limit at $t=0.05$, and closer at larger $t$. The paper quotes $10^{-5}$, against 801 points.
- Every learned kernel in notebooks 3 and 4 is compared on one shared grid, so the comparison is fair whatever the grid.

## 7. Cost: linear in $L$, quadratic in $n$

One BP pass costs $O(L\,n^2)$ per sequence. The quadratic term is the matrix–vector product with the kernel; in a batch it becomes a matrix–matrix product, which is what makes BP cheap in practice. Here we time a batch of 64 sequences (best of five runs).
""")

nb.code(r"""
def best_time(f, repeats=5):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best

ns, Ls = [101, 201, 401, 801, 1601], [16, 32, 64, 128, 256]
time_n, time_L = [], []
for n in ns:
    u_, w_ = cl.make_grid(n)
    x = cl.add_noise(rng, cl.sample_chain(rng, 64, "laplace"), 0.3)
    time_n.append(best_time(lambda: cl.grid_bp(x, 0.3, cl.log_kernel(u_), cl.log_normal_law(u_), u_, w_)))
u_, w_ = cl.make_grid(201)
for n_sites in Ls:
    x = cl.add_noise(rng, cl.sample_chain(rng, 64, "laplace", n_sites=n_sites), 0.3)
    time_L.append(best_time(lambda: cl.grid_bp(x, 0.3, cl.log_kernel(u_), cl.log_normal_law(u_), u_, w_)))

ms_n, ms_L = 1e3 * np.array(time_n) / 64, 1e3 * np.array(time_L) / 64     # milliseconds per sequence
fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.8, 2.4))
ax[0].loglog(ns, ms_n, "o", color=cl.BLUE)
ax[0].loglog(ns, ms_n[-1] * (np.array(ns) / ns[-1]) ** 2, color=cl.GREY, ls="--", lw=0.9, label="$n^2$")
ax[0].set_xlabel("grid points $n$"); ax[0].set_ylabel("milliseconds per sequence")
ax[0].legend(loc="upper left", frameon=False)
ax[1].loglog(Ls, ms_L, "o", color=cl.BLUE)
ax[1].loglog(Ls, ms_L[-1] * np.array(Ls) / Ls[-1], color=cl.GREY, ls="--", lw=0.9, label="$L$")
ax[1].set_xlabel("sites $L$")
ax[1].legend(loc="upper left", frameon=False)
for a_, ticks in ((ax[0], ns), (ax[1], Ls)):
    a_.set_xticks(ticks); a_.set_xticklabels([str(v) for v in ticks]); a_.xaxis.set_minor_locator(plt.NullLocator())
    a_.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a_.yaxis.set_minor_formatter(plt.NullFormatter())
cl.panel(ax[0], "a"); cl.panel(ax[1], "b")
for n, s_ in zip(ns, ms_n):
    print(f"n = {n:4d}: {s_:6.2f} ms per sequence of length 32")
""")

nb.md(r"""
Small grids are dominated by fixed overheads; from a few hundred points on, the time grows as $n^2$. The cost grows linearly in $L$.

## 8. One kernel, every noise level

The noise level enters BP only through the likelihood $\ell_t$. So the same kernel denoises at every $t$, and nothing has to be learned per noise level. Here one Laplace sequence is shown at three levels:
- the clean sequence (black);
- the noisy observation rescaled to the clean units, $x/e^{-t}$ (dots);
- BP's posterior mean with a band of $\pm2$ posterior standard deviations (orange).
""")

nb.code(r"""
u, w = cl.make_grid(401)
log_K, log_mu = cl.log_kernel(u, "laplace"), cl.log_normal_law(u)
a0 = cl.sample_chain(rng, 1, "laplace")
k = np.arange(1, cl.L + 1)
fig, ax = plt.subplots(1, 3, figsize=(cl.FULL_W, 2.2), sharey=True)
for a_, t, letter in zip(ax, (0.1, 0.5, 1.5), "abc"):
    x = cl.add_noise(rng, a0, t)
    r = cl.grid_bp(x, t, log_K, log_mu, u, w)
    sd = np.sqrt(r["var"][0])
    a_.fill_between(k, r["mean"][0] - 2 * sd, r["mean"][0] + 2 * sd, color=cl.ORANGE, alpha=0.2, lw=0)
    a_.plot(k, x[0] / np.exp(-t), "o", color=cl.GREY, ms=2.5, label=r"$x/e^{-t}$")
    a_.plot(k, a0[0], color="black", lw=1.2, label="clean $a$")
    a_.plot(k, r["mean"][0], color=cl.ORANGE, lw=1.4, label=r"$\mathbb{E}[a\mid x]$")
    a_.set_xlim(1, cl.L); a_.set_ylim(-5.5, 5.5); a_.set_xlabel("site $k$"); a_.set_title(rf"$t={t:g}$")
    cl.panel(a_, letter)
ax[0].set_ylabel("value")
ax[0].legend(loc="lower left", frameon=False, fontsize=8, ncol=3, handlelength=1.2, columnspacing=0.8)
""")

nb.md(r"""
At small noise the posterior mean follows the data closely. At large noise the observations say little: the posterior mean falls back towards the prior and the band widens. The kernel is the same in all three panels.

## 9. BP also gives the posterior of every pair

Learning the kernel (notebook 3) needs one more output: the posterior of each pair of neighbouring sites. It comes from the same messages,
$$\xi_k(a,a')\ \propto\ \mu_{\to}^k(a)\,K(a'\mid a)\,\ell_t(x_{k+1}\mid a')\,\mu_{\leftarrow}^{k+1}(a').$$
Summed over links and sequences, $\Xi(a,a')=\sum_{d,k}\xi_k^{(d)}(a,a')$ is the **expected number of transitions** from $a$ to $a'$ in the clean data, given what the noisy data show.

Below, $\Xi$ is computed from 512 noisy sequences, each at its own noise level, with the true kernel. It is shown next to the histogram of the transitions of the same sequences before noising. With the true kernel, $\Xi$ is an unbiased estimate of the clean counts: averaged over the noise, it equals them in expectation.
""")

nb.code(r"""
u, w = cl.make_grid(201)
log_K, log_mu = cl.log_kernel(u, "laplace"), cl.log_normal_law(u)
A = cl.sample_chain(rng, 512, "laplace")
t_each = rng.choice(cl.T_LEVELS, size=len(A))                     # each sequence at its own level
x = cl.add_noise(rng, A, t_each)
Xi = cl.grid_bp(x, t_each, log_K, log_mu, u, w, pairs=True)["Xi"]
print(f"total expected transitions: {Xi.sum():.6f} = 512 x 31 = {512 * 31}")

h = u[1] - u[0]
edges = np.append(u - h / 2, u[-1] + h / 2)
H, _, _ = np.histogram2d(A[:, 1:].ravel(), A[:, :-1].ravel(), bins=[edges, edges])   # H[i, j]: u_j -> u_i

fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.8, 2.9), sharey=True)
for a_, M, letter in ((ax[0], H, "a"), (ax[1], Xi, "b")):
    im = a_.imshow(np.maximum(M, 1e-3), origin="lower", extent=[-8, 8, -8, 8], cmap="Greys",
                   norm=LogNorm(1e-2, M.max()))
    a_.set_xlim(-4, 4); a_.set_ylim(-4, 4); a_.set_xlabel("$a_k$")
    cl.panel(a_, letter)
ax[0].set_ylabel("$a_{k+1}$")
fig.colorbar(im, ax=list(ax), shrink=0.9, pad=0.02, label="count").ax.minorticks_off()
""")

nb.md(r"""
(a) shows the histogram of the clean transitions, which in practice we never see. (b) shows $\Xi$, computed from the noisy sequences alone. Both concentrate along the line $a_{k+1}=\alpha a_k$. $\Xi$ is smoother: the noise blurs each transition, and BP spreads it over its possible origins.

## Summary

- The posterior of a noisy Markov chain is a tree, so BP is exact (Section 2: equal to brute force).
- **Gaussian kernel:** BP is the Kalman smoother, $O(L)$, exact.
- **Any kernel:** BP on a grid costs $O(L\,n^2)$.
  - It matches the exact Gaussian score to round-off for $t\ge0.05$ at $n=401$.
  - On the Laplace chain it is within about $10^{-5}$ of the continuum limit.
- **One kernel, every $t$:** the noise level enters only through $\ell_t$.
- **Pairs:** BP also gives $\Xi$, the expected transition counts. That is all that learning the kernel needs.

Notebook 3 uses $\Xi$ to learn the kernel from noisy data, and compares the result with neural denoisers.
""")

if __name__ == "__main__":
    nb.build("02_belief_propagation.ipynb")
