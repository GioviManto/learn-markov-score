"""Notebook 4: the stochastic Allen-Cahn field, the neural kernel, maximum likelihood against EM (paper Section 6, E58).

    .venv/bin/python tools/notebooks/nb04_allen_cahn.py
"""
from engine import Notebook

nb = Notebook()

nb.md(r"""
# 4 · The Allen–Cahn field: a neural kernel, by maximum likelihood and by EM

This notebook covers Section 6 of the paper and experiment E58.
- **The data.** The stochastic Allen–Cahn equation describes a field relaxing in a double-well potential. On a lattice, its stationary law is a nearest-neighbour Markov chain, so everything in notebooks 2 and 3 applies.
- **What is new.** The *shape* of the conditional law $K(a'\mid a)$ depends on the current value $a$. A shift kernel, which has a linear drift and the same innovation at every $a$, is then no better than the linear denoiser. The kernel family has to be able to represent the data.
- **The neural energy kernel** $K_\theta(a'\mid a)\propto e^{-E_\theta(a,a')}$ assumes nothing about the shape. We learn it from the same sequences in two ways:
  - **ML:** maximum likelihood on the clean sequences, where the transitions are observed;
  - **EM:** EM through BP on the noisy sequences, as in notebook 3.

  Both use the same M-step; they differ only in where the transition counts $\Xi$ come from.
- **The paper's numbers:**
  - the table of kernel families against the best network, rebuilt from the frozen runs;
  - E58, the clean-data neural kernel against networks at $N$ up to 32,768.
""")

nb.code(r"""
import glob, importlib.util, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import chainlab as cl
from markov_score.field import Phi4Chain

cl.style()
torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(4)
torch.manual_seed(4)
cells = {c["cell"]: c for c in json.load(open(cl.REPO / "outputs/E32/cells.json"))}
""")

nb.md(r"""
## 1. From the equation to a chain

The stochastic Allen–Cahn equation, at temperature $\Theta$ and with space-time white noise $\eta$, is
$$\partial_\tau\phi=\partial_x^2\phi-V'(\phi)+\sqrt{2\Theta}\,\eta,\qquad V(\phi)=\tfrac14(\phi^2-1)^2.$$
On a lattice of spacing $h$, its stationary law is
$$p(\phi)\ \propto\ \exp\Big(-\frac1\Theta\sum_i\Big[\frac{(\phi_{i+1}-\phi_i)^2}{2h}+hV(\phi_i)\Big]\Big).$$
Every term couples at most two neighbouring sites, so a snapshot of the field is **exactly** a Markov chain in the site index. Its kernel comes from the transfer operator
$$T(\phi,\phi')=e^{-hV(\phi)/2\Theta}\,e^{-(\phi'-\phi)^2/2\Theta h}\,e^{-hV(\phi')/2\Theta}.$$
- $T$ is symmetric and positive. Its top eigenvalue $\lambda_0$ has a positive eigenfunction $\psi_0$ (Perron–Frobenius).
- The chain has stationary law $\pi=\psi_0^2$ and kernel $K(\phi'\mid\phi)=T(\phi,\phi')\,\psi_0(\phi')/\big(\lambda_0\psi_0(\phi)\big)$.
- Rearranged, $K(\phi'\mid\phi)\propto\mathcal N(\phi';\phi,\Theta h)\,g(\phi')$: a Gaussian random-walk step, tilted by a function $g$ of the arrival point.
- The lag-1 correlation of the slowest mode is $\lambda_1/\lambda_0$, the analogue of the AR(1) coefficient.

We standardise the field, $a=\phi/s$ with $s^2=\mathrm{Var}_\pi(\phi)$, so that it has unit variance like the chains of notebooks 1–3. The cell below does the eigen-decomposition by hand for the paper's cold cell, $\Theta=0.3$ and $h=1$. It then checks the result against the cell file of experiment E32.
""")

nb.code(r"""
Theta, h_lat = 0.3, 1.0
phi = np.linspace(-12, 12, 2401)                       # a fine grid in physical units
wf = np.full(phi.size, phi[1] - phi[0]); wf[[0, -1]] /= 2
V = 0.25 * (phi**2 - 1) ** 2
logT = -(h_lat / (2 * Theta)) * (V[:, None] + V[None, :]) - (phi[:, None] - phi[None, :]) ** 2 / (2 * Theta * h_lat)
lam, vec = np.linalg.eigh(np.exp(logT) * np.sqrt(wf)[:, None] * np.sqrt(wf)[None, :])   # symmetrised operator
psi0 = np.abs(vec[:, -1]) / np.sqrt(wf)                 # top eigenfunction (one sign, Perron-Frobenius)
pi_phi = psi0**2 / (psi0**2 * wf).sum()                 # stationary law of phi
s = np.sqrt((phi**2 * pi_phi * wf).sum())
kurt = (phi**4 * pi_phi * wf).sum() / s**4 - 3

ref = cells["T0.3_h1_L32"]
print(f"lag-1 correlation lambda_1/lambda_0: {lam[-2] / lam[-1]:.6f}   (E32: {ref['rho1']:.6f})")
print(f"scale s:                             {s:.6f}   (E32: {ref['scale']:.6f})")
print(f"excess kurtosis of the site law:     {kurt:.4f}    (E32: {ref['excess_kurtosis']:.4f})")
""")

nb.md(r"""
The lattice spacing $h=1$ was chosen so that neighbouring sites have correlation 0.85, as on the Laplace chain.

From here on, the kernel on the BP grid comes from the package (`markov_score.field.Phi4Chain`). It does exactly this, and also handles the far tail, where $\psi_0$ falls below what the eigensolver can resolve. Two checks on the grid: every column of $K$ is a density, and $\pi$ is invariant, $\int K(a'\mid a)\,\pi(a)\,da=\pi(a')$.
""")

nb.code(r"""
u, w = cl.make_grid(201)
chain = Phi4Chain(Theta, h_lat)
log_K_true = chain.log_transition_matrix(u)           # log K(u_i | u_j), the convention of chainlab
log_pi = chain.log_stationary(u)                       # -inf where the field never goes
K_true, pi_u = np.exp(log_K_true), np.exp(log_pi)
reach = np.isfinite(log_pi)
print(f"reachable grid points: {reach.sum()} of {len(u)}, |a| <= {np.abs(u[reach]).max():.2f}")
print("max |sum_i w_i K(u_i|u_j) - 1| over reachable u_j:", np.abs((w @ K_true)[reach] - 1).max())
print("max |K pi - pi| / max pi:", np.abs(K_true @ (w * pi_u) - pi_u).max() / pi_u.max())
""")

nb.md(r"""
## 2. What the field looks like

In the figure:
- (a) the law of one site at the paper's four temperatures, with the spacing chosen at each temperature so that the correlation stays 0.85;
- (b) the kernel $K(a'\mid a)$ at $\Theta=0.3$, at $a=0$ and at the right well, against the Gaussian chain with the same correlation (dashed);
- (c) one exact sample of 128 sites at $\Theta=0.3$; the dotted lines are the two wells, $a=\pm1/s$.
""")

nb.code(r"""
fig, ax = plt.subplots(1, 3, figsize=(cl.FULL_W, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.5]})
grid_plot = np.linspace(-3, 3, 601)
for name, color in zip(("T0.3_h1_L32", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32"), cl.fs.BLUE_RAMP[4::-1]):
    c = cells[name]
    ax[0].plot(grid_plot, np.exp(Phi4Chain(c["T"], c["h"]).log_stationary(grid_plot)), color=color,
               label=rf"$\Theta={c['T']:g}$")
ax[0].set_xlim(-3, 3); ax[0].set_ylim(0, 0.64); ax[0].set_xlabel("$a$"); ax[0].set_ylabel(r"$\pi(a)$")
ax[0].legend(loc="upper center", frameon=False, fontsize=8, handlelength=1.0, ncol=2, columnspacing=0.8)

a_well = 1 / chain.scale
rho1 = chain.rho
for a0, color in ((0.0, cl.BLUE), (a_well, cl.ORANGE)):
    k_slice = np.exp(chain.log_transition_matrix(np.array([a0]), grid_plot)[:, 0])
    ax[1].plot(grid_plot, k_slice, color=color, label=f"$a={a0:.2f}$")
    gauss = np.exp(-(grid_plot - rho1 * a0) ** 2 / (2 * (1 - rho1**2))) / np.sqrt(2 * np.pi * (1 - rho1**2))
    ax[1].plot(grid_plot, gauss, color=color, ls="--", lw=1.0)
ax[1].set_xlim(-3, 3); ax[1].set_ylim(0, None); ax[1].set_xlabel("$a'$"); ax[1].set_ylabel(r"$K(a'\mid a)$")
ax[1].legend(loc="upper left", frameon=False, fontsize=8, handlelength=1.2)

sample = chain.sample_batch(rng, 1, 128)[0]
ax[2].plot(np.arange(1, 129), sample, color="black", lw=1.0)
for y in (a_well, -a_well):
    ax[2].axhline(y, color=cl.GREY, ls=":", lw=0.9)
ax[2].set_xlim(1, 128); ax[2].set_ylim(-2.6, 2.6); ax[2].set_xlabel("site $k$"); ax[2].set_ylabel("$a_k$")
for a_, letter in zip(ax, "abc"):
    cl.panel(a_, letter)
""")

nb.md(r"""
- **(a)** At low temperature the field sits in one well or the other, so the law of one site is bimodal. At high temperature the two wells merge.
- **(b)** This is the important panel.
  - From $a=0$ (blue), on the barrier, the next value is pulled towards both wells. The kernel is much wider than the Gaussian and **flat-topped**, with two shallow bumps.
  - From a well (orange) the next value is held there, and the kernel is **narrower** than the Gaussian.
  - The Gaussian chain (dashed) has the same shape at every $a$, only shifted.
- **(c)** The sample shows long domains in each well, joined by sharp kinks.

## 3. Why shift kernels fail here

A shift kernel assumes $a'=\alpha a+\varepsilon$ with $\varepsilon$ independent of $a$. That means a linear conditional mean and the same spread at every $a$. Here is the true conditional mean and standard deviation of the field kernel, against what any shift kernel with the same correlation would give:
""")

nb.code(r"""
m = (w * u) @ K_true                                   # E[a' | a = u_j]
sd = np.sqrt(np.maximum((w * u**2) @ K_true - m**2, 0))
sel = reach & (np.abs(u) <= 2.4)
fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.75, 2.4))
ax[0].plot(u[sel], m[sel], color="black", label="field")
ax[0].plot(u[sel], rho1 * u[sel], color=cl.GREY, ls="--", label="linear")
ax[0].set_xlabel("$a$"); ax[0].set_ylabel(r"$\mathbb{E}[a'\mid a]$")
ax[0].legend(loc="upper left", frameon=False)
ax[1].plot(u[sel], sd[sel], color="black")
ax[1].axhline(np.sqrt(1 - rho1**2), color=cl.GREY, ls="--")
ax[1].set_xlabel("$a$"); ax[1].set_ylabel(r"$\mathrm{sd}[a'\mid a]$"); ax[1].set_ylim(0, None)
cl.panel(ax[0], "a"); cl.panel(ax[1], "b")
""")

nb.md(r"""
The drift is not linear: it pushes towards the nearest well. The spread is not constant either: it is largest on the barrier at $a=0$ and smallest in the wells.

So the best shift kernel is close to a Gaussian chain, and BP with a Gaussian kernel is a linear denoiser. That is why, in the paper's table (Section 7 below), the shift mixture of notebook 3 lands at the linear floor: 1.004 times its error at $\Theta=0.3$. It does not collapse (all eight components are used). The family simply cannot represent the data, and no regulariser would fix that.

## 4. The neural energy kernel

The kernel is
$$K_\theta(a'\mid a)=\frac{e^{-E_\theta(a,a')}}{Z_\theta(a)},\qquad Z_\theta(a)=\sum_iw_i\,e^{-E_\theta(a,u_i)},$$
where $E_\theta:\mathbb R^2\to\mathbb R$ is a small MLP with layers $2\to16\to16\to1$, SiLU activations and 337 parameters. This is E58's headline width.
- **Normalised on the grid**, so every column is a density of the discretised model, the one BP uses.
- **No shape assumed:** no Gaussian part, no symmetry, no reversibility, nothing about the field.
- **The last layer starts at zero**, so the first kernel is uniform and everything it learns comes from the data.

The code follows `src/markov_score/energy_kernel.py`: inputs scaled by $2/8$, float64.
""")

nb.code(r"""
class Energy(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, a, a_next):
        return self.net(torch.stack([a, a_next], dim=-1) / 4)[..., 0]

u_t, logw_t = torch.as_tensor(u), torch.as_tensor(np.log(w))
NEXT, NOW = torch.meshgrid(u_t, u_t, indexing="ij")    # entry [i, j] is the transition u_j -> u_i

def log_kernel(energy):
    E = energy(NOW, NEXT)
    return -E - torch.logsumexp(logw_t[:, None] - E, dim=0, keepdim=True)

def neg_Q(energy, Xi):
    # -Q(theta) per transition: the cross-entropy of the counts Xi under the kernel
    return -(Xi * log_kernel(energy)).sum() / Xi.sum()

def invariant_law(log_K, iters=300):
    # log of the stationary law of a kernel on the grid (the law BP gives the first site)
    P = np.exp(log_K) * w[:, None]
    p = np.exp(cl.log_normal_law(u)) * w; p /= p.sum()
    for _ in range(iters):
        p = P @ p; p /= p.sum()
    return np.log(np.maximum(p / w, 1e-300))

print("parameters:", sum(p.numel() for p in Energy().parameters()))
""")

nb.md(r"""
## 5. One kernel, two ways to learn it

Both routes maximise the same $Q(\theta)=\sum_{ij}\Xi_{ij}\log K_\theta(u_i\mid u_j)$ by Adam steps through the network and its normaliser. They differ only in $\Xi$.
- **ML, clean data.** The transitions are observed, so $\Xi$ is their histogram, computed once. Each pair is split linearly between its four nearest grid cells. BP never appears in training; it is needed only to compute the score afterwards.
- **EM, noisy data.** Each iteration runs BP with the current kernel to get $\Xi$ (E-step), then takes 10 Adam steps on $Q$ (M-step).
  - The first site gets the kernel's own stationary law.
  - BP is never differentiated through.

The data are 512 sequences of 32 sites, drawn with the package's exact sampler:
- ML sees them clean;
- EM sees one noisy copy of each, at one of the twelve levels.

A validation set, scored with the exact score, picks the checkpoint for both routes.
""")

nb.code(r"""
A = chain.sample_batch(rng, 512 + 128 + 256, cl.L)
A_train, A_val, A_test = A[:512], A[512:640], A[640:]
t_train = rng.choice(cl.T_LEVELS, size=len(A_train))
X_train = cl.add_noise(rng, A_train, t_train)

val = []
for t in cl.T_LEVELS:
    x = cl.add_noise(rng, A_val, t)
    val.append((t, x, cl.bp_score(x, t, log_K_true, log_pi, u, w)))

def val_error(log_K):
    log_mu = invariant_law(log_K)
    num = sum(((cl.bp_score(x, t, log_K, log_mu, u, w) - s) ** 2).sum() for t, x, s in val)
    return float(np.sqrt(num / sum((s**2).sum() for _, _, s in val)))

def clean_counts(A):
    # histogram of the observed transitions u_j -> u_i, each pair split linearly over its four nearest grid cells
    n, h = len(u), u[1] - u[0]
    pos = np.clip((A - u[0]) / h, 0, n - 1 - 1e-9)
    i0 = np.floor(pos).astype(int); f = pos - i0
    Xi = np.zeros((n, n))
    for di in (0, 1):
        for dj in (0, 1):
            wt = (f[:, 1:] if di else 1 - f[:, 1:]) * (f[:, :-1] if dj else 1 - f[:, :-1])
            np.add.at(Xi, ((i0[:, 1:] + di).ravel(), (i0[:, :-1] + dj).ravel()), wt.ravel())
    return Xi

entropy = -(w * pi_u * (w[:, None] * K_true * np.where(K_true > 0, log_K_true, 0)).sum(0)).sum()
print(f"conditional entropy of the true kernel on the grid: {entropy:.4f} nats (the floor of -Q)")
""")

nb.code(r"""
# ML on the clean sequences
t0 = time.time()
energy_ml = Energy()
opt = torch.optim.Adam(energy_ml.parameters(), lr=1e-2)
Xi_clean = torch.as_tensor(clean_counts(A_train))
ml = dict(loss=[], curve={}, best=(np.inf, None))
for step in range(1, 2001):
    loss = neg_Q(energy_ml, Xi_clean)
    opt.zero_grad(); loss.backward(); opt.step()
    ml["loss"].append(loss.item())
    if step in (100, 250, 500, 750, 1000, 1250, 1500, 2000):
        with torch.no_grad():
            lk = log_kernel(energy_ml).numpy()
        ml["curve"][step] = val_error(lk)
        if ml["curve"][step] < ml["best"][0]:
            ml["best"] = (ml["curve"][step], lk)
print(f"ML: {time.time() - t0:.0f} s; validation error by step:",
      {k: round(v, 4) for k, v in ml["curve"].items()})
""")

nb.code(r"""
# EM on the noisy sequences
t0 = time.time()
energy_em = Energy()
opt = torch.optim.Adam(energy_em.parameters(), lr=1e-2)
em = dict(loglik=[], curve={}, best=(np.inf, None))
for it in range(1, 251):
    with torch.no_grad():
        lk = log_kernel(energy_em).numpy()
    r = cl.grid_bp(X_train, t_train, lk, invariant_law(lk), u, w, pairs=True)      # E-step
    em["loglik"].append(r["logZ"].mean())
    Xi = torch.as_tensor(r["Xi"])
    for _ in range(10):                                                              # M-step
        loss = neg_Q(energy_em, Xi)
        opt.zero_grad(); loss.backward(); opt.step()
    if it in (10, 25, 50, 75, 100, 125, 150, 200, 250):
        with torch.no_grad():
            lk = log_kernel(energy_em).numpy()
        em["curve"][it] = val_error(lk)
        if em["curve"][it] < em["best"][0]:
            em["best"] = (em["curve"][it], lk)
drops = np.diff(em["loglik"])
print(f"EM: {time.time() - t0:.0f} s; validation error by iteration:",
      {k: round(v, 4) for k, v in em["curve"].items()})
print(f"largest decrease of the log-likelihood between iterations: {max(0.0, -drops.min()):.2e} "
      f"(per sequence, out of {abs(em['loglik'][-1]):.1f})")
""")

nb.md(r"""
EM's log-likelihood dips slightly a few times (the largest dip is printed above). Two reasons:
- the M-step here is plain Adam, which can overshoot;
- the first site's law, the kernel's own stationary law, is not part of $Q$.

The experiments guard the M-step with step-halving, so that $Q$ never decreases (`energy_kernel.py`).

Both routes go through the same two phases (figure below):
1. **A plateau at the linear floor.** For the first several hundred Adam steps the kernel learns the correlation, a Gaussian-like kernel, and the score error sits at the linear denoiser's (dashed).
2. **A drop.** The kernel finds the two wells, and the error falls by an order of magnitude.

In the figure:
- (a) $-Q$ per transition during ML, against the conditional entropy of the true kernel (dotted), which is the lowest value $-Q$ can reach in expectation;
- (b) the validation score error against the number of Adam steps. For EM that is 10 steps per iteration.

**This plateau is what froze 23 of E58's 576 clean-data energy fits** (the docstring of `energy_kernel.py`). Their optimiser halved its learning rate on every rejected step and never let it grow back. The fits stopped at $Q\approx-0.84$, which is this plateau, with errors at the linear floor. Restarted, they climb to $Q\approx-0.73$, past the drop. The bug is fixed from E60 on (`fresh_on_reject`), but it is present in E58's frozen numbers (Section 7).
""")

nb.code(r"""
lin_val = float(np.sqrt(sum(((cl.linear_score(x, t, chain.covariance(cl.L)) - s) ** 2).sum() for t, x, s in val)
                        / sum((s**2).sum() for _, _, s in val)))
fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.8, 2.5))
ax[0].plot(np.arange(1, len(ml["loss"]) + 1), ml["loss"], color=cl.BLUE)
ax[0].axhline(entropy, color="black", ls=":", lw=0.9)
ax[0].set_xlabel("Adam step"); ax[0].set_ylabel(r"$-Q$ per transition")
ax[0].set_ylim(entropy - 0.02, ml["loss"][50])
ax[1].semilogy(list(ml["curve"]), list(ml["curve"].values()), "o-", color=cl.BLUE, ms=3.5, lw=1.0, label="ML, clean")
ax[1].semilogy([10 * k for k in em["curve"]], list(em["curve"].values()), "s-", color=cl.ORANGE, ms=3.5, lw=1.0,
               label="EM, noisy")
ax[1].axhline(lin_val, color=cl.GREY, ls="--", lw=0.9, label="linear floor")
ax[1].set_ylim(0.012, 2.0)
ax[1].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax[1].set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
ax[1].yaxis.set_minor_formatter(plt.NullFormatter())
ax[1].set_xlabel("Adam steps"); ax[1].set_ylabel("validation error")
ax[1].legend(loc="upper right", frameon=False)
cl.panel(ax[0], "a"); cl.panel(ax[1], "b")
""")

nb.md(r"""
## 6. What the two kernels learned

The figure shows $\log K(a'\mid a)$, clipped at $-8$: the truth, the kernel learned by ML from clean data, and the kernel learned by EM from noisy data. The axes are the current value $a$ (horizontal) and the next value $a'$ (vertical). Below it are the conditional laws at $a=0$ and at the right well.
""")

nb.code(r"""
kernels = {"truth": log_K_true, "ML, clean": ml["best"][1], "EM, noisy": em["best"][1]}
fig, ax = plt.subplots(1, 3, figsize=(cl.FULL_W, 2.4), sharey=True)
for a_, (name, lk), letter in zip(ax, kernels.items(), "abc"):
    im = a_.imshow(np.clip(np.where(np.isfinite(lk), lk, -8), -8, None), origin="lower", extent=[-8, 8, -8, 8],
                   cmap="Greys", vmin=-8, vmax=float(np.nanmax(log_K_true)))
    a_.set_xlim(-2.5, 2.5); a_.set_ylim(-2.5, 2.5); a_.set_xlabel("$a$"); a_.set_title(name)
    cl.panel(a_, letter)
ax[0].set_ylabel("$a'$")
fig.colorbar(im, ax=list(ax), shrink=0.9, pad=0.02, label=r"$\log K$").ax.minorticks_off()

j0, jw = np.argmin(np.abs(u)), np.argmin(np.abs(u - a_well))
fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W * 0.75, 2.3))
for a_, j, letter in ((ax[0], j0, "a"), (ax[1], jw, "b")):
    for (name, lk), color, ls in zip(kernels.items(), ("black", cl.BLUE, cl.ORANGE), ("-", "--", "-.")):
        a_.plot(u, np.exp(lk[:, j]), color=color, ls=ls, label=name)
    a_.set_xlim(-2.5, 2.5); a_.set_ylim(0, None); a_.set_xlabel("$a'$"); a_.set_title(f"$a={u[j]:.2f}$")
    cl.panel(a_, letter)
ax[0].set_ylabel(r"$K(a'\mid a)$")
ax[1].legend(loc="upper left", frameon=False, fontsize=8)
""")

nb.md(r"""
Neither kernel had any shape built in.
- **ML** sees the transitions, and reproduces the truth closely: the flat top on the barrier, and the narrow law in the well.
- **EM** gets the well right, but rounds the flat top into a single peak. Through the noise it sees the barrier less sharply: each noisy sequence carries less information about the transitions than its clean version, and the counts $\Xi$ are soft.

## 7. Scores on test data

Now the scores themselves: 256 test sequences at the twelve levels, against the exact score (BP with the true kernel and its stationary law). The linear floor is the best linear denoiser with the chain's exact covariance.
""")

nb.code(r"""
methods = {"neural kernel, ML on clean data": ml["best"][1], "neural kernel, EM on noisy data": em["best"][1]}
score_fns = {name: (lambda x, t, lk=lk, lm=invariant_law(lk): cl.bp_score(x, t, lk, lm, u, w))
             for name, lk in methods.items()}
score_fns["best linear denoiser"] = lambda x, t: cl.linear_score(x, t, chain.covariance(cl.L))
per_level, pooled = cl.score_errors(score_fns, lambda x, t: cl.bp_score(x, t, log_K_true, log_pi, u, w),
                                    A_test, np.random.default_rng(44))
for name, v in pooled.items():
    print(f"{name:34s} {v:.4f}   ({v / pooled['best linear denoiser']:.3f} x the linear floor)")
print(f"EM / ML: {pooled['neural kernel, EM on noisy data'] / pooled['neural kernel, ML on clean data']:.1f}")

fig, ax = plt.subplots(figsize=(4.4, 2.7))
for (name, e), color, marker in zip(per_level.items(), (cl.BLUE, cl.ORANGE, cl.GREY), ("o", "s", "")):
    ax.loglog(cl.T_LEVELS, e, marker=marker or None, color=color, ms=3.5, lw=1.0, ls="-" if marker else "--",
              label={"neural kernel, ML on clean data": "ML, clean", "neural kernel, EM on noisy data": "EM, noisy",
                     "best linear denoiser": "linear floor"}[name])
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("relative score error")
ax.legend(loc="lower left", frameon=False)
""")

nb.md(r"""
- Both neural kernels are far below the linear floor at small and intermediate noise, where the field's nonlinearity matters.
- At large noise every score becomes linear, and the floor catches up. At the largest levels it is better: it is given the exact covariance, while the learned kernels only estimate it.
- From the same 512 sequences, **ML on the clean data is about 4 times more accurate than EM on the noisy data**. Clean sequences carry more information, and their M-step counts observed transitions instead of BP's soft counts. The frozen runs find a similar factor, 2.7–3.4 on the Laplace chain (Section 8).

## 8. The paper's numbers

### Kernel families against the best network (the paper's Table 1, rebuilt)

The paper's Table 1 compares kernel families learned by EM from noisy data (experiments E33 and E43) with the best network (the better of a window CNN and a transformer, each trained with two score-matching losses). Each entry is the relative score error divided by that of the best linear denoiser, averaged over 16 seeds. The cell below rebuilds the table from the frozen rows in `outputs/`.
""")

nb.code(r"""
def frame(pattern):
    return pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(cl.REPO / pattern)))], ignore_index=True)

kern = pd.concat([frame("outputs/hpc_E33k_s*/kernels.csv"), frame("outputs/hpc_E33q_s*/kernels.csv"),
                  frame("outputs/hpc_E43a_s*/kernels.csv")], ignore_index=True)
nets = frame("outputs/hpc_E33n_s*/nets.csv")
floor = pd.read_csv(cl.REPO / "outputs/hpc_E33o/oracles.csv")
floor = floor[floor.arm == "lmmse_true"].drop_duplicates(["cell", "seed"]).set_index(["cell", "seed"]).risk
field_cells = {"T0.3_h1_L32": 0.3, "T0.5_iso_L32": 0.5, "T1_iso_L32": 1, "T2_iso_L32": 2}
rows = {"em_pair_quartic": "site energy (5)", "em_tilted_spline": "tilted spline (25)",
        "em_loglinear": "log-linear 2-D (100)", "em_mdn": "MDN (1,516)", "em_mixture": "shift mixture (25)"}

def ratio(d):
    return float((d.risk.values / floor.loc[list(zip(d.cell, d.seed))].values).mean()) if len(d) else np.nan

def family_table(M):
    k = kern[kern.n_chains == M].drop_duplicates(["cell", "seed", "arm"])
    table = {label: {T: ratio(k[(k.arm == arm) & (k.cell == c)]) for c, T in field_cells.items()}
             for arm, label in rows.items()}
    n = nets[nets.n_chains == M]
    table["best network"] = {T: min(ratio(d) for _, d in n[n.cell == c].groupby(["arm", "arch"]))
                             for c, T in field_cells.items()}
    return pd.DataFrame(table).T.rename_axis("Theta", axis=1)

for M in (2048, 128):
    print(f"M = {M} training sequences: error / best linear denoiser, mean over 16 seeds")
    print(family_table(M).round(3).to_string(na_rep="-"), "\n")
""")

nb.md(r"""
At $M=2048$ these are exactly the numbers in the paper's Table 1. The finished draft generates that table from these same rows, plus three rows this notebook does not rebuild:
- the neural energy kernel learned by EM (E55, 8 seeds): 0.122 at $\Theta=0.3$;
- a free mixture of 2-D Gaussians (E60);
- a U-Net (E55).
- **Every family whose conditional law depends on $a$** beats the best network at every temperature. That includes two that know nothing about the field: the log-linear kernel (0.18 against 0.48 at $\Theta=0.3$) and the mixture density network.
- **The shift mixture** sits on the linear floor (about 1.00), as Section 3 predicts.
- **The site energy** has the form of the lattice action, with 5 parameters, and is best everywhere. It also returns the temperature to within 1%.
- **The same holds with 128 sequences.** The site energy at $M=128$ (0.14 at $\Theta=0.3$) is still 3.5 times better than the best network at $M=2048$.

### E58: the neural kernel by maximum likelihood, against networks, up to $N=32{,}768$

E58 fits the neural energy kernel (width 16, as above) by clean-data maximum likelihood on two field cells and on the Laplace chain. It compares it with:
- the global MLP and the window CNN, trained on the same clean sequences;
- the clean site energy (`pair_clean`);
- the clean shift mixture.

The cell below uses the registered reader, `tools/core/read_e58.py`. It checks that E58 ran on the same test sequences as E30 (Laplace) and E33 (field), then gives the verdicts on E58's predictions, which were registered before the runs.
""")

nb.code(r"""
spec = importlib.util.spec_from_file_location("read_e58", cl.REPO / "tools/core/read_e58.py")
read_e58 = importlib.util.module_from_spec(spec); spec.loader.exec_module(read_e58)
df = read_e58.load()
for key, (ok, detail) in read_e58.verdicts(df).items():
    print(f"{key}: {'CONFIRMED' if ok else 'FALSIFIED'} -- {detail}")
sizes = list(read_e58.SIZES)

def seed_stat(cell, arm, stat):
    return np.array([stat(read_e58._series(df, cell, arm, m)) for m in sizes])

print("\nseed means and medians of energy_h16, the neural kernel by clean ML:")
for cell in read_e58.CELLS:
    print(f"  {cell:12s} mean  ", seed_stat(cell, "energy_h16", np.mean).round(4))
    print(f"  {'':12s} median", seed_stat(cell, "energy_h16", np.median).round(4))
""")

nb.code(r"""
fig, ax = plt.subplots(1, 2, figsize=(cl.FULL_W, 2.7), sharey=True)
arms = (("energy_h16", "neural kernel", cl.BLUE, "o"), ("pair_clean", "site energy", cl.PINK, "v"),
        ("window", "window CNN", cl.GREEN, "^"), ("mlp", "global MLP", cl.ORANGE, "D"),
        ("mixture_clean", "shift mixture", cl.YELLOW, "s"))
for a_, (cell, title), letter in zip(ax, (("T0.3_h1_L32", r"$\Theta=0.3$"), ("T1_iso_L32", r"$\Theta=1$")), "ab"):
    for arm, label, color, marker in arms:
        a_.loglog(sizes, seed_stat(cell, arm, np.median), marker=marker, color=color, ms=3.5, lw=1.0, label=label)
    a_.axhline(seed_stat(cell, "lmmse", np.median)[0], color=cl.GREY, ls="--", lw=0.9, label="linear floor")
    a_.set_xscale("log", base=2); a_.set_xticks(sizes); a_.set_xticklabels([str(s) for s in sizes])
    a_.xaxis.set_minor_locator(plt.NullLocator())
    a_.set_xlabel("training sequences $N$"); a_.set_title(title)
    cl.panel(a_, letter)
ax[0].set_ylim(1.5e-4, 0.9)
ax[0].set_ylabel("relative score error (median)")
ax[1].legend(loc="lower left", frameon=False, fontsize=8, ncol=3, columnspacing=0.5, handlelength=1.1, borderaxespad=0.3)
""")

nb.md(r"""
The figure shows medians over the 8 seeds. The seed means printed above are pulled up by the fits frozen on the plateau (Section 5). That is why the means of `energy_h16` are not monotone in $N$, and why P4 fails at one cell ($\Theta=0.3$, $N=512$, against the window CNN).
- **The neural kernel, learned by clean ML,** beats the global MLP everywhere. It beats the window CNN from small $N$ on, and keeps improving with $N$, while both networks flatten.
- **The site energy**, which has the form of the lattice action, is better still at every $N$ (P5). Where the physics is known, the right family wins.
- **The shift mixture** stays on the linear floor at every $N$: more data cannot fix a family that cannot represent the conditional law.
- **Data efficiency (P6):** the neural kernel at $N=128$ beats the window CNN at $N=32{,}768$, both on the Laplace chain and on the cold field cell.

### ML against EM, in the frozen runs

On the Laplace chain the same neural kernel was learned both ways: by EM from noisy data (E56) and by ML from clean data (E58), on the same sequences.
""")

nb.code(r"""
for m in (32, 128, 512, 2048):
    noisy, clean = read_e58.seed_mean(df, "laplace", "e56_energy", m), read_e58.seed_mean(df, "laplace", "energy_h16", m)
    print(f"N = {m:4d}: EM on noisy data {noisy:.4f}, ML on clean data {clean:.4f}, ratio {noisy / clean:.2f}")
""")

nb.md(r"""
On the Laplace chain, clean ML is 2.7 to 3.4 times more accurate than EM.

On the field, the EM neural kernel is E55, in the draft's Table 1. At $\Theta=0.3$ with $N=2048$ it is at 0.122 times the linear floor. E58's clean-ML kernel at the same $N$ is at $0.0076/0.2692\approx0.028$. That is a factor of about 4, as in the live run above.

## Summary

- **The field is a chain.** The lattice Allen–Cahn field is exactly a Markov chain whose kernel is a tilted random walk. Its conditional law changes shape with $a$: two bumps on the barrier, one-sided in a well.
- **Shift families fail.** They have a linear drift and a fixed innovation, so on this field they are no better than the linear denoiser.
- **The neural kernel works both ways.** The agnostic neural energy kernel (337 parameters) learns the field's kernel by ML on clean data and by EM through BP on noisy data. It uses the same M-step, never differentiates through BP, and assumes no shape.
  - Both routes first sit on a plateau at the linear floor, then drop by an order of magnitude.
  - That plateau is where E58's frozen fits stopped.
  - ML on clean data is 3 to 4 times more accurate than EM on noisy data: 4.0 live on the field, about 4 on the field in the frozen runs (E55 against E58), and 2.7–3.4 on the Laplace chain.
- **The paper's table is reproduced exactly from the frozen rows.**
  - Every family whose conditional law depends on $a$ beats the best network at every temperature.
  - The site energy is best and returns the physics.
- **E58:** the clean-data neural kernel beats both networks with far less data, and keeps improving where the networks flatten.
""")

if __name__ == "__main__":
    nb.build("04_allen_cahn_neural_kernel.ipynb")
