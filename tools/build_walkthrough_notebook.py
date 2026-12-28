"""Build and execute notebooks/neural_kernel_bp_walkthrough.ipynb.

    .venv/bin/python tools/build_walkthrough_notebook.py

The cells are run in order in one namespace by this script (no Jupyter kernel needed); printed output and every
matplotlib figure are stored in the notebook as cell outputs, so it reads as an executed notebook and still runs as
an ordinary one.
"""
from __future__ import annotations

import base64
import contextlib
import io
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "neural_kernel_bp_walkthrough.ipynb"

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r"""
# The neural kernel, BP and backpropagation: a walkthrough

This notebook shows the core of the method.
1. **The data.** A Markov chain $a=(a_1,\dots,a_L)$ with kernel $K(a'\mid a)$, noised by the diffusion: $x_t=\alpha_t a+\sqrt{\Delta_t}\,\varepsilon$.
2. **The grid.** Every density lives on $n$ equally spaced points with trapezoid weights.
3. **The neural kernel.** $K_\theta(a'\mid a)=e^{-E_\theta(a,a')}/Z_\theta(a)$, where $E_\theta$ is a small MLP.
4. **BP.**
   - The forward pass gives $\log p(x)$.
   - Backpropagating through it gives the posterior, the expected transition counts and the score.
5. **Learning the kernel.**
   - **Route B, clean chains:** plain maximum likelihood, with no BP.
   - **Route A, noisy chains:** EM through BP, or the gradient through BP directly.
6. **The score.** The learned kernel's score is compared with the true kernel's at every noise level.

The settings are those of the experiments, except that the grid has 201 points instead of 401 so that every cell runs in seconds on a laptop.
""")

code(r"""
import math, time
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False})
""")

md(r"""
## 1. The data: a Laplace AR(1) chain, and its noising

The chain is $a_{i+1}=\rho\,a_i+\eta_i$ with Laplace noise of variance $1-\rho^2$, so that $\mathrm{Var}(a_i)=1$, and $\rho=0.85$. This is the laboratory chain of the experiments.
- Its true kernel is known in closed form, $K(a'\mid a)=\frac{1}{2b}e^{-|a'-\rho a|/b}$ with $b=\sqrt{(1-\rho^2)/2}$, so every learned kernel can be checked against it.
- Its score is **not** in closed form (only the Gaussian chain's is). The reference score is computed by running BP on the grid with the true kernel, which is exact up to the grid.
- It is not Gaussian, so the score is not linear.

The forward diffusion is an Ornstein–Uhlenbeck process applied to every site independently: $\alpha_t=e^{-t}$ and $\Delta_t=1-e^{-2t}$.
""")

code(r"""
L, rho = 32, 0.85
b = math.sqrt((1 - rho**2) / 2)                 # Laplace scale: variance 2 b^2 = 1 - rho^2

def sample_chains(N, burn=200):
    a = torch.zeros(N, L + burn)
    eta = torch.distributions.Laplace(0.0, b).sample((N, L + burn))
    for i in range(1, L + burn):
        a[:, i] = rho * a[:, i - 1] + eta[:, i]
    return a[:, burn:]                          # stationary chains, shape [N, L]

def alpha_delta(t):
    return math.exp(-t), 1 - math.exp(-2 * t)

def noise(a, t):
    al, de = alpha_delta(t)
    return al * a + math.sqrt(de) * torch.randn_like(a)

A = sample_chains(4)
fig, ax = plt.subplots(1, 3, figsize=(11, 2.6), sharey=True)
for k, t in enumerate([0.0, 0.3, 1.0]):
    X = A if t == 0 else noise(A, t)
    ax[k].plot(X[:2].T, marker=".", lw=1)
    ax[k].set_title(f"t = {t}" + ("  (clean)" if t == 0 else ""))
    ax[k].set_xlabel("site i")
ax[0].set_ylabel("value")
plt.tight_layout()
""")

md(r"""
## 2. The grid

Every density is represented by its values at $n$ equally spaced points $u_1,\dots,u_n$ on $[-8,8]$. Integrals become trapezoid sums: $\int f(a)\,da \approx \sum_k w_k f(u_k)$.

We keep **log** weights, because all of BP below runs in log space with `logsumexp`, which doesn't underflow.
""")

code(r"""
n, half = 201, 8.0
u = torch.linspace(-half, half, n)               # grid points u_k
h = float(u[1] - u[0])
logw = torch.full((n,), math.log(h)); logw[[0, -1]] -= math.log(2)    # log trapezoid weights

log_pi = -0.5 * u**2 - 0.5 * math.log(2 * math.pi)   # initial law of a_1: N(0, 1) (the stationary variance)

print(f"n = {n} points, spacing h = {h:.3f}")
print("check: sum_k w_k N(u_k; 0, 1) =", float(torch.logsumexp(logw + log_pi, 0).exp()))
""")

md(r"""
## 3. The kernel as a table: the true one, and the neural one

A kernel on the grid is an $n\times n$ table `logK[j, k]` $=\log K(u_k\mid u_j)$, with row $j$ the current value and column $k$ the next value. Every row is a density: $\sum_k w_k K(u_k\mid u_j)=1$.

**The true Laplace kernel:**
$$K(a'\mid a)=\frac{1}{2b}\,e^{-|a'-\rho a|/b}.$$

**The neural kernel:**
$$K_\theta(a'\mid a)=\frac{e^{-E_\theta(a,a')}}{Z_\theta(a)},\qquad Z_\theta(a)=\sum_k w_k\,e^{-E_\theta(a,u_k)}.$$
- $E_\theta:\mathbb R^2\to\mathbb R$ is an MLP with layers $2\to16\to16\to1$, 337 parameters in total.
- Normalising on the grid makes every row a density by construction.
- Nothing about the shape is assumed: no Gaussian part, no symmetry.
- The last layer starts at zero, so the first kernel is uniform and everything it learns comes from the data.
""")

code(r"""
def true_log_kernel():
    lk = -(u[None, :] - rho * u[:, None]).abs() / b - math.log(2 * b)      # [j, k]
    return lk - torch.logsumexp(lk + logw, dim=1, keepdim=True)             # renormalise on the grid

def make_energy(seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)          # first kernel: uniform
    return net

def log_kernel(energy):
    # logK[j, k] = log K_theta(u_k | u_j): evaluate E on all grid pairs, normalise each row on the grid
    a, a_next = torch.meshgrid(u, u, indexing="ij")
    E = energy(torch.stack([a, a_next], -1) / (half / 2)).squeeze(-1)      # inputs scaled to [-2, 2]
    return -E - torch.logsumexp(logw - E, dim=1, keepdim=True)

energy = make_energy()
print("parameters:", sum(p.numel() for p in energy.parameters()))
print("rows are densities:", float((torch.logsumexp(log_kernel(energy) + logw, 1).exp() - 1).abs().max()))

def show_kernel(ax, logK, title):
    lk = logK.T.detach().clamp(min=-8.0)               # log K, clipped at e^-8 ≈ 3e-4
    im = ax.imshow(lk, origin="lower", extent=[-half, half, -half, half], cmap="Greys",
                   vmin=-8.0, vmax=float(true_log_kernel().max()))
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_title(title)
    ax.set_xlabel("$a$ (now)"); ax.set_ylabel("$a'$ (next)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$\log K$")

fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.4))
show_kernel(ax[0], true_log_kernel(), "true Laplace kernel")
show_kernel(ax[1], log_kernel(energy), "neural kernel at init (uniform)")
plt.tight_layout()
""")

md(r"""
### The network, drawn

**What the network sees.** The network is a function of **two numbers**: the current value $a$ and a candidate next value $a'$. It returns **one number**, the energy $E_\theta(a,a')$. Low energy means "this transition is likely".

**From network to table.**
- The network is evaluated on all $n^2=201^2=40{,}401$ grid pairs $(u_j,u_k)$ in **one batched call**.
- That gives an $n\times n$ energy table.
- Each row $j$ is turned into a density over the next value with a softmax over $k$ (weighted by the trapezoid weights $w_k$):
$$\log K_\theta(u_k\mid u_j)=-E_\theta(u_j,u_k)-\log\sum_{k'}w_{k'}e^{-E_\theta(u_j,u_{k'})}.$$

**Why it is so small.** The table has 40,401 entries, but they all come from the same 337 weights. So nearby entries cannot be set independently, and the kernel stays smooth in both arguments.
""")

code(r"""
from matplotlib.patches import FancyBboxPatch

# (1) the MLP itself: 2 -> 16 -> 16 -> 1
fig, ax = plt.subplots(figsize=(7.5, 3.6))
layers = [2, 16, 16, 1]
xs = [0, 1.6, 3.2, 4.8]
pos = [[(x, (k - (m - 1) / 2) * 0.22) for k in range(m)] for x, m in zip(xs, layers)]
for L0, L1 in zip(pos[:-1], pos[1:]):
    for p in L0:
        for q in L1:
            ax.plot([p[0], q[0]], [p[1], q[1]], color="0.82", lw=0.4, zorder=1)
for P in pos:
    for p in P:
        ax.add_patch(plt.Circle(p, 0.075, facecolor="white", edgecolor="black", lw=0.9, zorder=2))
ax.text(xs[0] - 0.18, pos[0][1][1], "$a$", ha="right", va="center", fontsize=12)
ax.text(xs[0] - 0.18, pos[0][0][1], "$a'$", ha="right", va="center", fontsize=12)
ax.text(xs[3] + 0.18, 0, r"$E_\theta(a,a')$", ha="left", va="center", fontsize=12)
for x, lab in zip(xs, ["input (÷4)", "16, SiLU", "16, SiLU", "output"]):
    ax.text(x, -2.0, lab, ha="center", fontsize=10)
for x0, x1, lab in [(xs[0], xs[1], "48"), (xs[1], xs[2], "272"), (xs[2], xs[3], "17 (init 0)")]:
    ax.text((x0 + x1) / 2, 1.95, lab, ha="center", fontsize=10, color="0.3")
ax.text(xs[1] + 0.8, 2.3, "parameters per layer", ha="center", fontsize=10, color="0.3")
ax.set_xlim(-0.9, 6.3); ax.set_ylim(-2.3, 2.6); ax.set_aspect("equal"); ax.axis("off")
plt.tight_layout(); plt.show()

# (2) from the network to the kernel table
fig, ax = plt.subplots(figsize=(10.5, 1.9))
boxes = [r"all grid pairs" "\n" r"$(u_j,u_k)$, $n^2$ of them",
         r"MLP $E_\theta$" "\n" "337 parameters",
         r"energy table" "\n" r"$E_{jk}$, $n\times n$",
         r"row softmax" "\n" r"$-E_{jk}-\log Z_j$",
         r"kernel table" "\n" r"$\log K_\theta[j,k]$"]
W, H, gap = 1.75, 0.95, 0.45
for i, txt in enumerate(boxes):
    x = i * (W + gap)
    ax.add_patch(FancyBboxPatch((x, 0), W, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="white", edgecolor="black", lw=1))
    ax.text(x + W / 2, H / 2, txt, ha="center", va="center", fontsize=10.5)
    if i:
        ax.annotate("", xy=(x - 0.03, H / 2), xytext=(x - gap + 0.03, H / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.1))
ax.set_xlim(-0.1, len(boxes) * (W + gap) - gap + 0.1); ax.set_ylim(-0.1, H + 0.1); ax.axis("off")
plt.tight_layout(); plt.show()

print(energy)
for name, p in energy.named_parameters():
    print(f"  {name:9s} {str(tuple(p.shape)):9s} {p.numel():4d}")
""")

md(r"""
## 4. BP, part 1: the forward pass gives the evidence $\log p(x)$

Given noisy observations $x$ at noise level $(\alpha,\Delta)$, the posterior over the clean chain is again a chain:
$$p(a\mid x)\propto\pi(a_1)\prod_i K(a_{i+1}\mid a_i)\prod_i\mathcal N(x_i;\alpha a_i,\Delta).$$

The forward pass of BP sums out $a_1, a_2, \dots$ one site at a time, with messages that live on the grid:
$$m_1(k)=\log\pi(u_k)+\log w_k+\ell_1(k),\qquad m_{i+1}(k)=\operatorname{logsumexp}_j\big[m_i(j)+\log K(u_k\mid u_j)\big]+\log w_k+\ell_{i+1}(k).$$
Here $\ell_i(k)=\log\mathcal N(x_i;\alpha u_k,\Delta)$, and $\log p(x)=\operatorname{logsumexp}_k\, m_L(k)$.

The cost is $L\,n^2$ per chain. The function below does exactly this, written in PyTorch so that autograd can differentiate through it.
""")

code(r"""
def log_lik(x, alpha, delta):
    # l[b, i, k] = log N(x_i; alpha u_k, delta)
    return -0.5 * (x[..., None] - alpha * u)**2 / delta - 0.5 * math.log(2 * math.pi * delta)

def log_evidence(x, logK, alpha, delta):
    # log p(x) for a batch of noisy chains x [B, L]: the forward pass of BP, in log space
    ll = log_lik(x, alpha, delta)
    m = log_pi + logw + ll[:, 0]                                            # [B, n]
    for i in range(1, x.shape[1]):
        m = torch.logsumexp(m[:, :, None] + logK, dim=1) + logw + ll[:, i]
    return torch.logsumexp(m, dim=1)                                        # [B]
""")

md(r"""
**Check against an exact answer.**
- For a *Gaussian* AR(1) kernel, $x$ is Gaussian with covariance $C=\alpha^2\Sigma+\Delta I$, where $\Sigma_{ij}=\rho^{|i-j|}$.
- So the grid forward pass must reproduce the exact multivariate normal log-density, up to grid error only.
""")

code(r"""
def gauss_log_kernel(r=rho):
    lk = -0.5 * (u[None, :] - r * u[:, None])**2 / (1 - r**2) - 0.5 * math.log(2 * math.pi * (1 - r**2))
    return lk

t = 0.3; al, de = alpha_delta(t)
Sig = torch.tensor(rho ** np.abs(np.subtract.outer(np.arange(L), np.arange(L))))
C = al**2 * Sig + de * torch.eye(L)
mvn = torch.distributions.MultivariateNormal(torch.zeros(L), C)
x = mvn.sample((5,))
print("grid BP   :", log_evidence(x, gauss_log_kernel(), al, de).numpy().round(6))
print("exact MVN :", mvn.log_prob(x).numpy().round(6))
""")

md(r"""
## 5. BP, part 2: backpropagation through the forward pass *is* the backward pass

The classical forward–backward algorithm adds a backward sweep, which gives the posterior of every site and every pair. Below we write it out explicitly, with no autograd, as in the experiment code.

Then we show the key fact (Eisner, 2016): **autograd through `log_evidence` computes the same quantities.**
- $\partial\log p(x)/\partial x_i=\big(\alpha\,\mathbb E[a_i\mid x]-x_i\big)/\Delta$. That is Tweedie's formula, i.e. the **score**.
- $\partial\log p(x)/\partial\log K(u_k\mid u_j)$ is the posterior **expected number of transitions** $u_j\to u_k$, i.e. the counts $\Xi_{jk}$ that EM needs.
""")

code(r"""
@torch.no_grad()
def forward_backward(x, logK, alpha, delta):
    # explicit BP: posterior means E[a_i | x] [B, L] and expected transition counts Xi [n, n]
    ll = log_lik(x, alpha, delta)
    B_, L_ = x.shape
    f = torch.empty(B_, L_, n); g = torch.zeros(B_, L_, n)
    f[:, 0] = log_pi + logw + ll[:, 0]
    for i in range(1, L_):                                                  # forward messages
        f[:, i] = torch.logsumexp(f[:, i - 1, :, None] + logK, 1) + logw + ll[:, i]
    for i in range(L_ - 2, -1, -1):                                         # backward messages
        g[:, i] = torch.logsumexp(logK + (logw + ll[:, i + 1] + g[:, i + 1])[:, None, :], 2)
    logZ = torch.logsumexp(f[:, -1], 1)                                     # = log p(x)
    post = (f + g - logZ[:, None, None]).exp()                              # site marginals (grid masses)
    means = post @ u
    Xi = torch.zeros(n, n)
    for i in range(L_ - 1):                                                 # pair marginals, summed
        lp = f[:, i, :, None] + logK + (logw + ll[:, i + 1] + g[:, i + 1])[:, None, :] - logZ[:, None, None]
        Xi += lp.exp().sum(0)
    return means, Xi, logZ

logK = true_log_kernel()
x = noise(sample_chains(8), t)
means, Xi_fb, logZ = forward_backward(x, logK, al, de)

# the same two quantities by backpropagation through the forward pass
xg = x.clone().requires_grad_()
lK = logK.clone().requires_grad_()
log_evidence(xg, lK, al, de).sum().backward()
score_autograd, Xi_autograd = xg.grad, lK.grad

score_tweedie = (al * means - x) / de
print("evidence: forward pass vs forward-backward, max diff:",
      float((log_evidence(x, logK, al, de) - logZ).abs().max()))
print("score: autograd vs Tweedie with BP posterior mean, max diff:",
      float((score_autograd - score_tweedie).abs().max()))
print("counts: autograd vs explicit pair marginals, max diff:", float((Xi_autograd - Xi_fb).abs().max()))
print("counts sum to B (L - 1):", float(Xi_fb.sum()), "=", 8 * (L - 1))
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
a0 = sample_chains(1); x0 = noise(a0, t)
m0, _, _ = forward_backward(x0, logK, al, de)
ax[0].plot(a0[0], "k-", lw=1.5, label="clean $a$")
ax[0].plot(x0[0] / al, ".", color="grey", label=r"noisy $x/\alpha$")
ax[0].plot(m0[0], "-", color="tab:blue", lw=1.5, label=r"BP: $E[a\mid x]$")
ax[0].set_xlabel("site i"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title(f"denoising at t = {t}")
ax[1].imshow(Xi_fb.T, origin="lower", extent=[-half, half, -half, half], cmap="Greys")
ax[1].set_xlim(-4, 4); ax[1].set_ylim(-4, 4); ax[1].set_title(r"expected counts $\Xi$ (8 noisy chains)")
ax[1].set_xlabel("$a$ (now)"); ax[1].set_ylabel("$a'$ (next)")
plt.tight_layout()
""")

md(r"""
## 6. Learning the kernel

Both routes maximise the same objective, the expected log-likelihood of the transitions:
$$Q(\theta)=\sum_{j,k}\Xi_{jk}\,\log K_\theta(u_k\mid u_j).$$
They differ only in where the counts $\Xi$ come from.

### Route B: clean chains, i.e. plain maximum likelihood, with no BP

- The transitions are observed, so $\Xi$ is a histogram counted **once**.
- The training loop backpropagates only through the 337-parameter network and its normaliser (the `logsumexp` over the grid). BP never appears.
- For brevity each pair is binned to its nearest grid point; the experiment code splits it linearly between the two neighbours.
""")

code(r"""
def transition_counts(A):
    idx = ((A - u[0]) / h).round().long().clamp(0, n - 1)                   # grid index of every value
    Xi = torch.zeros(n, n)
    Xi.index_put_((idx[:, :-1].flatten(), idx[:, 1:].flatten()), torch.ones(idx[:, 1:].numel()), accumulate=True)
    return Xi

def fit_counts(energy, Xi, steps, lr=1e-2):
    opt = torch.optim.Adam(energy.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        loss = -(Xi * log_kernel(energy)).sum() / Xi.sum()                  # -Q(theta) per transition
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(float(loss))
    return hist

N = 512
A_train = sample_chains(N)
energy_B = make_energy()
t0 = time.time()
loss_B = fit_counts(energy_B, transition_counts(A_train), steps=500)
print(f"route B: {N} clean chains, 500 Adam steps, {time.time() - t0:.1f} s")

# the floor: -E log K(a'|a) under the truth = entropy of the Laplace innovation
print(f"final -Q per transition {loss_B[-1]:.4f}; true conditional entropy {1 + math.log(2 * b):.4f}")
""")

md(r"""
**The training data: the histogram $\Xi$.**
- With clean chains, the data enter training **only** through this count table, which is computed once.
- On the left, every transition $(a_i,a_{i+1})$ falls into one grid cell. The mass lies along $a'=\rho a$.
- On the right, the same pairs collapsed onto the innovation $a'-\rho a$. They follow the Laplace density (sharp peak, heavy tails), not the Gaussian with the same variance. This is the shape the kernel has to learn, and the one the Kalman filter cannot represent.
""")

code(r"""
Xi_B = transition_counts(A_train)
print(f"{int(Xi_B.sum())} transitions; {int((Xi_B > 0).sum())} of {n * n} cells are non-empty")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
im = ax[0].imshow(Xi_B.T, origin="lower", extent=[-half, half, -half, half], cmap="Greys",
                  vmax=0.5 * float(Xi_B.max()))
ax[0].set_xlim(-4, 4); ax[0].set_ylim(-4, 4)
ax[0].set_xlabel("$a$ (now)"); ax[0].set_ylabel("$a'$ (next)"); ax[0].set_title(r"transition counts $\Xi$")
plt.colorbar(im, ax=ax[0], label="count")

innov = (A_train[:, 1:] - rho * A_train[:, :-1]).flatten()
z = torch.linspace(-3, 3, 400); s = math.sqrt(1 - rho**2)
ax[1].hist(innov.numpy(), bins=80, density=True, color="0.75")
ax[1].plot(z, (-z.abs() / b).exp() / (2 * b), "k-", lw=2, label="Laplace (true)")
ax[1].plot(z, (-0.5 * (z / s)**2).exp() / (s * math.sqrt(2 * math.pi)), "k--", lw=1.5,
           label="Gaussian, same variance")
ax[1].set_xlim(-2.5, 2.5); ax[1].set_xlabel(r"innovation $a'-\rho a$"); ax[1].set_ylabel("density")
ax[1].set_title("the same pairs, along the line"); ax[1].legend(frameon=False)
plt.tight_layout(); plt.show()
""")

md(r"""
**How one training step works.**

```
for step in range(500):
    logK = log_kernel(energy)                      # 1. MLP on all n^2 grid pairs, then row softmax
    loss = -(Xi * logK).sum() / Xi.sum()           # 2. average -log K over the observed transitions
    loss.backward()                                # 3. gradient through the softmax and the MLP
    opt.step()                                     # 4. Adam update of the 337 weights
```

**What the gradient does.** Write $R_j=\sum_k\Xi_{jk}$ for the number of transitions that leave cell $j$, and $N$ for the total. Then
$$\frac{\partial(-Q)}{\partial E_{jk}}=\frac{1}{N}\Big(\underbrace{\Xi_{jk}}_{\text{observed}}-\underbrace{R_j\,w_k\,K_\theta(u_k\mid u_j)}_{\text{expected under the model}}\Big).$$
- Where the data have **more** transitions than the model expects, the step **lowers** the energy, so the kernel grows there.
- Where the model puts mass the data do not support, the step raises the energy.
- Training stops when observed matches expected in every row. That is maximum likelihood.
- Backpropagation then carries this table of residuals into the 337 weights.

**Why we compare with the conditional entropy.**
$$-Q\;\approx\;\mathbb E[-\log K_\theta(a'\mid a)]\;=\;\underbrace{H(a'\mid a)}_{\text{floor}}\;+\;\underbrace{\mathbb E_a\,\mathrm{KL}\big(K(\cdot\mid a)\,\|\,K_\theta(\cdot\mid a)\big)}_{\ge 0}.$$
- No kernel can go below the true conditional entropy $1+\log 2b$, so the distance above the floor measures how far $K_\theta$ is from the truth, in nats.
- The loss is measured on the training pairs, so it is slightly optimistic. The fair test is the score error on fresh chains in section 7.

The next cell checks the gradient formula against autograd, and shows the residual table before and after training.
""")

code(r"""
def energy_table(energy):
    a, a_next = torch.meshgrid(u, u, indexing="ij")
    return energy(torch.stack([a, a_next], -1) / (half / 2)).squeeze(-1)

def residuals(energy):
    # d(-Q)/dE by autograd, and by the formula (observed - expected) / N
    E = energy_table(energy).detach().requires_grad_()
    logK = -E - torch.logsumexp(logw - E, dim=1, keepdim=True)
    loss = -(Xi_B * logK).sum() / Xi_B.sum()
    (g,) = torch.autograd.grad(loss, E)
    R = Xi_B.sum(1, keepdim=True)
    formula = (Xi_B - R * logw.exp() * logK.detach().exp()) / Xi_B.sum()
    return g, formula

g0, f0 = residuals(make_energy())
g1, f1 = residuals(energy_B)
print("gradient formula vs autograd, max diff: at init", float((g0 - f0).abs().max()),
      " after training", float((g1 - f1).abs().max()))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"wspace": 0.35})
lim = float(g0.abs().max())
for k, (g, title) in enumerate([(g0, "at init (uniform kernel)"), (g1, "after 500 steps")]):
    im = ax[k].imshow(g.T * Xi_B.sum(), origin="lower", extent=[-half, half, -half, half], cmap="RdBu_r",
                      vmin=-lim * Xi_B.sum(), vmax=lim * Xi_B.sum())
    ax[k].set_xlim(-4, 4); ax[k].set_ylim(-4, 4); ax[k].set_title(title)
    ax[k].set_xlabel("$a$ (now)"); ax[k].set_ylabel("$a'$ (next)")
plt.colorbar(im, ax=ax[:2], label="observed − expected")
ax[2].plot(loss_B, "k-", lw=1.5, label=r"$-Q$ per transition")
ax[2].axhline(1 + math.log(2 * b), color="k", ls=":", label="true conditional entropy")
ax[2].set_xlabel("Adam step"); ax[2].set_ylabel("nats per transition")
ax[2].set_title("training loss"); ax[2].legend(frameon=False)
plt.show()
""")

md(r"""
### Route A: noisy chains only, i.e. EM through BP

Now only the noisy views $y=\alpha_s a+\sqrt{\Delta_s}\,\varepsilon$ are observed, at a single noise level $s$, so the counts are unknown.
- **E-step:** BP with the current kernel gives the expected counts $\Xi$, using the `forward_backward` above.
- **M-step:** the same loop as route B, run on these counts. There is no BP inside it.
- **Repeat.** EM never decreases the evidence.

At the current $\theta$, $\nabla_\theta Q=\nabla_\theta\log p_\theta(y)$ (Fisher's identity). So each M-step starts on the gradient of the evidence itself, but BP runs once per EM iteration instead of once per Adam step.
""")

code(r"""
s = 0.3; al_s, de_s = alpha_delta(s)
Y_train = noise(A_train, s)                                                 # the SAME chains, now noisy

energy_A = make_energy()
opt = torch.optim.Adam(energy_A.parameters(), lr=1e-2)
evid, t0 = [], time.time()
for it in range(40):
    with torch.no_grad():
        logK = log_kernel(energy_A)
    _, Xi, logZ = forward_backward(Y_train, logK, al_s, de_s)               # E-step (BP)
    evid.append(float(logZ.mean()))
    for _ in range(10):                                                     # M-step (no BP)
        loss = -(Xi * log_kernel(energy_A)).sum() / Xi.sum()
        opt.zero_grad(); loss.backward(); opt.step()
print(f"route A (EM): {N} noisy chains at s = {s}, 40 iterations, {time.time() - t0:.1f} s")
with torch.no_grad():
    print(f"evidence per chain: start {evid[0]:.2f}, end {evid[-1]:.2f}, true kernel "
          f"{float(log_evidence(Y_train, true_log_kernel(), al_s, de_s).mean()):.2f}")
""")

md(r"""
### Route A, directly: follow the gradient through BP

The alternative to EM is to treat $-\log p_\theta(y)$ as a loss and call `.backward()`.
- Autograd then backpropagates through all $L$ steps of the forward pass.
- It must store every message array, $B\,L\,n^2$ numbers, so it needs mini-batches.
- It pays a full BP pass for every Adam step.

The first lines below check Fisher's identity: the gradient through BP equals the gradient of $Q$ at the current $\theta$. A few steps follow, to show that it trains.
""")

code(r"""
energy_D = make_energy()
for p in energy_D.parameters():                    # move away from the uniform start, so the check is not trivial
    p.data.add_(0.1 * torch.randn_like(p))
yb = Y_train[:16]
logK = log_kernel(energy_D).detach()
_, Xi, _ = forward_backward(yb, logK, al_s, de_s)
grads = []
for loss_fn in (lambda: -log_evidence(yb, log_kernel(energy_D), al_s, de_s).sum(),
                lambda: -(Xi * log_kernel(energy_D)).sum()):
    energy_D.zero_grad(); loss_fn().backward()
    grads.append(torch.cat([p.grad.flatten() for p in energy_D.parameters()]))
print("Fisher identity: relative difference of the two gradients =",
      float((grads[0] - grads[1]).norm() / grads[0].norm()))

energy_D = make_energy()
opt = torch.optim.Adam(energy_D.parameters(), lr=1e-2)
t0, hist_D = time.time(), []
for step in range(60):
    batch = Y_train[torch.randint(N, (32,))]
    loss = -log_evidence(batch, log_kernel(energy_D), al_s, de_s).mean()
    opt.zero_grad(); loss.backward(); opt.step()                            # backprop through BP
    hist_D.append(float(loss))
print(f"direct gradient: 60 Adam steps on batches of 32, {(time.time() - t0) / 60:.2f} s per step; "
      f"loss {np.mean(hist_D[:5]):.2f} -> {np.mean(hist_D[-5:]):.2f}")
""")

md(r"""
### What the three kernels learned

- The heat maps show each learned kernel.
- The slices show $K(a'\mid a)$ at three values of $a$, against the true Laplace kernel. The sharp peak is what a Gaussian kernel cannot represent.

**Read this as a picture of cost, not of final accuracy.** The noisy-data runs here are short: 40 EM iterations and 60 direct steps, against ladders of up to 1200 EM iterations in the experiments. Their kernels are therefore still too broad.
- Clean maximum likelihood is close to the truth after 500 cheap steps.
- Even with long runs, the noisy route stays behind at equal data. In E58 its score error was 2.7 to 3.4 times the clean route's.
""")

code(r"""
kernels = {"route B (clean ML)": energy_B, "route A (EM)": energy_A, "route A (direct, 60 steps)": energy_D}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
show_kernel(ax[0], true_log_kernel(), "true")
for k, (name, e) in enumerate(kernels.items()):
    with torch.no_grad():
        show_kernel(ax[k + 1], log_kernel(e), name)
plt.tight_layout()

fig, ax = plt.subplots(1, 3, figsize=(12, 2.8), sharey=True)
for k, a_now in enumerate([-1.5, 0.0, 1.5]):
    j = int(torch.argmin((u - a_now).abs()))
    ax[k].plot(u, true_log_kernel()[j].exp(), "k-", lw=2, label="true")
    for name, e in kernels.items():
        with torch.no_grad():
            ax[k].plot(u, log_kernel(e)[j].exp(), lw=1.2, label=name)
    ax[k].set_xlim(a_now * rho - 2.5, a_now * rho + 2.5); ax[k].set_title(f"$K(a' \\mid a={a_now})$")
    ax[k].set_xlabel("$a'$")
ax[0].legend(frameon=False, fontsize=7)
plt.tight_layout()
""")

md(r"""
## 7. The score, at every noise level

After training, the score of the whole $L$-dimensional diffusion comes from the kernel and BP. It is one backpropagation through the forward pass, and needs no score network:
$$s(x,t)=\nabla_x\log p_t(x).$$

We measure it against the reference score: the same BP computation with the *true* kernel, on fresh test chains. There is no closed form for it; it shares the grid with every learned kernel, so the comparison is fair. The error measure is the relative RMS error, pooled over the noise levels.
""")

code(r"""
def score(x, logK, t):
    al, de = alpha_delta(t)
    x = x.detach().requires_grad_()
    return torch.autograd.grad(log_evidence(x, logK, al, de).sum(), x)[0]

A_test = sample_chains(256)
levels = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
with torch.no_grad():
    logKs = {name: log_kernel(e) for name, e in kernels.items()}
logKs["Gaussian AR(1) (Kalman)"] = gauss_log_kernel()
err = {name: [] for name in logKs}
for t_ in levels:
    X = noise(A_test, t_)
    s_true = score(X, true_log_kernel(), t_)
    for name, lK in logKs.items():
        err[name].append((float(((score(X, lK, t_) - s_true)**2).sum()), float((s_true**2).sum())))
for name, e in err.items():
    pooled = math.sqrt(sum(a for a, _ in e) / sum(r for _, r in e))
    print(f"{name:28s} relative score error {pooled:.3f}")

fig, ax = plt.subplots(figsize=(5.5, 3.2))
for name, e in err.items():
    ax.plot(levels, [math.sqrt(a / r) for a, r in e], marker="o", label=name)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("noise level t"); ax.set_ylabel("relative score error")
ax.legend(frameon=False, fontsize=7)
plt.tight_layout()
""")

md(r"""
## Summary

| | data | BP during training? | backprop through BP? |
|---|---|---|---|
| Route B: clean maximum likelihood | clean chains | no | no |
| Route A: EM | noisy chains | once per EM iteration (E-step) | no |
| Route A: direct gradient | noisy chains | once per Adam step | yes |
| Score after training (all routes) | — | one forward pass | yes, with respect to $x$ |

- The only learned object is a function of **two numbers**, $E_\theta(a,a')$.
- BP on the grid turns it into the exact posterior, the expected counts and the score of the whole chain.
- A higher Markov order $p$ makes the BP state a $p$-dimensional grid, so the kernel table has $n^{p+1}$ entries. That is why order 2 is affordable and order 3 is not, at this resolution.
""")


# ------------------------------------------------------------------ execution
def _figures_png() -> list[str]:
    out = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return out


def main() -> None:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ns: dict = {"__name__": "__main__"}
    count = 0
    for kind, src in CELLS:
        if kind == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(src))
            continue
        count += 1
        buf = io.StringIO()
        t0 = time.time()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {count}>", "exec"), ns)
        outputs = []
        if buf.getvalue():
            outputs.append(nbformat.v4.new_output("stream", name="stdout", text=buf.getvalue()))
        for png in _figures_png():
            outputs.append(nbformat.v4.new_output("display_data", data={"image/png": png, "text/plain": "<Figure>"}))
        cell = nbformat.v4.new_code_cell(src, execution_count=count, outputs=outputs)
        nb.cells.append(cell)
        print(f"cell {count}: {time.time() - t0:.1f} s", flush=True)
        if buf.getvalue():
            print("   " + buf.getvalue().strip().replace("\n", "\n   "), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    nbformat.validate(nb)
    nbformat.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
