"""Notebook 3: learning the kernel by EM through BP, against neural denoisers (paper Section 5).

    .venv/bin/python tools/notebooks/nb03_em_vs_networks.py
"""
from engine import Notebook

nb = Notebook()

nb.md(r"""
# 3 · Learning the kernel: EM through BP, against neural denoisers

This notebook covers Section 5 of the paper. In practice the kernel is unknown; we only have noisy sequences.
- **Learning the denoiser reduces to learning the kernel.** BP turns any kernel into the exact score at every noise level (notebook 2).
- **The kernel is learned by expectation–maximisation (EM), with BP as the E-step.**
  - It uses noisy sequences only.
  - BP is never differentiated through.
  - The kernel is learned once for all noise levels.
- **Against neural denoisers trained on the same data**, the learned kernel is more accurate at every $N$. On the paper's full experiment the best of six networks is 2.1 to 2.8 times worse.

The notebook has two parts:
1. a **live run**: one seed, a 201-point grid and shorter network training, so that it runs in a few minutes on a laptop;
2. **the paper's numbers**: the frozen cluster results (16 seeds, 401 points), read from `outputs/`.
""")

nb.code(r"""
import time
import numpy as np
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import chainlab as cl

cl.style()
rng = np.random.default_rng(3)
torch.manual_seed(3)
u, w = cl.make_grid(201)                       # the experiments use 401 points; 201 keeps every cell fast
log_mu = cl.log_normal_law(u)                  # law of the first site, N(0, 1)
log_K_true = cl.log_kernel(u, "laplace")
""")

nb.md(r"""
## 1. Data

- **Training:** 2048 clean Laplace sequences. The run with $N=128$ uses the first 128 of them.
  - **EM** sees one noisy copy of each sequence, at one noise level drawn from the twelve.
  - **The networks** see the clean sequences, with fresh noise at every training step, as in the paper. This gives the networks more information than EM.
- **Validation:** 128 sequences at each of the twelve levels. It selects the EM iteration and the network checkpoint, using the exact score, for both sides alike (as in the paper).
- **Test:** 512 fresh sequences, scored at the twelve levels. The exact score is grid BP with the true kernel.
""")

nb.code(r"""
A_train = cl.sample_chain(rng, 2048, "laplace")
t_train = rng.choice(cl.T_LEVELS, size=len(A_train))           # one level per training sequence
X_train = cl.add_noise(rng, A_train, t_train)                   # what EM sees

A_val = cl.sample_chain(rng, 128, "laplace")
val = []                                                        # (t, x, exact score) at each level
for t in cl.T_LEVELS:
    x = cl.add_noise(rng, A_val, t)
    val.append((t, x, cl.bp_score(x, t, log_K_true, log_mu, u, w)))

def val_error(score_fn):
    num = sum(((score_fn(x, t) - s) ** 2).sum() for t, x, s in val)
    return float(np.sqrt(num / sum((s**2).sum() for _, _, s in val)))

A_test = cl.sample_chain(rng, 512, "laplace")
print(f"training {A_train.shape}, validation {len(val)} levels x {len(A_val)}, test {A_test.shape}")
""")

nb.md(r"""
## 2. EM through BP

Let $K_\theta$ be a family of kernels. The likelihood of a noisy sequence, $p_\theta(x)$, sums over every clean sequence compatible with $x$. BP computes it: it is the product of the normalisers of the forward messages (`logZ` in `chainlab.grid_bp`). EM maximises it in two alternating steps.

- **E-step.** Run BP with the current kernel and collect the posterior of every pair of neighbours. Summed over links and sequences this gives $\Xi(a,a')$, the **expected number of transitions** from $a$ to $a'$ in the clean data (notebook 2, Section 9).
- **M-step.** Raise
$$Q(\theta)=\iint\Xi(a,a')\,\log K_\theta(a'\mid a)\,da\,da',$$
the expected log-likelihood of the clean transitions under the current posterior.

The gradient of $Q$ at the current parameters is exactly the gradient of the log-likelihood (Fisher's identity). Each M-step therefore moves uphill, and the likelihood never decreases. Two practical consequences:
- **No differentiation through BP.** BP enters only through $\Xi$, which is fixed while $\theta$ moves.
- **No noise schedule.** The noise level appears only in the E-step, so the kernel is learned once for all $t$.

### The kernel family: a mixture of Gaussians for the innovation

This is the family behind the paper's main comparison. The innovation is a mixture of $C=8$ Gaussians,
$$K_\theta(a'\mid a)=\sum_{c=1}^{8}\pi_c\,\mathcal N\big(a'-\alpha a;\ \nu_c,\ s_c^2\big),$$
with 25 parameters: $\alpha$ and three per component, minus one for the constraint on the weights.

The M-step is almost closed-form: it is an ECM step, alternating two blocks that are each solved exactly given the other.
- **Mixture block, given $\alpha$.** Responsibilities of each component for each transition, then weighted means, variances and weights. This is one EM sweep for a mixture, with the transitions weighted by $\Xi$.
- **$\alpha$, given the responsibilities.** A weighted least-squares fit.

Each sweep raises $Q$. The starting point is the experiments': $\alpha_0=0.3$, with innovation variance $0.8$. The experiments use 16 sweeps per M-step. With 200 EM iterations, 4 are enough (the docstring of `MixtureInnovationKernel.m_step` in `src/markov_score/kernels.py` measures this), so we use 4.
""")

nb.code(r"""
C = 8

def mixture_init(rng, alpha=0.3, var=0.8):
    nu = np.linspace(-1, 1, C) * np.sqrt(var)
    return dict(alpha=alpha, pi=np.full(C, 1 / C), nu=nu - nu.mean(), s2=var * (0.5 + rng.random(C)))

def mixture_components(p, u):
    # log pi_c N(u_i - alpha u_j; nu_c, s2_c) for every transition u_j -> u_i, shape [C, n, n]
    e = u[:, None] - p["alpha"] * u[None, :]
    d = e[None] - p["nu"][:, None, None]
    s2 = p["s2"][:, None, None]
    return np.log(p["pi"])[:, None, None] - 0.5 * np.log(2 * np.pi * s2) - 0.5 * d**2 / s2, e

def mixture_log_kernel(p, u):
    comp, _ = mixture_components(p, u)
    return np.logaddexp.reduce(comp, axis=0)              # log K(u_i | u_j)

def mixture_m_step(p, Xi, u, sweeps=4, s2_min=(0.5 * (u[1] - u[0]))**2):
    p = dict(p)
    uj = u[None, :]                                       # the current value of each transition
    for _ in range(sweeps):
        comp, e = mixture_components(p, u)
        resp = np.exp(comp - np.logaddexp.reduce(comp, axis=0))     # which component made each transition
        W = resp * Xi[None]                                         # expected counts per component
        Nc = W.sum(axis=(1, 2))
        p["pi"] = Nc / Nc.sum()
        p["nu"] = (W * e).sum(axis=(1, 2)) / Nc
        p["s2"] = np.maximum((W * (e - p["nu"][:, None, None]) ** 2).sum(axis=(1, 2)) / Nc, s2_min)
        a_next = u[:, None] - p["nu"][:, None, None]                # a' - nu_c, for alpha by least squares
        num = ((W * a_next * uj).sum(axis=(1, 2)) / p["s2"]).sum()
        den = ((W * uj**2).sum(axis=(1, 2)) / p["s2"]).sum()
        p["alpha"] = num / den
    return p

def fit_em(X, t_each, n_iter, checkpoints, rng):
    # EM through BP from noisy sequences. Returns the trace and the parameters at each checkpoint.
    p, trace, saved = mixture_init(rng), dict(loglik=[], alpha=[]), {}
    for it in range(1, n_iter + 1):
        r = cl.grid_bp(X, t_each, mixture_log_kernel(p, u), log_mu, u, w, pairs=True)   # E-step
        trace["loglik"].append(r["logZ"].mean())          # log-likelihood per sequence, before this M-step
        p = mixture_m_step(p, r["Xi"], u)                 # M-step
        trace["alpha"].append(p["alpha"])
        if it in checkpoints:
            saved[it] = p
    return trace, saved
""")

nb.md(r"""
Now run EM for $N=128$ and $N=2048$ sequences: 200 iterations, with checkpoints along the way. The selected checkpoint is the one with the lowest validation error.
""")

nb.code(r"""
EM_CHECKPOINTS = (1, 2, 5, 10, 20, 50, 100, 200)
em = {}
for N in (128, 2048):
    t0 = time.time()
    trace, saved = fit_em(X_train[:N], t_train[:N], 200, EM_CHECKPOINTS, rng)
    curve = {it: val_error(lambda x, t, p=p: cl.bp_score(x, t, mixture_log_kernel(p, u), log_mu, u, w))
             for it, p in saved.items()}
    best = min(curve, key=curve.get)
    em[N] = dict(trace=trace, curve=curve, best=best, params=saved[best])
    drops = np.diff(trace["loglik"])
    print(f"N = {N:4d}: {time.time() - t0:5.1f} s; selected iteration {best}, alpha = {saved[best]['alpha']:.4f} "
          f"(true 0.85); largest decrease of the log-likelihood over 200 iterations: {max(0.0, -drops.min()):.1e}")
""")

nb.md(r"""
The log-likelihood never decreases, as EM guarantees. The figure shows:
- (a) the log-likelihood per training sequence against the EM iteration;
- (b) the coefficient $\alpha$;
- (c) the learned law of the innovation, $\sum_c\pi_c\mathcal N(\varepsilon;\nu_c,s_c^2)$, at the selected iteration, against the Laplace truth (dashed).
""")

nb.code(r"""
fig, ax = plt.subplots(1, 3, figsize=(cl.FULL_W, 2.4))
colors = {128: cl.fs.BLUE_RAMP[1], 2048: cl.fs.BLUE_RAMP[4]}
for N, r in em.items():
    it = np.arange(1, len(r["trace"]["loglik"]) + 1)
    ax[0].semilogx(it, r["trace"]["loglik"], color=colors[N], label=f"$N={N}$")
    ax[1].semilogx(it, r["trace"]["alpha"], color=colors[N])
ax[1].axhline(cl.ALPHA, color="black", ls="--", lw=0.9)
ax[0].set_xlabel("EM iteration"); ax[0].set_ylabel("log-likelihood per sequence")
ax[1].set_xlabel("EM iteration"); ax[1].set_ylabel(r"$\alpha$")
ax[0].legend(loc="lower right", frameon=False)

e = np.linspace(-2.5, 2.5, 600)
b = cl.laplace_scale()
for N, r in em.items():
    p = r["params"]
    dens = sum(pi * np.exp(-(e - nu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2) for pi, nu, s2 in zip(p["pi"], p["nu"], p["s2"]))
    ax[2].semilogy(e, dens, color=colors[N])
ax[2].semilogy(e, np.exp(-np.abs(e) / b) / (2 * b), color="black", ls="--")
ax[2].set_xlim(-2.5, 2.5); ax[2].set_ylim(1e-4, 5)
ax[2].set_xlabel(r"$\varepsilon$"); ax[2].set_ylabel("density")
for a_, letter in zip(ax, "abc"):
    cl.panel(a_, letter)
""")

nb.md(r"""
The mixture never sees a Laplace density, yet from noisy data alone it recovers $\alpha$ and the peaked, heavy-tailed shape of the innovation. With more data it gets closer to the kink. It can only approximate the kink by stacking Gaussians, so the very centre is the last part to converge.

## 3. The neural denoisers

The networks are trained as in the paper (`src/markov_score/nn_torch.py`, the E03 recipe).
- **Architectures** (the winners of the paper's screening):
  - a **global MLP**, with two hidden layers of 128 tanh units, which has no notion of locality;
  - a **window CNN**: a convolution of radius 4 followed by a pointwise MLP, which is local by construction.
- **Noise level:** it enters through the features $(\log t,\ \sin 2^k\log t,\ \cos 2^k\log t)$, $k=0..3$.
- **Objective:** denoising score matching with the noise parametrisation, $\min\ \mathbb E\,\lVert\hat\varepsilon_\theta(x,t)-\xi\rVert^2$. The score is then $S=-\hat\varepsilon_\theta/\sqrt{\Delta_t}$.
- **Training:**
  - each step draws a batch of 64 clean sequences, one of the twelve levels per sequence, and fresh noise;
  - Adam with learning rate $10^{-3}$ and gradient clipping at 1;
  - the checkpoint is selected on the validation set.

The paper trains for 32,000 steps; here we train for 8,000 to keep the notebook fast. The frozen results in Section 5 use the full budget.
""")

nb.code(r"""
torch.set_default_dtype(torch.float32)

class TimeFeatures(nn.Module):
    def __init__(self, n_freq=4):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq).float())
        self.dim = 2 * n_freq + 1
    def forward(self, t):
        v = torch.log(t)[:, None] * self.freqs
        return torch.cat([torch.log(t)[:, None], torch.sin(v), torch.cos(v)], dim=1)

class GlobalMLP(nn.Module):
    def __init__(self, n_sites=cl.L, hidden=128):
        super().__init__()
        self.tf = TimeFeatures()
        self.net = nn.Sequential(nn.Linear(n_sites + self.tf.dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_sites))
    def forward(self, x, t):
        return self.net(torch.cat([x, self.tf(t)], dim=1))

class WindowCNN(nn.Module):
    # a convolution of radius r, then a pointwise MLP. The convolution is written as one linear map applied to
    # every zero-padded window: the same function and weights as nn.Conv1d, and much faster on a CPU.
    def __init__(self, radius=4, width=64):
        super().__init__()
        self.tf, self.r = TimeFeatures(), radius
        self.conv = nn.Linear(2 * radius + 1, width)
        self.tproj = nn.Linear(self.tf.dim, width)
        self.head = nn.Sequential(nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
    def forward(self, x, t):
        windows = nn.functional.pad(x, (self.r, self.r)).unfold(1, 2 * self.r + 1, 1)    # [B, L, 2r + 1]
        h = self.conv(windows) + self.tproj(self.tf(t))[:, None, :]
        return self.head(h)[..., 0]

def net_score(model):
    def score(x, t):
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=torch.float32)
            eps = model(xt, torch.full((len(x),), float(t))).double().numpy()
        return -eps / np.sqrt(1 - np.exp(-2 * t))
    return score

def train_dsm(model, A, steps, checkpoints, seed, batch=64, lr=1e-3):
    g = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve, best = {}, (np.inf, None)
    levels = torch.tensor(cl.T_LEVELS, dtype=torch.float32)
    A = torch.as_tensor(A, dtype=torch.float32)
    for step in range(1, steps + 1):
        a = A[g.integers(0, len(A), size=batch)]
        t = levels[g.integers(0, len(levels), size=batch)]
        z = torch.as_tensor(g.standard_normal(a.shape), dtype=torch.float32)
        x = torch.exp(-t)[:, None] * a + torch.sqrt(1 - torch.exp(-2 * t))[:, None] * z
        loss = ((model(x, t) - z) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in checkpoints:
            curve[step] = val_error(net_score(model))
            if curve[step] < best[0]:
                best = (curve[step], {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return curve

for name, cls in (("global MLP", GlobalMLP), ("window CNN", WindowCNN)):
    print(f"{name}: {sum(p.numel() for p in cls().parameters()):,} parameters")
""")

nb.code(r"""
NET_CHECKPOINTS = (250, 500, 1000, 2000, 4000, 8000)
nets = {}
for N in (128, 2048):
    for name, cls in (("global MLP", GlobalMLP), ("window CNN", WindowCNN)):
        torch.manual_seed(N)
        model, t0 = cls(), time.time()
        curve = train_dsm(model, A_train[:N], 8000, NET_CHECKPOINTS, seed=N)
        nets[(name, N)] = dict(model=model, curve=curve)
        print(f"N = {N:4d}  {name}: {time.time() - t0:5.1f} s; selected step {min(curve, key=curve.get)}, "
              f"validation error {min(curve.values()):.3f}")
""")

nb.md(r"""
## 4. The comparison, live

Every model is scored on the same 512 test sequences at the twelve levels, against the exact score. Two references frame the comparison:
- **the true kernel**, with error 0 by definition;
- **the best linear denoiser**, $-Q_tx$ with the chain's covariance, which is the linear floor of notebook 1.
""")

nb.code(r"""
for N in (128, 2048):
    methods = {"EM-BP (mixture, 25 parameters)":
                   lambda x, t, p=em[N]["params"]: cl.bp_score(x, t, mixture_log_kernel(p, u), log_mu, u, w),
               "window CNN": net_score(nets[("window CNN", N)]["model"]),
               "global MLP": net_score(nets[("global MLP", N)]["model"]),
               "best linear denoiser": lambda x, t: cl.linear_score(x, t, cl.ar1_cov())}
    per_level, pooled = cl.score_errors(methods, lambda x, t: cl.bp_score(x, t, log_K_true, log_mu, u, w),
                                        A_test, np.random.default_rng(99))
    em[N]["test"], em[N]["per_level"] = pooled, per_level
    print(f"N = {N}")
    for m, v in pooled.items():
        print(f"   {m:32s} {v:.4f}   ({v / pooled['EM-BP (mixture, 25 parameters)']:.1f} x EM-BP)")

fig, ax = plt.subplots(figsize=(4.4, 2.8))
styles = {"EM-BP (mixture, 25 parameters)": (cl.BLUE, "s", "EM–BP"), "window CNN": (cl.GREEN, "^", "window CNN"),
          "global MLP": (cl.ORANGE, "o", "global MLP"), "best linear denoiser": (cl.GREY, "", "best linear")}
for m, (color, marker, label) in styles.items():
    ax.loglog(cl.T_LEVELS, em[2048]["per_level"][m], marker=marker or None, color=color, ms=3.5, lw=1.0,
              ls="--" if not marker else "-", label=label)
ax.set_xlabel("diffusion time $t$"); ax.set_ylabel("relative score error")
ax.legend(loc="lower left", frameon=False, ncol=2)
""")

nb.md(r"""
The figure shows the error at each level for $N=2048$.
- **EM–BP** is the most accurate of the three learned models at every level.
- **The best linear denoiser** is better still at large $t$. It is given the true covariance, and at large noise the score is linear, so only the covariance matters. The small error of EM–BP there comes from its slightly imperfect estimate of the covariance.
- **The window CNN** has a floor at small and intermediate $t$. That is the locality floor of notebook 1: a radius-4 window cannot see the long-range part of the score, and more data does not help.
- **The global MLP** has no such constraint but learns slowly: it has to discover the chain structure from scratch, across all 32 sites at once.

A note on parameter updates. EM selects its iteration among a few hundred. The networks are still improving after thousands of steps (in the paper, after 32,000).
""")

nb.code(r"""
fig, ax = plt.subplots(figsize=(4.4, 2.7))
N = 2048
c = em[N]["curve"]
ax.loglog(list(c), list(c.values()), "s-", color=cl.BLUE, ms=3.5, lw=1.0, label="EM–BP")
for name, color, marker in (("window CNN", cl.GREEN, "^"), ("global MLP", cl.ORANGE, "o")):
    c = nets[(name, N)]["curve"]
    ax.loglog(list(c), list(c.values()), marker=marker, color=color, ms=3.5, lw=1.0, label=name)
ax.set_yticks([0.03, 0.05, 0.1, 0.2, 0.5]); ax.set_yticklabels(["0.03", "0.05", "0.1", "0.2", "0.5"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("parameter updates"); ax.set_ylabel("validation error")
ax.legend(loc="lower left", frameon=False)
""")

nb.md(r"""
This is validation error against the number of parameter updates at $N=2048$: EM iterations for EM–BP, SGD steps for the networks.
- One EM iteration is much more expensive than one SGD step, because it is a BP pass over all the data. In the paper an iteration costs 190 to 270 BiGRU steps at $N=2048$.
- So fewer updates do not mean less time. The paper's Section 5.4 does the accounting in seconds.

## 5. The paper's numbers

The live run above is one seed. The paper's Figure 7 is the same comparison on the cluster:
- 16 seeds, 401 grid points, 32,000 network steps;
- six network architectures;
- $N$ from 32 to 2048.

The rows of EM–BP (experiment E02a) and of the networks (E03) are **paired**: the same seed, $N$ and test sequences. The cell below reads them from `outputs/`, exactly as the paper's figure generator does (`tools/paper_figs/make_paper_figures.py::_paired_e03`).
""")

nb.code(r"""
import csv, glob
from collections import defaultdict
import pandas as pd

risk = defaultdict(lambda: defaultdict(dict))                 # risk[arm][N][seed]
bundle = {}
with open(cl.REPO / "outputs/E02a/capacity.csv") as fh:
    for r in csv.DictReader(fh):
        if r["region"] == "all" and r["arm"] == "em_bp" and int(r["components"]) == 8:
            key = (int(r["seed"]), int(r["n_chains"]))
            risk["em_bp"][key[1]][key[0]] = float(r["risk"]); bundle[key] = r["test_bundle"]
with open(cl.REPO / "outputs/E03/confirm.csv") as fh:
    for r in csv.DictReader(fh):
        if r["region"] == "all":
            key = (int(r["seed"]), int(r["n_chains"]))
            assert bundle[key] == r["test_bundle"], "unpaired row"
            risk[r["arch"]][key[1]][key[0]] = float(r["risk"])

ns = sorted(risk["em_bp"])
archs = ("mlp", "window", "bigru", "tcn", "transformer", "unet")
mean = {a: np.array([np.mean(list(risk[a][n].values())) for n in ns]) for a in ("em_bp",) + archs}
print("seed means (16 seeds), relative score error")
print(pd.DataFrame(mean, index=pd.Index(ns, name="N")).round(4).to_string())
print("\nnetwork / EM-BP, mean of per-seed ratios")
ratio = {a: [np.mean([risk[a][n][s] / risk["em_bp"][n][s] for s in risk["em_bp"][n]]) for n in ns] for a in archs}
print(pd.DataFrame(ratio, index=pd.Index(ns, name="N")).round(2).to_string())
best = [min(archs, key=lambda a: mean[a][i]) for i in range(len(ns))]
print("\nbest network at each N:", dict(zip(ns, best)))
""")

nb.code(r"""
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for a in ("tcn", "transformer", "unet"):
    ax.loglog(ns, mean[a], "-", color=cl.GREY, lw=0.7, alpha=0.6)
ax.loglog(ns, mean["mlp"], "o-", color=cl.ORANGE, lw=1.0, label="global MLP")
ax.loglog(ns, mean["window"], "^-", color=cl.GREEN, lw=1.0, label="window CNN")
ax.loglog(ns, mean["bigru"], "D-", color="black", lw=1.0, ms=4, label="BiGRU")
ax.loglog(ns, mean["em_bp"], "s-", color=cl.BLUE, lw=1.0, label="EM–BP")
ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylim(0.015, 1.0); ax.set_xlim(ns[0] / 1.4, ns[-1] * 1.4)
ax.set_xlabel("training sequences $N$"); ax.set_ylabel("relative score error")
ax.legend(loc="upper right", frameon=False, ncol=2)
""")

nb.md(r"""
This is the paper's Figure 7, with the three other networks (TCN, transformer, U-Net) as thin grey lines.
- **EM–BP**, with 25 parameters, has the lowest error at every $N$: from 0.099 at $N=32$ to 0.023 at $N=2048$.
- **The global MLP** is 5.8 to 9.9 times worse.
- **The window CNN** is 2.1 to 5.6 times worse. Its error barely moves with $N$ (0.14 to 0.12), because of the locality floor.
- **The best network at each $N$** is 2.1 to 2.8 times worse: the window CNN at $N=32$, BiGRU above.

The live run lands close to the paper, given its smaller budget: one seed, a 201-point grid and 8,000 network steps.
- The networks land within about 10% of their 16-seed means.
- EM–BP matches at $N=128$.
- At $N=2048$ EM–BP is behind (0.031 against 0.023). It was still improving when it stopped: its selected checkpoint is the last one, at 200 iterations, while the paper allows 400. The likelihood flattens after about 20 iterations, but the shape of the innovation keeps improving long after (the paper measures a median of 229 updates for the shape).
""")

nb.code(r"""
print("            EM-BP           window CNN       global MLP")
print("            live   paper    live   paper     live   paper")
for N in (128, 2048):
    i = ns.index(N); r = em[N]["test"]
    print(f"N = {N:4d}   {r['EM-BP (mixture, 25 parameters)']:.3f}  {mean['em_bp'][i]:.3f}    "
          f"{r['window CNN']:.3f}  {mean['window'][i]:.3f}     {r['global MLP']:.3f}  {mean['mlp'][i]:.3f}")
""")

nb.md(r"""
### Other kernel families (experiment E56)

The mixture is one choice of family. E56 learns the kernel with six more families, by the same EM, on the same sequences.
- **Four shift families**, which expand the log-innovation law in a basis: B-splines, radial functions, Fourier and Legendre (25 parameters each).
- **Two agnostic families** that assume nothing about the shape:
  - a 2-D log-linear kernel (100 parameters);
  - the **neural energy kernel**, $K_\theta(a'\mid a)\propto e^{-E_\theta(a,a')}$, with $E_\theta$ a small MLP.

Notebook 4 is about the neural energy kernel.
""")

nb.code(r"""
k = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(cl.REPO / "outputs/hpc_E56_s*/kernels.csv")))])
k = k[k.failed == 0].drop_duplicates(["seed", "n_chains", "arm"])
fam = k.groupby(["arm", "n_chains"]).risk_pooled.mean().unstack()
fam.loc["mixture (E02a)"] = mean["em_bp"]
fam.loc["best network (E03)"] = np.minimum.reduce([mean[a] for a in archs])
print("seed means, relative score error"); print(fam.round(4).to_string())

fig, ax = plt.subplots(figsize=(4.4, 3.0))
names = {"spline": "B-spline", "rbf": "RBF", "fourier": "Fourier", "legendre": "Legendre",
         "loglinear2d": "log-linear 2-D", "energy": "neural energy"}
for (arm, label), color, marker in zip(names.items(), cl.fs.CAT[1:], "o^v<>p"):
    ax.loglog(fam.columns, fam.loc[arm], marker=marker, color=color, lw=1.0, ms=3.5, label=label)
ax.loglog(ns, mean["em_bp"], "s-", color=cl.BLUE, lw=1.0, ms=3.5, label="mixture")
ax.loglog(ns, fam.loc["best network (E03)"], "D--", color="black", lw=1.0, ms=3.5, label="best network")
ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_yticks([0.02, 0.05, 0.1, 0.2]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylim(0.017, 0.5); ax.set_xlim(ns[0] / 1.4, ns[-1] * 1.4)
ax.set_xlabel("training sequences $N$"); ax.set_ylabel("relative score error")
ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
""")

nb.md(r"""
- **Every shift family** beats the best network at every $N$, in 16 of 16 seeds (E56, P1). They land within 1.07–1.34 times the mixture.
- **The neural energy kernel** knows nothing about shifts, yet it ties the mixture at $N=2048$ (0.0235 against 0.0231) and beats every network.
- **The 2-D log-linear kernel** is the exception: it loses to the window CNN.

What matters is that the family can represent the conditional law of the chain. A family that cannot (notebook 4) is no better than the linear denoiser.

## Summary

- **Learning the denoiser = learning the kernel.** EM with BP as the E-step learns it from noisy sequences alone.
  - It needs no differentiation through BP and no noise schedule.
  - The likelihood rises monotonically.
- **Accuracy.** With 25 parameters it beats every network trained on the same data, at every $N$:
  - the best network is 2.1–2.8 times worse;
  - the global MLP is 5.8–9.9 times worse;
  - the window CNN is held back by the locality floor of notebook 1.
- **Families.** Every family that can represent the Laplace chain's conditional law does about as well, including an agnostic neural kernel.

Notebook 4 moves to the Allen–Cahn field. There the conditional law depends on the current state, so shift families fail, and the neural kernel is learned two ways: by maximum likelihood on clean data, and by EM on noisy data.
""")

if __name__ == "__main__":
    nb.build("03_em_bp_vs_networks.ipynb")
