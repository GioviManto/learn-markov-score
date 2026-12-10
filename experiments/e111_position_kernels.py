#!/usr/bin/env python
"""E111 — position-dependent and position-independent kernels: generation, and extrapolation past the training length.

Chains (markov_score.nonstationary.NonstationaryLaplaceChain): E68's stationary, drift10, switch05 and the periodic
schedules periodic8 and periodic12 (defined at any length). Training length 32, n in (128, 2048), seeds 0-7.

Arms (one cell per chain, seed, n, arm):
    shared_energy   one NeuralEnergyKernel for every link (E68's arm, E68's tags and EM)
    site_rel        E68's site_energy (position s_k = 2k/(L-2) - 1), E68's tags; at L = 128 read two ways:
                    site_rel (stretched) and site_abs (continued past the training range)
    site_fourier    the same network with the position as sin/cos(2 pi m k / 64), m = 1..8 (e111 tags)
    window, window_pos, transformer, transformer_abs     networks by E109's continuous-level DSM recipe
    oracle          the true per-link kernels inside BP in the sampler
    exact           a second independent draw of the chain (the floor of every generation metric)

Each arm: denoising excess over the per-link BP reference at L = 32 (and 128 on stationary/periodic chains), E68's
risk_pooled at L = 32 (G1), and E64's sampler at L = 32 (1024 samples) and 128 (256 samples) against exact draws:
pair_sw2, link_sw2, var_err, corr_err. Samples of seed 0 at n = 2048 are kept.

Parts: bundles (validation and test bundles with the reference, cached), arms.

PREDECLARED in experiments/registry/E111.json (G1-G3, P1-P6, D1-D3) before this file was written.

    python experiments/e111_position_kernels.py --quick --output-dir outputs/E111_quick --workers 4
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e68_nonstationary as e68  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import gen_metrics as gm  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import ExpectedStatistics  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.nonstationary import NonstationaryLaplaceChain  # noqa: E402
from markov_score.site_bp import site_bp_batch  # noqa: E402
from markov_score.site_energy_kernel import SiteEnergyKernel  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

N_TRAIN, T_SCHEDULE = FROZEN.n_sites, tuple(FROZEN.t_grid)
CHAINS = {"stationary": ("drift", 0.0, 8), "drift10": ("drift", 1.0, 8), "switch05": ("switch", 0.5, 8),
          "periodic8": ("periodic", 1.0, 8), "periodic12": ("periodic", 1.0, 12)}
E68_CHAINS = ("stationary", "drift10", "switch05")
EXTRAP = ("stationary", "periodic8", "periodic12")
KERNEL_ARMS = ("site_fourier", "site_rel", "shared_energy")
NET_ARMS = ("transformer_abs", "transformer", "window_pos", "window")
ARMS = KERNEL_ARMS + NET_ARMS + ("oracle", "exact")                 # slowest first

SETTINGS = dict(
    e68.SETTINGS,
    cells=tuple(CHAINS), seeds=tuple(range(8)), sizes=(2048, 128), arms=ARMS, long_length=128, n_freq=8,
    n_gen={32: 1024, 128: 256}, gen_steps=400, t_min=0.005, t_max=3.0, n_proj=64, n_keep=64,
    ladders=dict(e68.SETTINGS["ladders"], site_rel=e68.SETTINGS["ladders"]["site_energy"],
                 site_fourier=e68.SETTINGS["ladders"]["site_energy"], nets=e109.LADDER_E93),
    tfm=dict(d=32, heads=4, layers=2), tfm_lr=3e-3, window=dict(radius=4, width=64), window_pos=dict(radius=4, width=64),
    window_lr=1e-3, attn_budget=16e6,
)
QUICK = dict(
    e68.QUICK, cells=("stationary", "switch05", "periodic8"), seeds=(0,), sizes=(32,), long_length=48,
    n_gen={32: 32, 48: 16}, gen_steps=8, n_proj=16, n_keep=4,
    ladders=dict(e68.QUICK["ladders"], site_rel=(2, 4), site_fourier=(2, 4), nets=(10, 20)),
)


# ============================================================================================ chains and bundles

def chain_of(cfg, cell, L=N_TRAIN):
    schedule, delta, period = CHAINS[cell]
    return NonstationaryLaplaceChain(schedule, delta, n_sites=int(L), d_rho=cfg["d_rho"], d_logsd=cfg["d_logsd"],
                                     period=period)


def _tag(cell, kind, L):
    """E68's tags on E68's chains at the training length, so E68's bundles and fits reproduce; e111 tags otherwise."""
    if cell in E68_CHAINS and L == N_TRAIN:
        return f"e68-{kind}"
    return f"e111-{kind}-L{L}"


def make_bundle(cfg, kind, cell, seed, L, ref_grid=None):
    chain = chain_of(cfg, cell, L)
    grid, w = make_grid(cfg["half_width"], ref_grid or cfg["ref_grid"])
    rng = rng_for(_tag(cell, kind, L), cell, seed)
    A = chain.sample(rng, cfg["n_val"] if kind == "val" else cfg["n_test"])
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        out[t] = (X, e68._reference(chain, grid, w, X, t))
    return out


def _bundle_path(out, kind, cell, seed, L):
    return Path(out) / "bundles" / f"{kind}_{cell}_s{seed}_L{L}.npz"


def load_bundle(out, kind, cell, seed, L):
    z = np.load(_bundle_path(out, kind, cell, seed, L))
    return {t: (z[f"X_{i}"], z[f"m_{i}"]) for i, t in enumerate(T_SCHEDULE)}


def _ref_check(cfg, cell, seed, L, bundle):
    chain = chain_of(cfg, cell, L)
    grid, w = make_grid(cfg["half_width"], cfg["check_grid"])
    num = den = 0.0
    for t, (X, m_ref) in bundle.items():
        al, de = alpha_delta(t)
        fine = e68._reference(chain, grid, w, X, t)
        num += float((((al * (m_ref - fine)) / de) ** 2).sum())
        den += float((((al * fine - X) / de) ** 2).sum())
    return float(np.sqrt(num / den))


def _bundle_cell(args):
    cfg, out, kind, cell, seed, L = args
    p = _bundle_path(out, kind, cell, seed, L)
    t0 = time.perf_counter()
    b = make_bundle(cfg, kind, cell, seed, L)
    ensure_dir(p.parent)
    np.savez(p.with_suffix(".tmp.npz"), **{f"X_{i}": b[t][0] for i, t in enumerate(T_SCHEDULE)},
             **{f"m_{i}": b[t][1] for i, t in enumerate(T_SCHEDULE)})
    p.with_suffix(".tmp.npz").replace(p)
    check = (_ref_check(cfg, cell, seed, L, b) if (kind == "test" and seed == cfg["seeds"][0]
                                                    and cell.startswith("periodic")) else np.nan)
    print(f"  [E111 bundle] {kind} {cell} s={seed} L={L} {time.perf_counter() - t0:.0f} s"
          + ("" if np.isnan(check) else f" ref_check={check:.2e}"), flush=True)
    return [{"kind": kind, "cell": cell, "seed": seed, "L": L, "bundle": e03._bundle_hash(b), "ref_check_rel": check,
             "seconds": time.perf_counter() - t0}]


def lengths(cfg, cell):
    return (N_TRAIN, int(cfg["long_length"])) if cell in EXTRAP else (N_TRAIN,)


# ============================================================================================ kernel arms

class KernelArm:
    """E68's KernelArm for shared_energy and site_rel (= E68's site_energy, same tags), plus site_fourier."""

    def __init__(self, arm, cfg, grid, seed_key):
        self.arm, self.grid = arm, grid
        n_links = N_TRAIN - 1
        if arm == "shared_energy":
            self.k = NeuralEnergyKernel.init(cfg["energy_hidden"], int(rng_for("e68-energy-init", *seed_key).integers(2**31)),
                                             cfg["half_width"], lr=cfg["energy_lr"], n_inner=cfg["energy_inner"],
                                             fresh_on_reject=True)
        elif arm == "site_rel":
            self.k = SiteEnergyKernel.init(cfg["energy_hidden"], int(rng_for("e68-energy-init", *seed_key).integers(2**31)),
                                           cfg["half_width"], n_links, lr=cfg["energy_lr"], n_inner=cfg["energy_inner"])
        elif arm == "site_fourier":
            self.k = SiteEnergyKernel.init(cfg["energy_hidden"], int(rng_for("e111-energy-init", *seed_key).integers(2**31)),
                                           cfg["half_width"], n_links, lr=cfg["energy_lr"], n_inner=cfg["energy_inner"],
                                           pos="fourier", n_freq=cfg["n_freq"])
        else:
            raise ValueError(arm)

    def log_kernels(self, n_links=None, extend="stretch"):
        if self.arm == "shared_energy":
            lk = self.k.log_transition_matrix(self.grid)
            return lk if n_links is None else np.broadcast_to(lk, (int(n_links),) + lk.shape)
        return self.k.log_transition_matrices(self.grid, n_links=n_links, extend=extend)

    def step(self, xi, n_chains):
        stats = lambda x, n_edges: ExpectedStatistics(xi=x, site1=np.zeros(len(self.grid)), log_evidence=0.0,  # noqa: E731
                                                      n_edges=n_edges, n_chains=n_chains)
        new = object.__new__(KernelArm)
        new.arm, new.grid = self.arm, self.grid
        if self.arm == "shared_energy":
            new.k = self.k.m_step(stats(xi.sum(axis=0), n_chains * len(xi)), self.grid)
        else:
            new.k = self.k.m_step(stats(xi, n_chains * len(xi)), self.grid)
        return new

    def theta(self):
        return np.asarray(self.k.theta)


def fit_kernel(arm, cfg, A, cell, seed, val):
    """E68's fit_kernel (EM through per-link BP, Gaussian first-site law, the lowest validation risk on the ladder)."""
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    X, al, de = e68.training_views(A, cell, seed)
    ladder = tuple(sorted(cfg["ladders"][arm]))
    model, mu = KernelArm(arm, cfg, grid, (cell, seed, len(A))), (0.0, 1.0)
    saved, evidence, t0 = {}, [], time.perf_counter()
    for it in range(1, max(ladder) + 1):
        r = site_bp_batch(grid, w, model.log_kernels(), X, al, de, e68.log_gauss(grid, *mu), pairs=True)
        evidence.append(float(r.log_evidence.mean()))
        model = model.step(r.xi, len(A))
        m1 = float(r.site1 @ grid) / len(A)
        mu = (m1, max(float(r.site1 @ grid**2) / len(A) - m1**2, (grid[1] - grid[0]) ** 2))
        if it in ladder:
            saved[it] = (model, mu)
    wall = time.perf_counter() - t0
    curve = {c: e03._risk(e68._pairs(m.log_kernels(), mu_, grid, w, val)) for c, (m, mu_) in saved.items()}
    best = min(curve, key=curve.get)
    model, mu = saved[best]
    info = {"checkpoint": best, "at_cap": int(best == max(ladder)), "fit_wall": wall, "n_iters": len(evidence),
            "val_risk": curve[best], "n_params": int(model.theta().size), "mu_mean": mu[0], "mu_var": mu[1],
            "val_curve": ";".join(f"{c}:{v:.5f}" for c, v in sorted(curve.items()))}
    return model, mu, grid, w, info


def site_pm(grid, w, lks, mu):
    lm = e68.log_gauss(grid, *mu)
    return lambda X, t: site_bp_batch(grid, w, lks, X, *alpha_delta(t), lm).means


def sample_site_chain(lks, log_mu, grid, w, n, rng):
    """Exact ancestral samples of a chain with per-link grid kernels lks[k, i, j] = log K_k(u_i | u_j)."""
    p0 = np.exp(log_mu - log_mu.max()) * w
    idx = np.empty((n, len(lks) + 1), dtype=np.int64)
    idx[:, 0] = np.searchsorted(np.cumsum(p0 / p0.sum()), rng.random(n), side="right").clip(0, len(grid) - 1)
    for k, lk in enumerate(lks):
        P = np.exp(lk - lk.max(axis=0, keepdims=True)) * w[:, None]
        C = np.cumsum(P / P.sum(axis=0, keepdims=True), axis=0)
        idx[:, k + 1] = (C[:, idx[:, k]] < rng.random(n)[None, :]).sum(axis=0).clip(0, len(grid) - 1)
    return grid[idx]


# ============================================================================================ metrics

def excess(pm, bundle) -> float:
    """Excess DSM over the reference per entry, alpha^2 / Delta mean (m - m_ref)^2, averaged over the twelve levels."""
    tot = []
    for t, (X, m_ref) in bundle.items():
        al, de = alpha_delta(t)
        tot.append(float(al * al / de * np.mean((pm(X, t) - m_ref) ** 2)))
    return float(np.mean(tot))


def position_metrics(G, R, cfg, seed) -> dict:
    """Position-resolved generation metrics of G against R (both (m, L)): pooled pair_sw2, link_sw2 (mean over links of
    the sliced W2 of the 2-D pairs), var_err (mean |log var| per site), corr_err (mean |corr| difference per link)."""
    n_proj = int(cfg["n_proj"])
    pairs = lambda X: np.stack([X[:, :-1], X[:, 1:]], axis=-1).reshape(-1, 2)  # noqa: E731
    link = [gm.sliced_wasserstein2(np.stack([G[:, k], G[:, k + 1]], 1), np.stack([R[:, k], R[:, k + 1]], 1),
                                   n_proj=n_proj, seed=seed) for k in range(G.shape[1] - 1)]
    corr = lambda X: np.array([np.corrcoef(X[:, k], X[:, k + 1])[0, 1] for k in range(X.shape[1] - 1)])  # noqa: E731
    return dict(pair_sw2=gm.sliced_wasserstein2(pairs(G), pairs(R), n_proj=n_proj, seed=seed),
                link_sw2=float(np.mean(link)), var_err=float(np.mean(np.abs(np.log(G.var(0)) - np.log(R.var(0))))),
                corr_err=float(np.mean(np.abs(corr(G) - corr(R)))), n_gen=len(G), n_ref=len(R))


# ============================================================================================ one arm cell

def _net(cfg, arm):
    from markov_score import nn_torch as nt
    if arm == "window":
        return lambda: nt.build("window", N_TRAIN, **cfg["window"])
    if arm == "window_pos":
        return lambda: nt.build("window_pos", N_TRAIN, **cfg["window_pos"])
    if arm == "transformer":
        return lambda: nt.build("transformer", N_TRAIN, **cfg["tfm"])
    if arm == "transformer_abs":
        return lambda: nt.build("transformer", N_TRAIN, **cfg["tfm"], pos="abs")
    raise ValueError(arm)


def _arm_cell(args):
    cfg, out, cell, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t_cell = time.time()
    base = {"cell": cell, "seed": seed, "n": n}
    Ls = lengths(cfg, cell)
    bundles = {L: load_bundle(out, "test", cell, seed, L) for L in Ls}
    val = load_bundle(out, "val", cell, seed, N_TRAIN)
    train_tag = "e68-train" if cell in E68_CHAINS else "e111-train"
    A = chain_of(cfg, cell).sample(rng_for(train_tag, cell, seed, n), n)
    rows, pms, chains, info = [], {}, {}, {}
    if arm in KERNEL_ARMS:
        model, mu, grid, w, info = fit_kernel(arm, cfg, A, cell, seed, val)
        lk32 = model.log_kernels()
        lk32 = lk32 if lk32.ndim == 3 else np.broadcast_to(lk32, (N_TRAIN - 1,) + lk32.shape)
        reads = {arm: {N_TRAIN: lk32}}
        if len(Ls) > 1:
            L = Ls[1]
            if arm == "site_rel":
                reads = {"site_rel": {N_TRAIN: lk32, L: model.log_kernels(L - 1, "stretch")},
                         "site_abs": {N_TRAIN: lk32, L: model.log_kernels(L - 1, "continue")}}
            else:
                reads[arm][L] = model.log_kernels(L - 1, "continue")
        for name, by_L in reads.items():
            for L, lks in by_L.items():
                pms[(name, L)] = site_pm(grid, w, lks, mu)
                chains[(name, L)] = lambda m, rng, lks=lks: sample_site_chain(lks, e68.log_gauss(grid, *mu), grid, w, m, rng)
        risk = e03._risk(e68._pairs(lk32, mu, grid, w, bundles[N_TRAIN]))   # E68's risk_pooled (test bundle)
        info = {**info, "risk_pooled": risk}
    elif arm in NET_ARMS:
        def val_score(pm):
            return excess(pm, val)
        cfg_n = dict(cfg, ladders={"e111": cfg["ladders"]["nets"]})
        lr = cfg["tfm_lr"] if arm.startswith("transformer") else cfg["window_lr"]
        net, info = e110.train_net(cfg_n, "e111", cell, seed, n, A, val_score, _net(cfg, arm), lr, f"e111-{arm}")
        for L in Ls:
            pms[(arm, L)] = e110.chunked(net, L, cfg["attn_budget"])
    elif arm == "oracle":
        grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
        for L in Ls:
            ch = chain_of(cfg, cell, L)
            lm = ch.log_mu(grid)
            lks = ch.log_kernels(grid)
            pms[(arm, L)] = lambda X, t, lks=lks, lm=lm: site_bp_batch(grid, w, lks, X, *alpha_delta(t), lm).means
    # ---- denoising
    for (name, L), pm in pms.items():
        t0 = time.time()
        rows.append({**base, "arm": name, "L": L, "kind": "dsm", "excess": excess(pm, bundles[L]), "wall": time.time() - t0,
                     **({k: v for k, v in info.items() if k != "val_curve"} if L == N_TRAIN else {})})
    # ---- generation
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    keep = {}
    for L in Ls:
        m = int(cfg["n_gen"][L])
        R = chain_of(cfg, cell, L).sample(rng_for("e111-ref", cell, seed, n, L), m)
        outs = []
        if arm == "exact":
            outs.append(("exact", chain_of(cfg, cell, L).sample(rng_for("e111-exact2", cell, seed, n, L), m)))
        for (name, LL), pm in pms.items():
            if LL == L:
                outs.append((name, e109.generate(pm, (m, L), ladder, rng_for("e111-gen-noise", cell, seed, n, L))))
        for (name, LL), fn in chains.items():
            if LL == L:
                outs.append((f"{name}_chain", fn(m, rng_for("e111-chain", cell, seed, n, L))))
        for name, G in outs:
            rows.append({**base, "arm": name, "L": L, "kind": "gen", **position_metrics(G, R, cfg, seed)})
            keep[f"{name}_L{L}"] = G[: int(cfg["n_keep"])]
            r = rows[-1]
            print(f"  [E111] {cell} s={seed} n={n} L={L} {name:16s} link_sw2={r['link_sw2']:.4f} "
                  f"var_err={r['var_err']:.3f} corr_err={r['corr_err']:.3f}", flush=True)
        keep[f"reference_L{L}"] = R[: int(cfg["n_keep"])]
    if seed == cfg["seeds"][0] and n == max(cfg["sizes"]):
        np.savez_compressed(ensure_dir(Path(out) / "samples") / f"{cell}_{arm}_s{seed}_n{n}.npz", **keep)
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E111] {cell} seed={seed} n={n} {arm} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


# ============================================================================================ parts

def part_bundles(cfg, out, workers):
    cells = [(cfg, str(out), kind, c, s, L) for c in cfg["cells"] for s in cfg["seeds"]
             for kind, L in [("val", N_TRAIN)] + [("test", L) for L in lengths(cfg, c)]
             if not _bundle_path(out, kind, c, s, L).exists()]
    print(f"  bundles: {len(cells)} to build", flush=True)
    write_csv(Path(out) / "bundles.csv", run_cells(cells, _bundle_cell, workers, out, "bundles.csv",
                                                   key=lambda c: f"{c[2]}_{c[3]}_s{c[4]}_L{c[5]}"))


def part_arms(cfg, out, workers):
    cells = [(cfg, str(out), c, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"]
             for c in cfg["cells"] for s in cfg["seeds"]]
    print(f"  arms: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "e111.csv", run_cells(cells, _arm_cell, workers, out, "e111.csv",
                                                key=lambda c: f"{c[2]}_s{c[3]}_n{c[4]}_{c[5]}"))


def main() -> None:
    parser = experiment_parser("e111_position_kernels", "position-dependent kernels: generation and extrapolation")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
        cfg["n_gen"] = {N_TRAIN: 32, int(cfg["long_length"]): 16}
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"bundles": ("validation and test bundles with the per-link BP reference", lambda c, o: part_bundles(c, o, w)),
             "arms": ("every arm: fit, denoising, generation", lambda c, o: part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_train": N_TRAIN, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
