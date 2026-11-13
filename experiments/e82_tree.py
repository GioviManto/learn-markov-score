#!/usr/bin/env python
"""E82 — a tree instead of a chain: the Laplace chain's kernel on a binary tree whose internal nodes are hidden.

The paper's section title says a noisy Markov chain is a tree, and its limits say the graph must be a tree, but every
experiment is a chain. Here the graph is a binary tree of depth 5: the root is N(0, 1), every child is
rho * parent + Laplace noise (the paper's Laplace kernel, rho = 0.85), the 32 leaves are the data and the 31 internal
nodes are never observed. The leaves are not a Markov chain of any order, but the posterior given noisy leaves is a
tree, so BP on the tree (markov_score.tree_bp) is exact and EM through it learns the kernel from noisy leaves alone.

Arms
    tree_mixture    the C = 8 mixture kernel by EM through tree BP, one noisy view of each tree's leaves
    tree_energy     the neural kernel (width 16) by the same EM
    chain_mixture   the paper's method used blindly: the mixture as a first-order CHAIN kernel on the leaf sequence
    mlp, window, tcn, bigru, transformer, unet   E03's networks and recipe, DSM on the clean leaves
    lmmse           the best linear denoiser, from the exact leaf covariance

Parts
-----
check     gates G1 (Gaussian tree against the closed form) and G2 (401 against 801 points) -> gates.csv
bundles   per seed: validation and test trees with the exact reference, cached under bundles/
arms      seeds x sizes x arms -> arms.csv, one row per level

PREDECLARED in experiments/registry/E82.json (P1-P5, D1-D4, G1-G3) before this file was written.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from protocol import PROTOCOL  # noqa: E402
from markov_score import tree_bp as tb  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.kernels import GaussianAR1Kernel, MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = tuple(FROZEN.t_grid)
RHO = FROZEN.rho
DEPTH = 5
N_LEAVES = 2 ** DEPTH
assert N_LEAVES == FROZEN.n_sites, "E03's networks are built for FROZEN.n_sites inputs"
NETS = ("bigru", "transformer", "tcn", "unet", "window", "mlp")
ARMS = ("tree_energy", "chain_mixture", "tree_mixture") + NETS + ("lmmse",)        # slowest first

SETTINGS = dict(
    seeds=tuple(range(8)), sizes=(128, 512, 2048), arms=ARMS,
    n_val=PROTOCOL.n_val, n_test=PROTOCOL.n_test, grid_size=FROZEN.n_grid, half_width=FROZEN.half_width,
    components=8, em_init_rho=PROTOCOL.em_init_rho, em_init_var=PROTOCOL.em_init_var,
    tree_mixture_ladder=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600),
    tree_energy_ladder=(10, 20, 40, 80, 120, 160, 220, 300, 400, 600, 800, 1200),
    chain_ladder=PROTOCOL.em_checkpoints,
    energy_hidden=16, energy_lr=1e-2, energy_inner=10,
    # E03's screened winners (outputs/E03/winners.json; tests/test_e82.py holds the copy equal to the file)
    nets={"mlp": {"hp": {"hidden": [128, 128]}, "lr": 1e-3, "mode": "eps"},
          "window": {"hp": {"radius": 4, "width": 64}, "lr": 1e-3, "mode": "eps"},
          "tcn": {"hp": {"channels": 32, "dilations": [1, 2, 4, 8]}, "lr": 1e-3, "mode": "eps"},
          "bigru": {"hp": {"hidden": 32}, "lr": 1e-3, "mode": "eps"},
          "transformer": {"hp": {"d": 32, "heads": 4, "layers": 2}, "lr": 3e-3, "mode": "eps"},
          "unet": {"hp": {"channels": 16}, "lr": 1e-3, "mode": "eps"}},
    net_steps=PROTOCOL.net_steps, net_checkpoints=PROTOCOL.net_checkpoints, batch_size=PROTOCOL.batch_size,
    grad_clip=PROTOCOL.grad_clip, torch_threads=1, chunk=128,
    check_trees=256, check_grid=801,
)
QUICK = dict(seeds=(0,), sizes=(32,), arms=("tree_mixture", "tree_energy", "chain_mixture", "window", "lmmse"),
             n_val=32, n_test=32, grid_size=101, tree_mixture_ladder=(2, 4), tree_energy_ladder=(2, 4), chain_ladder=(2, 4),
             energy_hidden=8, net_steps=20, net_checkpoints=(10, 20), check_trees=8, check_grid=201)


# ---------------------------------------------------------------------------------------- data

def true_log_k(grid):
    return LaplaceAR1(RHO).log_transition_matrix(grid)


def sample(rng, n):
    return tb.sample_leaves(RHO, tb.laplace_noise(RHO), rng, n, DEPTH)


def tree_mean_fn(cfg, grid, w, log_k):
    return lambda X, t: tb.tree_bp_batch(grid, w, log_k, X, *alpha_delta(t), chunk=int(cfg["chunk"]))[0]


def chain_mean_fn(grid, w, log_k):
    return lambda X, t: grid_bp_batch(grid, w, log_k, X, *alpha_delta(t))[0]


def pairs_of(mean_fn, bundle):
    return [e03._sq(mean_fn(X, t), m_ref, X, t, e03.REGIONS["all"]) for t, (X, m_ref) in bundle.items()]


def make_bundle(cfg, kind, seed):
    """Noisy leaves at the twelve levels with the exact posterior means (tree BP, true kernel)."""
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    mean = tree_mean_fn(cfg, grid, w, true_log_k(grid))
    rng = rng_for(f"e82-{kind}", seed)
    A = sample(rng, cfg["n_val"] if kind == "val" else cfg["n_test"])
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        out[t] = (X, mean(X, t))
    return out


def _bundle_path(out, kind, seed):
    return Path(out) / "bundles" / f"{kind}_s{seed}.npz"


def load_bundle(out, kind, seed):
    z = np.load(_bundle_path(out, kind, seed))
    return {t: (z[f"X_{i}"], z[f"m_{i}"]) for i, t in enumerate(T_SCHEDULE)}


def _bundle_cell(args):
    cfg, out, kind, seed = args
    p = _bundle_path(out, kind, seed)
    t0 = time.perf_counter()
    b = make_bundle(cfg, kind, seed)
    ensure_dir(p.parent)
    np.savez(p.with_suffix(".tmp.npz"), **{f"X_{i}": b[t][0] for i, t in enumerate(T_SCHEDULE)},
             **{f"m_{i}": b[t][1] for i, t in enumerate(T_SCHEDULE)})
    p.with_suffix(".tmp.npz").replace(p)
    print(f"  [E82 bundle] {kind} seed={seed} {time.perf_counter() - t0:.0f} s", flush=True)
    return [{"kind": kind, "seed": seed, "bundle": e03._bundle_hash(b), "seconds": time.perf_counter() - t0}]


def one_view_groups(A, seed, n):
    """EM's interface, as E03's: one noisy copy of each tree's leaves, the trees split across the twelve levels."""
    idx = np.array_split(rng_for("e82-em-split", seed, n).permutation(len(A)), len(T_SCHEDULE))
    noise = rng_for("e82-em-noise", seed, n)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * A[ix] + np.sqrt(de) * noise.standard_normal(A[ix].shape), al, de))
    return out


# ---------------------------------------------------------------------------------------- arms

def _select(saved, score):
    """The checkpoint with the lowest validation error; one whose BP loses all mass cannot be selected."""
    curve = {}
    for it, k in sorted(saved.items()):
        try:
            v = score(k)
        except FloatingPointError:
            v = np.inf
        curve[it] = v if np.isfinite(v) else np.inf
    if not np.isfinite(min(curve.values())):
        raise FloatingPointError("BP lost all mass at every checkpoint on the validation bundle")
    best = min(curve, key=curve.get)
    return saved[best], {"checkpoint": int(best), "at_cap": int(best == max(saved)), "val_risk": float(curve[best]),
                         "n_params": int(np.asarray(saved[best].theta).size),
                         "val_curve": ";".join(f"{i}:{v:.6g}" for i, v in sorted(curve.items()))}


def fit_tree_kernel(cfg, arm, groups, grid, w, val, seed, n):
    if arm == "tree_mixture":
        k0 = MixtureInnovationKernel.init(cfg["components"], rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                                          rng=rng_for("e82-mix-init", seed, n))
        ladder = set(cfg["tree_mixture_ladder"])
    else:
        s = int(rng_for("e82-energy-init", seed, n).integers(0, 2 ** 31 - 1))
        k0 = NeuralEnergyKernel.init(hidden=int(cfg["energy_hidden"]), seed=s, half_width=cfg["half_width"],
                                     lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], fresh_on_reject=True)
        ladder = set(cfg["tree_energy_ladder"])
    t0 = time.perf_counter()
    _, trace, saved = tb.fit_tree_em(k0, grid, w, groups, n_iters=max(ladder), checkpoints=ladder, chunk=int(cfg["chunk"]))
    wall = time.perf_counter() - t0
    k, info = _select(saved, lambda kk: e03._risk(pairs_of(tree_mean_fn(cfg, grid, w, kk.log_transition_matrix(grid)), val)))
    ev = np.asarray(trace["log_evidence"], dtype=float)
    drop = float(max(0.0, -np.diff(ev).min()) / max(trace["n_edges"], 1)) if len(ev) > 1 else 0.0
    info.update({"wall": wall, "sec_per_iter": float(np.mean(trace["seconds"])), "monotone_violation": drop,
                 "fit_rho": float(getattr(k, "rho", np.nan)), "final_lr": float(getattr(k, "lr", np.nan)),
                 "theta": ";".join(f"{v:.10g}" for v in np.asarray(k.theta, dtype=float))})
    return k, info


def fit_chain_kernel(cfg, groups, grid, w, val, seed, n):
    """The mixture as a first-order chain kernel on the leaf sequence (E02a's fit and ladder): the wrong graph."""
    k0 = MixtureInnovationKernel.init(cfg["components"], rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                                      rng=rng_for("e82-chain-init", seed, n))
    ladder = set(cfg["chain_ladder"])
    t0 = time.perf_counter()
    _, trace, saved = fit_em(k0, grid, w, groups, n_iters=max(ladder), tol=FROZEN.em_loglik_tol, checkpoints=ladder)
    wall = time.perf_counter() - t0
    k, info = _select(saved, lambda kk: e03._risk(pairs_of(chain_mean_fn(grid, w, kk.log_transition_matrix(grid)), val)))
    info.update({"wall": wall, "sec_per_iter": float(np.mean(trace.seconds)) if trace.seconds else np.nan,
                 "fit_rho": float(k.rho), "theta": ";".join(f"{v:.10g}" for v in np.asarray(k.theta, dtype=float))})
    return k, info


def _rows(base, arm, pairs, info):
    pooled = e03._risk(pairs)
    return [{**base, "arm": arm, "t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan,
             "risk_pooled": pooled, "failed": 0, **info} for t, (e, r) in zip(T_SCHEDULE, pairs)]


def _arm_cell(args):
    cfg, out, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    val, test = load_bundle(out, "val", seed), load_bundle(out, "test", seed)
    base = {"seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val), "test_bundle": e03._bundle_hash(test)}
    A = sample(rng_for("e82-train", seed, n), n)
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    try:
        if arm == "lmmse":
            cov = tb.leaf_covariance(RHO, DEPTH)

            def mean(X, t):
                al, de = alpha_delta(t)
                return X @ (al * cov @ np.linalg.inv(al ** 2 * cov + de * np.eye(N_LEAVES))).T
            pairs, info = pairs_of(mean, test), {}
        elif arm in ("tree_mixture", "tree_energy"):
            k, info = fit_tree_kernel(cfg, arm, one_view_groups(A, seed, n), grid, w, val, seed, n)
            pairs = pairs_of(tree_mean_fn(cfg, grid, w, k.log_transition_matrix(grid)), test)
        elif arm == "chain_mixture":
            k, info = fit_chain_kernel(cfg, one_view_groups(A, seed, n), grid, w, val, seed, n)
            pairs = pairs_of(chain_mean_fn(grid, w, k.log_transition_matrix(grid)), test)
        else:
            net = cfg["nets"][arm]
            den, ninfo = e03._train_select(cfg, arm, net["hp"], net["lr"], net["mode"], A, val, seed, 0)
            pairs = e03._eval(den, test, "all")
            info = {k: ninfo[k] for k in ("checkpoint", "at_cap", "wall", "n_params", "val_curve")}
    except FloatingPointError as exc:
        print(f"  [E82] seed={seed} n={n:>5} {arm:13s} FAILED: {exc}", flush=True)
        return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}",
                 "risk_pooled": np.nan} for t in T_SCHEDULE]
    rows = _rows(base, arm, pairs, info)
    print(f"  [E82] seed={seed} n={n:>5} {arm:13s} pooled={rows[0]['risk_pooled']:.4f} ck={info.get('checkpoint')}", flush=True)
    return rows


# ---------------------------------------------------------------------------------------- gates G1, G2

def _rel(m_hat, m_ref, X, t):
    e, r = e03._sq(m_hat, m_ref, X, t, e03.REGIONS["all"])
    return float(np.sqrt(e / r))


def part_check(cfg, out, workers):
    """G1: tree BP against the Gaussian closed form. G2: the Laplace tree on the working grid against a finer one."""
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    fine, wf = make_grid(cfg["half_width"], cfg["check_grid"])
    cov = tb.leaf_covariance(RHO, DEPTH)
    gauss = GaussianAR1Kernel(rho=RHO, q=1 - RHO ** 2)
    rows = []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        rng = rng_for("e82-check", t)
        Ag = tb.sample_leaves(RHO, tb.gaussian_noise(RHO), rng, cfg["check_trees"], DEPTH)
        Xg = al * Ag + np.sqrt(de) * rng.standard_normal(Ag.shape)
        exact = Xg @ (al * cov @ np.linalg.inv(al ** 2 * cov + de * np.eye(N_LEAVES))).T
        g1 = _rel(tb.tree_bp_batch(grid, w, gauss.log_transition_matrix(grid), Xg, al, de)[0], exact, Xg, t)
        Al = sample(rng, cfg["check_trees"])
        Xl = al * Al + np.sqrt(de) * rng.standard_normal(Al.shape)
        m_fine = tb.tree_bp_batch(fine, wf, true_log_k(fine), Xl, al, de)[0]
        g2 = _rel(tb.tree_bp_batch(grid, w, true_log_k(grid), Xl, al, de)[0], m_fine, Xl, t)
        rows += [{"gate": "G1", "t": t, "rel_error": g1}, {"gate": "G2", "t": t, "rel_error": g2}]
        print(f"  [E82 check] t={t:g}  G1 {g1:.2e}  G2 {g2:.2e}", flush=True)
    write_csv(Path(out) / "gates.csv", rows)


# ---------------------------------------------------------------------------------------- parts

def part_bundles(cfg, out, workers):
    # every cell is listed: run_cells skips the finished ones, so a resumed job rebuilds nothing and keeps every row
    cells = [(cfg, str(out), kind, s) for s in cfg["seeds"] for kind in ("test", "val")]
    print(f"  bundles: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "bundles.csv", run_cells(cells, _bundle_cell, workers, out, "bundles.csv",
                                                   key=lambda c: f"{c[2]}_s{c[3]}"))


def part_arms(cfg, out, workers):
    cells = [(cfg, str(out), s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"] for s in cfg["seeds"]]
    print(f"  arms: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cells, _arm_cell, workers, out, "arms.csv",
                                                key=lambda c: f"s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e82_tree", "a binary tree with hidden internal nodes: tree BP, EM, and the networks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("gates G1 and G2", lambda c, o: part_check(c, o, w)),
             "bundles": ("validation and test trees with the exact reference", lambda c, o: part_bundles(c, o, w)),
             "arms": ("the arms", lambda c, o: part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_leaves": N_LEAVES, "depth": DEPTH, "rho": RHO, "t_schedule": list(T_SCHEDULE), "quick": args.quick,
                "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
