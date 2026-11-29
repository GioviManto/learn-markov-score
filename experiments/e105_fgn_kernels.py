#!/usr/bin/env python
"""E105 -- where does the neural kernel break on fractional Gaussian noise? (memory H x sample size n x chain length d x width)

E83's chains (fGn, exact Gaussian score, closed-form floors of the best first- and second-order chain) with the neural kernels
added: nk1_h* (E58's NeuralEnergyKernel, clean ML) and nk2_h* (NeuralPairEnergyKernel on the pair state, clean ML), plus
mix_clean (the C = 8 mixture by clean ML, the non-neural kernel under the same protocol). At d = 32 the draws carry E83's tags,
so E83's rows at n in (512, 2048) are reused (gate G2). Arms and sizes per cell group: see `cells`.

PREDECLARED in experiments/registry/E105.json (G1-G4, P1-P8, D1-D4) before this file was written.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e62_second_order as e62  # noqa: E402
import e83_fgn as e83  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.ar2_kernel import clean_triples  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import clean_statistics  # noqa: E402
from markov_score.kernels import MixtureInnovationKernel  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.neural_pair_kernel import NeuralPairEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e83.T_SCHEDULE
HURST = e83.HURST
D_MAIN = 32
RANK = ("nk2", "first", "pair", "nk1", "mix", "window", "mlp", "floor")        # slowest first, for the worker pool's tail

SETTINGS = dict(
    e83.SETTINGS, hurst=HURST, seeds=tuple(range(8)), nk_pair_grid=101, nk1_ladder=e58.SETTINGS["ladder"],
    nk2_ladder=(5, 10, 20, 40, 80, 160), energy_lr=1e-2, energy_inner=10, pair_energy_lr=1e-2,
    mix_ladder=e58.SETTINGS["ladder"], d_axis=(16, 64), main_sizes=(128, 512, 2048, 8192), width_sizes=(512, 2048),
    only_cells="", only_arms="", only_d="", only_n="",
)
QUICK = dict(e83.QUICK, hurst=(0.5, 0.8), seeds=(0,), nk_pair_grid=21, grid_size=101, pair_grid=21, nk1_ladder=(2, 4),
             nk2_ladder=(2, 4), mix_ladder=(2, 4), d_axis=(16,), main_sizes=(32,), width_sizes=(32,), n_val=32, n_test=32)


# ---------------------------------------------------------------------------------------- the design

def cells(cfg):
    """(d, H, seed, n, arm). d = 32 main grid, widths, and the d axis at n = 2048 (see the registry's design)."""
    out = []
    seeds, hs = cfg["seeds"], cfg["hurst"]
    sizes = cfg["main_sizes"]
    n_lo, n_hi, n_mid = min(sizes), max(sizes), 2048 if 2048 in sizes else max(sizes)
    for n in sizes:
        arms = ["nk1_h32", "nk2_h32", "mix_clean"]
        if n in (n_lo, n_hi):
            arms += ["window", "mlp"]                  # E83 has these at 512 and 2048
        if n == n_lo:
            arms += ["first", "pair"]
        out += [(D_MAIN, H, s, n, a) for a in arms for H in hs for s in seeds]
    for n in cfg["width_sizes"]:
        out += [(D_MAIN, H, s, n, a) for a in ("nk1_h16", "nk1_h64", "nk2_h16") for H in hs for s in seeds]
    out += [(D_MAIN, H, s, n_mid, a) for a in ("floor1", "floor2") for H in hs for s in seeds]
    for d in cfg["d_axis"]:
        arms = ("nk1_h32", "nk2_h32", "mix_clean", "first", "window", "mlp", "floor1", "floor2")
        out += [(d, H, s, n_mid, a) for a in arms for H in hs for s in seeds]
    only = cfg.get("only_cells")
    if only:
        out = [c for c in out if f"{c[0]}:{c[3]}:{c[4]}" in set(only.split(","))]
    for key, col in (("only_arms", 4), ("only_d", 0), ("only_n", 3)):        # job splits: comma lists, empty = all
        if cfg.get(key):
            keep = set(str(cfg[key]).split(","))
            out = [c for c in out if str(c[col]) in keep]
    rank = lambda a: RANK.index(next(r for r in RANK if a.startswith(r)))
    return sorted(out, key=lambda c: (rank(c[4]), -c[3], c[0], c[1], c[2]))


def _key(c):
    d, H, s, n, a = c
    return f"d{d}_H{H:.2f}_s{s}_n{n}_{a}"


# ---------------------------------------------------------------------------------------- data (E83's tags at d = 32)

def _tag(d):
    return () if d == D_MAIN else (d,)


def sample(H, rng, n, d):
    return rng.standard_normal((n, d)) @ np.linalg.cholesky(e83.fgn_cov(H, d)).T


def bundle(cfg, kind, H, seed, d):
    S = e83.fgn_cov(H, d)
    rng = rng_for(f"e83-{kind}", H, seed, *_tag(d))
    A = sample(H, rng, cfg["n_val"] if kind == "val" else cfg["n_test"], d)
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        out[t] = (X, e83.gaussian_means(S, X, t))
    return out


def groups(A, H, seed, d):
    idx = np.array_split(rng_for("e83-train-em-split", H, seed, *_tag(d)).permutation(len(A)), len(T_SCHEDULE))
    noise = rng_for("e83-train-em-noise", H, seed, *_tag(d))
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * A[ix] + np.sqrt(de) * noise.standard_normal(A[ix].shape), al, de))
    return out


# ---------------------------------------------------------------------------------------- the neural kernel fits

def _slope(k, grid, w, mu_fn):
    """Slope of the fitted first-order conditional mean E[a_t | a_{t-1}] (invariant-law weighted), D4."""
    lk = k.log_transition_matrix(grid)
    m = (np.exp(lk) * (w * grid)[:, None]).sum(axis=0)
    pi = np.exp(mu_fn(k)) * w
    return float((pi * grid * m).sum() / (pi * grid * grid).sum())


def fit_clean_first(cfg, kernel, A, grid, w, val, mu_fn, ladder):
    stats, t0, saved, cur = clean_statistics(grid, A), time.perf_counter(), {}, kernel
    top = max(ladder)
    for it in range(top + 1):
        if it in ladder:
            saved[it] = cur
        if it < top:
            cur = cur.m_step(stats, grid)
    curve = {}
    for it in sorted(saved):
        try:
            curve[it] = e03._risk(e62._first_pairs(saved[it], grid, w, mu_fn, val))
        except FloatingPointError:
            curve[it] = np.inf
    best = min(curve, key=curve.get)
    k = saved[best]
    return k, {"checkpoint": best, "at_cap": int(best == top), "wall": time.perf_counter() - t0, "val_risk": curve[best],
               "n_params": int(np.asarray(k.theta).size), "final_lr": float(getattr(k, "lr", np.nan)),
               "stalled": int(float(getattr(k, "lr", 1.0)) < 1e-10 and best == top),
               "fit_slope": _slope(k, grid, w, mu_fn)}


def fit_clean_pair(cfg, kernel, A, grid, w, val, ladder):
    xi3, t0, saved, cur = clean_triples(grid, A), time.perf_counter(), {}, kernel
    top = max(ladder)
    for it in range(top + 1):
        if it in ladder:
            saved[it] = cur
        if it < top:
            cur = cur.m_step(xi3, grid, w)
    curve = {}
    for it in sorted(saved):
        try:
            curve[it] = e03._risk(e62._pair_pairs(saved[it], grid, w, val))
        except FloatingPointError:
            curve[it] = np.inf
    best = min(curve, key=curve.get)
    k = saved[best]
    return k, {"checkpoint": best, "at_cap": int(best == top), "wall": time.perf_counter() - t0, "val_risk": curve[best],
               "n_params": int(np.asarray(k.theta).size), "final_lr": float(k.lr),
               "stalled": int(float(k.lr) < 1e-10 and best == top), "fit_slope": np.nan}


# ---------------------------------------------------------------------------------------- the cell

def _cell(args):
    cfg, (d, H, seed, n, arm) = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    e03.N_SITES = d                                   # the networks and E03's scorer are built for d sites
    e03.REGIONS["all"] = slice(0, d)
    val, test = bundle(cfg, "val", H, seed, d), bundle(cfg, "test", H, seed, d)
    base = {"d": d, "hurst": H, "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test)}
    S = e83.fgn_cov(H, d)
    try:
        if arm in ("floor1", "floor2"):
            Q = e83.first_order_cov(S) if arm == "floor1" else e83.second_order_cov(S)
            pairs = [e03._sq(e83.gaussian_means(Q, X, t), m, X, t, e03.REGIONS["all"]) for t, (X, m) in test.items()]
            info = {"closed_form": e83.closed_form_floor(S, Q)}
        else:
            A = sample(H, rng_for("e83-train", H, seed, n, *_tag(d)), n, d)
            if arm == "first":
                grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
                k, mu_fn, info = e62.fit_first(cfg, groups(A, H, seed, d), grid, w, val, (H, seed, n, *_tag(d)))
                pairs = e62._first_pairs(k, grid, w, mu_fn, test)
            elif arm == "pair":
                grid, w = make_grid(cfg["half_width"], cfg["pair_grid"])
                k, info = e62.fit_pair(cfg, groups(A, H, seed, d), grid, w, val, (H, seed, n, *_tag(d)))
                pairs = e62._pair_pairs(k, grid, w, test)
            elif arm == "mix_clean":
                grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
                mu_fn = e33._stationary_mu(grid, w)
                k0 = MixtureInnovationKernel.init(cfg["components"], rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                                                  rng=rng_for("e105-mix-init", H, seed, n, d))
                k, info = fit_clean_first(cfg, k0, A, grid, w, val, mu_fn, set(cfg["mix_ladder"]))
                pairs = e62._first_pairs(k, grid, w, mu_fn, test)
            elif arm.startswith("nk1_h"):
                grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
                mu_fn = e33._stationary_mu(grid, w)
                s0 = int(rng_for("e105-nk1-init", H, seed, n, d, arm).integers(0, 2**31 - 1))
                k0 = NeuralEnergyKernel.init(hidden=int(arm[5:]), seed=s0, half_width=cfg["half_width"],
                                             lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], fresh_on_reject=True)
                k, info = fit_clean_first(cfg, k0, A, grid, w, val, mu_fn, set(cfg["nk1_ladder"]))
                pairs = e62._first_pairs(k, grid, w, mu_fn, test)
            elif arm.startswith("nk2_h"):
                grid, w = make_grid(cfg["half_width"], cfg["nk_pair_grid"])
                s0 = int(rng_for("e105-nk2-init", H, seed, n, d, arm).integers(0, 2**31 - 1))
                k0 = NeuralPairEnergyKernel.init(hidden=int(arm[5:]), seed=s0, half_width=cfg["half_width"],
                                                 lr=cfg["pair_energy_lr"], n_inner=cfg["energy_inner"])
                k, info = fit_clean_pair(cfg, k0, A, grid, w, val, set(cfg["nk2_ladder"]))
                pairs = e62._pair_pairs(k, grid, w, test)
            else:                                     # window, mlp: E03's screened winners
                net = cfg["nets"][arm]
                den, info = e03._train_select(cfg, arm, net["hp"], net["lr"], net["mode"], A, val, seed, 0)
                pairs = e03._eval(den, test, "all")
    except FloatingPointError as exc:                 # E33 amendment 3: a failed fit is a row, and it counts against
        print(f"  [E105] d={d} H={H:.2f} seed={seed} n={n:>5} {arm:9s} FAILED: {exc}", flush=True)
        return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}",
                 "risk_pooled": np.nan} for t in T_SCHEDULE]
    rows = e62._rows(base, arm, pairs, info)
    print(f"  [E105] d={d} H={H:.2f} seed={seed} n={n:>5} {arm:9s} pooled={rows[0]['risk_pooled']:.4f}", flush=True)
    return rows


def part_arms(cfg, out, workers):
    cs = [(cfg, c) for c in cells(cfg)]
    print(f"  arms: {len(cs)} cells", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cs, _cell, workers, out, "arms.csv", key=lambda c: _key(c[1])))


def main() -> None:
    parser = experiment_parser("e105_fgn_kernels", "neural kernels on fractional Gaussian noise, exact score known")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"arms": ("the arms on fGn", lambda c, o: part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": D_MAIN, "t_schedule": list(T_SCHEDULE), "quick": args.quick,
                "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
