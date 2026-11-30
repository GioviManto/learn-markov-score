#!/usr/bin/env python
"""E99 — the synthetic-calcium ladder: which mechanism breaks the first-order kernel, and does the pair-state kernel repair it?

Rungs (markov_score.calcium_ladder; every one has an exact oracle): R0 E84's calcium_a, R1 slow decay (gamma 0.98), R2 rise time
(AR(2), roots 0.90 and 0.55), R4 saturation (h(c) = c / (1 + c / K)), R5 spike bursting (amendments A1/A2 of E99: R5 replaces the
registered jitter, R3 is dropped because its oracle fails G1 at the affordable pair grid).

Arms on the same draws within a rung: lmmse (Monte-Carlo covariance of the rung, E57's estimator), the first-order energy kernel
(E61's EM through grid BP on 701 points, E56's ladder), the pair-state kernel (E97's Ar2MixtureKernel EM through pair-state BP on
141 points, E97's ladder), and the window CNN and the BiGRU (E57's cell, E03's recipe and winners). The score is E61's: the
relative score error against the rung's exact posterior mean, pooled over the twelve levels.

Parts
-----
oracle    (rung, split, level) -> the noisy test/validation bundles with exact posterior means, cached as npz in --set bundle_dir
check     G1: the oracle against a twice finer grid on 256 test chains -> check.csv
kernels   lmmse + energy + pair -> kernels.csv
nets      window + bigru -> nets.csv

Validation and test bundles do NOT depend on the seed (one set per rung: 'the same test draws for every arm within a rung');
the training chains and EM views are E61's (tags e61-<rung>-train, e61-<rung>-em-*, with R0 under E84's name calcium_a).

PREDECLARED in experiments/registry/E99.json (design, G1-G3, P1-P5, amendments A1, A2) before this file was written.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e57_chain_families as e57  # noqa: E402
import e61_chain_panel as e61  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import calcium_ladder as cl  # noqa: E402
from markov_score.ar2_kernel import Ar2MixtureKernel, fit_pair_em  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.pair_bp import pair_bp_batch, stationary_pair  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

N_SITES, T_SCHEDULE = e61.N_SITES, e61.T_SCHEDULE
RUNGS = ("R0", "R1", "R2", "R4", "R5")
TAG_NAME = {"R0": "calcium_a"}          # E61/E84's name for R0's training and EM tags (G2 reproduces E84)
PAIR_LADDER = (10, 20, 40, 80, 120, 160, 220, 300)
PAIR_GRID = 141

SETTINGS = dict(e61.SETTINGS, rungs=RUNGS, chains=RUNGS, sizes=(32, 128, 512, 2048), seeds=tuple(range(8)), half_width=14.0,
                grid_size=701, n_val=256, n_test=512, check_chains=256, cov_chains=4000, pair_components=8,
                pair_grid=PAIR_GRID, pair_ladder=PAIR_LADDER, kernel_arms=("energy", "pair"), net_archs=("window", "bigru"),
                bundle_dir="")
QUICK = dict(e61.QUICK, rungs=("R0", "R2"), chains=("R0", "R2"), sizes=(32,), seeds=(0,), half_width=14.0, grid_size=141,
             n_val=8, n_test=8, check_chains=8, cov_chains=200, pair_components=2, pair_grid=41, pair_ladder=(2, 4),
             kernel_arms=("energy", "pair"), net_archs=("window", "bigru"), ladder=(2, 4), net_checkpoints=(20, 40),
             energy_hidden=8, bundle_dir="")

_RUNG_CACHE: dict = {}


def rung_of(name: str):
    if not _RUNG_CACHE:
        _RUNG_CACHE.update(cl.make_rungs())
    return _RUNG_CACHE[name]


def tag_name(rung: str) -> str:
    return TAG_NAME.get(rung, f"e99-{rung}")


def oracle_size(cfg, kind: str, check: bool = False) -> int:
    """quick runs shrink every grid; full runs use the registered sizes (701/1401 first order and saturation, 201/401 pair)."""
    full = cl.CHECK_GRID[kind] if check else cl.ORACLE_GRID[kind]
    return int(full if not cfg.get("quick_grids") else (cfg["grid_size"] * (2 if check else 1) if kind != "pair"
                                                         else cfg["pair_grid"] * (2 if check else 1)))


# ---------------------------------------------------------------------------------------- bundles (the oracle, cached)

def _chains(rung: str, split: str, n: int) -> np.ndarray:
    r = rung_of(rung)
    rng = rng_for(f"e99-{rung}-{split}-chains")
    return np.stack([r.sample(rng, N_SITES) for _ in range(n)])


def _noisy(rung: str, split: str, A: np.ndarray, t: float) -> np.ndarray:
    al, de = alpha_delta(t)
    return al * A + np.sqrt(de) * rng_for(f"e99-{rung}-{split}-noise", t).standard_normal(A.shape)


def _bundle_file(cfg, rung: str, split: str, t: float) -> Path:
    return Path(cfg["bundle_dir"]) / f"{rung}_{split}_t{t:g}.npz"


def level_bundle(cfg, rung: str, split: str, t: float):
    """(X, m_ref) of one level: from the cache, else computed (and cached) here."""
    n = int(cfg["n_val"] if split == "val" else cfg["n_test"])
    path = _bundle_file(cfg, rung, split, t) if cfg.get("bundle_dir") else None
    if path is not None and path.exists():
        z = np.load(path)
        if z["X"].shape[0] == n:
            return z["X"], z["m_ref"]
    A = _chains(rung, split, n)
    X = _noisy(rung, split, A, t)
    al, de = alpha_delta(t)
    kind = cl.KIND[rung]
    m = cl.oracle_means(rung_of(rung), kind, X, al, de, oracle_size(cfg, kind))
    if path is not None:
        ensure_dir(path.parent)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, X=X, m_ref=m)
        os.replace(tmp, path)
    return X, m


def bundle(cfg, rung: str, split: str) -> dict:
    return {t: level_bundle(cfg, rung, split, t) for t in T_SCHEDULE}


def _oracle_cell(args):
    cfg, rung, split, t = args
    t0 = time.time()
    level_bundle(cfg, rung, split, t)
    return [{"rung": rung, "split": split, "t": t, "wall": time.time() - t0, "failed": 0}]


def _check_cell(args):
    cfg, rung, t = args
    kind = cl.KIND[rung]
    n = int(cfg["check_chains"])
    A = _chains(rung, "test", int(cfg["n_test"]))
    X = _noisy(rung, "test", A, t)[:n]               # the first n rows of the test bundle's own noisy level
    al, de = alpha_delta(t)
    coarse = cl.oracle_means(rung_of(rung), kind, X, al, de, oracle_size(cfg, kind))
    fine = cl.oracle_means(rung_of(rung), kind, X, al, de, oracle_size(cfg, kind, check=True))
    e, r = e03._sq(coarse, fine, X, t, e03.REGIONS["all"])
    return [{"rung": rung, "t": t, "sq_err": e, "sq_ref": r, "grid": oracle_size(cfg, kind),
             "ref_grid": oracle_size(cfg, kind, check=True), "failed": 0}]


# ---------------------------------------------------------------------------------------- the cells' common data

def _bundle_hash(b) -> str:
    return e03._bundle_hash(b)


def _cell_common(cfg, rung, seed, n):
    """E61's signature with E99's data: training chains with E61's tag, seed-free validation and test bundles with the exact means."""
    grid, weights = make_grid(cfg["half_width"], cfg["grid_size"])
    tn = tag_name(rung)
    rng_train = rng_for(f"e61-{tn}-train", seed, n)
    r = rung_of(rung)
    A = np.stack([r.sample(rng_train, N_SITES) for _ in range(n)])
    val, test = bundle(cfg, rung, "val"), bundle(cfg, rung, "test")
    base = dict(chain=rung, seed=seed, n_chains=n, val_bundle=_bundle_hash(val), test_bundle=_bundle_hash(test))
    return A, val, test, base, grid, weights, None, None


# E57's network cell reads this at call time (as E61 and E84 do): the networks now train on E99's rungs.
e57._cell_common = _cell_common


def _groups(rung, A, seed):
    return e61._one_view_groups(tag_name(rung), A, seed)


# ---------------------------------------------------------------------------------------- arms

def _lmmse_pairs(cfg, rung, test):
    r = rung_of(rung)
    rng = rng_for(f"e99-{rung}-cov")
    S = np.stack([r.sample(rng, N_SITES) for _ in range(int(cfg["cov_chains"]))])
    return e57._lmmse_pairs(np.cov(S, rowvar=False), S.mean(0), test)


def _pair_pairs(kernel, bundle_, grid, w):
    """per-level (sq_err, sq_ref) of the pair-state kernel against the exact means; non-finite BP is a FloatingPointError."""
    if not np.all(np.isfinite(np.asarray(kernel.theta, float))):
        raise FloatingPointError("non-finite kernel parameters")
    lk2 = kernel.log_k2(grid, w)
    log_mu2 = np.log(np.maximum(stationary_pair(lk2, w), 1e-300))
    out = []
    for t in T_SCHEDULE:
        X, m_ref = bundle_[t]
        al, de = alpha_delta(t)
        with np.errstate(all="ignore"):
            m, _ = pair_bp_batch(grid, w, lk2, X, al, de, log_mu2)
        if not np.all(np.isfinite(m)):
            raise FloatingPointError(f"pair BP lost mass at t = {t}")
        out.append(e03._sq(m, m_ref, X, t, e03.REGIONS["all"]))
    return out


def _fit_pair(cfg, rung, seed, n, A, val):
    grid, w = make_grid(cfg["half_width"], int(cfg["pair_grid"]))
    k0 = Ar2MixtureKernel.init(int(cfg["pair_components"]), rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                               rng=rng_for("e99-pair-init", rung, seed, n))
    ladder = tuple(int(c) for c in cfg["pair_ladder"])
    t0 = time.perf_counter()
    with np.errstate(all="ignore"):
        saved, sec_iter = fit_pair_em(k0, grid, w, _groups(rung, A, seed), set(ladder))
    wall = time.perf_counter() - t0
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = e03._risk(_pair_pairs(saved[it], val, grid, w))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation bundle")
    k = saved[best]
    return k, grid, w, {"checkpoint": best, "at_cap": int(best == max(saved)), "n_params": int(len(k.theta)),
                        "val_risk": best_v, "val_curve": ";".join(f"{a}:{b:.6g}" for a, b in sorted(curve.items())),
                        "wall": wall, "sec_per_iter": sec_iter, "phi1": float(k.phi[0]), "phi2": float(k.phi[1])}


def _kernel_cell(args):
    cfg, rung, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    A, val, test, base, grid, weights, *_ = _cell_common(cfg, rung, seed, n)
    row0 = {**base, "arm": arm}
    if arm == "lmmse":
        pairs = _lmmse_pairs(cfg, rung, test)
        pooled = e03._risk(pairs)
        return [{**row0, "t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan,
                 "risk_pooled": pooled, "failed": 0} for t, (e, r) in zip(T_SCHEDULE, pairs)]
    try:
        if arm == "energy":
            k0 = e61._init(cfg, tag_name(rung), "energy", seed, n)
            k, info = e56._fit_and_select(cfg, k0, _groups(rung, A, seed), grid, weights, val)
            pairs = e56._pairs(k, test, grid, weights)
            extra = {"hp": e61._hp(cfg, "energy")}
        elif arm == "pair":
            k, g2, w2, info = _fit_pair(cfg, rung, seed, n, A, val)
            pairs = _pair_pairs(k, test, g2, w2)
            extra = {"hp": json.dumps({"C": int(cfg["pair_components"]), "grid": int(cfg["pair_grid"])})}
        else:
            raise ValueError(f"unknown arm {arm!r}")
    except FloatingPointError as exc:       # E33 amendment 3: a failed fit is a row, and it counts against
        print(f"  [E99] {rung} seed={seed} n={n:>5} {arm:8s} FAILED: {exc}", flush=True)
        return [{**row0, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}", "risk_pooled": np.nan}
                for t in T_SCHEDULE]
    pooled = e03._risk(pairs)
    theta = ";".join(f"{v:.10g}" for v in np.asarray(k.theta, dtype=float))
    print(f"  [E99] {rung} seed={seed} n={n:>5} {arm:8s} pooled={pooled:.4f} ck={info['checkpoint']}", flush=True)
    return [{**row0, **extra, "t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan,
             "risk_pooled": pooled, **info, "theta": theta, "failed": 0} for t, (e, r) in zip(T_SCHEDULE, pairs)]


def _key(cell):
    _, rung, seed, n, arm = cell
    return f"{rung}_s{seed}_n{n}_{arm}"


# ---------------------------------------------------------------------------------------- parts

def part_oracle(cfg, out, workers):
    cells = [(cfg, r, sp, t) for r in cfg["rungs"] for sp in ("val", "test") for t in T_SCHEDULE]
    write_csv(Path(out) / "oracle.csv", run_cells(cells, _oracle_cell, workers, out, "oracle.csv",
                                                  key=lambda c: f"{c[1]}_{c[2]}_t{c[3]:g}"))


def part_check(cfg, out, workers):
    cells = [(cfg, r, t) for r in cfg["rungs"] for t in T_SCHEDULE]
    write_csv(Path(out) / "check.csv", run_cells(cells, _check_cell, workers, out, "check.csv",
                                                 key=lambda c: f"{c[1]}_t{c[2]:g}"))


def part_kernels(cfg, out, workers):
    cells = [(cfg, r, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in tuple(cfg["kernel_arms"]) + ("lmmse",)
             for r in cfg["rungs"] for s in cfg["seeds"]]
    print(f"  kernels: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kernel_cell, workers, out, "kernels.csv", key=_key))


def part_nets(cfg, out, workers):
    cells = [(cfg, r, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for r in cfg["rungs"] for s in cfg["seeds"]
             for a in cfg["net_archs"]]
    write_csv(Path(out) / "nets.csv", run_cells(cells, e57._net_cell, workers, out, "nets.csv", key=e57._net_key))


def main() -> None:
    parser = experiment_parser("e99_calcium_ladder", "synthetic calcium ladder: one mechanism at a time, exact oracles")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
        cfg["quick_grids"] = True
    cfg["chains"] = tuple(cfg["rungs"])
    cfg = apply_overrides(cfg, args.set)
    cfg["chains"] = tuple(cfg["rungs"])
    out = ensure_dir(args.output_dir)
    if not cfg["bundle_dir"]:
        cfg["bundle_dir"] = str(out / "bundles")
    w = args.workers
    parts = {"oracle": ("exact posterior means of the validation and test bundles", lambda c, o: part_oracle(c, o, w)),
             "check": ("G1: oracle grid refinement", lambda c, o: part_check(c, o, w)),
             "kernels": ("lmmse, energy, pair", lambda c, o: part_kernels(c, o, w)),
             "nets": ("window and bigru", lambda c, o: part_nets(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    tag = "_".join(selected) if args.only else "all"
    consts = {"R4": {"K": rung_of("R4").K, "mean": rung_of("R4").mean, "sd": rung_of("R4").sd}} if "R4" in cfg["rungs"] else {}
    if "R5" in cfg["rungs"]:
        consts["R5"] = {"stationary_variance": cl.measured_variance(rung_of("R5")), "burst": [0.40, 1.0]}
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, "rung_constants": consts, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
