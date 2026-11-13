#!/usr/bin/env python
"""E81 — BP with a first-order kernel plus a learned correction, on data that are not first-order Markov.

The paper's main limit: BP with a first-order kernel assumes first-order Markov data, and once the data are far enough
from a first-order chain the networks win. The repair it offers (BP on pairs) needs the order to be known. Here the two
are combined without knowing anything: BP with a first-order kernel is kept as the base, and a network learns only the
correction (markov_score.hybrid),

    eps_hat = eps_BP(x, t) + r_phi(x, eps_BP, t),      r_phi = 0 before training.

Two families of data:
    ar2      E62's second-order Laplace chains (phi2 from 0 to 0.6), E62's streams and bundles, exact pair-state reference
    regime   E73's hidden-regime chain, E73's streams and bundles, exact reference on the doubled grid

Arms (clean training sequences for all):
    first_clean     the C = 8 mixture as a first-order kernel by clean-data maximum likelihood, then BP: the hybrids' base
    bigru, window   E03's networks, E03's recipe
    hybrid_bigru, hybrid_window   the same networks as corrections on top of first_clean's BP

Parts
-----
bundles   ar2: validation and test bundles with the pair-state reference (E62's code), cached under bundles/
arms      ar2: phi2 x seeds x sizes x arms -> arms.csv
regime    seeds x sizes x arms -> regime.csv

PREDECLARED in experiments/registry/E81.json (P1-P5, D1-D3) before this file was written.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e57_chain_families as e57  # noqa: E402
import e62_second_order as e62  # noqa: E402
import e73_real_and_hidden as e73  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import hybrid  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import clean_statistics  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.regime_kernel import doubled, sample_regime_chain  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

N_SITES, T_SCHEDULE = FROZEN.n_sites, tuple(FROZEN.t_grid)
PHI2 = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
ARMS = ("hybrid_bigru", "hybrid_window", "bigru", "window", "first_clean")       # slowest first
HYBRID_ARCH = {"hybrid_bigru": "bigru", "hybrid_window": "window"}

SETTINGS = dict(
    e62.SETTINGS, phi2=PHI2, seeds=(0, 1, 2, 3), sizes=(512, 2048), arms=ARMS,
    nets={a: e57.SETTINGS["nets"][a] for a in ("bigru", "window")},
    hybrid_checkpoints=(0, 500, 1000, 2000, 4000, 8000, 16000, 32000),
    regime_sizes=(512, 2048), burn_regime=300,
)
QUICK = dict(e62.QUICK, phi2=(0.0, 0.4), seeds=(0,), sizes=(32,), regime_sizes=(32,), hybrid_checkpoints=(0, 10, 20),
             net_checkpoints=(10, 20), net_steps=20)


# ---------------------------------------------------------------------------------------- the base kernel and the hybrid

def base_kernel(cfg, A, val, key, cache_dir=None):
    """first_clean: the C = 8 mixture as a first-order kernel by clean-data maximum likelihood (E62's fit and ladder),
    its own stationary law at the first site. Returns (grid, w, log K, log mu, info); deterministic in `key`.

    The fit is the same for the three arms that need it on one data set (first_clean and the two hybrids) and its
    1,200 M-steps take about half an hour, so with `cache_dir` the first cell to finish writes it there (atomic rename)
    and the others load it; a cell that finds no file simply fits. The cached arrays are what the fit returned."""
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / ("_".join(str(k) for k in key) + ".npz")
        if path.exists():
            z = np.load(path, allow_pickle=False)
            return grid, w, z["lk"], z["mu"], json.loads(str(z["info"]))
    k, mu_fn, info = e62.fit_first(cfg, clean_statistics(grid, A), grid, w, val, key, clean=True)
    lk, mu = k.log_transition_matrix(grid), mu_fn(k)
    if path is not None:
        ensure_dir(path.parent)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, lk=lk, mu=mu, info=json.dumps(info))
        os.replace(tmp, path)
    return grid, w, lk, mu, info


def _bp_pairs(grid, w, lk, mu, bundle):
    return [e03._sq(grid_bp_batch(grid, w, lk, X, *alpha_delta(t), log_mu=mu)[0], m_ref, X, t, e03.REGIONS["all"])
            for t, (X, m_ref) in bundle.items()]


def fit_hybrid(cfg, arm, A, val, test, base, key):
    """Train the correction on top of the base kernel's BP; select the checkpoint on the validation error (all sites).
    Returns (test pairs, info); info["risk_ckpt0"] is the test error of the untrained hybrid, which must be BP's."""
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    grid, w, lk, mu, binfo = base
    arch = HYBRID_ARCH[arm]
    model = hybrid.build(arch, int(rng_for("e81-init", arm, *key).integers(0, 2 ** 31 - 1)), **cfg["nets"][arch]["hp"])
    hcfg = hybrid.HybridConfig(steps=max(cfg["hybrid_checkpoints"]), batch_size=int(cfg["batch_size"]),
                               lr=float(cfg["nets"][arch]["lr"]), grad_clip=float(cfg["grad_clip"]),
                               checkpoints=tuple(int(c) for c in cfg["hybrid_checkpoints"]),
                               seed=int(rng_for("e81-train", arm, *key).integers(0, 2 ** 31 - 1)), t_levels=T_SCHEDULE)
    t0 = time.perf_counter()
    saved = hybrid.train(model, A, lambda X, t: hybrid.bp_eps(grid, w, lk, mu, X, t), hcfg)
    train_seconds = time.perf_counter() - t0
    eps_val = {t: hybrid.bp_eps(grid, w, lk, mu, X, t) for t, (X, _) in val.items()}
    eps_test = {t: hybrid.bp_eps(grid, w, lk, mu, X, t) for t, (X, _) in test.items()}

    def pairs_on(bundle, eps):
        return [e03._sq(hybrid.posterior_mean(model, X, t, eps[t]), m_ref, X, t, e03.REGIONS["all"])
                for t, (X, m_ref) in bundle.items()]

    curve = {}
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        curve[step] = e03._risk(pairs_on(val, eps_val))
    model.load_state_dict(saved[0])
    risk0 = e03._risk(pairs_on(test, eps_test))
    best = min(curve, key=curve.get)
    model.load_state_dict(saved[best])
    info = {"checkpoint": int(best), "at_cap": int(best == max(saved)), "val_risk": float(curve[best]),
            "n_params": int(hybrid.n_params(model)), "risk_ckpt0": float(risk0), "base_val_risk": float(binfo["val_risk"]),
            "base_checkpoint": int(binfo["checkpoint"]), "base_rho": float(binfo["fit_rho"]),
            "train_seconds": train_seconds, "val_curve": ";".join(f"{k}:{v:.6f}" for k, v in sorted(curve.items()))}
    return pairs_on(test, eps_test), info


def run_arm(cfg, arm, A, val, test, key, seed, cache_dir=None):
    """One arm on one data set; `key` names the data set for the random streams."""
    if arm in ("bigru", "window"):
        net = cfg["nets"][arm]
        den, info = e03._train_select(cfg, arm, net["hp"], net["lr"], net["mode"], A, val, seed, 0)
        return e03._eval(den, test, "all"), {k: info[k] for k in ("checkpoint", "at_cap", "wall", "n_params", "val_curve")}
    base = base_kernel(cfg, A, val, key, cache_dir)
    if arm == "first_clean":
        grid, w, lk, mu, binfo = base
        return _bp_pairs(grid, w, lk, mu, test), dict(binfo)
    return fit_hybrid(cfg, arm, A, val, test, base, key)


def _failed(base, arm, exc):
    return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}", "risk_pooled": np.nan}
            for t in T_SCHEDULE]


# ---------------------------------------------------------------------------------------- ar2 (E62's chains)

def _ar2_cell(args):
    cfg, out, phi2, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    val, test = e62.load_bundle(out, "val", phi2, seed), e62.load_bundle(out, "test", phi2, seed)
    base = {"family": "ar2", "phi2": phi2, "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test)}
    A = e62.sample(phi2, rng_for("e62-train", phi2, seed, n), n, cfg["burn"])           # E62's training stream
    try:
        pairs, info = run_arm(cfg, arm, A, val, test, ("ar2", phi2, seed, n), seed, Path(out) / "base")
    except FloatingPointError as exc:
        print(f"  [E81 ar2] phi2={phi2:+.2f} seed={seed} n={n:>5} {arm:13s} FAILED: {exc}", flush=True)
        return _failed(base, arm, exc)
    rows = e62._rows(base, arm, pairs, info)
    print(f"  [E81 ar2] phi2={phi2:+.2f} seed={seed} n={n:>5} {arm:13s} pooled={rows[0]['risk_pooled']:.4f} "
          f"ck={info.get('checkpoint')}", flush=True)
    return rows


# ---------------------------------------------------------------------------------------- regime (E73's chain)

def regime_data(cfg, seed, n):
    """E73's hidden-regime cell: its training stream and its validation and test bundles (reference on the doubled grid)."""
    g, w = make_grid(cfg["half_width"], cfg["grid_size"])
    G, W = doubled(g, w)
    lk_true = e73.TRUE_REGIME.log_transition_matrix(G)
    mu_true = e33._stationary_mu(G, W)(e73.TRUE_REGIME)
    val = e73._regime_bundle("val", seed, cfg["n_val"], G, W, lk_true, mu_true)
    test = e73._regime_bundle("test", seed, cfg["n_test"], G, W, lk_true, mu_true)
    A = sample_regime_chain(e73.TRUE_REGIME, rng_for("e73-regime-train", seed, n), n, N_SITES, burn=cfg["burn_regime"])
    return A, val, test


def _regime_cell(args):
    cfg, out, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    A, val, test = regime_data(cfg, seed, n)
    base = {"family": "regime", "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test)}
    try:
        pairs, info = run_arm(cfg, arm, A, val, test, ("regime", seed, n), seed, Path(out) / "base")
    except FloatingPointError as exc:
        print(f"  [E81 regime] seed={seed} n={n:>5} {arm:13s} FAILED: {exc}", flush=True)
        return _failed(base, arm, exc)
    rows = e62._rows(base, arm, pairs, info)
    print(f"  [E81 regime] seed={seed} n={n:>5} {arm:13s} pooled={rows[0]['risk_pooled']:.4f} "
          f"ck={info.get('checkpoint')}", flush=True)
    return rows


# ---------------------------------------------------------------------------------------- parts

def part_bundles(cfg, out, workers):
    """E62's bundle cells. Every cell is listed (run_cells skips the finished ones), so a resumed job neither rebuilds a
    bundle nor fails on an empty list, and bundles.csv always holds every row."""
    cells = [(cfg, str(out), kind, p, s) for p in cfg["phi2"] for s in cfg["seeds"] for kind in ("test", "val")]
    print(f"  bundles: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "bundles.csv", run_cells(cells, e62._bundle_cell, workers, out, "bundles.csv",
                                                   key=lambda c: f"{c[2]}_{c[3]:+.2f}_s{c[4]}"))


def part_arms(cfg, out, workers):
    cells = [(cfg, str(out), p, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"]
             for p in cfg["phi2"] for s in cfg["seeds"]]
    print(f"  arms: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cells, _ar2_cell, workers, out, "arms.csv",
                                                key=lambda c: f"{c[2]:+.2f}_s{c[3]}_n{c[4]}_{c[5]}"))


def part_regime(cfg, out, workers):
    cells = [(cfg, str(out), s, n, a) for n in sorted(cfg["regime_sizes"], reverse=True) for a in cfg["arms"]
             for s in cfg["seeds"]]
    print(f"  regime: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "regime.csv", run_cells(cells, _regime_cell, workers, out, "regime.csv",
                                                  key=lambda c: f"s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e81_bp_residual", "BP with a first-order kernel plus a learned correction")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"bundles": ("ar2: validation and test bundles with the pair-state reference", lambda c, o: part_bundles(c, o, w)),
             "arms": ("ar2: the arms on the second-order chains", lambda c, o: part_arms(c, o, w)),
             "regime": ("the arms on the hidden-regime chain", lambda c, o: part_regime(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
