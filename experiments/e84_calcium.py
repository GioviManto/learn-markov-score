#!/usr/bin/env python
"""E84 — synthetic calcium imaging: the Gaussian closure against grid BP, and E61's panel on spiking chains.

The calcium concentration decays and jumps up at spikes, c' = gamma c + sigma0 z + J B (markov_score.calcium), and the
fluorescence adds Gaussian noise, which composes with the diffusion noise into one Gaussian factor per site: real
fluorescence is the latent chain already at a finite diffusion time. This synthetic run has the exact score:

    calcium_a   gamma 0.90, p 0.05        calcium_b   gamma 0.95, p 0.02        (Gaussian part sd 0.1, standardised)

E61's driver is reused IN PROCESS (as E61 reused E57's): its chain constructor is replaced by E84's, so its kernel cell
(mixture, free4, energy by EM through grid BP; energy_clean by clean ML; lmmse, the Gaussian closure) and E57's network
cell (mlp, window) run on the calcium chains with E84's tags (e61-calcium_*-...). The grid is wider (half-width 14,
701 points): standardised spikes are large. e61_chain_panel.py itself is not modified.

Parts
-----
check     G1: the 701-point reference against 1401 points on 256 test chains of seed 0 -> check.csv
kernels   chains x seeds x sizes x (lmmse + kernel arms) -> kernels.csv
nets      chains x seeds x sizes x networks -> nets.csv

PREDECLARED in experiments/registry/E84.json (G1, P1-P5, D1-D4) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e61_chain_panel as e61  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, select_parts  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.calcium import CalciumChain  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

e03 = e61.e03
N_SITES, T_SCHEDULE = e61.N_SITES, e61.T_SCHEDULE
CHAINS = {"calcium_a": CalciumChain(0.90, 0.05), "calcium_b": CalciumChain(0.95, 0.02)}

SETTINGS = dict(e61.SETTINGS, chains=tuple(CHAINS), sizes=(128, 512, 2048), seeds=tuple(range(8)),
                half_width=14.0, grid_size=701, check_n=256, check_grid=1401)
QUICK = dict(e61.QUICK, chains=tuple(CHAINS), half_width=14.0, grid_size=141, check_n=16, check_grid=281)


def chain_prior(chain: str):
    try:
        return CHAINS[chain]
    except KeyError:
        raise ValueError(f"unknown chain {chain!r}") from None


e61.chain_prior = chain_prior       # in process only: E61's cells read this global at call time


def part_check(cfg, out, workers=1):
    rows = []
    for chain in cfg["chains"]:
        prior = CHAINS[chain]
        rng = rng_for(f"e84-{chain}-check", 0)
        A = np.stack([prior.sample(rng, N_SITES) for _ in range(cfg["check_n"])])
        ref_grid = make_grid(cfg["half_width"], cfg["check_grid"])
        grid = make_grid(cfg["half_width"], cfg["grid_size"])
        lk_fine, lk = prior.log_transition_matrix(ref_grid[0]), prior.log_transition_matrix(grid[0])
        pairs = []
        for t in T_SCHEDULE:
            al, de = alpha_delta(t)
            X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
            m_fine = grid_bp_batch(*ref_grid, lk_fine, X, al, de)[0]
            m = grid_bp_batch(*grid, lk, X, al, de)[0]
            pairs.append(e03._sq(m, m_fine, X, t, e03.REGIONS["all"]))
        rows += [{"chain": chain, "t": t, "sq_err": e, "sq_ref": r, "pooled": e03._risk(pairs),
                  "grid": cfg["grid_size"], "ref_grid": cfg["check_grid"]} for t, (e, r) in zip(T_SCHEDULE, pairs)]
        print(f"  [E84 check] {chain}: {cfg['grid_size']} vs {cfg['check_grid']} points, pooled {e03._risk(pairs):.2e}",
              flush=True)
    write_csv(Path(out) / "check.csv", rows)


def main() -> None:
    parser = experiment_parser("e84_calcium", "synthetic calcium imaging: Gaussian closure, grid BP, kernels, networks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("G1: reference refinement", lambda c, o: part_check(c, o, w)),
             "kernels": ("kernel arms and the Gaussian closure", lambda c, o: e61.part_kernels(c, o, w)),
             "nets": ("the two networks", lambda c, o: e61.part_nets(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, "chains_params": {c: vars(p) for c, p in CHAINS.items()}, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
