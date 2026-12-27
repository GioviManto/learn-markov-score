#!/usr/bin/env python
"""E154 — the kernel's curves and samples of the length, generation, gap and forecast figures with E152's and E153's kernels.

Nothing is trained. Data, test sequences, noise, samplers, references and scores are those of E109, E110, E112 and E126,
imported (E130 for the first site of the generated sequences); only the kernels change:

laplace, field     E152, part main, arm neural, d = 32
hairpin, calcium   E152, parts hairpin and calcium (dataset 7), arm neural
alanine            E153, the budget with the lowest validation loss

Parts (one cell per dataset, k, seed, n)
-----
check   the old kernels through this code, seed 0 (gate G1; alanine: E153's 4,000-step kernel, the old one was not stored)
dsm     test DSM loss at 32, 128, 512 and 2,048 sites, both n of E110
gen     512 sites at the largest n: the kernel inside the diffusion, and its own chain; first site as in E130; every sequence kept
cond    a gap of 8, forecasts of 16 and 96, at the largest n: kernel_cond (diffusion) and kernel_exact

PREDECLARED in experiments/registry/E154.json (G1-G3, P1-P6, D1-D2) before this file was written.

    python experiments/e154_kernel_figures.py --quick --set "e152='...'" --set "e153='...'" --output-dir outputs/E154_quick
"""
from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
import e112_conditional_generation as e112  # noqa: E402
import e119_fair_length as e119  # noqa: E402
import e126_generation_seeds as e126  # noqa: E402
import e130_reruns as e130  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

SYNTH = e110.SYNTH
E152_PART = {"laplace": "main", "field": "main", "hairpin": "hairpin", "calcium": "calcium"}
SETTINGS = dict(e126.SETTINGS, L_gen=512, e152="", e153="", tasks=("impute", "forecast", "forecast_long"), check_seed=0,
                check_lengths=(32, 128, 512), bp_chunk=e112.SETTINGS["bp_chunk"])
QUICK = dict(e126.QUICK, L_gen=64, n_cases=4, n_samples=4, check_lengths=(32, 64))


# ============================================================================================ the new kernels

def new_row(cfg, ds, k, seed, n) -> dict:
    """The row of E152's neural kernel for a cell of the one-dimensional datasets."""
    import pandas as pd
    d = pd.read_csv(Path(cfg["e152"]) / f"{E152_PART[ds]}.csv", low_memory=False, dtype={"dataset": str})
    key = str(k) if ds == "calcium" else ds
    q = d[(d.dataset == key) & (d.d == 32) & (d.n == n) & (d.seed == seed) & (d.arm == "neural") & (d.failed == 0)]
    if len(q) != 1:
        raise KeyError(f"E152 holds {len(q)} neural kernels for {(ds, k, seed, n)}")
    return q.iloc[0].to_dict()


def new_alanine(cfg, seed, n, budget=None) -> dict:
    """E153's kernel for a cell: the lowest validation loss over the budgets, or the budget asked for."""
    import pandas as pd
    d = pd.read_csv(Path(cfg["e153"]) / "fits.csv", low_memory=False)
    q = d[(d.n == n) & (d.seed == seed) & (d.failed == 0)]
    q = q if budget is None else q[q.budget == budget]
    if q.empty:
        raise KeyError(f"E153 holds no kernel for alanine {(seed, n, budget)}")
    r = q.loc[q.val.idxmin()].to_dict()
    z = np.load(Path(cfg["e153"]) / "kernels" / f"n{n}_s{seed}_b{int(r['budget'])}.npz")
    if int(z["checkpoint"]) != int(r["checkpoint"]):
        raise RuntimeError(f"alanine {(seed, n)}: the stored kernel is not the row's checkpoint")
    return dict(r, U=z["U"], logK=z["logK"].astype(float), log_pi=z["log_pi"])


# ============================================================================================ one cell's models

def _synthetic(cfg, ds, seed, n, theta) -> dict:
    """E109's synthetic setup for a given theta: the loss at every length (E110's rule), the denoiser and the chain."""
    import e93_alpha_scaling as e93
    from markov_score import ancestral as an
    D = e119.setup(cfg, ds, 0, seed, n)
    c93 = dict(cfg["e93"])
    data = e93.make_data(c93, ds, 32, seed, 2)
    grid, w = data["grid"], data["w"]
    kern = NeuralEnergyKernel.from_theta(theta, 16, float(c93["half_width"]))
    lk, mu = kern.log_transition_matrix(grid), e109.stationary_log_density(kern, grid, w)
    long_score = e110.synth_scorer(cfg, ds, seed)

    def loss(L):
        if L in cfg["n_test_long"]:
            return long_score(e109.grid_pm(grid, w, lk, mu), L)
        return D["score"](e93._kernel_mean(data, kern), L)
    return dict(loss=loss, kernel_pm=lambda m, L: e109.grid_pm(grid, w, lk, mu), reference=D["reference"],
                chain=lambda rng, m, L: an.sample_grid_chain(lk, mu, grid, w, m, L, rng), parts=(grid, w, lk, mu), D=D, sigma=0.0)


def _recording(cfg, ds, k, seed, n, row) -> dict:
    """E109's hairpin or calcium setup with the frozen kernel (row None) or with E152's theta in its place."""
    old = e109.frozen_kernel(ds, k, seed, n)
    use = old if row is None else {**old, "theta": row["theta"], "checkpoint": row["checkpoint"], "at_cap": row["at_cap"],
                                   "n_params": row["n_params"], "frozen_dsm": row["dsm"], "source": "E152"}
    if len(use["theta"].split(";")) != len(old["theta"].split(";")):
        raise RuntimeError("E152's kernel has another shape")
    key = (ds, int(k), int(seed), int(n))
    try:
        e109._INPUTS[key] = use
        D = e109.SETUP[ds](cfg, ds, k, seed, n)
    finally:
        e109._INPUTS[key] = old
    grid, w = make_grid(float(use["half_width"]), int(use["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in use["theta"].split(";")], int(use["hidden"]), float(use["half_width"]))
    pm = (lambda m, L: D["kernel_pm"](m, L)) if ds == "calcium" else (lambda m, L: D["kernel_pm"](m))
    return dict(loss=D["kernel_score"], kernel_pm=pm, reference=D["reference"], chain=D["kernel_chain"], D=D,
                parts=(grid, w, kern.log_transition_matrix(grid), e109.stationary_log_density(kern, grid, w)),
                sigma=float(D["fit"].get("sigma", 0.0) or 0.0) if ds == "hairpin" else 0.0)           # E112's rule


def _alanine(cfg, seed, n, r) -> dict:
    """E109's alanine setup around a stored log-kernel."""
    import e106_real_chains as e106
    from markov_score import grid_nd as gn
    D = e119.setup(cfg, "alanine", 0, seed, n)
    c106 = dict(e106.SETTINGS, data_dir=cfg["e106_dir"], **cfg["e106_overrides"])
    U, logK, dt = r["U"], r["logK"], e106._dtype(c106)
    stat = gn.stationary_log_pi(logK)

    def pm(lp):
        return lambda Y, t: gn.posterior_mean(Y, t, U, logK, lp, sigma2=0.0, dtype=dt)

    def chain(rng, m, L):
        P, p0 = np.exp(logK - logK.max(1, keepdims=True)), np.exp(stat - stat.max())
        C = np.cumsum(P / P.sum(1, keepdims=True), axis=1)
        idx = np.empty((m, L), dtype=np.int64)
        idx[:, 0] = np.searchsorted(np.cumsum(p0 / p0.sum()), rng.random(m), side="right").clip(0, len(U) - 1)
        for i in range(1, L):
            idx[:, i] = (C[idx[:, i - 1]] < rng.random(m)[:, None]).sum(1).clip(0, len(U) - 1)
        return U[idx]
    return dict(loss=lambda L: D["score"](pm(r["log_pi"]), L), kernel_pm=lambda m, L: pm(stat), reference=D["reference"],
                chain=chain, D=D, parts=None, sigma=0.0)


def model(cfg, ds, k, seed, n, old=False) -> tuple[dict, dict]:
    """(the cell's functions, what is written about its kernel). `old`: the frozen kernel, for the gate."""
    if ds == "alanine":
        r = new_alanine(cfg, seed, n, 4000 if old else None)
        return _alanine(cfg, seed, n, r), dict(source_loss=r["dsm_32"], checkpoint=r["checkpoint"], budget=r["budget"])
    r = None if old else new_row(cfg, ds, k, seed, n)
    info = {} if old else dict(source_loss=r["dsm"], checkpoint=r["checkpoint"], budget=r["last"])
    if ds in SYNTH:
        t = (e126._fit_row(cfg, ds, k, seed, n) if old else r)["theta"]
        return _synthetic(cfg, ds, seed, n, [float(x) for x in t.split(";")]), info
    return _recording(cfg, ds, k, seed, n, r), info


@contextlib.contextmanager
def first_site_of_training(ds):
    """E130's first site for the generated sequences: N(0, 1), the law EM used, except on the field and on alanine."""
    old = e109.stationary_log_density
    if ds not in ("field", "alanine"):
        e109.stationary_log_density = lambda kern, grid, w: e130.normal_log_density(grid)
    try:
        yield
    finally:
        e109.stationary_log_density = old


def generator(cfg, ds, k, seed, n, old=False) -> dict:
    with first_site_of_training(ds):                    # every setup computes its first-site law here, not later
        return model(cfg, ds, k, seed, n, old)[0]


# ============================================================================================ parts

def _dsm_rows(cfg, base, M, lengths, **extra) -> list[dict]:
    rows = []
    for L in lengths:
        t0 = time.time()
        rows.append({**base, "kind": "dsm", "arm": "kernel", "L": int(L), **M["loss"](int(L)), "wall": time.time() - t0, **extra})
    return rows


def _gen_rows(cfg, base, M, arms) -> tuple[list[dict], dict]:
    ds, k, seed, n = (base[x] for x in ("dataset", "k", "seed", "n"))
    L, ch = int(cfg["L_gen"]), e109.DIM[ds]
    m = int(cfg["n_gen"][ch][list(cfg["lengths"]).index(L)])
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    R = M["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))

    def draw(arm):
        rng = rng_for("e110-gen-noise", ds, k, seed, n, L)                                 # the same for every arm
        if arm == "kernel":
            return e109.generate(M["kernel_pm"](m, L), (m, L) if ch == 1 else (m, L, 2), ladder, rng)
        return e109._first(M["chain"](rng, m, L))
    rows, keep = [], {"reference": R}
    for arm in arms:
        t0 = time.time()
        G = keep[arm] = draw(arm)
        rows.append({**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                     **e110.long_metrics(G, R, cfg), "edge_frac": e130.edge_frac(G, ds) if ch == 1 else np.nan,
                     "rare": float((G[..., 0] > 2).mean()) if ds == "alanine" else np.nan,
                     "rare_ref": float((R[..., 0] > 2).mean()) if ds == "alanine" else np.nan, "wall": time.time() - t0})
    return rows, keep


def _cond_rows(cfg, base, M, tasks, arms) -> tuple[list[dict], dict]:
    ds, k, seed, n = (base[x] for x in ("dataset", "k", "seed", "n"))
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    Sn, (grid, w, lk, mu) = int(cfg["n_samples"]), M["parts"]
    rows, keep = [], {}
    for task in tasks:
        L, obs = e112.masks(task)
        Y, S = e112.cases(cfg, ds, k, seed, n, L, M["D"], M["sigma"])
        Yb, Sb = np.repeat(Y, Sn, axis=0), np.repeat(S, Sn)
        den = e112.KernelDenoiser(grid, w, lk, mu, Sb, obs, Yb, int(cfg["bp_chunk"]))
        for arm in arms:
            t0, rng = time.time(), rng_for("e112-noise", ds, k, seed, n, task, "cond" if arm == "kernel_cond" else "exact")
            Xs = e112.conditional_sampler(den, Yb, obs, ladder, rng) if arm == "kernel_cond" else den.sample(rng)[:, ~obs]
            Xs = Xs.reshape(len(Y), Sn, -1)
            rows.append({**base, "kind": "cond", "arm": arm, "task": task, "L": L, **e112.scores(Xs, Y[:, ~obs]), "wall": time.time() - t0})
            keep[f"{task}_{arm}"] = Xs[: int(cfg["n_keep_fc"])]
        keep[f"{task}_cases"] = Y[: int(cfg["n_keep_fc"])]
    return rows, keep


def _cell(args):
    cfg, part, ds, k, seed, n, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    base = dict(part=part, dataset=ds, k=k, seed=seed, n=n)
    M, info = (generator(cfg, ds, k, seed, n), {}) if part == "gen" else model(cfg, ds, k, seed, n, old=part == "check")
    keep = {}
    if part == "dsm":
        rows = _dsm_rows(cfg, base, M, cfg["lengths"], **info)
    elif part == "gen":
        rows, keep = _gen_rows(cfg, base, M, ("kernel", "kernel_chain"))
    elif part == "cond":
        rows, keep = _cond_rows(cfg, base, M, cfg["tasks"], ("kernel_cond", "kernel_exact"))
    else:
        rows = _dsm_rows(cfg, base, M, cfg["check_lengths"])
        if ds in ("laplace", "hairpin"):
            rows += _gen_rows(cfg, base, generator(cfg, ds, k, seed, n, old=True), ("kernel",))[0]
        if ds == "hairpin":
            rows += _cond_rows(cfg, base, M, ("impute", "forecast"), ("kernel_cond",))[0]
    if keep:
        np.savez_compressed(ensure_dir(Path(out) / f"{part}_samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    print(f"  [E154 {part}] {ds}{k or ''} s={seed} n={n}", flush=True)
    return rows


def cells_for(cfg, out, part) -> list[tuple]:
    out_cells = []
    for ds in cfg["datasets"]:
        if part == "cond" and e109.DIM[ds] == 2:
            continue
        ks = tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        ns = sorted(cfg["sizes"][ds], reverse=True)
        ns, seeds = (ns, cfg["seeds"][ds]) if part == "dsm" else (ns[:1], (cfg["check_seed"],) if part == "check" else cfg["seeds"][ds])
        out_cells += [(cfg, part, ds, int(k), int(s), int(n), str(out)) for n in ns for k in ks for s in seeds]
    slow = {"calcium": 0, "alanine": 1, "laplace": 2, "field": 3, "hairpin": 4}
    return sorted(out_cells, key=lambda c: (slow[c[2]], -c[5], c[4]))


PARTS = {"check": "the old kernels through this code", "dsm": "loss at every length", "gen": "sequences of 512 sites",
         "cond": "gaps and forecasts"}


def run_part(part, cfg, out, workers):
    rows = run_cells(cells_for(cfg, out, part), _cell, workers, out, f"{part}.csv",
                     key=lambda c: f"{c[1]}_{c[2]}_k{c[3]}_s{c[4]}_n{c[5]}")
    write_csv(Path(out) / f"{part}.csv", rows)


def sources(cfg) -> dict:
    """The sha256 of every table the kernels come from (written into params)."""
    files = [Path(cfg["e152"]) / f"{p}.csv" for p in ("main", "hairpin", "calcium")] + [Path(cfg["e153"]) / "fits.csv"]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"set e152 and e153 to the folders of the two experiments; missing: {missing}")
    return {f"{f.parent.name}/{f.name}": e126._sha(f) for f in files}


def main() -> None:
    parser = experiment_parser("e154_kernel_figures", "length, generation, gaps and forecasts with the repaired kernels")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = apply_overrides({**SETTINGS, **(QUICK if args.quick else {})}, args.set)
    parts = {p: (label, None) for p, label in PARTS.items()}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, "source_sha256": sources(cfg), **cfg}
    out = ensure_dir(args.output_dir)
    write_json(out / f"params_{'_'.join(selected) if args.only else 'all'}.json", {**resolved, **provenance(resolved)})
    for p in selected:
        print(f"[{p}] {PARTS[p]} ...", flush=True)
        run_part(p, cfg, out, args.workers)


if __name__ == "__main__":
    main()
