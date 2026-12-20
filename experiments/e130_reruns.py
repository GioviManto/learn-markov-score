#!/usr/bin/env python
"""E130 — reruns for two faults found while adding seed bands to the paper's figures (registry E130.json).

    clean-laplace, clean-field   E93's kernel_clean arm on every E93 cell with fresh_on_reject=True (the fix of bf55e2c
                                 for the stale-Adam stall), plus the 13 stalled cells again with fresh_on_reject=False
                                 (arm kernel_clean_e93, gate G1). Each row counts the retried and the rejected M-steps.
    mem-laplace, mem-hairpin     E120's dynamics part for the kernel arm, with the sampler's first site drawn from
                                 N(0, 1), the law EM and the score use, instead of the kernel's stationary law.
    gen                          E126's two kernel arms at 512 sites with the first-site law EM used: N(0, 1) on laplace,
                                 hairpin and calcium, the kernel's stationary law on the field (so the field reproduces
                                 E126: gate G4).

Every part imports its source driver; nothing below changes a source's data, fit, selection or random streams.

    python experiments/e130_reruns.py --quick --output-dir outputs/E130_quick --workers 2      # part all (the job)
    python experiments/e130_reruns.py --only gen --output-dir outputs/E130_gen --workers 4    # one part alone
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_clean_kernel as e58  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
import e117_memorization_dynamics as e117  # noqa: E402
import e120_nn_distributions as e120  # noqa: E402
import e126_generation_seeds as e126  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

# E93's run (outputs/hpc_E93_*/params_run.json, driver_params): the clean ladder stopped at 800.
C93 = dict(half_width=FROZEN.half_width, grid_size=FROZEN.n_grid, n_val=256, n_test=512,
           energy_lr=e58.SETTINGS["energy_lr"], energy_inner=e58.SETTINGS["energy_inner"], clean_top=800, em_top=800,
           torch_threads=1)
C93_QUICK = dict(C93, grid_size=101, n_val=32, n_test=32, clean_top=10)
DS93 = (16, 32, 64, 128)
NS93 = (32, 128, 512, 2048, 8192)
# The 13 E93 kernel_clean rows with an excess above 5 times their (dataset, d, n) seed median and a selected checkpoint
# below the cap of 800 (found 20 Dec 2026; tools/core/read_e130.py recomputes this list from E93's rows and checks it).
STALLED = (("field", 16, 8192, 3), ("field", 32, 2048, 4), ("field", 32, 8192, 0), ("field", 64, 32, 7),
           ("field", 64, 128, 6), ("field", 64, 512, 0), ("field", 64, 8192, 2), ("field", 128, 128, 3),
           ("field", 128, 2048, 6), ("field", 128, 8192, 3), ("field", 128, 8192, 7), ("laplace", 32, 512, 0),
           ("laplace", 32, 512, 5))
EDGE = {"calcium": 12.0}          # |x| beyond which a generated sequence counts as at the grid edge; 6.0 elsewhere


def normal_log_density(grid) -> np.ndarray:
    """N(0, 1) on the grid: the first-site law of fit_em and grid_bp_batch when log_mu is None."""
    return -0.5 * np.asarray(grid, float) ** 2 - 0.5 * np.log(2.0 * np.pi)


def edge_frac(G, ds) -> float:
    G = np.asarray(G, float)
    return float(np.mean(np.abs(G.reshape(len(G), -1)).max(1) > EDGE.get(ds, 6.0)))


# ============================================================================================ clean

def ladder_fit(kernel, grid, stats, ladder):
    """e58.fit_clean_ladder, counting the M-steps that retried (a smaller step size than an accepted first attempt
    gives) and those that rejected every attempt (the state object is kept)."""
    saved, cur, t0 = {}, kernel, time.perf_counter()
    top = max(ladder)
    n_retry = n_reject = 0
    lr_min = float(cur.lr)
    for it in range(top + 1):
        if it in ladder:
            saved[it] = cur
        if it < top:
            nxt = cur.m_step(stats, grid)
            if nxt.state is cur.state:
                n_reject += 1
                n_retry += 1
            elif nxt.lr < min(cur.lr * 1.25, cur.lr_max) * (1.0 - 1e-12):
                n_retry += 1
            lr_min = min(lr_min, float(nxt.lr))
            cur = nxt
    sec = (time.perf_counter() - t0) / max(top, 1)
    return saved, dict(n_retry=n_retry, n_reject=n_reject, lr_min=lr_min, sec_per_step=sec)


def _clean_cell(args):
    c93, ds, d, n, seed, arm = args
    import torch
    torch.set_num_threads(int(c93["torch_threads"]))
    t0 = time.time()
    base = dict(dataset=ds, d=d, n=n, alpha=n / d, seed=seed)
    data = e93.make_data(c93, ds, d, seed, n)
    grid = data["grid"]
    stats = e93.clean_statistics(grid, data["A"])
    k0 = replace(e93._energy_init(c93, data["tag"], seed, n, "clean"), fresh_on_reject=(arm == "kernel_clean"))
    saved, info = ladder_fit(k0, grid, stats, set(e93._ladder(int(c93["clean_top"]))))
    cand = {it: (lambda k=k: e93._kernel_mean(data, k)) for it, k in saved.items()}
    try:
        row = e93._pick(cand, data, base, arm, t0, n_params=int(np.asarray(k0.theta).size),
                        note=f"sec_per_step={info['sec_per_step']:.3f}")
    except FloatingPointError as exc:
        row = {**base, "arm": arm, "failed": 1, "note": f"FloatingPointError: {exc}", "wall": time.time() - t0}
    row.update(info, fresh_on_reject=int(arm == "kernel_clean"))
    print(f"  [E130 clean] {ds} d={d} n={n} s={seed} {arm}: excess={row.get('excess', np.nan):.3g} "
          f"ck={row.get('checkpoint')} retry={info['n_retry']} reject={info['n_reject']} ({time.time() - t0:.0f} s)",
          flush=True)
    return [row]


def clean_cells(c93, ds, quick=False):
    cells = [(c93, ds, d, n, s, "kernel_clean") for d in DS93 for n in NS93 for s in range(8)]
    cells += [(c93, ds, 32, 32768, s, "kernel_clean") for s in range(8)]
    cells += [(c93, ds, d, n, s, "kernel_clean_e93") for (dd, d, n, s) in STALLED if dd == ds]
    if quick:
        cells = [c for c in cells if c[2] == 32 and c[3] == 32 and c[4] < 2] + \
                [(c93, ds, 32, 32, 0, "kernel_clean_e93")]
    return sorted(cells, key=lambda c: (-c[3], c[2], c[4], c[5]))      # the largest n first


def part_clean(c93, out, workers, ds, quick):
    rows = run_cells(clean_cells(c93, ds, quick), _clean_cell, workers, out, f"clean_{ds}.csv",
                     key=lambda c: f"{c[1]}_d{c[2]}_n{c[3]}_s{c[4]}_{c[5]}")
    write_csv(Path(out) / f"clean_{ds}.csv", rows)


# ============================================================================================ mem

_FIT_KERNEL = e117.fit_kernel
_MEM_METRICS = e120._E117_METRICS


def _fit_kernel_normal(cfg, ds, D, seed, n):
    """E117's fit_kernel unchanged (fit, scoring pm, ladder), but the sampler's first site drawn from N(0, 1)."""
    cands, top = _FIT_KERNEL(cfg, ds, D, seed, n)
    out = {}
    for it, make in cands.items():
        kern = make.__defaults__[0]                  # E117's closures are lambda k=k: pms(k)

        def make_normal(make=make, kern=kern):
            pmx = make()
            if ds == "laplace":
                grid, w = D["data"]["grid"], D["data"]["w"]
                return pmx[0], e109.grid_pm(grid, w, kern.log_transition_matrix(grid), normal_log_density(grid))
            _, lk, grid, w = pmx
            return (lambda M: e109.measured_pm(grid, w, lk, np.full(M, D["sig"]), normal_log_density(grid))), lk, grid, w
        out[it] = make_normal
    return out, top


def _mem_cell(args):
    ds = args[1]

    def metrics(G, A, H, bins=10):
        return {**_MEM_METRICS(G, A, H, bins), "edge_frac": edge_frac(G, ds)}

    e117.fit_kernel, e120._E117_METRICS = _fit_kernel_normal, metrics       # per worker process
    try:
        return e120._task_dyn(args)
    finally:
        e117.fit_kernel, e120._E117_METRICS = _FIT_KERNEL, _MEM_METRICS


def part_mem(cfg, out, workers, ds):
    tasks = [(cfg, ds, n, s, a, str(out)) for (_, _, n, s, a) in e117._tasks(cfg, ds)]
    rows = run_cells(tasks, _mem_cell, workers, out, f"mem_{ds}.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"mem_{ds}.csv", rows)


# ============================================================================================ gen

GEN_DS = ("laplace", "field", "hairpin", "calcium")


def _gen_cell(args):
    cfg, ds, k, seed, n, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t_cell = time.time()
    out = Path(out)
    law = "stationary" if ds == "field" else "normal"
    base = dict(dataset=ds, k=k, seed=seed, n=n, law=law)
    stationary = e109.stationary_log_density
    if law == "normal":                               # every setup computes its first-site law eagerly, here
        e109.stationary_log_density = lambda kern, grid, w: normal_log_density(grid)
    try:
        D = e126.setup(cfg, ds, k, seed, n)
    finally:
        e109.stationary_log_density = stationary
    L = int(cfg["L"])
    ch = e109.DIM[ds]
    m = int(cfg["n_gen"][ch][list(cfg["lengths"]).index(L)])
    shape = (m, L) if ch == 1 else (m, L, 2)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
    noise = lambda: rng_for("e110-gen-noise", ds, k, seed, n, L)  # noqa: E731 (E126's tags)
    kpm = D["kernel_pm"](m) if ds != "calcium" else D["kernel_pm"](m, L)
    arms = [("kernel", lambda: e109.generate(kpm, shape, ladder, noise())),
            ("kernel_chain", lambda: e109._first(D["kernel_chain"](noise(), m, L)))]
    rows, keep = [], {"reference": R}
    for arm, fn in arms:
        t0 = time.time()
        G = fn()
        rows.append({**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                     **e110.long_metrics(G, R, cfg), "edge_frac": edge_frac(G, ds), "wall": time.time() - t0})
        keep[arm] = G
        print(f"  [E130 gen] {ds}{k or ''} s={seed} n={n} {arm:12s} ({law}) acf1={rows[-1]['acf1_gen']:.4f}/"
              f"{rows[-1]['acf1_ref']:.4f} var={rows[-1]['var_gen']:.4f}/{rows[-1]['var_ref']:.4f} "
              f"edge={rows[-1]['edge_frac']:.3f} ({rows[-1]['wall']:.0f}s)", flush=True)
    np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    return rows


def gen_cells(cfg, out):
    return [c for c in e126._cells(cfg, out) if c[1] in GEN_DS]


def part_gen(cfg, out, workers):
    rows = run_cells(gen_cells(cfg, out), _gen_cell, workers, out, "gen.csv",
                     key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "gen.csv", rows)


# ============================================================================================ one job

FNS = {"clean": _clean_cell, "mem": _mem_cell, "gen": _gen_cell}
KEYS = {"clean": lambda c: f"{c[1]}_d{c[2]}_n{c[3]}_s{c[4]}_{c[5]}", "mem": lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}",
        "gen": lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}"}


def _any_cell(args):
    kind, name, cell = args
    return [{**r, "part_file": name} for r in FNS[kind](cell)]


def part_all(c93, cmem, cgen, out, workers, quick):
    """Every cell of the three parts in one pool (Giovanni: one job), the slowest first: the hairpin EM ladders (about
    4 h), the laplace ones, calcium generation, then the 349 clean fits. Writes the five CSVs of the separate parts."""
    cells = []
    for ds in ("hairpin", "laplace"):
        cells += [("mem", f"mem_{ds}", (cmem, ds, n, s, a, str(out))) for (_, _, n, s, a) in e117._tasks(cmem, ds)]
    cells += [("gen", "gen", c) for c in gen_cells(cgen, out)]
    for ds in ("laplace", "field"):
        cells += [("clean", f"clean_{ds}", c) for c in clean_cells(c93, ds, quick)]
    rows = run_cells(cells, _any_cell, workers, out, "all.csv", key=lambda c: f"{c[0]}_{KEYS[c[0]](c[2])}")
    for name in dict.fromkeys(c[1] for c in cells):
        write_csv(Path(out) / f"{name}.csv", [r for r in rows if r["part_file"] == name])


# ============================================================================================ driver

def main() -> None:
    parser = experiment_parser("e130_reruns", "stalled clean fits and the sampler's first-site law, rerun")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    c93 = dict(C93_QUICK if args.quick else C93)
    cmem = dict(e120.SETTINGS, arms=("kernel",))
    cgen = dict(e126.SETTINGS, datasets=GEN_DS)
    if args.quick:
        cmem.update(e120.QUICK, arms=("kernel",))
        cgen.update(e126.QUICK, datasets=GEN_DS)
    cmem, cgen = apply_overrides(cmem, args.set), apply_overrides(cgen, args.set)
    w = args.workers
    parts = {
        "all": ("every cell in one pool, one job", lambda o: part_all(c93, cmem, cgen, o, w, args.quick)),
        "clean-laplace": ("E93's kernel_clean with fresh_on_reject, laplace", lambda o: part_clean(c93, o, w, "laplace", args.quick)),
        "clean-field": ("E93's kernel_clean with fresh_on_reject, field", lambda o: part_clean(c93, o, w, "field", args.quick)),
        "mem-laplace": ("E120 dynamics, kernel, N(0, 1) first site, laplace", lambda o: part_mem(cmem, o, w, "laplace")),
        "mem-hairpin": ("E120 dynamics, kernel, N(0, 1) first site, hairpin", lambda o: part_mem(cmem, o, w, "hairpin")),
        "gen": ("E126's kernel arms, EM's first-site law", lambda o: part_gen(cgen, o, w)),
    }
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only or "all")
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected)
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, "c93": c93,
                "stalled": [list(s) for s in STALLED], "edge": EDGE}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(out)


if __name__ == "__main__":
    main()
