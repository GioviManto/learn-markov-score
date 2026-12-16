#!/usr/bin/env python
"""E124 — the law at the first site when sampling from a long-trained kernel (registry E124.json).

E120 found the laplace kernel, after 3,200 EM iterations, generating every window at the grid edge for one seed. EM and
the DSM score start the chain from N(0, 1) at the first site; E117's sampler starts it from the kernel's own stationary
law. This driver refits E117's laplace kernel cells (imported) and, at the selected and last checkpoints, generates with
E117's rng tags from three first-site laws: stationary (E117's), normal, empirical (KDE of the training values).

    python experiments/e124_end_prior.py --quick --output-dir outputs/E124_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e117_memorization_dynamics as e117  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

SETTINGS = dict(e117.SETTINGS, sizes={"laplace": (32, 128), "hairpin": (16, 64)}, arms=("kernel",), edge=6.0, kde_bw=0.2)
QUICK = dict(e117.QUICK, arms=("kernel",), edge=6.0, kde_bw=0.2)
# Hairpin amendment (16 Dec, before any E124 output was read): the selected checkpoint only, so the ladder stops at the
# source's top (the selection rule never looks past it, so the selected checkpoint is unchanged).
LAWS = ("stationary", "normal", "empirical")


def first_site_laws(kern, grid, w, A, bw) -> dict:
    """log densities on the grid: the kernel's stationary law, N(0, 1), a KDE of the training values."""
    stat = e109.stationary_log_density(kern, grid, w)
    normal = -0.5 * grid ** 2 - 0.5 * np.log(2.0 * np.pi)
    v = np.asarray(A, float).ravel()
    dens = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bw) ** 2).sum(1)
    dens = dens / np.sum(dens * w)
    return {"stationary": stat, "normal": normal, "empirical": np.log(np.maximum(dens, 1e-300))}


def _task(args):
    cfg, ds, n, seed, arm = args
    t0 = time.time()
    base = dict(dataset=ds, n=n, seed=seed, arm=arm)
    D = e117.data_of(cfg, ds, seed, n)
    data = D["data"]
    grid, w = data["grid"], data["w"]
    groups = [(X, *e117.alpha_delta(t)) for X, t in
              e117.e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, 32)]
    ck = set(int(c) for c in cfg["em_ladder"])
    k0 = e117.e93._energy_init(D["c93"], data["tag"], seed, n, "em")
    _, _, saved = e117.fit_em(k0, grid, w, groups, n_iters=max(ck), tol=e117.FROZEN.em_loglik_tol, checkpoints=ck,
                              log_mu=data["em_mu"])
    rows, vals = [], {}
    for it, kern in sorted(saved.items()):
        try:
            _, _, val, _ = e117._scores(cfg, ds, D, "kernel", (e117.e93._kernel_mean(data, kern), None))
        except FloatingPointError:
            val = np.nan
        vals[it] = val
    src = [it for it in vals if it <= int(cfg["source_em_top"]) and np.isfinite(vals[it])]
    sel = min(src, key=lambda it: vals[it]) if src else None
    last = max(saved)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    m = int(cfg["n_gen"])
    for which, it in (("selected", sel), ("last", last)):
        if it is None:
            continue
        kern = saved[it]
        lk = kern.log_transition_matrix(grid)
        laws = first_site_laws(kern, grid, w, data["A"], float(cfg["kde_bw"]))
        p_stat = np.exp(laws["stationary"]) * w
        edge_mass = float(p_stat[np.abs(grid) > cfg["edge"]].sum() / p_stat.sum())
        for law in LAWS:
            G = e109.generate(e109.grid_pm(grid, w, lk, laws[law]), (m, 32), ladder,
                              rng_for("e117-gen", ds, seed, n, arm, which))
            rows.append(dict(**base, kind="mem", which=which, step=it, law=law,
                             edge_frac=float(np.mean(np.abs(G).max(1) > cfg["edge"])), stat_edge_mass=edge_mass,
                             **e117.mem_metrics(G, D["A"], D["H"], cfg["hist_bins"]), failed=0))
    rows.append(dict(**base, kind="fit", selected=sel, last=last, wall=time.time() - t0, failed=0))
    print(f"  [E124] n={n} s={seed} sel {sel} last {last}: " + " ".join(
        f"{r['which'][0]}/{r['law'][:4]} kl={r['nn_kl']:.2f} edge={r['edge_frac']:.2f}" for r in rows if r["kind"] == "mem")
        + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def _task_hairpin(args):
    cfg, ds, n, seed, arm = args
    t0 = time.time()
    base = dict(dataset=ds, n=n, seed=seed, arm=arm)
    top = int(cfg["source_energy_top"])
    c = dict(cfg, energy_ladder=tuple(i for i in cfg["energy_ladder"] if i <= top))
    D = e117.data_of(c, ds, seed, n)
    cands, _ = e117.fit_kernel(c, ds, D, seed, n)
    vals = {}
    for it, make in cands.items():
        try:
            vals[it] = e117._scores(c, ds, D, "kernel", make())[2]
        except FloatingPointError:
            vals[it] = np.nan
    ok = [it for it in vals if np.isfinite(vals[it])]
    sel = min(ok, key=lambda it: vals[it]) if ok else None
    rows = []
    if sel is not None:
        kern = cands[sel].__defaults__[0]              # the kernel object behind E117's closure (lambda k=k: pms(k))
        _, lk, grid, w = cands[sel]()
        laws = first_site_laws(kern, grid, w, D["A"], float(cfg["kde_bw"]))
        p_stat = np.exp(laws["stationary"]) * w
        edge_mass = float(p_stat[np.abs(grid) > cfg["edge"]].sum() / p_stat.sum())
        ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
        m = int(cfg["n_gen"])
        for law in LAWS:
            pm = e109.measured_pm(grid, w, lk, np.full(m, D["sig"]), laws[law])
            G = e109.generate(pm, (m, 32), ladder, rng_for("e117-gen", ds, seed, n, arm, "selected"))
            rows.append(dict(**base, kind="mem", which="selected", step=sel, law=law,
                             edge_frac=float(np.mean(np.abs(G).max(1) > cfg["edge"])), stat_edge_mass=edge_mass,
                             **e117.mem_metrics(G, D["A"], D["H"], cfg["hist_bins"]), failed=0))
    rows.append(dict(**base, kind="fit", selected=sel, wall=time.time() - t0, failed=0))
    print(f"  [E124] hairpin n={n} s={seed} sel {sel}: " + " ".join(
        f"{r['law'][:4]} kl={r['nn_kl']:.2f} edge={r['edge_frac']:.2f}" for r in rows if r["kind"] == "mem")
        + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def part(cfg, out, workers, ds):
    tasks = e117._tasks(cfg, ds)
    rows = run_cells(tasks, _task if ds == "laplace" else _task_hairpin, workers, out, f"{ds}.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"{ds}.csv", rows)


def main() -> None:
    parser = experiment_parser("e124_end_prior", "first-site law when sampling from long-trained kernels")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"laplace": ("laplace kernels, three first-site laws", lambda c, o: part(c, o, w, "laplace")),
             "hairpin": ("hairpin kernels at the selected checkpoint, three laws", lambda c, o: part(c, o, w, "hairpin"))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
