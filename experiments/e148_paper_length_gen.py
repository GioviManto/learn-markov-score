#!/usr/bin/env python
"""E148 — longer sequences, generation, gaps and forecasts with E147's chosen networks.

Nothing is trained. The data, test sequences, noise, samplers and scores are those of E110, E112, E118, E119 and E126,
imported; only the networks change: for every cell, E147's network with the lowest validation loss over sizes and
learning rates. Kernels are not refitted; two arms run again to check that the pipeline is the old one (gate G1).

Parts (one cell per dataset, k, seed, n)
-----
dsm        test DSM loss at 32, 128, 512 and 2048 sites: tfm_slide, tfm_plain, window, mlp_slide
gen        sequences of 512 sites at the largest n: window, tfm_slide, mlp_slide (kernel at seed 0, for G1)
cond       filling a gap of 8, forecasting 16 and 96 sites, by replacement (kernel_cond at hairpin seed 0, for G1)
slide128   E118's test windows of 128 sites, networks trained on 32

PREDECLARED in experiments/registry/E148.json (G0-G3, P1-P7, D1-D2) before this file was written.

    python experiments/e148_paper_length_gen.py --quick --set "e147='outputs/E147_quick'" --output-dir outputs/E148_quick
"""
from __future__ import annotations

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
import e147_paper_nets as e147  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import sliding as sl  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

SYNTH = e110.SYNTH
KEY = {"laplace": "laplace", "field": "field", "hairpin": "13.24", "alanine": "alanine"}      # E147's keys; calcium: str(k)
SETTINGS = dict(e126.SETTINGS, L_gen=512, e147="", tasks=("impute", "forecast"), kernel_gate_seed=0, bp_chunk=e112.SETTINGS["bp_chunk"],
                e118={})
QUICK = dict(e126.QUICK, L_gen=64, n_cases=4, n_samples=4, kernel_gate_seed=0)


# ============================================================================================ E147's networks

def family(ds, continuous: bool) -> str:
    base = "synth" if ds in SYNTH else ds
    return f"gen_{base}" if continuous else base


def pick_networks(rows, fam, key, seed, n) -> dict:
    """arch -> (size, row): the lowest validation loss over sizes and learning rates."""
    q = rows[(rows.family == fam) & (rows.key.astype(str) == str(key)) & (rows.seed == seed) & (rows.n == n)]
    if q.empty:
        raise KeyError((fam, key, seed, n))
    out = {}
    for arch, g in q.groupby("arm"):
        r = g.loc[g.val.idxmin()]
        if int(r.chosen_lr) != 1:
            raise RuntimeError(f"the chosen network of {(fam, key, seed, n, arch)} is not the one whose weights were saved")
        out[arch] = (str(r["size"]), r)
    return out


def load_networks(cfg, ds, k, seed, n, continuous=True, archs=("transformer", "window", "mlp")) -> tuple[dict, dict]:
    """(arch -> network in evaluation mode, arch -> its row in E147's nets.csv)."""
    import pandas as pd
    import torch
    from markov_score import stacked_nets as sn
    root = Path(cfg["e147"])
    rows = pd.read_csv(root / "nets.csv", dtype={"key": str})
    fam, key = family(ds, continuous), str(k) if ds == "calcium" else KEY[ds]
    nets, info = {}, {}
    for arch, (size, r) in pick_networks(rows, fam, key, seed, n).items():
        if arch not in archs:
            continue
        pack = torch.load(root / "weights" / f"{r['stack']}.pt", map_location="cpu", weights_only=False)
        m = [tuple(c) for c in pack["cells"]].index((fam, key, int(seed), int(n)))
        if (pack["arch"], pack["size"]) != (arch, size):
            raise RuntimeError(f"{r['stack']}: holds {(pack['arch'], pack['size'])}, expected {(arch, size)}")
        net = sn.member(pack["state"], m, e147.build(arch, size, pack["L"], pack["ch"], 0))
        net.eval()
        nets[arch], info[arch] = net, r
    return nets, info


def info_row(base, info) -> list[dict]:
    return [{**base, "kind": "net", "arm": a, "L": 32, "size": r["size"], "lr": r.lr, "checkpoint": r.checkpoint,
             "n_params": r.n_params, "val": r.val, "e147_test": r.test, "stack": r["stack"]} for a, r in info.items()]


def arms_at(cfg, nets) -> dict:
    """arm -> (L -> posterior mean), E119's arms for the networks at hand."""
    d, budget = int(cfg["d_train"]), cfg["attn_budget"]
    pm = e119._pm
    out = {"tfm_slide": lambda L: sl.slide_pm(pm(nets["transformer"]), d, "centre"),
           "tfm_plain": lambda L: e110.chunked(nets["transformer"], L, budget)}
    if "window" in nets:
        out["window"] = lambda L: e110.chunked(nets["window"], L, budget)
    if "mlp" in nets:
        out["mlp_slide"] = lambda L: sl.slide_pm(pm(nets["mlp"]), d, "centre")
    return out


# ============================================================================================ cells

def _dsm_cell(args):
    cfg, ds, k, seed, n, out = args
    _threads(cfg)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = e119.setup(cfg, ds, k, seed, n)
    nets, info = load_networks(cfg, ds, k, seed, n)
    long_score = e110.synth_scorer(cfg, ds, seed) if ds in SYNTH else None
    rows = info_row(base, info)
    for L in cfg["lengths"]:
        for arm, make in arms_at(cfg, nets).items():
            t0 = time.time()
            r = long_score(make(L), L) if long_score is not None and L in cfg["n_test_long"] else D["score"](make(L), L)
            rows.append({**base, "kind": "dsm", "arm": arm, "L": L, **r, "wall": time.time() - t0})
    print(f"  [E148 dsm] {ds}{k or ''} s={seed} n={n}", flush=True)
    return rows


def _gen_cell(args):
    cfg, ds, k, seed, n, out = args
    _threads(cfg)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    gate = seed == int(cfg["kernel_gate_seed"]) and ds in ("laplace", "field", "hairpin")
    D = e126.setup(cfg, ds, k, seed, n) if gate else e119.setup(cfg, ds, k, seed, n)
    nets, info = load_networks(cfg, ds, k, seed, n)
    L, ch = int(cfg["L_gen"]), e109.DIM[ds]
    m = int(cfg["n_gen"][ch][list(cfg["lengths"]).index(L)])
    shape = (m, L) if ch == 1 else (m, L, 2)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
    make = arms_at(cfg, nets)
    pms = {a: make[a](L) for a in ("window", "tfm_slide", "mlp_slide") if a in make}
    if gate:
        pms["kernel"] = D["kernel_pm"](m)
    rows, keep = info_row(base, info), {"reference": R}
    for arm, pm in pms.items():
        t0 = time.time()
        G = e109.generate(pm, shape, ladder, rng_for("e110-gen-noise", ds, k, seed, n, L))
        rows.append({**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                     **e110.long_metrics(G, R, cfg), "wall": time.time() - t0})
        keep[arm] = G
    np.savez_compressed(ensure_dir(Path(out) / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    print(f"  [E148 gen] {ds}{k or ''} s={seed} n={n}", flush=True)
    return rows


def _cond_cell(args):
    cfg, ds, k, seed, n, out = args
    _threads(cfg)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = e119.setup(cfg, ds, k, seed, n)
    nets, info = load_networks(cfg, ds, k, seed, n)
    make = arms_at(cfg, nets)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    Sn = int(cfg["n_samples"])
    rows, keep = info_row(base, info), {}

    def run(task, arm, sampler, tag, Y, obs):
        t0 = time.time()
        Xs = sampler(rng_for("e112-noise", ds, k, seed, n, task, tag)).reshape(len(Y), Sn, -1)
        rows.append({**base, "kind": "cond", "arm": arm, "task": task, "L": Y.shape[1], **e112.scores(Xs, Y[:, ~obs]),
                     "wall": time.time() - t0})
        keep[f"{task}_{arm}"] = Xs[: int(cfg["n_keep_fc"])]

    for task in tuple(cfg["tasks"]) + ("forecast_long",):
        L, obs = e112.masks(task)
        Y, S = e112.cases(cfg, ds, k, seed, n, L, D, D["sigma"])
        Yb = np.repeat(Y, Sn, axis=0)
        long = task == "forecast_long"
        arms = ({"tfm_slide_replace": "tfm_slide", "mlp_slide_replace": "mlp_slide"} if long
                else {"transformer_replace": "tfm_plain", "window_replace": "window"})
        for name, arm in arms.items():
            run(task, name, lambda rng, pm=make[arm](L): e112.replacement_sampler(pm, Yb, obs, ladder, rng), "replace", Y, obs)
        if ds == "hairpin" and seed == int(cfg["kernel_gate_seed"]) and not long:
            fit = e109.SETUP[ds](cfg, ds, k, seed, n)["fit"]
            grid, w, lk, mu, _ = e112.kernel_of(cfg, ds, k, seed, n, fit)
            den = e112.KernelDenoiser(grid, w, lk, mu, np.repeat(S, Sn), obs, Yb, int(cfg["bp_chunk"]))
            run(task, "kernel_cond", lambda rng: e112.conditional_sampler(den, Yb, obs, ladder, rng), "cond", Y, obs)
        keep[f"{task}_cases"] = Y[: int(cfg["n_keep_fc"])]
    np.savez_compressed(ensure_dir(Path(out) / "cond_samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    print(f"  [E148 cond] {ds}{k or ''} s={seed} n={n}", flush=True)
    return rows


def _slide128_cell(args):
    """E118's 128-site test windows, networks of the twelve-level families trained on 32 sites."""
    cfg, ds, k, seed, n, out = args
    _threads(cfg)
    import e93_alpha_scaling as e93
    import e118_table1_d128 as e118
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    nets, info = load_networks(cfg, ds, k, seed, n, continuous=False)
    rows = info_row(base, info)
    c118 = dict(e118.SETTINGS, **cfg["e118"])
    if ds in SYNTH:
        test = e93.make_data(dict(c118["e93"]), ds, 128, seed, n)["test"]
    else:
        H = e118.hairpin_data(c118, seed, n) if ds == "hairpin" else e118.calcium_data(c118, k, seed, n)
        test = H["test1"]
    for arch, net in nets.items():
        modes = e118.modes_at_long(arch, net, int(cfg["d_train"]))
        pm = modes["direct" if arch == "window" else "slide"]
        if ds in SYNTH:
            ex, bay = e93.excess_levels(pm, test)
            r = dict(dsm=float(ex.mean() + bay.mean()), excess=float(ex.mean()), bayes=float(bay.mean()))
        else:
            r = dict(dsm=e118.net_dsm(pm, test[0], test[-1]))
        rows.append({**base, "kind": "slide128", "arm": arch, "L": 128, **r})
    print(f"  [E148 slide128] {ds}{k or ''} s={seed} n={n}", flush=True)
    return rows


def _threads(cfg):
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))


# ============================================================================================ parts

def cells_for(cfg, out, part):
    out_cells = []
    for ds in cfg["datasets"]:
        if (part == "cond" and ds not in e119.FORECAST) or (part == "slide128" and ds == "alanine"):
            continue
        ks = tuple(range(1, 11)) if (ds == "calcium" and part == "slide128") else \
            tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        ns = [max(cfg["sizes"][ds])] if part == "gen" else sorted(cfg["sizes"][ds], reverse=True)
        out_cells += [(cfg, ds, int(k), int(s), int(n), str(out)) for n in ns for k in ks for s in cfg["seeds"][ds]]
    return out_cells


CELL = {"dsm": _dsm_cell, "gen": _gen_cell, "cond": _cond_cell, "slide128": _slide128_cell}


def run_part(part, cfg, out, workers):
    rows = run_cells(cells_for(cfg, out, part), CELL[part], workers, out, f"{part}.csv",
                     key=lambda c: f"{part}_{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / f"{part}.csv", rows)


def main() -> None:
    parser = experiment_parser("e148_paper_length_gen", "length, generation and forecasting with E147's networks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    if not (Path(cfg["e147"]) / "nets.csv").exists():
        raise SystemExit("set e147 to E147's output folder: --set \"e147='...'\"")
    parts = {p: (label, lambda c, o, p=p: run_part(p, c, o, args.workers)) for p, label in
             (("dsm", "loss at every length"), ("gen", "sequences of 512 sites"), ("cond", "gaps and forecasts"),
              ("slide128", "32-site networks on 128 sites"))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{'_'.join(selected) if args.only else 'all'}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
