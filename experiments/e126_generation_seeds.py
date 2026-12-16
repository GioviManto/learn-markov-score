#!/usr/bin/env python
"""E126 — Figure 17 for every seed: sequences of 512 sites from E110's and E119's saved models, with E110's noise.

Figure 17 (fig:generation) shows seed 0 only, because E110 kept the generated sequences of seed 0 only. Every seed's
models were saved, so this generates again, at L = 512, from

    kernel, kernel_chain   E110's kernel: laplace/field from the theta in E110's fit rows (outputs/E126_inputs),
                           hairpin/calcium from outputs/E109_inputs (E109.frozen_kernel), alanine refitted by
                           e109.setup_alanine exactly as E110 did (it never stored the alanine kernel)
    window                 E110's window CNN (outputs/E119_inputs/models, sha256 manifest), 1-D data
    tfm_slide, mlp_slide   E119's sliding windows over E110's transformer and E119's MLP (outputs/E126_inputs/mlp)

with E110's sequence count at 512 sites (64 on 1-D data, 16 on alanine), E110's sampler, and E110's tags
rng_for('e110-gen-noise', ds, k, seed, n, L) (the same for every arm) and rng_for('e110-ref', ds, k, seed, n, L).
Every sequence is kept: samples/<ds>_k<k>_s<seed>_n<n>.npz; E110's metrics per arm in e126.csv.

PREDECLARED in experiments/registry/E126.json (G1-G3, P1-P3, D1-D2) before this file was written.

    python experiments/e126_generation_seeds.py --quick --output-dir outputs/E126_quick --workers 2
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
import e119_fair_length as e119  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs" / "E126_inputs"
SYNTH = e110.SYNTH
SETTINGS = dict(e119.SETTINGS, L=512, inputs=str(INPUTS), forecast=False)
QUICK = dict(e119.QUICK, L=64, forecast=False)


# ============================================================================================ kernels

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_row(cfg, ds, k, seed, n) -> dict:
    csv.field_size_limit(sys.maxsize)
    with (Path(cfg["inputs"]) / "kernels.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["dataset"], int(r["k"]), int(r["seed"]), int(r["n"])) == (ds, int(k), int(seed), int(n)):
                return r
    raise KeyError((ds, k, seed, n))


def synthetic(cfg, ds, k, seed, n) -> dict:
    """E119's data and references (no fit) and E110's kernel rebuilt from its theta on E93's grid, with the kernel's
    stationary law at the first site, as e109.setup_synthetic used it."""
    import e93_alpha_scaling as e93
    from markov_score.energy_kernel import NeuralEnergyKernel
    D = e119.setup(cfg, ds, k, seed, n)
    c93 = dict(cfg["e93"])
    data = e93.make_data(c93, ds, 32, seed, n)
    grid, w = data["grid"], data["w"]
    r = _fit_row(cfg, ds, k, seed, n)
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], 16, float(c93["half_width"]))
    lk = kern.log_transition_matrix(grid)
    mu = e109.stationary_log_density(kern, grid, w)
    from markov_score import ancestral as an
    return dict(reference=D["reference"], heldout=None,
                kernel_pm=lambda m: e109.grid_pm(grid, w, lk, mu),
                kernel_chain=lambda rng, m, L: an.sample_grid_chain(lk, mu, grid, w, m, L, rng),
                fit=dict(checkpoint=int(float(r["checkpoint"])), n_params=int(r["n_params"]), source=r["source"]))


def setup(cfg, ds, k, seed, n) -> dict:
    if ds in SYNTH:
        return synthetic(cfg, ds, k, seed, n)
    D = e109.SETUP[ds](cfg, ds, k, seed, n)     # hairpin, calcium: frozen kernels; alanine: E110's refit
    return dict(reference=D["reference"], heldout=D["heldout"], kernel_pm=D["kernel_pm"],
                kernel_chain=D["kernel_chain"], fit=D["fit"])


def load_mlp(cfg, ds, k, seed, n):
    """E119's global MLP for the cell (1-D data), checked against E126's manifest."""
    import torch
    from markov_score import nn_torch as nt
    f = Path(cfg["inputs"]) / "mlp" / f"{ds}_k{k}_s{seed}_n{n}.pt"
    model = nt.build("mlp", 32, **cfg["mlp"])
    if f.exists():
        want = json.loads((Path(cfg["inputs"]) / "manifest.json").read_text())["files"][f"mlp/{f.name}"]["sha256"]
        if _sha(f) != want:
            raise RuntimeError(f"{f.name}: sha256 does not match E126's manifest")
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["mlp"])
    elif not cfg["fresh_models"]:
        raise FileNotFoundError(f)
    model.eval()
    return model


# ============================================================================================ one cell

def _cell(args):
    cfg, ds, k, seed, n, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t_cell = time.time()
    out = Path(out)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = setup(cfg, ds, k, seed, n)
    nets, sha = e119.load_models(cfg, ds, k, seed, n)
    mlp = load_mlp(cfg, ds, k, seed, n) if e109.DIM[ds] == 1 else None
    slid, _ = e119.arms_of(cfg, nets, mlp)
    L = int(cfg["L"])
    ch = e109.DIM[ds]
    m = int(cfg["n_gen"][ch][list(cfg["lengths"]).index(L)])
    shape = (m, L) if ch == 1 else (m, L, 2)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
    noise = lambda: rng_for("e110-gen-noise", ds, k, seed, n, L)  # noqa: E731  the same for every arm
    kpm = D["kernel_pm"](m) if ds != "calcium" else D["kernel_pm"](m, L)
    arms = [("kernel", lambda: e109.generate(kpm, shape, ladder, noise())),
            ("kernel_chain", lambda: e109._first(D["kernel_chain"](noise(), m, L)))]
    if "window" in nets:
        arms.append(("window", lambda: e109.generate(e110.chunked(nets["window"], L, cfg["attn_budget"]), shape, ladder,
                                                     noise())))
    arms.append(("tfm_slide", lambda: e109.generate(slid["tfm_slide"](L), shape, ladder, noise())))
    if mlp is not None:
        arms.append(("mlp_slide", lambda: e109.generate(slid["mlp_slide"](L), shape, ladder, noise())))
    rows = [{**base, "kind": "fit", "arm": "kernel", "L": 32, **{k_: v for k_, v in D["fit"].items() if k_ != "theta"},
             "model_sha": sha}]
    keep = {"reference": R}
    for arm, fn in arms:
        t0 = time.time()
        G = fn()
        wall = time.time() - t0
        rows.append({**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                     **e110.long_metrics(G, R, cfg), "wall": wall})
        keep[arm] = G
        print(f"  [E126] {ds}{k or ''} s={seed} n={n} {arm:12s} acf1={rows[-1]['acf1_gen']:.4f}/{rows[-1]['acf1_ref']:.4f}"
              f" var={rows[-1]['var_gen']:.4f} ({wall:.0f}s)", flush=True)
    if D["heldout"] is not None:
        try:
            H = D["heldout"](L)
        except (ValueError, IndexError):
            H = None
        if H is not None and len(H) > 0:
            rows.append({**base, "kind": "gen", "arm": "heldout", "L": L, **e109.gen_metrics(H, R, cfg, seed),
                         **e110.long_metrics(H, R, cfg), "wall": 0.0})
            keep["heldout"] = H
    np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E126] {ds}{k or ''} seed={seed} n={n} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


def _cells(cfg, out):
    cells = []
    for ds in cfg["datasets"]:
        ks = tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        n = max(cfg["sizes"][ds])                                       # Figure 17: the largest n of Figure 4
        for k in ks:
            for s in cfg["seeds"][ds]:
                cells.append((cfg, ds, int(k), int(s), int(n), str(out)))
    order = {"alanine": 0, "calcium": 1, "laplace": 2, "field": 3, "hairpin": 4}         # the slow cells first
    return sorted(cells, key=lambda c: (order.get(c[1], 9), c[3]))


def part_all(cfg, out, workers):
    rows = run_cells(_cells(cfg, out), _cell, workers, out, "e126.csv", key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "e126.csv", rows)


def main() -> None:
    parser = experiment_parser("e126_generation_seeds", "Figure 17 for every seed, from the saved models")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("generation at 512 sites from every seed's models", lambda c, o: part_all(c, o, args.workers))}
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
