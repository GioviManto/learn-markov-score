#!/usr/bin/env python
"""E114 -- memorization on every dataset, and a proper floor for the generation metrics.

The user (12 Dec 2026): a memorization check on all data for the appendix. E92 covered synthetic data only. E114 takes
E110's own models and E110's own samples (regenerated exactly: E110's sampler, ladder, sample counts and noise tags) on
laplace, field, hairpin, calcium and alanine, and asks whether any generated window is a near-copy of a training window.

Per cell (dataset, k, seed, n) of E110, at L = 32:
    gen       kernel, kernel_chain, transformer, window (1-D) regenerated as E110; G1 compares E109's pair_sw2 with
              E110's row
    mem       E92's metrics against the model's own training windows A: frac_mem (d1 < d2 / 3), med_ratio (median d1 to
              a size-matched subset of A / median d1 to as many new real windows), d1/d2 quantiles; plus the CONTROL
              (real windows never seen, scored as if generated: validation windows on real data, fresh draws on
              synthetic)
Seed 0 only (E110 kept its 2048-site samples for seed 0): every 32-long stretch of the saved 2048-site sequences,
the same metrics (the real 2048-site reference is the control). Seed 0 at the smallest n: the FLOORS, E109's
gen_metrics between the two time-ordered halves of the test windows and between the validation and test windows,
at L = 32 and 128 (synthetic: two fresh sets).

PREDECLARED in experiments/registry/E114.json before this file was written.

    PYTHONPATH=src python experiments/e114_memorization_all.py --quick --output-dir outputs/E114_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

# Imported, not copied: E109's datasets and metrics, E110's settings and model builders, E92's nearest neighbours.
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
from e92_memorization import nn_two  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("kernel", "kernel_chain", "transformer", "window")

SETTINGS = dict(
    e110.SETTINGS,
    mem_cells=(("laplace", 0, (32, 2048), tuple(range(8))), ("field", 0, (32,), tuple(range(8))),
               ("hairpin", 0, (16, 256), tuple(range(8))), ("calcium", 7, (16, 512), (0, 1, 2, 3)),
               ("alanine", 0, (16, 4096), (0, 1, 2, 3))),
    e110_dir="outputs/hpc_E110_{ds}", stretch=32, long_L=2048, floor_lengths=(32, 128), floor_m=128,
)
QUICK = dict(mem_cells=(("hairpin", 0, (16,), (0,)), ("laplace", 0, (32,), (0,))), floor_lengths=(32,), floor_m=16,
             n_gen={1: (32, 8), 2: (8, 4)}, gen_steps=8)


# ------------------------------------------------------------------------------------------------- metrics

def flat(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(len(X), -1)


def stretches(X: np.ndarray, d: int) -> np.ndarray:
    """Every d-long stretch (stride 1) of every sequence in X (m, L[, ch]) -> (m (L - d + 1), d[, ch])."""
    X = np.asarray(X, float)
    idx = np.arange(X.shape[1] - d + 1)[:, None] + np.arange(d)[None, :]
    return X[:, idx].reshape(-1, d, *X.shape[2:])


def memorization(G, A, N, rng) -> dict:
    """E92's metrics: frac_mem against all of A; med_ratio with A and N size-matched (k = min sizes)."""
    Gf, Af, Nf = flat(G), flat(A), flat(N)
    d1, d2 = nn_two(Gf, Af) if len(Af) >= 2 else (np.full(len(Gf), np.nan), np.full(len(Gf), np.nan))
    k = min(len(Af), len(Nf))
    Ak = Af[rng.choice(len(Af), k, replace=False)]
    Nk = Nf[rng.choice(len(Nf), k, replace=False)]
    a1 = nn_two(Gf, Ak)[0] if k >= 2 else np.full(len(Gf), np.nan)
    n1 = nn_two(Gf, Nk)[0] if k >= 2 else np.full(len(Gf), np.nan)
    q = d1 / d2
    return dict(frac_mem=float(np.mean(q < 1.0 / 3.0)), q05_ratio=float(np.nanquantile(q, 0.05)),
                min_ratio=float(np.nanmin(q)), med_d_train=float(np.median(a1)), med_d_new=float(np.median(n1)),
                med_ratio=float(np.median(a1) / np.median(n1)), n_samples=len(Gf), n_train=len(Af), n_matched=k)


# ------------------------------------------------------------------------------------------------- models

def setup(cfg, ds, k, seed, n, fits: pd.DataFrame) -> dict:
    """E109's setup; on laplace and field the kernel is rebuilt from E110's recorded theta instead of refitted."""
    if ds not in e110.SYNTH:
        return e109.SETUP[ds](cfg, ds, k, seed, n)
    import e55_unet_energy as e55
    import e93_alpha_scaling as e93
    from frozen_config import FROZEN
    from markov_score.energy_kernel import NeuralEnergyKernel
    from markov_score.priors import LaplaceAR1
    c93 = dict(cfg["e93"])
    data = e93.make_data(c93, ds, 32, seed, n)
    grid, w = data["grid"], data["w"]
    r = fits[(fits.dataset == ds) & (fits.seed == seed) & (fits.n == n) & (fits.arm == "kernel")].iloc[0]
    kern = NeuralEnergyKernel.from_theta([float(x) for x in str(r["theta"]).split(";")], 16, float(c93["half_width"]))
    lk = kern.log_transition_matrix(grid)
    mu = e109.stationary_log_density(kern, grid, w)
    if ds == "laplace":
        prior = LaplaceAR1(FROZEN.rho)
        draw = lambda rng, m, L: np.stack([prior.sample(rng, L) for _ in range(m)])  # noqa: E731
    else:
        chain, _ = e55.resolve_cell(e55.find_cell(data["tag"]))
        draw = lambda rng, m, L: chain.sample_batch(rng, m, L)  # noqa: E731
    return dict(A=data["A"], kernel_pm=lambda m: e109.grid_pm(grid, w, lk, mu),
                kernel_chain=lambda rng, m, L: an.sample_grid_chain(lk, mu, grid, w, m, L, rng),
                reference=lambda L, m, rng: draw(rng, m, L), heldout=None, draw=draw)


def load_nets(cfg, ds, k, seed, n) -> dict:
    import torch
    from markov_score import nn_torch as nt
    state = torch.load(ROOT / cfg["e110_dir"].format(ds=ds) / "models" / f"{ds}_k{k}_s{seed}_n{n}.pt",
                       map_location="cpu")
    nets = {"transformer": e110.transformer_of(cfg, ds, state["transformer"])}
    if "window" in state:
        m = nt.build("window", 32, **cfg["window"])
        m.load_state_dict(state["window"])
        m.eval()
        nets["window"] = m
    return nets


def new_and_control(D, ds, k, seed, n, L, m):
    """New real windows (for med_ratio) and the control set (real windows never seen, scored as if generated)."""
    if ds in e110.SYNTH:
        N = D["draw"](rng_for("e114-new", ds, k, seed, n, L), max(len(D["A"]), 2), L)
        C = D["draw"](rng_for("e114-control", ds, k, seed, n, L), m, L)
        return N, C
    N = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
    return N, D["heldout"](L)


# ------------------------------------------------------------------------------------------------- cell

def _key(cell):
    _, ds, k, seed, n = cell
    return f"{ds}_k{k}_s{seed}_n{n}"


def _cell(args):
    cfg, ds, k, seed, n = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    e110_csv = pd.read_csv(ROOT / cfg["e110_dir"].format(ds=ds) / "e110.csv", low_memory=False)
    fits = e110_csv[e110_csv.kind == "fit"]
    D = setup(cfg, ds, k, seed, n, fits)
    nets = load_nets(cfg, ds, k, seed, n)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    rows = []
    L = 32
    ch = e109.DIM[ds]
    m = int(cfg["n_gen"][ch][0])
    shape = (m, L) if ch == 1 else (m, L, 2)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
    # E110's noise tag, so these are E110's samples
    noise = lambda: rng_for("e110-gen-noise", ds, k, seed, n, L)  # noqa: E731
    kpm = D["kernel_pm"](m) if ds != "calcium" else D["kernel_pm"](m, L)
    gens = {"kernel": lambda: e109.generate(kpm, shape, ladder, noise()),
            "kernel_chain": lambda: e109._first(D["kernel_chain"](noise(), m, L))}
    for a, model in nets.items():
        gens[a] = lambda model=model: e109.generate(e110.chunked(model, L, cfg["attn_budget"]), shape, ladder, noise())
    N, C = new_and_control(D, ds, k, seed, n, L, m)
    A = np.asarray(D["A"], float)
    ref = e110_csv[(e110_csv.kind == "gen") & (e110_csv.seed == seed) & (e110_csv.n == n) & (e110_csv.L == L)]
    for arm, fn in gens.items():
        t1 = time.time()
        G = fn()
        pair = e109.gen_metrics(G, R, cfg, seed)["pair_sw2"]
        e = ref[ref.arm == arm].pair_sw2
        e110_pair = float(e.iloc[0]) if len(e) else np.nan
        mem = memorization(G, A, N, rng_for("e114-match", ds, k, seed, n, arm))
        rows.append({**base, "part": "mem", "arm": arm, "L": L, "pair_sw2": pair, "pair_sw2_e110": e110_pair,
                     "reproduced": int(np.isfinite(e110_pair) and abs(pair - e110_pair) <= 1e-6 * abs(e110_pair)),
                     **mem, "wall": time.time() - t1})
        print(f"  [E114] {ds} s{seed} n={n:>4} {arm:12s} mem={mem['frac_mem']:.3f} ratio={mem['med_ratio']:.3f} "
              f"pair={pair:.4f} (E110 {e110_pair:.4f})", flush=True)
    if C is not None and len(C) >= 2:
        mem = memorization(C, A, N, rng_for("e114-match", ds, k, seed, n, "control"))
        rows.append({**base, "part": "mem", "arm": "control", "L": L, "reproduced": 1, **mem})
        print(f"  [E114] {ds} s{seed} n={n:>4} control      mem={mem['frac_mem']:.3f} ratio={mem['med_ratio']:.3f}",
              flush=True)
    if seed == int(cfg["image_seed"]):
        rows += _long(cfg, ds, k, seed, n, A, base)
        if n == min({c[0]: c[2] for c in cfg["mem_cells"]}[ds]):
            rows += _floors(cfg, ds, k, seed, n, D, base)
    for r in rows:
        r["cell_wall"] = time.time() - t0
    return rows


def _long(cfg, ds, k, seed, n, A, base):
    f = ROOT / cfg["e110_dir"].format(ds=ds) / "samples" / f"{ds}_k{k}_s{seed}_n{n}.npz"
    if not f.exists():
        return []
    z, d, L = np.load(f), int(cfg["stretch"]), int(cfg["long_L"])
    ref_key = f"reference_L{L}"
    if ref_key not in z.files:
        return []
    N = stretches(z[ref_key], d)
    rows = []
    for arm in (*ARMS, "control"):
        key = ref_key if arm == "control" else f"{arm}_L{L}"
        if key not in z.files:
            continue
        S = stretches(z[key], d)
        mem = memorization(S, A, N, rng_for("e114-long", ds, k, seed, n, arm))
        rows.append({**base, "part": "long", "arm": arm, "L": L, "n_sequences": len(z[key]), **mem})
        print(f"  [E114] {ds} s{seed} n={n:>4} long {arm:12s} mem={mem['frac_mem']:.4f} ratio={mem['med_ratio']:.3f}",
              flush=True)
    return rows


def _floors(cfg, ds, k, seed, n, D, base):
    rows = []
    for L in cfg["floor_lengths"]:
        if ds in e110.SYNTH:
            m = int(cfg["floor_m"])
            pairs = {"two_fresh_sets": (D["draw"](rng_for("e114-floor-a", ds, L), m, L),
                                        D["draw"](rng_for("e114-floor-b", ds, L), m, L))}
        else:
            T = D["reference"](L, 0, rng_for("e110-ref", ds, k, seed, n, L))
            h = len(T) // 2
            pairs = {"test_halves": (T[:h], T[h:])}
            try:
                H = D["heldout"](L)
            except (ValueError, IndexError):
                H = None
            if H is not None and len(H) >= 2:
                pairs["val_vs_test"] = (H, T)
        for kind, (X, Y) in pairs.items():
            if min(len(X), len(Y)) < 2:
                continue
            g = e109.gen_metrics(X, Y, cfg, seed)
            lm = e110.long_metrics(X, Y, cfg)
            rows.append({**base, "part": "floor", "arm": kind, "L": L, "n_a": len(X), "n_b": len(Y),
                         "pair_sw2": g["pair_sw2"], "acf_err": g["acf_err"], "acf_long_err": lm["acf_long_err"]})
            print(f"  [E114] {ds} floor L={L} {kind:14s} n={len(X)}/{len(Y)} pair={g['pair_sw2']:.4f} "
                  f"acf={g['acf_err']:.3f}", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------- parts

def part_all(cfg, out, workers):
    cells = [(cfg, ds, k, s, n) for ds, k, sizes, seeds in cfg["mem_cells"] for n in sorted(sizes, reverse=True)
             for s in seeds]
    rows = run_cells(cells, _cell, workers, out, "e114.csv", key=_key)
    write_csv(Path(out) / "e114.csv", rows)


def main() -> None:
    parser = experiment_parser("e114_memorization_all", "memorization on every dataset; proper floors")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("regenerate E110's samples, memorization, long stretches, floors",
                     lambda c, o: part_all(c, o, args.workers))}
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
