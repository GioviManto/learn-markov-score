#!/usr/bin/env python
"""E119 — a fair length test: the transformer and the global MLP trained on windows of 32, run window by window.

E110's cells, data and saved networks (experiments/e109_generation_paper.py and e110_long_sequences.py imported, not
copied; the models are verbatim copies in outputs/E119_inputs/models, sha256 in its manifest.json), no kernel fit (the
kernel's rows are E110's frozen ones), plus the paper's global MLP trained at d = 32 by E110's recipe. Arms
(markov_score.sliding):

    tfm_plain      the transformer as in E110 (gate G1)
    tfm_biasfix    its bias entries at distances >= 32 (never trained, 0) set to the learned entry at distance 31
    tfm_local      its attention masked beyond distance 31
    tfm_slide      windows of 32 every 16 sites, each site from the window whose centre is nearest
    tfm_avg        windows of 32 every 8 sites, the covering windows averaged (MultiDiffusion)
    mlp_slide, mlp_avg, window_slide   the same for the MLP and E110's window CNN (1-D data)

For each (dataset, k, seed, n) cell:
    dsm       test DSM of every arm at L = 32, 128, 512, 2048 (E110's test windows and noise)
    gen       tfm_slide and mlp_slide by E64's sampler at every L, E110's counts, noise and references, E110's metrics
    forecast  E112's forecast_long (L = 128, sites 0-31 observed) on E112's datasets: tfm_plain_replace (gate G5),
              tfm_slide_replace, mlp_slide_replace, E112's cases, sampler noise and scores

PREDECLARED in experiments/registry/E119.json (G1-G5, P1-P7, D1-D4) before this file was written.

    python experiments/e119_fair_length.py --quick --set "datasets=('laplace', 'hairpin')" \
        --output-dir outputs/E119_quick --workers 2
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
import e112_conditional_generation as e112  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import sliding as sl  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs" / "E119_inputs"
SYNTH = e110.SYNTH
FORECAST = ("laplace", "field", "hairpin", "calcium")              # E112's datasets
SETTINGS = dict(
    e110.SETTINGS,
    d_train=32, avg_stride=8, local_radius=31, mlp=dict(hidden=(128, 128)), mlp_lr=1e-3,
    models_dir=str(INPUTS / "models"), fresh_models=False,
    gen_arms=("tfm_slide", "mlp_slide"), forecast=True, n_cases=128, n_samples=16, n_keep_fc=8,
)
QUICK = dict(e110.QUICK, fresh_models=True, n_cases=4, n_samples=4, n_keep_fc=2)


# ============================================================================================ data

def _synthetic(cfg, ds, seed, n) -> dict:
    """e109.setup_synthetic's data, bundles, scores and reference draws, without its EM fit."""
    import e55_unet_energy as e55
    import e93_alpha_scaling as e93
    from frozen_config import FROZEN
    from markov_score.priors import LaplaceAR1
    c93 = dict(cfg["e93"])
    data = e93.make_data(c93, ds, 32, seed, n)
    if ds == "laplace":
        prior = LaplaceAR1(FROZEN.rho)
        draw = lambda rng, m, L: np.stack([prior.sample(rng, L) for _ in range(m)])  # noqa: E731
    else:
        chain, _ = e55.resolve_cell(e55.find_cell(data["tag"]))
        draw = lambda rng, m, L: chain.sample_batch(rng, m, L)  # noqa: E731
    cache = {}

    def bundle(L):
        if L not in cache:
            cache[L] = data if L == 32 else e93.make_data(c93, ds, L, seed, n)
        return cache[L]

    def score(pm, L):
        ex, bay = e93.excess_levels(pm, bundle(L)["test"])
        return dict(dsm=float(ex.mean() + bay.mean()), excess=float(ex.mean()), bayes=float(bay.mean()))

    return dict(A=data["A"], score=score, val_score=lambda pm: float(e93.excess_levels(pm, data["val"])[0].mean()),
                reference=lambda L, m, rng: draw(rng, m, L), sigma=0.0)


def _alanine(cfg, seed, n) -> dict:
    """e109.setup_alanine's data, bundles and references, without its kernel fit."""
    import torch
    import e106_real_chains as e106
    torch.set_num_threads(int(cfg["torch_threads"]))
    c106 = dict(e106.SETTINGS, data_dir=cfg["e106_dir"], **cfg["e106_overrides"])
    A = e106.train_set(c106, "alanine", seed, n)
    Wv, xi_v = e106.bundle(c106, "alanine", "val", 32)
    load = e106.load(c106, "alanine")
    return dict(
        A=A, val_score=lambda pm: float(np.mean(list(e106.dsm(pm, Wv, xi_v).values()))),
        score=lambda pm, L: dict(dsm=float(np.mean(list(e106.dsm(pm, *e106.bundle(c106, "alanine", "test", L)).values())))),
        reference=lambda L, m, rng: e106.windows(load["test"], L, L), sigma=0.0)


def setup(cfg, ds, k, seed, n) -> dict:
    if ds in SYNTH:
        return _synthetic(cfg, ds, seed, n)
    if ds == "alanine":
        return _alanine(cfg, seed, n)
    D = e109.SETUP[ds](cfg, ds, k, seed, n)                           # hairpin, calcium: frozen kernels, no fit
    sigma = float(D["fit"].get("sigma", 0.0) or 0.0) if ds == "hairpin" else 0.0     # e112._cell's rule
    return dict(A=D["A"], score=D["score"], val_score=D["val_score"], reference=D["reference"], sigma=sigma)


# ============================================================================================ networks

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models(cfg, ds, k, seed, n) -> tuple[dict, str]:
    """E110's transformer (and window CNN on 1-D data) for the cell; the file's sha256 must match the manifest."""
    import torch
    from markov_score import nn_torch as nt
    f = Path(cfg["models_dir"]) / f"{ds}_k{k}_s{seed}_n{n}.pt"
    if f.exists():
        sha = _sha(f)
        man = f.parent.parent / "manifest.json"
        if man.exists():
            want = json.loads(man.read_text())["files"].get(f.name, {}).get("sha256")
            if want != sha:
                raise RuntimeError(f"{f.name}: sha256 {sha} does not match the manifest ({want})")
        states = torch.load(f, map_location="cpu", weights_only=True)
    elif cfg["fresh_models"]:                                         # --quick only: untrained networks, plumbing
        torch.manual_seed(0)
        tfm = (nt.Transformer(**cfg["tfm"], ch=2, pos="rel") if e109.DIM[ds] == 2
               else nt.build("transformer", 32, **cfg["tfm"]))
        states, sha = {"transformer": tfm.state_dict(), "window": nt.build("window", 32, **cfg["window"]).state_dict()}, "fresh"
    else:
        raise FileNotFoundError(f)
    nets = {"transformer": e110.transformer_of(cfg, ds, states["transformer"])}
    if e109.DIM[ds] == 1:
        w = nt.build("window", 32, **cfg["window"])
        w.load_state_dict(states["window"])
        w.eval()
        nets["window"] = w
    return nets, sha


def _pm(model):
    from markov_score import unet_ddpm as ud
    return lambda X, t: ud.posterior_mean(model, X, t)


def arms_of(cfg, nets, mlp) -> dict:
    """arm -> (L -> posterior-mean function)."""
    d, budget = int(cfg["d_train"]), cfg["attn_budget"]
    tfm = nets["transformer"]
    fix = sl.with_far_bias_fixed(tfm, d)
    loc = sl.with_local_attention(tfm, int(cfg["local_radius"]))
    out = {"tfm_plain": lambda L: e110.chunked(tfm, L, budget),
           "tfm_biasfix": lambda L: e110.chunked(fix, L, budget),
           "tfm_local": lambda L: e110.chunked(loc, L, budget),
           "tfm_slide": lambda L: sl.slide_pm(_pm(tfm), d, "centre"),
           "tfm_avg": lambda L: sl.slide_pm(_pm(tfm), d, "average", int(cfg["avg_stride"]))}
    if mlp is not None:
        out.update({"mlp_slide": lambda L: sl.slide_pm(_pm(mlp), d, "centre"),
                    "mlp_avg": lambda L: sl.slide_pm(_pm(mlp), d, "average", int(cfg["avg_stride"])),
                    "window_slide": lambda L: sl.slide_pm(_pm(nets["window"]), d, "centre")})
    return out, fix


# ============================================================================================ one cell

def _cell(args):
    cfg, ds, k, seed, n, out = args
    import torch
    from markov_score import nn_torch as nt
    t_cell = time.time()
    out = Path(out)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = setup(cfg, ds, k, seed, n)
    nets, sha = load_models(cfg, ds, k, seed, n)
    rows = [{**base, "kind": "fit", "arm": "transformer", "L": 32, "model_sha": sha,
             **sl.far_bias_report(nets["transformer"], int(cfg["d_train"]))}]
    mlp = None
    if e109.DIM[ds] == 1:
        mlp, info = e110.train_net(cfg, ds, k, seed, n, D["A"], D["val_score"],
                                   lambda: nt.build("mlp", 32, **cfg["mlp"]), cfg["mlp_lr"], "e119mlp")
        rows.append({**base, "kind": "fit", "arm": "mlp", "L": 32, **info})
        torch.save({"mlp": mlp.state_dict()}, ensure_dir(out / "models") / f"{ds}_k{k}_s{seed}_n{n}.pt")
    arms, fix = arms_of(cfg, nets, mlp)
    rows.append({**base, "kind": "fit", "arm": "tfm_biasfix", "L": 32, **sl.far_bias_report(fix, int(cfg["d_train"]))})
    long_score = e110.synth_scorer(cfg, ds, seed) if ds in SYNTH else None

    # ---- denoising at every length
    for L in cfg["lengths"]:
        use_own = long_score is not None and L in cfg["n_test_long"]
        for arm, make in arms.items():
            t0 = time.time()
            pm = make(L)
            r = long_score(pm, L) if use_own else D["score"](pm, L)
            rows.append({**base, "kind": "dsm", "arm": arm, "L": L, **r, "wall": time.time() - t0})
        print(f"  [E119] {ds}{k or ''} s={seed} n={n} L={L} dsm " + " ".join(
            f"{x['arm']}={x['dsm']:.4f}" for x in rows if x["kind"] == "dsm" and x["L"] == L), flush=True)

    # ---- generation at every length (E110's counts, noise and references)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    keep = {}
    ch = e109.DIM[ds]
    for L, m in zip(cfg["lengths"], cfg["n_gen"][ch]):
        shape = (m, L) if ch == 1 else (m, L, 2)
        R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
        if R is None or len(R) == 0:
            continue
        for arm in cfg["gen_arms"]:
            if arm not in arms:
                continue
            t0 = time.time()
            G = e109.generate(arms[arm](L), shape, ladder, rng_for("e110-gen-noise", ds, k, seed, n, L))
            wall = time.time() - t0
            r = {**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                 **e110.long_metrics(G, R, cfg), "wall": wall, "sec_per_site": wall / max(1, G.shape[0] * G.shape[1])}
            rows.append(r)
            keep[f"{arm}_L{L}"] = G[: int(cfg["n_keep"])]
            print(f"  [E119] {ds}{k or ''} s={seed} n={n} L={L} {arm:10s} acf1={r['acf1_gen']:.3f}/{r['acf1_ref']:.3f} "
                  f"pair_sw2={r['pair_sw2']:.4f} ({wall:.0f}s)", flush=True)
        keep[f"reference_L{L}"] = R[: int(cfg["n_keep"])]

    # ---- forecast_long (E112's cases, replacement sampler and noise)
    if cfg["forecast"] and ds in FORECAST:
        L, obs = e112.masks("forecast_long")
        Y, S = e112.cases(cfg, ds, k, seed, n, L, D, D["sigma"])
        C, Sn = len(Y), int(cfg["n_samples"])
        Yb = np.repeat(Y, Sn, axis=0)
        fc = {"tfm_plain_replace": arms["tfm_plain"](L), "tfm_slide_replace": arms["tfm_slide"](L)}
        if mlp is not None:
            fc["mlp_slide_replace"] = arms["mlp_slide"](L)
        for arm, pm in fc.items():
            t0 = time.time()
            noise = rng_for("e112-noise", ds, k, seed, n, "forecast_long", "replace")
            Xs = e112.replacement_sampler(pm, Yb, obs, ladder, noise).reshape(C, Sn, -1)
            r = {**base, "kind": "cond", "arm": arm, "task": "forecast_long", "L": L, **e112.scores(Xs, Y[:, ~obs]),
                 "wall": time.time() - t0}
            rows.append(r)
            keep[f"forecast_long_{arm}"] = Xs[: int(cfg["n_keep_fc"])]
            print(f"  [E119] {ds}{k or ''} s={seed} n={n} forecast_long {arm:18s} crps={r['crps']:.4f} "
                  f"cov={r['coverage']:.3f}/{r['coverage_expected']:.3f} ({r['wall']:.0f}s)", flush=True)
        keep["forecast_long_cases"] = Y[: int(cfg["n_keep_fc"])]

    if seed == int(cfg["image_seed"]):
        np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep)
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E119] {ds}{k or ''} seed={seed} n={n} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


def part_all(cfg, out, workers):
    rows = run_cells(e110._cells(cfg, out), _cell, workers, out, "e119.csv",
                     key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "e119.csv", rows)


def main() -> None:
    parser = experiment_parser("e119_fair_length", "fair length test: fixed-size networks run window by window")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("dsm, generation and forecast of every arm at every length", lambda c, o: part_all(c, o, args.workers))}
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
