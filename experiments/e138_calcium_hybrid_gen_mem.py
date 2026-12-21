#!/usr/bin/env python
"""E138 — the kernel plus a learned correction on real calcium: generation and memorization.

    eps_hat(x, t) = eps_BP(x, t) + r_phi(x, eps_BP, t)          (markov_score.hybrid, E100's models refitted)

E100 kept no network weights, so its calcium hybrids are refitted with E100's own functions (e100.calcium_setup,
e100.train, e100.eps_bp, e100.eps_hat), seeds and selection, and this time the weights are saved.

    gen   n = 512: base (the kernel), hybrid_bigru, hybrid_window, base_kde (the kernel with E131's first-site law,
          amendment of 21 Dec); 64 sequences of 512 sites with E131's t6 sampler
          (N(0, I) at T = 6, 444 geometric steps to 0.005), one random stream per (dataset, seed) shared by the arms;
          base_e131 (seed 0) = the kernel with E131's first-site law and random stream (gate G3); ref rows = the test
          windows of 512 sites (E129's _calcium_ref)
    mem   n = 16: base, hybrid_bigru (E100's ladder extended to 128,000) and bigru (E88/E96's net, the same ladder
          extension); at every checkpoint 256 generated windows of 32 sites (E117's sampler) scored by E117's
          mem_metrics against the training and 256 test windows

Parts
-----
cells   every gen and mem cell -> e138.csv, samples/*.npy, arrays/*.npz, weights/*.pt

PREDECLARED in experiments/registry/E138.json (G1-G4, P1-P6, D1-D4; amendment: base_kde, P7) before any output.

    python experiments/e138_calcium_hybrid_gen_mem.py --quick --output-dir outputs/E138_quick --workers 2
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e100_calcium_residual as e100  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e117_memorization_dynamics as e117  # noqa: E402
import e131_calcium_sampler as e131  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import hybrid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e100.T_SCHEDULE
GEN_ARMS = ("hybrid_bigru", "hybrid_window", "base", "base_kde")
MEM_ARMS = ("hybrid_bigru", "bigru", "base")

SETTINGS = dict(
    calcium_sets=tuple(range(1, 11)), seeds=(0, 1, 2, 3), gen_n=512, mem_n=16, gen_arms=GEN_ARMS,
    gate_seeds=(0,), mem_arms=MEM_ARMS,
    hybrid_checkpoints=tuple(e100.SETTINGS["hybrid_checkpoints"]), net_ladder=tuple(e88.NET_LADDER),
    mem_extra=(64000, 128000), nets=dict(e100.SETTINGS["nets"]), batch_size=64, grad_clip=1.0, torch_threads=1,
    n_seq=64, seq_len=512, acf_lags=64, kde_bw=0.2, t_min=0.005, t6=6.0, steps6=444,
    mem_t_max=3.0, mem_gen_steps=400, n_gen=256, n_held=256, hist_bins=10,
    spikefinder_dir=e100.SETTINGS["spikefinder_dir"], e96_overrides={})
QUICK = dict(calcium_sets=(7,), seeds=(0,), hybrid_checkpoints=(0, 5, 10), net_ladder=(5, 10), mem_extra=(20, 40),
             n_seq=4, seq_len=64, acf_lags=16, steps6=11, mem_gen_steps=8, n_gen=16, n_held=16,
             e96_overrides=dict(n_val=48, n_test=64))


# ============================================================================================ data

def setup(cfg, k, seed, n) -> dict:
    """E100's calcium setup (kernel, training windows, validation and test DSM) plus the split and the neurons."""
    import e96_spikefinder_arms as e96
    D = e100.calcium_setup(cfg, k, seed, n)
    c96 = dict(e96.SETTINGS, data_dir=cfg["spikefinder_dir"], **cfg["e96_overrides"])
    neurons = e88.load_dataset(c96, k)
    D.update(c96=c96, neurons=neurons, sp=e88.split(c96, k, seed, neurons))
    return D


def base_fn(D, mu=None):
    return lambda X, t, s: e100.eps_bp(D["grid"], D["w"], D["lk"], mu, X, t, s)


def pm_measured(D, model, S, mu=None):
    """Posterior mean of the measured window for rows with sigma S: (X - sqrt(Delta) eps_hat) / alpha."""
    def pm(X, t):
        al, de = alpha_delta(t)
        return (X - math.sqrt(de) * e100.eps_hat(model, X, t, e100.eps_bp(D["grid"], D["w"], D["lk"], mu, X, t, S))) / al
    return pm


def stats(cfg, Y) -> dict:
    return e131.stats(dict(acf_lags=int(cfg["acf_lags"])), Y)


def ref_windows(cfg, D) -> np.ndarray:
    """E129's _calcium_ref: the test neurons' traces cut into windows of seq_len sites, clipped."""
    clip = e88.clip_level(D["c96"])
    L = int(cfg["seq_len"])
    R = [np.clip(e88.windows(D["neurons"][i]["F"], L), -clip, clip) for i in D["sp"]["test_ids"]]
    R = [r for r in R if len(r)]
    return np.concatenate(R) if R else np.zeros((0, L))


def save_weights(out, name, state):
    import torch
    torch.save(state, ensure_dir(Path(out) / "weights") / f"{name}.pt")


# ============================================================================================ hybrid fits

def fit_hybrid(cfg, D, arm, k, seed, n, ladder):
    """E100's _cell fit, on a ladder that may extend E100's: selection on E100's ladder only."""
    arch = e100.HYBRID_ARCH[arm]
    model = hybrid.build(arch, int(rng_for("e100-init", arm, "calcium", k, seed, n).integers(0, 2 ** 31 - 1)),
                         **cfg["nets"][arch]["hp"])
    saved = e100.train(model, D["A"], D["S"], base_fn(D), dict(cfg, hybrid_checkpoints=tuple(ladder)),
                       (arm, "calcium", k, seed, n))
    curve = {}
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        curve[step] = D["val"](model)
    model.load_state_dict(saved[0])
    ck0 = D["test"](model)
    top = max(cfg["hybrid_checkpoints"])
    best = min((s for s in curve if s <= top), key=curve.get)
    model.load_state_dict(saved[best])
    info = dict(checkpoint=int(best), at_cap=int(best == top), val=float(curve[best]), test_ckpt0=ck0,
                n_params=int(hybrid.n_params(model)), test_dsm=D["test"](model),
                val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    return model, saved, curve, info


# ============================================================================================ gen

def _gen_cell(cfg, k, seed, arm, out):
    n = int(cfg["gen_n"])
    t0 = time.time()
    D = setup(cfg, k, seed, n)
    base = dict(part="gen", kind="run", k=k, seed=seed, n=n, arm=arm, kernel_frozen_dsm=D["info"]["frozen_metric"])
    m, L = int(cfg["n_seq"]), int(cfg["seq_len"])
    lad = e131.ladder(cfg["t6"], cfg["steps6"], cfg["t_min"])
    rows = []
    model = None
    if arm in e100.HYBRID_ARCH:
        model, saved, _, info = fit_hybrid(cfg, D, arm, k, seed, n, cfg["hybrid_checkpoints"])
        save_weights(out, f"gen_k{k}_s{seed}_n{n}_{arm}_ck{info['checkpoint']}", saved[info["checkpoint"]])
    else:
        info = dict(test_dsm=D["test"](None))
    fit_wall = time.time() - t0
    kde = ds.empirical_log_mu(D["grid"], D["w"], D["A"], cfg["kde_bw"])          # E131's first-site law
    if arm == "base_e131":                                   # E131's first-site law and random stream
        mu, rng = kde, rng_for("e131-gen", k, seed, "direct", "t6")
    else:                                                    # the shared stream; N(0, 1) first site except base_kde
        mu, rng = (kde if arm == "base_kde" else None), rng_for("e138-gen", k, seed)
    Sq = D["S"][rng.integers(0, len(D["S"]), m)]
    t1 = time.time()
    Y = e109.generate(pm_measured(D, model, Sq, mu), (m, L), lad, rng)
    rows.append({**base, **info, **stats(cfg, Y), "fit_wall": fit_wall, "gen_wall": time.time() - t1,
                 "wall": time.time() - t0, "failed": 0})
    np.save(ensure_dir(Path(out) / "samples") / f"calcium_k{k}_s{seed}_{arm}_t6.npy", Y.astype(np.float32))
    if arm == "base":
        R = ref_windows(cfg, D)
        rows.append(dict(part="gen", kind="ref", k=k, seed=seed, n=-1, arm="ref",
                         **(stats(cfg, R) if len(R) else {"n_seq": 0}), failed=0))
    print(f"  [E138] gen k={k} s={seed} {arm:13s} test={info['test_dsm']:.5f} var={rows[0]['var']:.3f} "
          f"between={rows[0]['between']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return rows


# ============================================================================================ mem

def _bigru(cfg, D, k, seed, n, ladder):
    """E88's _net_cell recipe for the bigru (construction seeded), saved states at every checkpoint."""
    import torch
    from markov_score import nn_torch as nt
    hp, lr = e88.NET_HP["bigru"]
    c96 = D["c96"]
    torch.manual_seed(int(rng_for("e138-net-init", k, seed, n).integers(0, 2 ** 31 - 1)))
    model = nt.build("bigru", e88.D_SITES, **hp)
    tcfg = nt.TrainConfig(steps=max(ladder), batch_size=int(c96["batch_size"]), lr=lr, grad_clip=c96["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=tuple(ladder), t_levels=e88.T_SCHEDULE,
                          device=c96["device"],
                          seed=int(rng_for("e88-net-seed", k, seed, n, "bigru").integers(0, 2 ** 31 - 1)))
    saved = nt.train(model, D["A"], tcfg)
    return model, saved


def _net_dsm(pm, W, xi) -> float:
    """E88's net DSM: mean over the levels of the per-entry squared noise error, through the posterior mean."""
    tot = []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + math.sqrt(de) * xi[t]
        xh = (Y - al * pm(Y, t)) / math.sqrt(de)
        tot.append(float(((xi[t] - xh) ** 2).mean()))
    return float(np.mean(tot))


def _mem_cell(cfg, k, seed, arm, out):
    import torch
    from markov_score import nn_torch as nt
    n = int(cfg["mem_n"])
    t0 = time.time()
    D = setup(cfg, k, seed, n)
    A, S = D["A"], D["S"]
    Wv, Sv = D["sp"]["val"]
    Wt, St = D["sp"]["test"]
    H = Wt[rng_for("e138-held", k, seed).permutation(len(Wt))[: int(cfg["n_held"])]]
    xi_tr = e88.noises("e138-train-noise", k, seed, A.shape)
    train_dsm = e100._measured_metric(D["grid"], D["w"], D["lk"], None, A, S, xi_tr)
    base = dict(part="mem", k=k, seed=seed, n=n, arm=arm, n_train=len(A), n_held=len(H))
    top = None
    if arm == "hybrid_bigru":
        ladder = tuple(cfg["hybrid_checkpoints"]) + tuple(cfg["mem_extra"])
        model, saved, curve, info = fit_hybrid(cfg, D, arm, k, seed, n, ladder)
        sel, last = info["checkpoint"], max(saved)

        def load(step):
            model.load_state_dict(saved[step])
            return model
        val_of = curve.get
        tr_of = lambda step: train_dsm(load(step))  # noqa: E731
        test_of = lambda step: D["test"](load(step))  # noqa: E731
        pm_of = lambda step, Sq: pm_measured(D, load(step), Sq)  # noqa: E731
        steps = sorted(saved)
    elif arm == "bigru":
        ladder = tuple(cfg["net_ladder"]) + tuple(cfg["mem_extra"])
        model, saved = _bigru(cfg, D, k, seed, n, ladder)
        xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
        xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)

        def den(step):
            return nt.Denoiser(nt.load_checkpoint(model, saved[step]), "eps").posterior_mean
        curve = {s: _net_dsm(den(s), Wv, xi_v) for s in sorted(saved)}
        top = max(cfg["net_ladder"])
        sel, last = min((s for s in curve if s <= top), key=curve.get), max(saved)
        info = dict(checkpoint=int(sel), at_cap=int(sel == top), val=float(curve[sel]),
                    n_params=int(sum(p.numel() for p in model.parameters())), test_dsm=_net_dsm(den(sel), Wt, xi_t),
                    val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
        val_of = curve.get
        tr_of = lambda step: _net_dsm(den(step), A, xi_tr)  # noqa: E731
        test_of = lambda step: _net_dsm(den(step), Wt, xi_t)  # noqa: E731
        pm_of = lambda step, Sq: den(step)  # noqa: E731
        steps = sorted(saved)
    else:
        sel = last = 0
        info = dict(test_dsm=D["test"](None))
        val_of = lambda step: D["val"](None)  # noqa: E731
        tr_of = lambda step: train_dsm(None)  # noqa: E731
        test_of = lambda step: info["test_dsm"]  # noqa: E731
        pm_of = lambda step, Sq: pm_measured(D, None, Sq)  # noqa: E731
        steps = [0]
    fit_wall = time.time() - t0
    lad = np.geomspace(cfg["mem_t_max"], cfg["t_min"], int(cfg["mem_gen_steps"]) + 1)
    m = int(cfg["n_gen"])
    rows, arrays = [], {}
    for step in steps:
        rng = rng_for("e138-mem", k, seed, n, step)
        Sq = S[rng.integers(0, len(S), m)]                  # drawn for every arm: the same stream at the same step
        G = e109.generate(pm_of(step, Sq), (m, e88.D_SITES), lad, rng)
        met = e117.mem_metrics(G, A, H, cfg["hist_bins"])
        d1, d2 = e117.nn_two(G.reshape(m, -1), A.reshape(len(A), -1))
        h1, _ = e117.nn_two(H.reshape(len(H), -1), A.reshape(len(A), -1))
        arrays.update({f"ck{step}_d1": d1.astype(np.float32), f"ck{step}_d2": d2.astype(np.float32),
                       f"ck{step}_h1": h1.astype(np.float32)})
        if step in (sel, last):
            arrays[f"ck{step}_G"] = G.astype(np.float32)
        rows.append({**base, "kind": "curve", "step": int(step), "val": float(val_of(step)), "train_dsm": tr_of(step),
                     **met, "gen_var": float(G.var()), "failed": 0})
    np.savez_compressed(ensure_dir(Path(out) / "arrays") / f"mem_k{k}_s{seed}_n{n}_{arm}.npz", **arrays)
    if arm != "base":
        for which, step in (("selected", sel), ("last", last)):
            save_weights(out, f"mem_k{k}_s{seed}_n{n}_{arm}_{which}_ck{step}", saved[step])
    rows.append({**base, "kind": "fit", **info, "selected": int(sel), "last": int(last), "test_last": test_of(last),
                 "kernel_frozen_dsm": D["info"]["frozen_metric"], "fit_wall": fit_wall, "wall": time.time() - t0,
                 "failed": 0})
    fm = {r["step"]: r["f_mem"] for r in rows if r["kind"] == "curve"}
    print(f"  [E138] mem k={k} s={seed} {arm:13s} sel={sel} f_mem sel={fm[sel]:.3f} last={fm[last]:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return rows


# ============================================================================================ cells

def _cell(args):
    cfg, part, k, seed, arm, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    try:
        return (_gen_cell if part == "gen" else _mem_cell)(cfg, k, seed, arm, out)
    except FloatingPointError as exc:
        print(f"  [E138] {part} k={k} s={seed} {arm} FAILED: {exc}", flush=True)
        return [dict(part=part, kind="run" if part == "gen" else "fit", k=k, seed=seed,
                     n=int(cfg["gen_n" if part == "gen" else "mem_n"]), arm=arm, failed=1, error=str(exc))]


def cells(cfg) -> list:
    """(part, k, seed, arm), slowest first."""
    ks, ss = [int(k) for k in cfg["calcium_sets"]], [int(s) for s in cfg["seeds"]]
    out = []
    if "hybrid_bigru" in cfg["mem_arms"]:
        out += [("mem", k, s, "hybrid_bigru") for k in ks for s in ss]
    out += [("gen", k, s, a) for a in cfg["gen_arms"] for k in ks for s in ss]
    out += [("gen", k, s, "base_e131") for k in ks for s in ss if s in cfg["gate_seeds"]]
    out += [("mem", k, s, a) for a in cfg["mem_arms"] if a != "hybrid_bigru" for k in ks for s in ss]
    return out


def part_cells(cfg, out, workers) -> None:
    todo = [(cfg, p, k, s, a, str(out)) for p, k, s, a in cells(cfg)]
    print(f"  cells: {len(todo)}", flush=True)
    write_csv(Path(out) / "e138.csv", run_cells(todo, _cell, workers, out, "e138.csv",
                                                key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e138_calcium_hybrid_gen_mem", "Calcium hybrids: generation and memorization")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("calcium hybrids: generation (n 512) and memorization (n 16)", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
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
