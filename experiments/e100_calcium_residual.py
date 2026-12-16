#!/usr/bin/env python
"""E100 (amended 16 Dec 2026) — the kernel's BP score plus a small learned correction, on fGn, the hairpin and calcium.

    eps_hat(x, t) = eps_BP(x, t) + r_phi(x, eps_BP, t)          (markov_score.hybrid; r_phi = 0 before training)

eps_BP is the noise predicted by BP with a FROZEN first-order kernel of the paper:
    fgn      E83's 'first' kernel (the thesis mixture by EM through diffusion), its stationary first-site law; clean data
    hairpin  E98's energy kernel; measured model y = a + sigma z, emission variance alpha^2 sigma^2 + Delta
    calcium  E96's energy kernel; the same measured model with each window's own sigma
For measured data eps_BP = sqrt(Delta) (x - alpha m) / v with m the BP posterior mean of the hidden chain and
v = alpha^2 sigma^2 + Delta (E88's kernel_dsm); for clean data sigma = 0 and this is (x - alpha m) / sqrt(Delta).

Arms: base (BP alone), hybrid_window and hybrid_bigru (E81's correction networks, recipe and ladder), selected on the
family's validation metric. fGn and hairpin also generate with every arm (the paper's sampler, the same noise).

Parts
-----
cells   every (family, cell, arm) -> e100.csv, gen/*.npz

PREDECLARED in experiments/registry/E100.json (registration of 27 Nov and amendment of 16 Dec) before this file was written.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e03_baselines as e03  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e57_chain_families as e57  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import hybrid  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.kernels import MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E83_FIRST = ROOT / "outputs" / "E100_inputs" / "e83_first.csv"
T_SCHEDULE = e83.T_SCHEDULE
ARMS = ("hybrid_bigru", "hybrid_window", "base")                  # slowest first
HYBRID_ARCH = {"hybrid_bigru": "bigru", "hybrid_window": "window"}

SETTINGS = dict(
    families=("fgn", "hairpin", "calcium"), fgn_hurst=(0.6, 0.7, 0.8), fgn_sizes=(2048, 512), fgn_seeds=tuple(range(8)),
    hairpin_sizes=(256, 16), hairpin_seeds=tuple(range(8)), calcium_sets=tuple(range(1, 11)), calcium_sizes=(512, 16),
    calcium_seeds=(0, 1, 2, 3), arms=ARMS, nets={a: e57.SETTINGS["nets"][a] for a in ("bigru", "window")},
    hybrid_checkpoints=(0, 500, 1000, 2000, 4000, 8000, 16000, 32000), batch_size=64, grad_clip=1.0, torch_threads=1,
    e83=dict(e83.SETTINGS), gen_steps=400, t_min=0.005, t_max=3.0, fgn_gen=(1024, 32), hairpin_gen=(64, 512),
    fgn_acf=16, hairpin_acf=64, q_lo=0.3, q_hi=0.7,
    hairpin_dir=os.environ.get("MSD_HAIRPIN_DIR", str(Path.home() / "msd-icml" / "data" / "pymbar-hairpin-20R55_4T")),
    spikefinder_dir=os.environ.get("MSD_SPIKEFINDER_DIR",
                                   str(Path.home() / "msd-icml" / "data" / "spikefinder" / "train" / "spikefinder.train")),
    e98_overrides={}, e96_overrides={})
QUICK = dict(fgn_hurst=(0.7,), fgn_sizes=(512,), fgn_seeds=(0,), hairpin_sizes=(16,), hairpin_seeds=(0,),
             calcium_sets=(7,), calcium_sizes=(16,), calcium_seeds=(0,), hybrid_checkpoints=(0, 5, 10),
             e83=dict(e83.SETTINGS, n_val=64, n_test=64), gen_steps=10, fgn_gen=(8, 32), hairpin_gen=(4, 64),
             e98_overrides=dict(n_rep_val=1, n_rep_test=1), e96_overrides=dict(n_val=48, n_test=64))


# ============================================================================================ BP's predicted noise

def eps_bp(grid, w, lk, mu, X, t, s) -> np.ndarray:
    """BP's predicted noise for rows X at levels t (per row) with measurement sd s (per row; 0 for clean data)."""
    X = np.asarray(X, float)
    tt = np.broadcast_to(np.asarray(t, float), (X.shape[0],))
    ss = np.broadcast_to(np.asarray(s, float), (X.shape[0],))
    al = np.exp(-tt)[:, None, None]
    de = (1.0 - np.exp(-2.0 * tt))[:, None, None]
    v = al * al * (ss * ss)[:, None, None] + de
    out = np.empty_like(X)
    for a in range(0, X.shape[0], 256):
        sl = slice(a, a + 256)
        m = grid_bp_batch(grid, w, lk, X[sl], al[sl], v[sl], log_mu=mu, chunk=None)[0]
        out[sl] = np.sqrt(de[sl, :, 0]) * (X[sl] - al[sl, :, 0] * m) / v[sl, :, 0]
    return out


def train(model, A, S, base, cfg, seed_key):
    """hybrid.train's recipe (Adam, clip, a level per example, fresh noise every step), with each row's own sigma."""
    import torch
    hc = hybrid.HybridConfig(steps=max(cfg["hybrid_checkpoints"]), batch_size=int(cfg["batch_size"]),
                             checkpoints=tuple(int(c) for c in cfg["hybrid_checkpoints"]), t_levels=T_SCHEDULE,
                             seed=int(rng_for("e100-train", *seed_key).integers(0, 2 ** 31 - 1)))
    torch.manual_seed(hc.seed)
    rng = np.random.default_rng(hc.seed)
    arch = HYBRID_ARCH[seed_key[0]]
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["nets"][arch]["lr"]))
    saved = {0: {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.train()
    for step in range(1, hc.steps + 1):
        idx = rng.integers(0, len(A), size=min(hc.batch_size, len(A)))
        t_np = rng.choice(hc.t_levels, size=len(idx)).astype(float)
        z_np = rng.standard_normal((len(idx), A.shape[1]))
        x_np = np.exp(-t_np)[:, None] * A[idx] + np.sqrt(1.0 - np.exp(-2.0 * t_np))[:, None] * z_np
        e_np = base(x_np, t_np, S[idx])
        x, e, z = (torch.as_tensor(a, dtype=torch.float32) for a in (x_np, e_np, z_np))
        loss = ((e + model(x, e, torch.as_tensor(t_np, dtype=torch.float32)) - z) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        opt.step()
        if step in hc.checkpoints:
            saved[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return saved


def eps_hat(model, X, t, e) -> np.ndarray:
    """eps_BP + r for rows X at one level t (model None: BP alone)."""
    if model is None:
        return e
    import torch
    model.eval()
    with torch.no_grad():
        out = []
        for a in range(0, len(X), 1024):
            x = torch.as_tensor(X[a:a + 1024], dtype=torch.float32)
            ee = torch.as_tensor(e[a:a + 1024], dtype=torch.float32)
            out.append(model(x, ee, torch.full((x.shape[0],), float(t))).double().numpy())
    return e + np.concatenate(out)


# ============================================================================================ families

def fgn_setup(cfg, H, seed, n):
    c = cfg["e83"]
    with E83_FIRST.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["hurst"]) == H and int(r["seed"]) == seed
                and int(r["n_chains"]) == n]
    if len(rows) != 1:
        raise SystemExit(f"E100_inputs has {len(rows)} E83 first kernels for H={H} seed={seed} n={n}")
    r = rows[0]
    th = np.array([float(x) for x in r["theta"].split(";")])
    C = (len(th) - 1) // 3
    kern = MixtureInnovationKernel(rho=float(th[0]), pi=th[1:1 + C], mu=th[1 + C:1 + 2 * C], s2=th[1 + 2 * C:])
    grid, w = make_grid(c["half_width"], c["grid_size"])
    lk, mu = kern.log_transition_matrix(grid), e33._stationary_mu(grid, w)(kern)
    val, test = e83.bundle(c, "val", H, seed), e83.bundle(c, "test", H, seed)
    A = e83.sample(H, rng_for("e83-train", H, seed, n), n)

    def metric(model, bundle):
        pairs = []
        for t, (X, m_ref) in bundle.items():
            al, de = alpha_delta(t)
            e = eps_bp(grid, w, lk, mu, X, t, 0.0)
            pm = (X - math.sqrt(de) * eps_hat(model, X, t, e)) / al
            pairs.append(e03._sq(pm, m_ref, X, t, e03.REGIONS["all"]))
        return float(e03._risk(pairs))

    return dict(grid=grid, w=w, lk=lk, mu=mu, A=A, S=np.zeros(len(A)), val=lambda m: metric(m, val),
                test=lambda m: metric(m, test), sigma_gen=0.0,
                info=dict(frozen_metric=float(r["risk_pooled"]), base_checkpoint=int(r["checkpoint"]),
                          val_bundle=e03._bundle_hash(val), test_bundle=e03._bundle_hash(test),
                          frozen_val_bundle=r["val_bundle"], frozen_test_bundle=r["test_bundle"]))


def _measured_metric(grid, w, lk, mu, W, S, xi):
    def metric(model):
        tot = []
        for t in T_SCHEDULE:
            al, de = alpha_delta(t)
            Y = al * W + math.sqrt(de) * xi[t]
            tot.append(float(((xi[t] - eps_hat(model, Y, t, eps_bp(grid, w, lk, mu, Y, t, S))) ** 2).mean()))
        return float(np.mean(tot))
    return metric


def _frozen_energy(ds_name, k, seed, n):
    from markov_score.energy_kernel import NeuralEnergyKernel
    r = e109.frozen_kernel(ds_name, k, seed, n)
    grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]),
                                         float(r["half_width"]))
    return grid, w, kern.log_transition_matrix(grid), r


def hairpin_setup(cfg, k, seed, n):
    c98 = dict(e98.SETTINGS, data_dir=cfg["hairpin_dir"], **cfg["e98_overrides"])
    data = e98.load(c98)
    A = e98.train_set(c98, data, seed, n)
    grid, w, lk, r = _frozen_energy("hairpin", 0, seed, n)
    sig = float(data["sigma"])
    Wv, xi_v = e98.scored(c98, data, "val", seed)
    Wt, xi_t = e98.scored(c98, data, "test", seed)
    lo, hi = np.quantile(data["train"], [cfg["q_lo"], cfg["q_hi"]])
    return dict(grid=grid, w=w, lk=lk, mu=None, A=A, S=np.full(len(A), sig), sigma_gen=sig, data=data,
                val=_measured_metric(grid, w, lk, None, Wv, np.full(len(Wv), sig), xi_v),
                test=_measured_metric(grid, w, lk, None, Wt, np.full(len(Wt), sig), xi_t), thresholds=(lo, hi),
                info=dict(frozen_metric=float(r["frozen_dsm"]), base_checkpoint=int(r["checkpoint"])))


def calcium_setup(cfg, k, seed, n):
    import e96_spikefinder_arms as e96
    c96 = dict(e96.SETTINGS, data_dir=cfg["spikefinder_dir"], **cfg["e96_overrides"])
    neurons = e88.load_dataset(c96, k)
    sp = e88.split(c96, k, seed, neurons)
    A, S = e88.train_set(c96, k, seed, n, sp)
    grid, w, lk, r = _frozen_energy("calcium", k, seed, n)
    Wv, Sv = sp["val"]
    Wt, St = sp["test"]
    xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    return dict(grid=grid, w=w, lk=lk, mu=None, A=A, S=S, val=_measured_metric(grid, w, lk, None, Wv, Sv, xi_v),
                test=_measured_metric(grid, w, lk, None, Wt, St, xi_t),
                info=dict(frozen_metric=float(r["frozen_dsm"]), base_checkpoint=int(r["checkpoint"])))


SETUP = {"fgn": fgn_setup, "hairpin": hairpin_setup, "calcium": calcium_setup}


# ============================================================================================ generation

def generate(cfg, fam, D, model, key):
    m, L = cfg["fgn_gen"] if fam == "fgn" else cfg["hairpin_gen"]
    grid, w, lk, mu, sig = D["grid"], D["w"], D["lk"], D["mu"], D["sigma_gen"]

    def pm(X, t):
        al, de = alpha_delta(t)
        return (X - math.sqrt(de) * eps_hat(model, X, t, eps_bp(grid, w, lk, mu, X, t, sig))) / al

    lad = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    Y = e109.generate(pm, (int(m), int(L)), lad, rng_for("e100-gen", fam, *key))
    row = {"gen_var": float(Y.var()), "gen_mean": float(Y.mean()),
           "gen_acf": ";".join(f"{x:.6f}" for x in ds.acf(Y, cfg["fgn_acf" if fam == "fgn" else "hairpin_acf"]))}
    if fam == "hairpin":
        row.update(ds.dwell_row(Y, *D["thresholds"], tag="q30_"))
    return Y, row


# ============================================================================================ cells

def _cell(args):
    cfg, fam, key, seed, n, arm, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    D = SETUP[fam](cfg, key, seed, n)
    base = dict(family=fam, key=key, seed=seed, n=n, arm=arm, **D["info"])
    model, info = None, {}
    if arm != "base":
        arch = HYBRID_ARCH[arm]
        model = hybrid.build(arch, int(rng_for("e100-init", arm, fam, key, seed, n).integers(0, 2 ** 31 - 1)),
                             **cfg["nets"][arch]["hp"])
        bfn = lambda X, t, s: eps_bp(D["grid"], D["w"], D["lk"], D["mu"], X, t, s)  # noqa: E731
        saved = train(model, D["A"], D["S"], bfn, cfg, (arm, fam, key, seed, n))
        curve = {}
        for step in sorted(saved):
            model.load_state_dict(saved[step])
            curve[step] = D["val"](model)
        model.load_state_dict(saved[0])
        info["test_ckpt0"] = D["test"](model)
        best = min(curve, key=curve.get)
        model.load_state_dict(saved[best])
        info.update(checkpoint=int(best), at_cap=int(best == max(saved)), val=float(curve[best]),
                    n_params=int(hybrid.n_params(model)), val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    row = {**base, **info, "test": D["test"](model), "fit_wall": time.time() - t0}
    if fam in ("fgn", "hairpin"):
        t1 = time.time()
        Y, g = generate(cfg, fam, D, model, (key, seed, n))
        row.update(g, gen_wall=time.time() - t1)
        np.save(ensure_dir(Path(out) / "gen") / f"{fam}_{key}_s{seed}_n{n}_{arm}.npy", Y.astype(np.float32))
    print(f"  [E100] {fam} {key} s={seed} n={n} {arm:13s} test={row['test']:.5f} frozen={D['info']['frozen_metric']:.5f} "
          f"ck={row.get('checkpoint', '-')} ({time.time() - t0:.0f}s)", flush=True)
    return [row]


def part_cells(cfg, out, workers):
    cells = []
    for arm in cfg["arms"]:
        if "fgn" in cfg["families"]:
            cells += [(cfg, "fgn", float(H), s, int(n), arm, str(out)) for n in cfg["fgn_sizes"] for H in cfg["fgn_hurst"]
                      for s in cfg["fgn_seeds"]]
        if "hairpin" in cfg["families"]:
            cells += [(cfg, "hairpin", 0, s, int(n), arm, str(out)) for n in cfg["hairpin_sizes"] for s in cfg["hairpin_seeds"]]
        if "calcium" in cfg["families"]:
            cells += [(cfg, "calcium", int(k), s, int(n), arm, str(out)) for n in cfg["calcium_sizes"]
                      for k in cfg["calcium_sets"] for s in cfg["calcium_seeds"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e100.csv", run_cells(cells, _cell, workers, out, "e100.csv",
                                                key=lambda c: f"{c[1]}_{c[2]}_s{c[3]}_n{c[4]}_{c[5]}"))


def main() -> None:
    parser = experiment_parser("e100_calcium_residual", "The kernel's BP score plus a learned correction")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("hybrids on fGn, the hairpin and calcium", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set,
                **{k: v for k, v in cfg.items() if k != "e83"}}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
