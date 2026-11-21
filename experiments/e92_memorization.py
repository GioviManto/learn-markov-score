#!/usr/bin/env python
"""E92 — memorization in generation: do the models' samples copy their training sequences?

For each data set (the Laplace chain, the Allen-Cahn field at Theta = 0.3), seed and training-set size n, every model
generates 2048 sequences with E64's ancestral sampler (400 bridge steps from t = 3 to 0.005, posterior-mean readout, the
same sampler noise for every arm of a cell), and each sample is compared with the n training sequences and with n fresh
draws of the chain (held out):

    frac_mem       fraction of samples whose nearest training sequence is closer than a third of the second nearest
                   (d1/d2 < 1/3, Yoon et al. 2023; Gu et al. 2023)
    frac_mem_held  the same against the held-out draws: the chance level of near-duplicates
    med_ratio      median d1 to the training set / median d1 to the held-out set (1 without copying, -> 0 with copying)
    sw2            sliced W2 to 2048 exact draws
    dsm_train, dsm_test   DSM loss (twelve levels) on the training sequences and on 2048 fresh sequences (kernels, networks)

Arms: exact (fresh draws), empirical (positive control: the posterior mean under the empirical distribution of the
training set, the exact optimum of the DSM loss on n sequences, which regenerates them), oracle_sampler (true kernel
through BP), the frozen fitted kernels through BP, and five networks retrained with E64's recipe, read out at the
validation-selected checkpoint (_sel) and at the last one (_final).

Part
----
gen   (data, seed, n, group) -> memorization.csv; group = kernels (exact, empirical, oracle, frozen kernels) or one network

PREDECLARED in experiments/registry/E92.json (G1, G2, P1-P5, D1-D3) before this file was written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e05_generation as e05  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from e63_compute import NETS  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score import gen_metrics as gm  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

FIELD = "T0.3_h1_L32"
T12 = tuple(FROZEN.t_grid)
NET_ARMS = ("mlp", "window", "bigru", "transformer", "unet")
SETTINGS = dict(e58.SETTINGS, data=("laplace", FIELD), seeds=(0, 1, 2, 3), sizes=(32, 128, 512, 2048), n_gen=2048,
                gen_steps=400, t_min=0.005, t_max=3.0, n_dsm_test=2048, nets=NET_ARMS,
                net_checkpoints=e58.SETTINGS["net_checkpoints"], torch_threads=1)
QUICK = dict(e58.QUICK, data=("laplace",), seeds=(0,), sizes=(32,), n_gen=64, gen_steps=10, n_dsm_test=64,
             nets=("window",), net_checkpoints=(10, 20))


# ------------------------------------------------------------------------------------------ data, kernels

def fresh_draws(data, tag, seed, n, m):
    if data == "laplace":
        prior, rng = LaplaceAR1(FROZEN.rho), rng_for(tag, seed, n)
        return np.stack([prior.sample(rng, FROZEN.n_sites) for _ in range(m)])
    cell = next(c for c in e33.CELLS if c["id"] == data)
    chain, _ = e33.resolve_cell(cell)
    return chain.sample_batch(rng_for(tag, seed, data, n), m, cell["L"])


# Amendment 1 (21 Nov 2026): the deployment archive leaves out outputs/hpc_* (.gitattributes), so the frozen fits are
# also shipped as verbatim row copies under outputs/E92_inputs (tools/core/e92_inputs.py); the first root with a match wins.
DEFAULT_ROOTS = (Path(__file__).resolve().parents[1] / "outputs", Path(__file__).resolve().parents[1] / "outputs" / "E92_inputs")
INPUT_ROOTS = DEFAULT_ROOTS


def _rows(pattern):
    import glob
    import pandas as pd
    for root in INPUT_ROOTS:
        files = sorted(glob.glob(str(root / pattern)))
        if files:
            return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raise FileNotFoundError(f"E92: no frozen file matches {pattern} under {[str(r) for r in INPUT_ROOTS]}")


def frozen_kernels(data, seed, n):
    """(arm, kernel, stored pooled error) for the frozen fits of this data set, seed and n."""
    out = []
    th = lambda r: np.array([float(v) for v in str(r["theta"]).split(";")])  # noqa: E731
    hw = float(FROZEN.half_width)
    if data == "laplace":
        d = _rows("E02a/capacity.csv")
        r = d[(d.region == "all") & (d.arm == "em_bp") & (d.components == 8) & (d.seed == seed) & (d.n_chains == n)]
        if len(r):
            out.append(("mixture_em", e05._mixture_from_theta(th(r.iloc[0]), 8), float(r.iloc[0].risk)))
        d = _rows("hpc_E56_s*/kernels.csv")
        r = d[(d.arm == "energy") & (d.failed == 0) & (d.seed == seed) & (d.n_chains == n)]
        if len(r):
            out.append(("energy_em", NeuralEnergyKernel.from_theta(th(r.iloc[0]), int(json.loads(r.iloc[0].hp)["hidden"]), hw),
                        float(r.iloc[0].risk_pooled)))
    else:
        d = _rows("hpc_E55_kern_T0.3_h1_L32/kernels.csv")
        r = d[(d.selection == "risk") & (d.seed == seed) & (d.n_chains == n)]
        if len(r):
            out.append(("energy_em", NeuralEnergyKernel.from_theta(th(r.iloc[-1]), int(json.loads(r.iloc[-1].hp)["hidden"]), hw),
                        float(r.iloc[-1].risk)))
    d = _rows("hpc_E58_kern_*/kernels.csv")
    r = d[(d.cell == data) & (d.arm == "energy_h16") & (d.seed == seed) & (d.n_chains == n)]
    if len(r):
        out.append(("energy_clean", NeuralEnergyKernel.from_theta(th(r.iloc[0]), 16, hw), float(r.iloc[0].risk_pooled)))
    return out


def empirical_mean_fn(A):
    """Posterior mean under the empirical distribution of the training set: the DSM optimum on n sequences."""
    A = np.asarray(A, float)
    a2 = (A * A).sum(1)

    def mean(X, t):
        al, de = alpha_delta(t)
        d2 = (X * X).sum(1)[:, None] - 2.0 * al * X @ A.T + al * al * a2[None, :]
        logw = -d2 / (2.0 * de)
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return (w @ A) / w.sum(axis=1, keepdims=True)
    return mean


# ------------------------------------------------------------------------------------------- metrics

def nn_two(G, S):
    """Distances to the nearest and second-nearest rows of S, for every row of G."""
    d2 = (G * G).sum(1)[:, None] - 2.0 * G @ S.T + (S * S).sum(1)[None, :]
    d2 = np.maximum(d2, 0.0)
    part = np.partition(d2, 1, axis=1)[:, :2]
    return np.sqrt(part[:, 0]), np.sqrt(part[:, 1])


def memorization(G, A, H):
    d1, d2 = nn_two(G, A)
    h1, h2 = nn_two(G, H)
    return dict(frac_mem=float(np.mean(d1 < d2 / 3.0)), frac_mem_held=float(np.mean(h1 < h2 / 3.0)),
                med_d_train=float(np.median(d1)), med_d_held=float(np.median(h1)),
                med_ratio=float(np.median(d1) / np.median(h1)))


def dsm_loss(mean_fn, clean, tag, seed, n):
    rng = rng_for(tag, seed, n)
    tot = 0.0
    for t in T12:
        al, de = alpha_delta(t)
        xi = rng.standard_normal(clean.shape)
        X = al * clean + np.sqrt(de) * xi
        xh = (X - al * mean_fn(X, t)) / np.sqrt(de)
        tot += float(((xi - xh) ** 2).mean())
    return tot / len(T12)


# ------------------------------------------------------------------------------------------- networks

def train_two(cfg, arch, A, val, seed, n, data):
    """E64's recipe (levels log-uniform in [t_min, t_max], E03's checkpoints): the validation-selected and last readouts."""
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg["torch_threads"]))
    hp, lr, mode = NETS[arch]
    s = int(rng_for("e92-net-seed", data, arch, seed, n).integers(0, 2**31 - 1))
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    model = nt.build(arch, A.shape[1], **hp)
    tcfg = nt.TrainConfig(steps=1, batch_size=cfg["batch_size"], lr=lr, grad_clip=cfg["grad_clip"], parameterization=mode)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ck = sorted(set(int(c) for c in cfg["net_checkpoints"]))
    lo, hi = np.log(cfg["t_min"]), np.log(cfg["t_max"])
    saved = {}
    model.train()
    for step in range(1, ck[-1] + 1):
        idx = rng.integers(0, len(A), size=min(cfg["batch_size"], len(A)))
        a = torch.as_tensor(A[idx], dtype=torch.float32)
        t = torch.as_tensor(np.exp(rng.uniform(lo, hi, size=len(idx))), dtype=torch.float32)
        al, de = torch.exp(-t)[:, None], 1.0 - torch.exp(-2.0 * t)[:, None]
        z = torch.as_tensor(rng.standard_normal(a.shape), dtype=torch.float32)
        loss = nt.dsm_loss(model, a, al * a + torch.sqrt(de) * z, z, t, al, de, tcfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        if step in ck:
            saved[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curve = {}
    for step, state in sorted(saved.items()):
        curve[step] = e03._risk(e03._eval(nt.Denoiser(nt.load_checkpoint(model, state), mode), val, "bulk"))
    best = min(curve, key=lambda k: (curve[k], k))
    sel = nt.build(arch, A.shape[1], **hp)
    den_sel = nt.Denoiser(nt.load_checkpoint(sel, saved[best]).eval(), mode)
    den_fin = nt.Denoiser(nt.load_checkpoint(model, saved[ck[-1]]).eval(), mode)
    info = dict(checkpoint_sel=best, checkpoint_final=ck[-1], val_risk_sel=curve[best], val_risk_final=curve[ck[-1]],
                n_params=nt.n_params(model))
    return den_sel, den_fin, info


# ------------------------------------------------------------------------------------------- one cell

def _cell(args):
    cfg, data, seed, n, group = args
    t0 = time.perf_counter()
    ctx = e58.context(cfg, data, seed, n)
    A, val, test, grid, w = ctx["A"], ctx["val"], ctx["test"], ctx["grid"], ctx["w"]
    L = A.shape[1]
    H = fresh_draws(data, "e92-held", seed, n, n)
    R = fresh_draws(data, "e92-ref", seed, n, cfg["n_gen"])
    C = fresh_draws(data, "e92-dsmtest", seed, n, cfg["n_dsm_test"])
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], cfg["gen_steps"] + 1)
    noise = lambda: rng_for("e92-gen-noise", data, seed, n)  # noqa: E731   same sampler noise for every arm of a cell
    base = dict(data=data, seed=seed, n_chains=n, n_gen=cfg["n_gen"], gen_steps=cfg["gen_steps"], t_min=cfg["t_min"])
    rows = []

    def add(arm, G, mean_fn=None, **extra):
        m = memorization(G, A, H)
        m["sw2"] = gm.sliced_wasserstein2(G, R, seed=seed)
        if mean_fn is not None:
            m["dsm_train"] = dsm_loss(mean_fn, A, "e92-dsm-train", seed, n)
            m["dsm_test"] = dsm_loss(mean_fn, C, "e92-dsm-test", seed, n)
        rows.append({**base, "arm": arm, **m, **extra, "failed": 0})
        print(f"  [E92] {data} s{seed} n={n:>5} {arm:20s} mem={m['frac_mem']:.3f} (held {m['frac_mem_held']:.3f}) "
              f"ratio={m['med_ratio']:.3f} sw2={m['sw2']:.4f}", flush=True)

    if group == "kernels":
        add("exact", fresh_draws(data, "e92-exact", seed, n, cfg["n_gen"]))
        emp = empirical_mean_fn(A)
        add("empirical", an.generate(emp, cfg["n_gen"], L, ladder, noise()), mean_fn=emp)
        orc = lambda X, t: e58.grid_bp_batch(grid, w, ctx["log_k"], X, *alpha_delta(t), log_mu=ctx["log_mu"])[0]  # noqa: E731
        add("oracle_sampler", an.generate(orc, cfg["n_gen"], L, ladder, noise()), mean_fn=orc)
        for arm, kern, stored in frozen_kernels(data, seed, n):
            mf = e58.kernel_mean_fn(ctx, kern)
            pairs = e58.score_pairs(mf, test)
            rebuilt = float(np.sqrt(sum(p[0] for p in pairs) / sum(p[1] for p in pairs)))
            add(arm, an.generate(mf, cfg["n_gen"], L, ladder, noise()), mean_fn=mf, stored_risk=stored,
                rebuilt_risk=rebuilt, g1_rel=abs(rebuilt - stored) / stored)
    else:
        den_sel, den_fin, info = train_two(cfg, group, A, val, seed, n, data)
        add(f"{group}_sel", an.generate(den_sel.posterior_mean, cfg["n_gen"], L, ladder, noise()),
            mean_fn=den_sel.posterior_mean, **info)
        add(f"{group}_final", an.generate(den_fin.posterior_mean, cfg["n_gen"], L, ladder, noise()),
            mean_fn=den_fin.posterior_mean, **info)
    print(f"  [E92] {data} s{seed} n={n:>5} {group} done in {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def part_gen(cfg, out, workers):
    groups = ("kernels",) + tuple(cfg["nets"])
    order = {"transformer": 0, "bigru": 1, "unet": 2, "mlp": 3, "window": 4, "kernels": 5}   # slowest first
    cells = [(cfg, d, s, n, g) for g in sorted(groups, key=lambda g: order.get(g, 9)) for d in cfg["data"]
             for n in sorted(cfg["sizes"], reverse=True) for s in cfg["seeds"]]
    write_csv(Path(out) / "memorization.csv", run_cells(cells, _cell, workers, out, "memorization.csv",
                                                         key=lambda c: f"{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e92_memorization", "memorization in generation: kernels against networks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"gen": ("generate and compare with the training sequences", lambda c, o: part_gen(c, o, w))}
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
