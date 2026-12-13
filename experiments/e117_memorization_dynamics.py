#!/usr/bin/env python
"""E117 — memorization over training time, with Bonnaire et al.'s and Garnier-Brun et al.'s metrics.

Table 1's models on laplace (E93) and hairpin (E98), trained 4 x longer than the sources (experiments imported, not
copied). One task per (dataset, n, seed, arm):

    curve   at every checkpoint: the DSM loss on the training windows and on test windows (fixed noise), the source's
            validation criterion
    mem     at the selected checkpoint (the source's rule on its own ladder: Table 1's model) and at the last one:
            256 generated windows (E64's sampler) against the training windows: f_mem (d1 / d2 < 1/3, Bonnaire et al.
            2025) and against held-out windows: the nearest-neighbour divergence (KL between the histograms of the
            generated and the held-out windows' nearest-training distances, Garnier-Brun et al. 2026)

PREDECLARED in experiments/registry/E117.json (G1-G2, P1-P7, D1-D4) before this file was written.

    python experiments/e117_memorization_dynamics.py --quick --output-dir outputs/E117_quick --workers 4
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_regime_baselines as e14  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e93.T_SCHEDULE
HAIRPIN_DIR = os.environ.get("MSD_HAIRPIN_DIR", str(Path.home() / "msd-icml" / "data" / "pymbar-hairpin-20R55_4T"))
SETTINGS = dict(
    datasets=("laplace", "hairpin"), sizes={"laplace": (32, 128, 512, 2048), "hairpin": (16, 64, 256)},
    seeds=(0, 1, 2, 3), arms=("transformer", "window", "mlp", "kernel"),
    net_ladder={"laplace": (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000),
                "hairpin": tuple(e88.NET_LADDER) + (64000, 128000)},
    source_net_top=32000,
    em_ladder=tuple(e93._ladder(800)) + (1600, 3200), source_em_top=800,             # E93: _ladder(em_top = 800)
    energy_ladder=tuple(e56.LADDER) + (3200, 4800, 6400, 9600), source_energy_top=max(e56.LADDER),
    n_eval=1024, n_gen=256, n_held=256, gen_steps=400, t_min=0.005, t_max=3.0, hist_bins=10,
    e93=dict(e109.SETTINGS["e93"]), hairpin=dict(e98.SETTINGS, data_dir=HAIRPIN_DIR), torch_threads=1,
)
QUICK = dict(
    sizes={"laplace": (32,), "hairpin": (16,)}, seeds=(0,),
    net_ladder={"laplace": (10, 20, 40), "hairpin": (10, 20, 40)}, source_net_top=20,
    em_ladder=(2, 4, 8), source_em_top=4, energy_ladder=(2, 4, 8), source_energy_top=4,
    n_eval=64, n_gen=16, n_held=16, gen_steps=8,
    e93=dict(e109.QUICK["e93"]), hairpin=dict(e98.SETTINGS, data_dir=HAIRPIN_DIR, **e98.QUICK),
)


# ============================================================================================ metrics

def nn_two(G, S):
    """Distances to the nearest and second-nearest rows of S, for every row of G (E92's)."""
    d2 = (G * G).sum(1)[:, None] - 2.0 * G @ S.T + (S * S).sum(1)[None, :]
    part = np.partition(np.maximum(d2, 0.0), 1, axis=1)[:, :2]
    return np.sqrt(part[:, 0]), np.sqrt(part[:, 1])


def mem_metrics(G, A, H, bins: int = 10) -> dict:
    """f_mem of G against the training windows A; the KL divergence between the histograms of log d1 of G and of the
    held-out windows H (10 bins at the pooled quantiles, counts + 0.5) and the ratio of their medians."""
    G, A, H = (np.asarray(x, float).reshape(len(x), -1) for x in (G, A, H))
    d1, d2 = nn_two(G, A)
    h1, _ = nn_two(H, A)
    lg, lh = np.log(d1 + 1e-12), np.log(h1 + 1e-12)
    edges = np.quantile(np.concatenate([lg, lh]), np.linspace(0.0, 1.0, int(bins) + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pg = np.histogram(lg, edges)[0] + 0.5
    ph = np.histogram(lh, edges)[0] + 0.5
    pg, ph = pg / pg.sum(), ph / ph.sum()
    return dict(f_mem=float(np.mean(d1 < d2 / 3.0)), med_d_train=float(np.median(d1)), med_d_held=float(np.median(h1)),
                med_ratio=float(np.median(d1) / np.median(h1)), nn_kl=float(np.sum(pg * np.log(pg / ph))),
                n_gen=len(G), n_held=len(H), n_train=len(A))


def mc_dsm(pm, W, xi) -> float:
    """Mean over the twelve levels of the per-entry DSM loss with fixed noise (e109.net_dsm)."""
    return e109.net_dsm(pm, W, xi)


def _rows_to(W, M, tag):
    """W tiled (n < M) or subsampled (n >= M) to M rows."""
    if len(W) < M:
        return np.resize(np.arange(len(W)), M)
    return rng_for(tag).permutation(len(W))[:M]


def _noise(tag, shape):
    rng = rng_for(tag)
    return {t: rng.standard_normal(shape) for t in T_SCHEDULE}


# ============================================================================================ data

def data_of(cfg, ds, seed, n) -> dict:
    M = int(cfg["n_eval"])
    if ds == "laplace":
        c93 = dict(cfg["e93"])
        data = e93.make_data(c93, "laplace", 32, seed, n)
        prior = LaplaceAR1(FROZEN.rho)
        rt, rh = rng_for("e117-test", seed), rng_for("e117-heldout", seed)
        Wte = np.stack([prior.sample(rt, 32) for _ in range(M)])
        H = np.stack([prior.sample(rh, 32) for _ in range(int(cfg["n_held"]))])
        A = data["A"]
        out = dict(c93=c93, data=data, A=A, H=H, sig=None)
    else:
        c98 = dict(cfg["hairpin"])
        data = e98.load(c98)
        A = e98.train_set(c98, data, seed, n)
        blocks = e98.blocks(data["test"])
        Wte = blocks[np.resize(np.arange(len(blocks)), M)]
        out = dict(c98=c98, data=data, A=A, H=blocks, sig=float(data["sigma"]),
                   val=e98.scored(c98, data, "val", seed), test=e98.scored(c98, data, "test", seed))
    Wtr = A[_rows_to(A, M, f"e117-train-rows-{ds}-{seed}-{n}")]
    out.update(Wtr=Wtr, xi_tr=_noise(f"e117-train-noise-{ds}-{seed}-{n}", Wtr.shape), Wte=Wte,
               xi_te=_noise(f"e117-test-noise-{ds}-{seed}", Wte.shape))
    return out


# ============================================================================================ arms

def train_net(cfg, ds, D, seed, n, arch):
    """Saved states at every checkpoint: laplace E93's arm_net (its tags), hairpin E98's recipe (construction seeded)."""
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg["torch_threads"]))
    ck = tuple(int(c) for c in cfg["net_ladder"][ds])
    if ds == "laplace":
        conf, c93, tag = e93.NETS[arch], D["c93"], D["data"]["tag"]
        torch.manual_seed(int(rng_for("e93-net-init", arch, tag, seed, n).integers(0, 2**31 - 1)))
        model = nt.build(arch, 32, **conf["hp"])
        tcfg = nt.TrainConfig(steps=max(ck), batch_size=c93["batch_size"], lr=conf["lr"], grad_clip=c93["grad_clip"],
                              parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE,
                              seed=int(rng_for("e93-net-train", arch, tag, seed, n).integers(0, 2**31 - 1)),
                              hutchinson=(arch != "window"))
    else:
        hp, lr = e98.NET_HP[arch]
        c98 = D["c98"]
        torch.manual_seed(int(rng_for("e117-net-init", "hairpin", seed, n, arch).integers(0, 2**31 - 1)))
        model = nt.build(arch, 32, **hp)
        tcfg = nt.TrainConfig(steps=max(ck), batch_size=int(c98["batch_size"]), lr=lr, grad_clip=c98["grad_clip"],
                              parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE, device="cpu",
                              seed=int(rng_for("e98-net-seed", seed, n, arch).integers(0, 2**31 - 1)))
    saved = nt.train(model, D["A"], tcfg)

    def pm_at(step):
        return nt.Denoiser(nt.load_checkpoint(model, saved[step]), "eps").posterior_mean
    return {s: (lambda s=s: pm_at(s)) for s in sorted(saved)}, int(cfg["source_net_top"])


def fit_kernel(cfg, ds, D, seed, n):
    """{iteration: (pm for scoring, pm for sampling)} along the EM ladder: laplace E93's kernel_em, hairpin E98's energy."""
    if ds == "laplace":
        data, c93 = D["data"], D["c93"]
        grid, w = data["grid"], data["w"]
        groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, 32)]
        ck = set(int(c) for c in cfg["em_ladder"])
        k0 = e93._energy_init(c93, data["tag"], seed, n, "em")
        _, trace, saved = fit_em(k0, grid, w, groups, n_iters=max(ck), tol=FROZEN.em_loglik_tol, checkpoints=ck,
                                 log_mu=data["em_mu"])

        def pms(kern):
            mu = e109.stationary_log_density(kern, grid, w)
            return e93._kernel_mean(data, kern), e109.grid_pm(grid, w, kern.log_transition_matrix(grid), mu)
        return {it: (lambda k=k: pms(k)) for it, k in sorted(saved.items())}, int(cfg["source_em_top"])
    c98 = D["c98"]
    grid, w = make_grid(c98["half_width"], int(c98["grid_size"]))
    S = np.full(len(D["A"]), D["sig"])
    ck = set(int(c) for c in cfg["energy_ladder"])
    _, trace, saved = fit_em(e98._kernel0(c98, "energy", seed, n), grid, w, e88.em_groups(D["A"], S),
                             n_iters=max(ck), tol=1e-12, checkpoints=ck)

    def pms(kern):
        lk = kern.log_transition_matrix(grid)
        mu = e109.stationary_log_density(kern, grid, w)
        return (lambda M: e109.measured_pm(grid, w, lk, np.full(M, D["sig"]), mu)), lk, grid, w
    return {it: (lambda k=k: pms(k)) for it, k in sorted(saved.items())}, int(cfg["source_energy_top"])


# ============================================================================================ one task

def _scores(cfg, ds, D, arm, pmx):
    """(train DSM, test DSM, validation criterion, the source's test DSM) for one checkpoint."""
    if ds == "laplace":
        pm = pmx[0] if arm == "kernel" else pmx
        val = float(e93.excess_levels(pm, D["data"]["val"])[0].mean())
        ex, bay = e93.excess_levels(pm, D["data"]["test"])
        return mc_dsm(pm, D["Wtr"], D["xi_tr"]), mc_dsm(pm, D["Wte"], D["xi_te"]), val, float(ex.mean() + bay.mean())
    if arm == "kernel":
        mk, lk, grid, w = pmx
        kd = lambda W, xi: float(np.mean(list(e88.kernel_dsm(lk, grid, w, W, np.full(len(W), D["sig"]), xi).values())))  # noqa: E731
        return kd(D["Wtr"], D["xi_tr"]), kd(D["Wte"], D["xi_te"]), kd(*D["val"]), kd(*D["test"])
    return mc_dsm(pmx, D["Wtr"], D["xi_tr"]), mc_dsm(pmx, D["Wte"], D["xi_te"]), mc_dsm(pmx, *D["val"]), mc_dsm(pmx, *D["test"])


def sampler_pm(ds, arm, pmx):
    """M -> the posterior mean the sampler uses for M windows (kernels: with the stationary law at the ends)."""
    if arm != "kernel":
        return lambda M: pmx
    return (lambda M: pmx[1]) if ds == "laplace" else pmx[0]


def _task(args):
    cfg, ds, n, seed, arm = args
    t0 = time.time()
    base = dict(dataset=ds, n=n, seed=seed, arm=arm)
    D = data_of(cfg, ds, seed, n)
    try:
        cands, src_top = fit_kernel(cfg, ds, D, seed, n) if arm == "kernel" else train_net(cfg, ds, D, seed, n, arm)
    except FloatingPointError as e:
        return [dict(**base, kind="fit", failed=1, error=str(e))]
    fit_wall = time.time() - t0
    rows = []
    for ck, make in cands.items():
        try:
            tr, te, val, src = _scores(cfg, ds, D, arm, make())
        except FloatingPointError:
            tr = te = val = src = np.nan
        rows.append(dict(**base, kind="curve", step=ck, train_dsm=tr, test_dsm=te, gap=te - tr, rel_gap=(te - tr) / te,
                         val=val, source_test_dsm=src, failed=0))
    src_rows = [r for r in rows if r["step"] <= src_top and np.isfinite(r["val"])]
    sel = min(src_rows, key=lambda r: r["val"])["step"] if src_rows else None
    last = max(cands)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    m = int(cfg["n_gen"])
    for which, ck in (("selected", sel), ("last", last)):
        if ck is None:
            rows.append(dict(**base, kind="mem", which=which, step=ck, failed=1))
            continue
        try:                                     # reload the checkpoint: the networks share one module object
            G = e109.generate(sampler_pm(ds, arm, cands[ck]())(m), (m, 32), ladder,
                              rng_for("e117-gen", ds, seed, n, arm, which))
        except FloatingPointError as e:
            rows.append(dict(**base, kind="mem", which=which, step=ck, failed=1, error=str(e)))
            continue
        rows.append(dict(**base, kind="mem", which=which, step=ck, **mem_metrics(G, D["A"], D["H"], cfg["hist_bins"]),
                         failed=0))
    sel_row = next((r for r in rows if r["kind"] == "curve" and r["step"] == sel), {})
    rows.append(dict(**base, kind="fit", selected=sel, last=last, source_top=src_top,
                     source_test_dsm=sel_row.get("source_test_dsm", np.nan), fit_wall=fit_wall,
                     wall=time.time() - t0, failed=0))
    print(f"  [E117] {ds} n={n} s={seed} {arm:11s} selected {sel} (test {sel_row.get('test_dsm', np.nan):.4f}, "
          f"gap {sel_row.get('rel_gap', np.nan):+.3f}); last {last} gap {rows[len(cands) - 1]['rel_gap']:+.3f}; "
          + " ".join(f"{r['which']} f_mem={r.get('f_mem', np.nan):.3f} kl={r.get('nn_kl', np.nan):.3f}"
                     for r in rows if r["kind"] == "mem") + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def _tasks(cfg, ds):
    slow = {"transformer": 0, "kernel": 1, "window": 2, "mlp": 3}
    return [(cfg, ds, n, s, a) for a in sorted(cfg["arms"], key=lambda a: slow[a])
            for n in sorted(cfg["sizes"][ds], reverse=True) for s in cfg["seeds"]]


def part(cfg, out, workers, ds):
    rows = run_cells(_tasks(cfg, ds), _task, workers, out, f"{ds}.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"{ds}.csv", rows)


def main() -> None:
    parser = experiment_parser("e117_memorization_dynamics", "memorization over training time (Bonnaire et al., "
                                                              "Garnier-Brun et al.)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {ds: (f"{ds}: curves and memorization", lambda c, o, ds=ds: part(c, o, w, ds)) for ds in ("laplace", "hairpin")}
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
