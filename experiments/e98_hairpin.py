#!/usr/bin/env python
"""E98 — a real first-order chain seen through white noise: the extension of a DNA hairpin in an optical trap.

The extension of hairpin 20R55/4T at constant force (pymbar's optical-trap example, 0.1 ms) hops between a folded and an
unfolded state. A data-only screen found that at a 0.4 ms step its autocorrelations are those of a first-order chain plus
white noise, y = a + sigma z. That is E88's model of fluorescence, so E88's machinery applies unchanged:

    EM through grid BP learns the kernel K(a'|a) from the measured windows, every window at t0 = log(1 + sigma^2)/2;
    the score of the diffused measurement alpha_t y + sqrt(Delta_t) xi is BP on the hidden chain a with emission variance
    alpha_t^2 sigma^2 + Delta_t (e88.kernel_dsm), and networks are trained by DSM on the measured windows themselves.

Parts
-----
check      G1 (data checksum, force column, length, sigma) -> check.csv
ref        the lmmse reference per seed -> ref.csv
kernels    seeds x sizes x (energy, free4) -> kernels.csv (dsm per level; grid_check on the registered cell)
nets       seeds x sizes x (mlp, window, transformer, bigru) -> nets.csv

PREDECLARED in experiments/registry/E98.json (G1-G3, P1-P4, D1-D4) before this file was written. The data are NOT in git:
MSD_HAIRPIN_DIR (or --set data_dir=...) points at the folder holding 20R55_4T.trajectories and 20R55_4T.forces.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.free_mixture_kernel import FreeMixtureKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e03.T_SCHEDULE
D_SITES = 32
SHA256 = "4db83ce25b6c9b68b4fb2df284035f4ce3d3bd4b2e6ced8c4cb992a21e2c832f"
DEFAULT_DIR = os.environ.get("MSD_HAIRPIN_DIR", str(Path.home() / "msd-icml" / "data" / "pymbar-hairpin-20R55_4T"))
NET_HP = {"mlp": ({"hidden": [128, 128]}, 1e-3), "window": ({"radius": 4, "width": 64}, 1e-3),
          "transformer": ({"d": 32, "heads": 4, "layers": 2}, 3e-3), "bigru": ({"hidden": 32}, 1e-3)}   # E96's

SETTINGS = dict(data_dir=DEFAULT_DIR, force=13.24, step=4, frac_train=0.6, frac_val=0.1, stride=8, n_rep_val=8,
                n_rep_test=8, seeds=tuple(range(8)), sizes=(256, 128, 64, 32, 16), arms=("energy", "free4"),
                nets=("mlp", "window", "transformer", "bigru"), half_width=8.0, grid_size=401, check_grid=801,
                check_rows=256, check_seed=0, check_n=256, energy_hidden=16, energy_ladder=e56.LADDER, energy_lr=1e-2,
                energy_inner=10, free_components=4, free_lr=1e-2, free_inner=10, free_ladder=e56.LADDER,
                net_ladder=e88.NET_LADDER, batch_size=64, grad_clip=1.0, torch_threads=1, device="cpu",
                em_init_rho=0.9, em_init_var=0.19, sigma2_range=(0.05, 0.5), n_points=12500)
QUICK = dict(seeds=(0,), sizes=(32,), grid_size=141, check_grid=201, check_rows=32, check_n=32, energy_ladder=(2, 4),
             free_ladder=(2, 4), net_ladder=(20, 40), batch_size=16, energy_hidden=8, n_rep_val=2, n_rep_test=2)


# ----------------------------------------------------------------------------------------------- data

_CACHE: dict = {}


def clip_level(cfg) -> float:
    return float(cfg["half_width"]) - 0.5


def load(cfg) -> dict:
    """The force column at the registered step, standardised on the training block, cut into contiguous blocks."""
    key = (cfg["data_dir"], float(cfg["force"]), int(cfg["step"]), float(cfg["frac_train"]), float(cfg["frac_val"]),
           float(cfg["half_width"]))
    if key in _CACHE:
        return _CACHE[key]
    d = Path(cfg["data_dir"])
    sha = hashlib.sha256((d / "20R55_4T.trajectories").read_bytes()).hexdigest()
    X = np.loadtxt(d / "20R55_4T.trajectories")
    F = np.atleast_1d(np.loadtxt(d / "20R55_4T.forces"))
    cols = np.flatnonzero(np.isclose(F, float(cfg["force"])))
    if len(cols) != 1:
        raise ValueError(f"force {cfg['force']} matches columns {cols.tolist()}")
    y = X[:: int(cfg["step"]), int(cols[0])]
    n = len(y)
    a, b = int(cfg["frac_train"] * n), int((cfg["frac_train"] + cfg["frac_val"]) * n)
    m, s = float(y[:a].mean()), float(y[:a].std())
    z = (y - m) / s
    sigma = e88.noise_sd(z[:a])
    c = clip_level(cfg)
    out = dict(train=np.clip(z[:a], -c, c), val=np.clip(z[a:b], -c, c), test=np.clip(z[b:], -c, c), sigma=float(sigma),
               sha=sha, column=int(cols[0]), n_points=n, mean_nm=m, sd_nm=s, clipped=float(np.mean(np.abs(z) >= c)))
    _CACHE[key] = out
    return out


def train_pool(cfg, data) -> np.ndarray:
    z, st = data["train"], int(cfg["stride"])
    return np.stack([z[i: i + D_SITES] for i in range(0, len(z) - D_SITES + 1, st)])


def blocks(z: np.ndarray) -> np.ndarray:
    m = len(z) // D_SITES
    return z[: m * D_SITES].reshape(m, D_SITES)


def train_set(cfg, data, seed, n) -> np.ndarray:
    P = train_pool(cfg, data)
    return P[rng_for("e98-train", seed, n).permutation(len(P))[: int(n)]]


def scored(cfg, data, part: str, seed: int):
    """Validation or test windows (non-overlapping), each repeated n_rep times with its own noise draws per level."""
    W = np.tile(blocks(data[part]), (int(cfg[f"n_rep_{part}"]), 1))
    rng = rng_for(f"e98-{part}-noise", seed)
    return W, {t: rng.standard_normal(W.shape) for t in T_SCHEDULE}


def sig(data, W) -> np.ndarray:
    return np.full(len(W), data["sigma"])


# ------------------------------------------------------------------------------------------- cells

def _kernel0(cfg, arm, seed, n):
    rho, var = cfg["em_init_rho"], cfg["em_init_var"]
    if arm == "free4":
        return FreeMixtureKernel.init(int(cfg["free_components"]), rho=rho, var=var, lr=cfg["free_lr"],
                                      n_inner=int(cfg["free_inner"]))
    if arm == "energy":
        from markov_score.energy_kernel import NeuralEnergyKernel
        s = int(rng_for("e98-energy-init", seed, n).integers(0, 2**31 - 1))
        return NeuralEnergyKernel.init(hidden=int(cfg["energy_hidden"]), seed=s, half_width=cfg["half_width"],
                                       lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], device=cfg["device"],
                                       fresh_on_reject=True)
    raise ValueError(arm)


def _kernel_cell(args):
    """A cell whose BP loses all mass is a FAILED row; a checkpoint whose validation BP loses mass cannot be selected."""
    cfg, seed, n, arm = args
    try:
        return _kernel_cell_body(args)
    except FloatingPointError as e:
        return [dict(seed=seed, n_req=n, arm=arm, metric="failed", level=-1, value=np.nan, failed=1, error=str(e))]


def _kernel_cell_body(args):
    cfg, seed, n, arm = args
    t0 = time.time()
    data = load(cfg)
    W = train_set(cfg, data, seed, n)
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    ck = tuple(int(c) for c in cfg["energy_ladder" if arm == "energy" else "free_ladder"])
    _, trace, saved = fit_em(_kernel0(cfg, arm, seed, n), grid, w, e88.em_groups(W, sig(data, W)), n_iters=max(ck),
                             tol=1e-12, checkpoints=set(ck))
    Wv, xi_v = scored(cfg, data, "val", seed)
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(np.mean(list(e88.kernel_dsm(saved[it].log_transition_matrix(grid), grid, w, Wv, sig(data, Wv),
                                                  xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    kb = saved[best]
    log_k = kb.log_transition_matrix(grid)
    Wt, xi_t = scored(cfg, data, "test", seed)
    per = e88.kernel_dsm(log_k, grid, w, Wt, sig(data, Wt), xi_t)
    grid_check = np.nan
    if arm == "energy" and seed == int(cfg["check_seed"]) and n == int(cfg["check_n"]):
        r = int(cfg["check_rows"])
        sub = {t: xi_t[t][:r] for t in T_SCHEDULE}
        lo = np.mean(list(e88.kernel_dsm(log_k, grid, w, Wt[:r], sig(data, Wt[:r]), sub).values()))
        g2, w2 = make_grid(cfg["half_width"], int(cfg["check_grid"]))
        hi = np.mean(list(e88.kernel_dsm(kb.log_transition_matrix(g2), g2, w2, Wt[:r], sig(data, Wt[:r]), sub).values()))
        grid_check = float(abs(lo - hi) / hi)
    base = dict(seed=seed, n_req=n, n_train=len(W), arm=arm, checkpoint=best, at_cap=int(best == max(saved)),
                n_params=int(len(np.asarray(kb.theta))), wall=time.time() - t0, sigma=data["sigma"], failed=0,
                grid_check=grid_check, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())),
                theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float).ravel()),
                ll_monotone_drop=float(max(0.0, -np.min(np.diff(trace.log_evidence))) if len(trace.log_evidence) > 1 else 0.0))
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    return rows


def _dsm_net(den, W, xi):
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + np.sqrt(de) * xi[t]
        xh = (Y - al * den.posterior_mean(Y, t)) / np.sqrt(de)
        out[t] = float(((xi[t] - xh) ** 2).mean())
    return out


def _net_cell(args):
    import torch
    from markov_score import nn_torch as nt
    cfg, seed, n, arch = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    data = load(cfg)
    W = train_set(cfg, data, seed, n)
    hp, lr = NET_HP[arch]
    model = nt.build(arch, D_SITES, **hp)
    ck = tuple(int(c) for c in cfg["net_ladder"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=int(cfg["batch_size"]), lr=lr, grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE, device=cfg["device"],
                          seed=int(rng_for("e98-net-seed", seed, n, arch).integers(0, 2**31 - 1)))
    saved = nt.train(model, W, tcfg)
    Wv, xi_v = scored(cfg, data, "val", seed)
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        v = float(np.mean(list(_dsm_net(nt.Denoiser(nt.load_checkpoint(model, saved[step]), "eps"), Wv, xi_v).values())))
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    den = nt.Denoiser(nt.load_checkpoint(model, saved[best]), "eps")
    Wt, xi_t = scored(cfg, data, "test", seed)
    per = _dsm_net(den, Wt, xi_t)
    base = dict(seed=seed, n_req=n, n_train=len(W), arm=arch, checkpoint=best, at_cap=int(best == max(saved)),
                n_params=int(sum(p.numel() for p in model.parameters())), wall=time.time() - t0, failed=0,
                val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    return rows


def _ref_cell(args):
    """lmmse from the mean and covariance of the whole training pool: E[y | x] = m + a S (a^2 S + D I)^-1 (x - a m)."""
    cfg, seed = args
    data = load(cfg)
    P = train_pool(cfg, data)
    m, S = P.mean(0), np.cov(P, rowvar=False)
    Wt, xi_t = scored(cfg, data, "test", seed)
    eye = np.eye(D_SITES)
    per = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * Wt + np.sqrt(de) * xi_t[t]
        G = al * S @ np.linalg.inv(al * al * S + de * eye)
        xh = (Y - al * (m + (Y - al * m) @ G.T)) / np.sqrt(de)
        per[t] = float(((xi_t[t] - xh) ** 2).mean())
    base = dict(seed=seed, n_req=-1, n_train=len(P), arm="lmmse", failed=0)
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    return rows


# ------------------------------------------------------------------------------------------- parts

def part_check(cfg, out, workers=1):
    data = load(cfg)
    s2 = data["sigma"] ** 2
    lo, hi = cfg["sigma2_range"]
    row = dict(gate="G1", sha256=data["sha"], sha_ok=int(data["sha"] == SHA256), column=data["column"],
               n_points=data["n_points"], n_ok=int(data["n_points"] == int(cfg["n_points"])), sigma2=s2,
               sigma_ok=int(lo <= s2 <= hi), mean_nm=data["mean_nm"], sd_nm=data["sd_nm"], clipped=data["clipped"],
               pool=len(train_pool(cfg, data)), n_val=len(blocks(data["val"])), n_test=len(blocks(data["test"])))
    row["ok"] = int(row["sha_ok"] and row["n_ok"] and row["sigma_ok"])
    write_csv(Path(out) / "check.csv", [row])
    print(row)


def part_ref(cfg, out, workers):
    cells = [(cfg, s) for s in cfg["seeds"]]
    write_csv(Path(out) / "ref.csv", run_cells(cells, _ref_cell, workers, out, "ref.csv", key=lambda c: f"s{c[1]}"))


def part_kernels(cfg, out, workers):
    cells = [(cfg, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"] for s in cfg["seeds"]]
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kernel_cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def part_nets(cfg, out, workers):
    cells = [(cfg, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["nets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "nets.csv", run_cells(cells, _net_cell, workers, out, "nets.csv",
                                                key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e98_hairpin", "A real first-order chain through white noise: the DNA hairpin extension")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("G1 data", lambda c, o: part_check(c, o, w)),
             "ref": ("lmmse reference", lambda c, o: part_ref(c, o, w)),
             "kernels": ("kernels by EM through BP", lambda c, o: part_kernels(c, o, w)),
             "nets": ("networks by DSM", lambda c, o: part_nets(c, o, w))}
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
