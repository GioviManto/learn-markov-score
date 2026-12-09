#!/usr/bin/env python
"""E106 — first-order chains as latent video: a synthetic 2-D latent chain with an exact oracle and three real chains.

A clip of T frames whose latent state z_k is a first-order chain is the paper's model with a vector state: BP on the
chain turns a learned one-step kernel into the score of the noised clip at any level and any clip length. E106 compares
that (grid_nd: neural energy kernel on a product grid, clean ML; and a hidden chain + white noise by marginal ML) with
what a video diffusion model would use (a DDPM U-Net over time, a transformer over the frame tokens with relative or
absolute positions), on

    synth     z' = rho R(theta) z + b (L1, L2), Laplace L, continuous 2-D states (exact oracle by fine-grid BP)
    alanine   alanine dipeptide backbone dihedrals (phi, psi) every 10 ps (MD, mdshare)
    hairpin   DNA hairpin 20R55/4T extension at 13.24 pN every 0.4 ms (optical trap, pymbar; E98's data)
    colloid   colloid phase along a periodic laser field every 0.32 s (video microscopy, Zenodo 14931759)

Parts
-----
check      G1: checksums, pool / validation / test sizes per dataset -> check.csv
oracle     synth: the oracle's test DSM at d and d_long, and G3 (oracle grid 72^2 vs 96^2) -> oracle.csv
ref        lmmse per dataset at d and d_long (seed-free) -> ref.csv
kernels    datasets x seeds x sizes x (ours, ours_noise) -> kernels.csv (G2 grid_check on the registered cell)
nets       datasets x seeds x sizes x (unet, tfm_rel, tfm_abs) -> nets.csv

PREDECLARED in experiments/registry/E106.json (G1-G4, P1-P4, D1-D5) before this file was written. The data are NOT in
git: MSD_DATA_DIR (or --set data_dir=...) holds mdshare-alanine-dipeptide/, pymbar-hairpin-20R55_4T/ and
zenodo-14931759-colloid-periodic/phase_tracks.npz (built by tools/core/prep_e106_colloid.py).
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import grid_nd as gn  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e03.T_SCHEDULE
SHA = {"alanine": "f5ad30768a7cf3451b3061cb2ecb7f7d1de8c13044534376d26a6653d4cd5717",
       "hairpin": "4db83ce25b6c9b68b4fb2df284035f4ce3d3bd4b2e6ced8c4cb992a21e2c832f",
       "colloid": "3483433160936b90bd6c7bb568182eebdc2254055274a2e7bbf5a687bcb5757d"}
FILES = {"alanine": "mdshare-alanine-dipeptide/alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
         "hairpin": "pymbar-hairpin-20R55_4T/20R55_4T.trajectories",
         "colloid": "zenodo-14931759-colloid-periodic/phase_tracks.npz"}
DIM = {"synth": 2, "alanine": 2, "hairpin": 1, "colloid": 1}
DEFAULT_DIR = os.environ.get("MSD_DATA_DIR", str(Path.home() / "msd-icml" / "data"))

SETTINGS = dict(data_dir=DEFAULT_DIR, datasets=("synth", "alanine", "hairpin", "colloid"), d=32, d_long=96,
                pool_stride=4, n_val=128, n_test=512, n_test_long=128, rep_val=1, rep_test=2,
                sizes=(4096, 1024, 256, 64, 16), seeds=tuple(range(8)), arms=("ours", "ours_noise"),
                noise_datasets=("hairpin", "colloid"), nets=("unet", "tfm_rel", "tfm_abs"),
                grid1=241, grid2=48, grid1_check=481, grid2_check=64, grid_margin=1.0, check_seed=0, check_n=256,
                check_rows=128, hidden=64, k_lr=3e-3, k_batch=256, k_batch_noise=32,
                k_ladder=(250, 500, 1000, 2000, 4000), bp_dtype="float64",
                unet_base=32, unet_lr=2e-4, unet_batch=128, unet_warmup=1000, tfm_d=32, tfm_heads=4, tfm_layers=2,
                tfm_lr=3e-3, tfm_batch=64, net_ladder=(1000, 2000, 4000, 8000, 16000, 32000), device="cpu",
                torch_threads=1, compile=False, oracle_grid=72, oracle_check_grid=96, oracle_half=5.0,
                oracle_check_rows=64, synth_rho=0.93, synth_theta=0.35, synth_b=0.25, synth_burn=200,
                synth_frames=300_000, alanine_stride=10, hairpin_step=4, colloid_stride=8)
QUICK = dict(datasets=("synth", "hairpin"), sizes=(64,), seeds=(0,), n_val=16, n_test=16, n_test_long=8, rep_test=1,
             grid1=121, grid2=24, grid1_check=161, grid2_check=32, check_n=64, check_rows=8, hidden=16,
             k_ladder=(20, 40), net_ladder=(20, 40), unet_base=16, unet_warmup=5, tfm_d=16, oracle_grid=32,
             oracle_check_grid=40, oracle_check_rows=4, synth_frames=40_000)


# ----------------------------------------------------------------------------------------------- data

_CACHE: dict = {}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _blocks(y, ftr=0.6, fva=0.1):
    n = len(y)
    a, b = int(ftr * n), int((ftr + fva) * n)
    return y[:a], y[a:b], y[b:]


def synth_mean(z, cfg):
    th, rho = float(cfg["synth_theta"]), float(cfg["synth_rho"])
    R = rho * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return z @ R.T


def load(cfg, ds: str) -> dict:
    """{train, val, test: lists of (L, D) float64 segments, sha, meta}. Real data standardised on the training block."""
    key = (ds, cfg["data_dir"], cfg["synth_frames"])
    if key in _CACHE:
        return _CACHE[key]
    root = Path(cfg["data_dir"])
    parts, sha = {"train": [], "val": [], "test": []}, ""
    if ds == "synth":
        rng = rng_for("e106-synth-chain")
        n = int(cfg["synth_frames"]) + int(cfg["synth_burn"])
        z = np.zeros((n, 2))
        L = rng.laplace(0.0, 1.0, size=(n, 2)) * float(cfg["synth_b"])
        for k in range(1, n):
            z[k] = synth_mean(z[k - 1], cfg) + L[k]
        for name, blk in zip(parts, _blocks(z[int(cfg["synth_burn"]):])):
            parts[name].append(blk)
        out = {**parts, "sha": "synthetic", "meta": {}}
    else:
        p = root / FILES[ds]
        sha = _sha(p)
        if ds == "alanine":
            zf = np.load(p, allow_pickle=False)
            for k in zf.files:
                a = zf[k][:: int(cfg["alanine_stride"])].astype(np.float64)
                phi = np.mod(a[:, 0] - 2.1, 2 * np.pi) + 2.1 - 2 * np.pi
                psi = np.mod(a[:, 1] + 1.9, 2 * np.pi) - 1.9
                for name, blk in zip(parts, _blocks(np.stack([phi, psi], 1))):
                    parts[name].append(blk)
        elif ds == "hairpin":
            X = np.loadtxt(p)
            F = np.atleast_1d(np.loadtxt(p.with_suffix(".forces")))
            col = int(np.flatnonzero(np.isclose(F, 13.24))[0])
            for name, blk in zip(parts, _blocks(X[:: int(cfg["hairpin_step"]), col][:, None])):
                parts[name].append(blk)
        elif ds == "colloid":
            zf = np.load(p, allow_pickle=False)
            phase, pid = zf["phase"].astype(np.float64), zf["pid"]
            ids = np.unique(pid)
            perm = rng_for("e106-colloid-split").permutation(ids)
            ntr, nva = int(round(0.6 * len(ids))), int(round(0.1 * len(ids)))
            which = {int(i): ("train" if r < ntr else "val" if r < ntr + nva else "test") for r, i in enumerate(perm)}
            cuts = np.flatnonzero(np.diff(pid) != 0) + 1
            for sp, seg in zip(np.split(pid, cuts), np.split(phase, cuts)):
                parts[which[int(sp[0])]].append(seg[:: int(cfg["colloid_stride"])][:, None])
        else:
            raise ValueError(ds)
        tr = np.concatenate(parts["train"])
        m, s = tr.mean(0), tr.std(0)
        parts = {k: [(seg - m) / s for seg in v] for k, v in parts.items()}
        out = {**parts, "sha": sha, "meta": {"mean": m.tolist(), "sd": s.tolist()}}
    _CACHE[key] = out
    return out


def windows(segs, L: int, stride: int) -> np.ndarray:
    w = [s[i:i + L] for s in segs for i in range(0, len(s) - L + 1, stride)]
    return np.stack(w) if w else np.zeros((0, L, segs[0].shape[1]))


def pool(cfg, ds):
    return windows(load(cfg, ds)["train"], int(cfg["d"]), int(cfg["pool_stride"]))


def train_set(cfg, ds, seed, n):
    P = pool(cfg, ds)
    return P[rng_for("e106-train", ds, seed, n).permutation(len(P))[: int(n)]]


def bundle(cfg, ds, part: str, L: int):
    """Seed-free scored windows (rows repeated per noise draw) and their noise per level."""
    segs = load(cfg, ds)["val" if part == "val" else "test"]
    W = windows(segs, L, L)
    cap = {"val": cfg["n_val"], "test": cfg["n_test"] if L == cfg["d"] else cfg["n_test_long"]}[part]
    W = W[rng_for("e106-pick", ds, part, L).permutation(len(W))[: int(cap)]]
    W = np.tile(W, (int(cfg["rep_val" if part == "val" else "rep_test"]), 1, 1))
    rng = rng_for("e106-noise", ds, part, L)
    return W, {t: rng.standard_normal(W.shape) for t in T_SCHEDULE}


def dsm(pm, W, xi) -> dict:
    """Per-entry DSM loss in noise units per level; pm(Y, t) -> posterior mean of the clean windows."""
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + math.sqrt(de) * xi[t]
        xh = (Y - al * pm(Y, t)) / math.sqrt(de)
        out[t] = float(((xi[t] - xh) ** 2).mean())
    return out


def _rows(base, per):
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    return rows


def lengths(cfg):
    return (int(cfg["d"]), int(cfg["d_long"]))


# ----------------------------------------------------------------------------------------------- grids

def kernel_grid(cfg, ds, fine=False):
    P = pool(cfg, ds)
    size = int(cfg[("grid1" if DIM[ds] == 1 else "grid2") + ("_check" if fine else "")])
    U, axes = gn.data_grid(P, size, float(cfg["grid_margin"]))
    return U, axes


def oracle_kernel(cfg, size):
    """The synth kernel on a size^2 grid over [-h, h]^2: rows exp(-|u_k - m(u_j)|_1 / b), normalised; stationary law."""
    h = float(cfg["oracle_half"])
    U, _ = gn.product_grid([-h, -h], [h, h], size)
    M = synth_mean(U, cfg)
    logk = -np.abs(U[None, :, :] - M[:, None, :]).sum(-1) / float(cfg["synth_b"])
    mx = logk.max(1, keepdims=True)
    logk = logk - (mx + np.log(np.exp(logk - mx).sum(1, keepdims=True)))
    return U, logk, gn.stationary_log_pi(logk)


def _dtype(cfg):
    import torch
    return torch.float64 if cfg["bp_dtype"] == "float64" else torch.float32


# ----------------------------------------------------------------------------------------------- cells

def _kernel_cell(args):
    cfg, ds, seed, n, arm = args
    try:
        return _kernel_cell_body(args)
    except FloatingPointError as e:
        return [dict(dataset=ds, seed=seed, n_req=n, arm=arm, L=-1, metric="failed", level=-1, value=np.nan, failed=1,
                     error=str(e))]


def _kernel_cell_body(args):
    import torch
    cfg, ds, seed, n, arm = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    A = train_set(cfg, ds, seed, n)
    U, axes = kernel_grid(cfg, ds)
    log_pi = gn.soft_marginal(A, U, axes)
    s = int(rng_for("e106-kernel-init", ds, seed, n, arm).integers(0, 2**31 - 1))
    fc = gn.FitConfig(hidden=int(cfg["hidden"]), lr=float(cfg["k_lr"]),
                      batch=int(cfg["k_batch"] if arm == "ours" else cfg["k_batch_noise"]),
                      checkpoints=tuple(int(c) for c in cfg["k_ladder"]), seed=s)
    ker, saved = gn.fit_clean(A, U, fc) if arm == "ours" else gn.fit_noise(A, U, log_pi, fc)
    dt = _dtype(cfg)

    def pm_of(logK, s2, UU=U, lp=log_pi):
        return lambda Y, t: gn.posterior_mean(Y, t, UU, logK, lp, sigma2=s2, dtype=dt)

    Wv, xi_v = bundle(cfg, ds, "val", int(cfg["d"]))
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        state, extra = saved[step]
        try:
            v = float(np.mean(list(dsm(pm_of(gn.log_matrix_of(ker, state), extra["sigma2"]), Wv, xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    state, extra = saved[best]
    logK = gn.log_matrix_of(ker, state)
    grid_check = np.nan
    if seed == int(cfg["check_seed"]) and n == int(cfg["check_n"]):
        Wt, xi_t = bundle(cfg, ds, "test", int(cfg["d"]))
        r = int(cfg["check_rows"])
        Wr, xr = Wt[:r], {t: x[:r] for t, x in xi_t.items()}
        lo = np.mean(list(dsm(pm_of(logK, extra["sigma2"]), Wr, xr).values()))
        U2, axes2 = kernel_grid(cfg, ds, fine=True)
        ker2 = gn.EnergyKernel(U2, int(cfg["hidden"]))
        ker2.load_state_dict({**state, "U": ker2.U})
        lp2 = gn.soft_marginal(A, U2, axes2)
        with torch.no_grad():
            logK2 = ker2.log_matrix().double().numpy()
        hi = np.mean(list(dsm(pm_of(logK2, extra["sigma2"], U2, lp2), Wr, xr).values()))
        grid_check = float(abs(lo - hi) / hi)
    base = dict(dataset=ds, seed=seed, n_req=n, n_train=len(A), arm=arm, checkpoint=best,
                at_cap=int(best == max(saved)), n_params=gn.n_params(ker) + (arm == "ours_noise"),
                sigma2=extra["sigma2"], grid=len(U), failed=0, grid_check=grid_check,
                val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    rows = []
    for L in lengths(cfg):
        Wt, xi_t = bundle(cfg, ds, "test", L)
        rows += _rows({**base, "L": L}, dsm(pm_of(logK, extra["sigma2"]), Wt, xi_t))
    for r in rows:
        r["wall"] = time.time() - t0
    return rows


def _build_net(cfg, ds, arm, seed, n):
    import torch
    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    ch = DIM[ds]
    s = int(rng_for("e106-net-init", ds, seed, n, arm).integers(0, 2**31 - 1))
    if arm == "unet":
        return ud.build(s, base=int(cfg["unet_base"]), ch=ch), s
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        return nt.Transformer(d=int(cfg["tfm_d"]), heads=int(cfg["tfm_heads"]), layers=int(cfg["tfm_layers"]), ch=ch,
                              pos="rel" if arm == "tfm_rel" else "abs"), s


def _net_cell(args):
    import torch
    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    cfg, ds, seed, n, arm = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    dev = nt.pick_device(cfg["device"])
    A = train_set(cfg, ds, seed, n)
    sq = (lambda Z: Z[..., 0]) if DIM[ds] == 1 else (lambda Z: Z)            # scalar states: the original networks
    model, s = _build_net(cfg, ds, arm, seed, n)
    ck = tuple(int(c) for c in cfg["net_ladder"])
    if arm == "unet":
        saved = ud.train_dsm(model, sq(A), T_SCHEDULE,
                             ud.DSMConfig(steps=max(ck), batch_size=int(cfg["unet_batch"]), lr=float(cfg["unet_lr"]),
                                          warmup=int(cfg["unet_warmup"]), checkpoints=ck, seed=s, device=dev,
                                          compile=bool(cfg["compile"])))
    else:
        saved = nt.train(model, sq(A), nt.TrainConfig(steps=max(ck), batch_size=int(cfg["tfm_batch"]),
                                                      lr=float(cfg["tfm_lr"]), checkpoints=ck, t_levels=T_SCHEDULE,
                                                      seed=s, device=dev, parameterization="eps", loss="dsm"))
    model.to(dev)

    def pm(Y, t):
        Z = ud.posterior_mean(model, sq(Y), t)
        return Z.reshape(Y.shape)

    Wv, xi_v = bundle(cfg, ds, "val", int(cfg["d"]))
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        v = float(np.mean(list(dsm(pm, Wv, xi_v).values())))
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    model.load_state_dict(saved[best])
    base = dict(dataset=ds, seed=seed, n_req=n, n_train=len(A), arm=arm, checkpoint=best, at_cap=int(best == max(ck)),
                n_params=int(sum(p.numel() for p in model.parameters())), failed=0, device=str(dev),
                val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    rows = []
    for L in lengths(cfg):
        Wt, xi_t = bundle(cfg, ds, "test", L)
        rows += _rows({**base, "L": L}, dsm(pm, Wt, xi_t))
    for r in rows:
        r["wall"] = time.time() - t0
    return rows


def lmmse_pm(cfg, ds):
    """The stationary linear yardstick: mean and block-Toeplitz covariance from the whole training block."""
    segs = load(cfg, ds)["train"]
    D = segs[0].shape[1]
    mu = np.concatenate(segs).mean(0)
    cache = {}

    def cov(L):
        if L not in cache:
            gam = []
            for k in range(L):
                num, cnt = np.zeros((D, D)), 0
                for sg in segs:
                    c = sg - mu
                    if len(c) > k:
                        num += c[: len(c) - k].T @ c[k:]
                        cnt += len(c) - k
                gam.append(num / cnt)
            C = np.zeros((L * D, L * D))
            for i in range(L):
                for j in range(L):
                    C[i * D:(i + 1) * D, j * D:(j + 1) * D] = gam[j - i] if j >= i else gam[i - j].T
            cache[L] = C
        return cache[L]

    def pm(Y, t):
        al, de = alpha_delta(t)
        L = Y.shape[1]
        C, m = cov(L), np.tile(mu, L)
        G = al * C @ np.linalg.inv(al * al * C + de * np.eye(len(C)))
        Yf = Y.reshape(len(Y), -1)
        return (m + (Yf - al * m) @ G.T).reshape(Y.shape)
    return pm


def _ref_cell(args):
    cfg, ds = args
    pm = lmmse_pm(cfg, ds)
    rows = []
    for L in lengths(cfg):
        Wt, xi_t = bundle(cfg, ds, "test", L)
        rows += _rows(dict(dataset=ds, seed=-1, n_req=-1, arm="lmmse", L=L, failed=0), dsm(pm, Wt, xi_t))
    return rows


def _oracle_cell(args):
    import torch
    cfg, = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    U, logK, lpi = oracle_kernel(cfg, int(cfg["oracle_grid"]))
    pm = lambda Y, t: gn.posterior_mean(Y, t, U, logK, lpi, dtype=_dtype(cfg))  # noqa: E731
    rows = []
    for L in lengths(cfg):
        Wt, xi_t = bundle(cfg, "synth", "test", L)
        rows += _rows(dict(dataset="synth", seed=-1, n_req=-1, arm="oracle", L=L, grid=len(U), failed=0),
                      dsm(pm, Wt, xi_t))
    Wt, xi_t = bundle(cfg, "synth", "test", int(cfg["d"]))
    r = int(cfg["oracle_check_rows"])
    Wr, xr = Wt[:r], {t: x[:r] for t, x in xi_t.items()}
    lo = np.mean(list(dsm(pm, Wr, xr).values()))
    U2, logK2, lpi2 = oracle_kernel(cfg, int(cfg["oracle_check_grid"]))
    hi = np.mean(list(dsm(lambda Y, t: gn.posterior_mean(Y, t, U2, logK2, lpi2, dtype=_dtype(cfg)), Wr, xr).values()))
    rows.append(dict(dataset="synth", seed=-1, n_req=-1, arm="oracle_gate", L=int(cfg["d"]), metric="G3", level=-1,
                     value=float(abs(lo - hi) / hi), dsm_coarse=float(lo), dsm_fine=float(hi), failed=0))
    for row in rows:
        row["wall"] = time.time() - t0
    return rows


# ----------------------------------------------------------------------------------------------- parts

def part_check(cfg, out, workers=1):
    rows = []
    for ds in cfg["datasets"]:
        data = load(cfg, ds)
        Wv, _ = bundle(cfg, ds, "val", int(cfg["d"]))
        Wt, _ = bundle(cfg, ds, "test", int(cfg["d"]))
        Wl, _ = bundle(cfg, ds, "test", int(cfg["d_long"]))
        ok = int(ds == "synth" or data["sha"] == SHA[ds])
        rows.append(dict(gate="G1", dataset=ds, sha256=data["sha"], sha_ok=ok, pool=len(pool(cfg, ds)),
                         n_val_rows=len(Wv), n_test_rows=len(Wt), n_test_long_rows=len(Wl),
                         train_points=int(sum(len(s) for s in data["train"])), segments=len(data["train"]),
                         **{f"meta_{k}": str(v) for k, v in data["meta"].items()}))
        print(rows[-1], flush=True)
    write_csv(Path(out) / "check.csv", rows)


def part_oracle(cfg, out, workers):
    if "synth" not in cfg["datasets"]:
        return
    write_csv(Path(out) / "oracle.csv", run_cells([(cfg,)], _oracle_cell, 1, out, "oracle.csv", key=lambda c: "oracle"))


def part_ref(cfg, out, workers):
    cells = [(cfg, ds) for ds in cfg["datasets"]]
    write_csv(Path(out) / "ref.csv", run_cells(cells, _ref_cell, workers, out, "ref.csv", key=lambda c: c[1]))


def _sizes(cfg, ds):
    P = len(pool(cfg, ds))
    return [n for n in sorted(cfg["sizes"], reverse=True) if n <= P]


def part_kernels(cfg, out, workers):
    cells = [(cfg, ds, s, n, a) for ds in cfg["datasets"] for n in _sizes(cfg, ds) for a in cfg["arms"]
             if a == "ours" or ds in cfg["noise_datasets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kernel_cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_nets(cfg, out, workers):
    cells = [(cfg, ds, s, n, a) for ds in cfg["datasets"] for n in _sizes(cfg, ds) for a in cfg["nets"]
             for s in cfg["seeds"]]
    write_csv(Path(out) / "nets.csv", run_cells(cells, _net_cell, workers, out, "nets.csv",
                                                key=lambda c: f"{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e106_real_chains", "First-order chains as latent video: synth oracle and three real chains")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("G1 data", lambda c, o: part_check(c, o, w)),
             "oracle": ("synth oracle and G3", lambda c, o: part_oracle(c, o, w)),
             "ref": ("lmmse reference", lambda c, o: part_ref(c, o, w)),
             "kernels": ("our kernels (clean ML; hidden chain + noise)", lambda c, o: part_kernels(c, o, w)),
             "nets": ("U-Net and transformers by DSM", lambda c, o: part_nets(c, o, w))}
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
