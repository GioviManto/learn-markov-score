#!/usr/bin/env python
"""E103 -- a vector state per site: product kernel, particle smoothing and the learned factorised kernel against the exact
joint-state reference, as the dimension d grows.

    a_t^c = rho a_{t-1}^c + q e_t^c,   e_t^c = lam e_t^{c-1} + sqrt(1 - lam^2) v_t^c,   v ~ 0.5 N(-0.8, 0.36) + 0.5 N(0.8, 0.36)

(markov_score.coupled_chain), observed as x = alpha a + sqrt(Delta) z per coordinate at the twelve levels. The reference
is BP over the sites with the whole vector as the state (markov_score.vector_tree_bp), the true kernel applied one
coordinate at a time.

Parts
-----
ref     per (d, lam, seed): the reference on the 256 test chains (saved to refs/) and arm prod_true (the true marginal
        kernel of each coordinate, coordinates independent) -> ref.csv
arms    prod (learned per-coordinate first-order kernels), tree (learned factorised kernel), particle (FFBSm with the
        true kernel), the gates G1 (finer and wider grid) and G2 (16384 particles) -> arms.csv; particle means -> pmeans/

PREDECLARED in experiments/registry/E103.json (amendment of 22 Dec 2026) before this file was written.

    python experiments/e103_dim_scaling.py --quick --output-dir outputs/E103_quick --workers 2
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e62_second_order as e62  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import coupled_chain as cc  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import clean_statistics  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.neural_triple_kernel import NeuralTripleEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.triple_bp import clean_quadruples  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402
from markov_score.vector_particle import smooth_means  # noqa: E402
from markov_score.vector_tree_bp import FactorisedKernel, scalar_factor_bp, vector_bp_batch  # noqa: E402

T_SCHEDULE = e62.T_SCHEDULE
L_SITES, D_MAX = 32, 4

SETTINGS = dict(
    rho=0.9, lams=(0.0, 0.2, 0.5), dims=(1, 2, 3), pf_dims=(1, 2, 3, 4), seeds=(0, 1, 2, 3), sizes=(256, 2048),
    n_test=256, n_val=256, burn=200, half_width=5.0, ref_grid=(61, 61, 31), prod_grid=61, tree_grid=31,
    g1_half_width=6.0, g1_grid=(0, 109, 55), g1_chains=64, g1_lam=0.5, pf_M=(256, 1024, 4096), pf_chains=32,
    pf_burn=100, g2_M=16384, g2_chains=16, nk1_ladder=tuple(e58.SETTINGS["ladder"]), nk3_ladder=(5, 10, 20, 40, 80, 160),
    hidden=32, lr=1e-2, inner=10, threads=1,
)
QUICK = dict(lams=(0.0, 0.5), seeds=(0,), sizes=(64,), n_test=6, n_val=32, ref_grid=(21, 15, 9), prod_grid=21,
             tree_grid=9, g1_grid=(0, 21, 13), g1_chains=3, pf_M=(64, 128), pf_chains=2, g2_M=256, g2_chains=2,
             nk1_ladder=(2, 4), nk3_ladder=(2, 4), hidden=8)


# ---------------------------------------------------------------------------------------- data

def draw(cfg, kind, seed, n, levels):
    """(v, z): the driving noise of n four-coordinate chains and, if `levels`, the observation noise of each level."""
    rng = rng_for(f"e103-{kind}", seed)
    v = cc.draw_v(rng, (n, int(cfg["burn"]) + L_SITES, D_MAX))
    z = rng.standard_normal((len(T_SCHEDULE), n, L_SITES, D_MAX)) if levels else None
    return v, z


def chains(cfg, v, d, lam):
    return cc.chain_from_v(v[..., :d], cfg["rho"], lam, int(cfg["burn"]))


def test_X(cfg, d, lam, seed):
    """{t: X (n_test, L, d)} and the clean chains."""
    v, z = draw(cfg, "test", seed, int(cfg["n_test"]), True)
    A = chains(cfg, v, d, lam)
    out = {}
    for i, t in enumerate(T_SCHEDULE):
        al, de = alpha_delta(t)
        out[t] = al * A + np.sqrt(de) * z[i, :, :, :d]
    return out, A


def _hash(Xs) -> str:
    h = hashlib.sha256()
    for t in sorted(Xs):
        h.update(np.ascontiguousarray(Xs[t], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def _pairs(means, ref, Xs, rows=None):
    """E03's per-level (sq_err, sq_ref) on the flattened (chain, site x coordinate) arrays."""
    out = []
    for t in T_SCHEDULE:
        X, m, r = Xs[t], means[t], ref[t]
        if rows is not None:
            X, r = X[rows], r[rows]
        n = len(X)
        out.append(e03._sq(m.reshape(n, -1), r.reshape(n, -1), X.reshape(n, -1), t, slice(None)))
    return out


def _rows(base, arm, pairs, info):
    pooled = e03._risk(pairs) if pairs is not None else np.nan
    if pairs is None:
        pairs = [(np.nan, np.nan)] * len(T_SCHEDULE)
    return [{**base, "arm": arm, "t": t, "sq_err": e, "sq_ref": r,
             "risk_level": float(np.sqrt(e / r)) if r and r > 0 else np.nan, "risk_pooled": pooled, "failed": 0, **info}
            for t, (e, r) in zip(T_SCHEDULE, pairs)]


def _failed(base, arm, exc):
    print(f"  [E103] {base} {arm} FAILED: {exc}", flush=True)
    return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"{type(exc).__name__}: {exc}",
             "risk_pooled": np.nan} for t in T_SCHEDULE]


def _ref_path(cfg, d, lam, seed) -> Path:
    return Path(cfg["_out"]) / "refs" / f"d{d}_lam{lam:.1f}_s{seed}.npz"


def load_ref(cfg, d, lam, seed):
    z = np.load(_ref_path(cfg, d, lam, seed))
    return {t: z[f"m{i}"] for i, t in enumerate(T_SCHEDULE)}


def _true_kernel(cfg, d, lam, size, half_width):
    grid, w = make_grid(half_width, size)
    f1, fcs = cc.true_factors(grid, w, cfg["rho"], lam, d)
    return FactorisedKernel(grid, w, f1, fcs)


def _bp_all(kernel, Xs, rows=None):
    mu = kernel.stationary()
    out = {}
    for t in T_SCHEDULE:
        X = Xs[t] if rows is None else Xs[t][rows]
        out[t] = vector_bp_batch(kernel, X, *alpha_delta(t), mu)
    return out


# ---------------------------------------------------------------------------------------- part ref

def _ref_cell(cfg, d, lam, seed):
    Xs, _ = test_X(cfg, d, lam, seed)
    G = int(cfg["ref_grid"][d - 1])
    base = {"part": "ref", "d": d, "lam": lam, "seed": seed, "test_bundle": _hash(Xs), "grid": G}
    t0 = time.perf_counter()
    ref = _bp_all(_true_kernel(cfg, d, lam, G, cfg["half_width"]), Xs)
    wall = time.perf_counter() - t0
    path = _ref_path(cfg, d, lam, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"m{i}": ref[t] for i, t in enumerate(T_SCHEDULE)})
    n = int(cfg["n_test"]) * L_SITES * len(T_SCHEDULE)
    rows = _rows(base, "ref", None, {"wall": wall, "wall_per_site": wall / n, "ops_per_site": d * G ** (d + 2)})
    grid, w = make_grid(cfg["half_width"], int(cfg["prod_grid"]))
    lks = [cc.log_marginal_kernel(grid, w, cfg["rho"], lam, c) for c in range(1, d + 1)]
    t0 = time.perf_counter()
    m = {t: scalar_factor_bp(grid, w, lks, Xs[t], *alpha_delta(t)) for t in T_SCHEDULE}
    wall = time.perf_counter() - t0
    rows += _rows({**base, "grid": int(cfg["prod_grid"])}, "prod_true", _pairs(m, ref, Xs),
                  {"wall": wall, "wall_per_site": wall / n})
    print(f"  [E103] ref d={d} lam={lam} seed={seed} done", flush=True)
    return rows


# ---------------------------------------------------------------------------------------- part arms: learned kernels

def _init_seed(*tag) -> int:
    return int(rng_for("e103-init", *tag).integers(0, 2 ** 31 - 1))


def fit_first(cfg, A_c, V_c, grid, w, tag):
    """A first-order neural energy kernel by clean ML on one coordinate's pairs; ladder checkpoint with the highest
    held-out clean log-likelihood (the binned validation pairs)."""
    st, sv = clean_statistics(grid, A_c), clean_statistics(grid, V_c)
    k = NeuralEnergyKernel.init(hidden=int(cfg["hidden"]), seed=_init_seed(*tag), half_width=cfg["half_width"],
                                lr=cfg["lr"], n_inner=int(cfg["inner"]))
    ladder = set(int(x) for x in cfg["nk1_ladder"])
    top, best = max(ladder), (-np.inf, None, None)
    for it in range(top + 1):
        if it in ladder:
            ll = float(np.sum(sv.xi * k.log_transition_matrix(grid)) / max(int(sv.n_edges), 1))
            if ll > best[0]:
                best = (ll, it, k)
        if it < top:
            k = k.m_step(st, grid)
    return best[2], {"checkpoint": best[1], "at_cap": int(best[1] == top), "val_ll": best[0]}


def _quads(A, c):
    """(a_{t-1}^{c-1}, a_t^{c-1}, a_{t-1}^c, a_t^c) rows for factor c (0-based coordinates c - 1, c)."""
    return np.stack([A[:, :-1, c - 1], A[:, 1:, c - 1], A[:, :-1, c], A[:, 1:, c]], axis=-1).reshape(-1, 4)


def fit_triple(cfg, A, V, c, grid, w, tag):
    xi, xv = clean_quadruples(grid, _quads(A, c)), clean_quadruples(grid, _quads(V, c))
    k = NeuralTripleEnergyKernel.init(hidden=int(cfg["hidden"]), seed=_init_seed(*tag), half_width=cfg["half_width"],
                                      lr=cfg["lr"], n_inner=int(cfg["inner"]))
    ladder = set(int(x) for x in cfg["nk3_ladder"])
    top, best = max(ladder), (-np.inf, None, None)
    for it in range(top + 1):
        if it in ladder:
            ll = k.q(xv, grid, w)
            if ll > best[0]:
                best = (ll, it, k)
        if it < top:
            k = k.m_step(xi, grid, w)
    return best[2], {"checkpoint": best[1], "at_cap": int(best[1] == top), "val_ll": best[0]}


def _train_val(cfg, d, lam, seed, n):
    v_tr, _ = draw(cfg, "train", seed, max(int(s) for s in cfg["sizes"]), False)
    v_va, _ = draw(cfg, "val", seed, int(cfg["n_val"]), False)
    return chains(cfg, v_tr[:n], d, lam), chains(cfg, v_va, d, lam)


def _infos(infos):
    return {k: ";".join(str(i[k]) for i in infos) for k in ("checkpoint", "at_cap", "val_ll")}


def _prod_cell(cfg, d, lam, seed, n):
    Xs, _ = test_X(cfg, d, lam, seed)
    base = {"part": "arms", "d": d, "lam": lam, "seed": seed, "n_chains": n, "test_bundle": _hash(Xs),
            "grid": int(cfg["prod_grid"])}
    try:
        A, V = _train_val(cfg, d, lam, seed, n)
        grid, w = make_grid(cfg["half_width"], int(cfg["prod_grid"]))
        t0 = time.perf_counter()
        fits = [fit_first(cfg, A[:, :, c], V[:, :, c], grid, w, ("k1", lam, seed, n, c)) for c in range(d)]
        fit_wall = time.perf_counter() - t0
        lks = [k.log_transition_matrix(grid) for k, _ in fits]
        t0 = time.perf_counter()
        m = {t: scalar_factor_bp(grid, w, lks, Xs[t], *alpha_delta(t)) for t in T_SCHEDULE}
        wall = time.perf_counter() - t0
    except (FloatingPointError, RuntimeError) as exc:
        return _failed(base, "prod", exc)
    n_sites = int(cfg["n_test"]) * L_SITES * len(T_SCHEDULE)
    info = {"fit_wall": fit_wall, "wall": wall, "wall_per_site": wall / n_sites, **_infos([i for _, i in fits])}
    print(f"  [E103] prod d={d} lam={lam} seed={seed} n={n} done", flush=True)
    return _rows(base, "prod", _pairs(m, load_ref(cfg, d, lam, seed), Xs), info)


def _tree_cell(cfg, d, lam, seed, n):
    Xs, _ = test_X(cfg, d, lam, seed)
    G = int(cfg["tree_grid"])
    base = {"part": "arms", "d": d, "lam": lam, "seed": seed, "n_chains": n, "test_bundle": _hash(Xs), "grid": G}
    try:
        A, V = _train_val(cfg, d, lam, seed, n)
        grid, w = make_grid(cfg["half_width"], G)
        t0 = time.perf_counter()
        k1, i1 = fit_first(cfg, A[:, :, 0], V[:, :, 0], grid, w, ("tree1", lam, seed, n))
        trip = [fit_triple(cfg, A, V, c, grid, w, ("tree", lam, seed, n, c)) for c in range(1, d)]
        fit_wall = time.perf_counter() - t0
        ker = FactorisedKernel(grid, w, k1.log_transition_matrix(grid), [k.log_k3(grid, w) for k, _ in trip])
        t0 = time.perf_counter()
        m = _bp_all(ker, Xs)
        wall = time.perf_counter() - t0
        wdir = Path(cfg["_out"]) / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        np.savez(wdir / f"tree_d{d}_lam{lam:.1f}_s{seed}_n{n}.npz", k1=k1.theta,
                 **{f"k{c + 1}": k.theta for c, (k, _) in enumerate(trip, start=1)})
    except (FloatingPointError, RuntimeError) as exc:
        return _failed(base, "tree", exc)
    n_sites = int(cfg["n_test"]) * L_SITES * len(T_SCHEDULE)
    info = {"fit_wall": fit_wall, "wall": wall, "wall_per_site": wall / n_sites, **_infos([i1] + [i for _, i in trip])}
    print(f"  [E103] tree d={d} lam={lam} seed={seed} n={n} done", flush=True)
    return _rows(base, "tree", _pairs(m, load_ref(cfg, d, lam, seed), Xs), info)


# ---------------------------------------------------------------------------------------- part arms: particles, gates

def _pf_cell(cfg, d, lam, seed, M):
    Xs, _ = test_X(cfg, d, lam, seed)
    rows_ = np.arange(int(cfg["pf_chains"]))
    base = {"part": "arms", "d": d, "lam": lam, "seed": seed, "M": M, "test_bundle": _hash(Xs), "chains": len(rows_)}
    rng = rng_for("e103-pf", d, lam, seed, M)
    t0 = time.perf_counter()
    m = {t: smooth_means(Xs[t][rows_], *alpha_delta(t), cfg["rho"], lam, M, rng, burn=int(cfg["pf_burn"]))
         for t in T_SCHEDULE}
    wall = time.perf_counter() - t0
    pdir = Path(cfg["_out"]) / "pmeans"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / f"d{d}_lam{lam:.1f}_s{seed}_M{M}.npz", **{f"m{i}": m[t] for i, t in enumerate(T_SCHEDULE)})
    pairs = _pairs(m, load_ref(cfg, d, lam, seed), Xs, rows_) if d in cfg["dims"] else None
    info = {"wall": wall, "wall_per_site": wall / (len(rows_) * L_SITES * len(T_SCHEDULE))}
    print(f"  [E103] particle d={d} lam={lam} seed={seed} M={M} done", flush=True)
    return _rows(base, "particle", pairs, info)


def _g1_cell(cfg, d):
    lam = float(cfg["g1_lam"])
    Xs, _ = test_X(cfg, d, lam, 0)
    rows_ = np.arange(int(cfg["g1_chains"]))
    lo, hi = int(cfg["ref_grid"][d - 1]), int(cfg["g1_grid"][d - 1])
    base = {"part": "g1", "d": d, "lam": lam, "seed": 0, "test_bundle": _hash(Xs), "chains": len(rows_),
            "grid": lo, "grid_hi": hi, "half_width_hi": cfg["g1_half_width"]}
    t0 = time.perf_counter()
    m_lo = _bp_all(_true_kernel(cfg, d, lam, lo, cfg["half_width"]), Xs, rows_)
    m_hi = _bp_all(_true_kernel(cfg, d, lam, hi, cfg["g1_half_width"]), Xs, rows_)
    Xr = {t: Xs[t][rows_] for t in T_SCHEDULE}
    print(f"  [E103] G1 d={d} done", flush=True)
    return _rows(base, "g1", _pairs(m_lo, m_hi, Xr), {"wall": time.perf_counter() - t0})


def _g2_cell(cfg):
    Xs, _ = test_X(cfg, 1, 0.0, 0)
    rows_ = np.arange(int(cfg["g2_chains"]))
    M = int(cfg["g2_M"])
    base = {"part": "g2", "d": 1, "lam": 0.0, "seed": 0, "M": M, "test_bundle": _hash(Xs), "chains": len(rows_)}
    rng = rng_for("e103-pf", 1, 0.0, 0, M)
    t0 = time.perf_counter()
    m = {t: smooth_means(Xs[t][rows_], *alpha_delta(t), cfg["rho"], 0.0, M, rng, burn=int(cfg["pf_burn"]))
         for t in T_SCHEDULE}
    print("  [E103] G2 done", flush=True)
    return _rows(base, "g2", _pairs(m, load_ref(cfg, 1, 0.0, 0), Xs, rows_), {"wall": time.perf_counter() - t0})


# ---------------------------------------------------------------------------------------- driver

def _cell(args):
    kind, cfg, *rest = args
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(int(cfg["threads"]))
    with threadpool_limits(int(cfg["threads"])):
        return {"ref": _ref_cell, "prod": _prod_cell, "tree": _tree_cell, "particle": _pf_cell,
                "g1": _g1_cell, "g2": _g2_cell}[kind](cfg, *rest)


def _key(c):
    kind, _, *rest = c
    if kind in ("ref", "particle"):
        d, lam, seed = rest[:3]
        return f"{kind}_d{d}_lam{lam:.1f}_s{seed}" + (f"_M{rest[3]}" if kind == "particle" else "")
    if kind in ("prod", "tree"):
        d, lam, seed, n = rest
        return f"{kind}_d{d}_lam{lam:.1f}_s{seed}_n{n}"
    return f"{kind}" + (f"_d{rest[0]}" if rest else "")


def _lams(cfg, d):
    return (0.0,) if d == 1 else tuple(float(x) for x in cfg["lams"])


def ref_cells(cfg):
    return [("ref", cfg, d, lam, s) for d in sorted(cfg["dims"], reverse=True) for lam in _lams(cfg, d)
            for s in cfg["seeds"]]


def arm_cells(cfg):
    """Slowest first, for the pool's tail."""
    dims, seeds, sizes = sorted(cfg["dims"], reverse=True), cfg["seeds"], sorted(cfg["sizes"], reverse=True)
    Ms = sorted((int(m) for m in cfg["pf_M"]), reverse=True)
    out = [("g1", cfg, d) for d in dims if d >= 2] + [("g2", cfg)]
    for M in Ms:
        for d in sorted(cfg["pf_dims"], reverse=True):
            out += [("particle", cfg, d, lam, s, M) for lam in _lams(cfg, d) for s in seeds]
        if M == Ms[0]:
            out += [("tree", cfg, d, lam, s, n) for d in dims if d >= 2 for n in sizes for lam in _lams(cfg, d)
                    for s in seeds]
    out += [("prod", cfg, d, lam, s, n) for d in dims for n in sizes for lam in _lams(cfg, d) for s in seeds]
    return out


def part_ref(cfg, out, workers):
    cfg = dict(cfg, _out=str(out))
    cs = ref_cells(cfg)
    print(f"  ref cells: {len(cs)}", flush=True)
    write_csv(Path(out) / "ref.csv", run_cells(cs, _cell, workers, out, "ref.csv", key=_key))


def part_arms(cfg, out, workers):
    cfg = dict(cfg, _out=str(out))
    cs = arm_cells(cfg)
    print(f"  arm cells: {len(cs)}", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cs, _cell, workers, out, "arms.csv", key=_key))


def main() -> None:
    parser = experiment_parser("e103_dim_scaling", "vector state per site: product, particle and factorised kernels")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"ref": ("reference and prod_true", lambda c, o: part_ref(c, o, w)),
             "arms": ("learned kernels, particles, gates", lambda c, o: part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": L_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
