#!/usr/bin/env python
"""E102 -- order-p chains: the dense grid's cost curve and a discrete-state (order-q HMM) kernel, against the exact
order-p reference.

    a_t = sum_i phi_i a_{t-i} + sigma_e v_t,   v ~ 0.5 N(-0.8, 0.36) + 0.5 N(0.8, 0.36),   roots 0.9 | 0.9, 0.6 | 0.9, 0.6, 0.3

(unit stationary variance), observed as x = alpha a + sqrt(Delta) z at the twelve levels. The reference is dense grid BP
of order p (bp_grid, pair_bp, triple_bp) with the true kernel at G = 141 (p = 1, 2) or 101 (p = 3) on [-5, 5].

Parts
-----
ref     per (p, seed): the reference on the 256 test chains (saved to refs/) -> ref.csv
arms    dense (the true kernel on coarser grids), hmm (order-q HMM fitted by EM on clean chains, q = p and p - 1),
        g1 (the reference against a 1.5x finer grid) -> arms.csv

PREDECLARED in experiments/registry/E102.json (amendment of 22 Dec 2026) before this file was written.

    python experiments/e102_order_scaling.py --quick --output-dir outputs/E102_quick --workers 2
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e62_second_order as e62  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import coupled_chain as cc  # noqa: E402
from markov_score import order_hmm as oh  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.kernel_readings import stationary_law  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.pair_bp import pair_bp_batch, stationary_pair  # noqa: E402
from markov_score.triple_bp import stationary_triple, triple_bp_batch  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e62.T_SCHEDULE
L_SITES = 32
ROOTS = {1: (0.9,), 2: (0.9, 0.6), 3: (0.9, 0.6, 0.3)}

SETTINGS = dict(
    orders=(1, 2, 3), seeds=(0, 1, 2, 3), sizes=(256, 2048), n_test=256, n_val=256, burn=200, half_width=5.0,
    ref_grid=(141, 141, 101), ladder=((31, 41, 61, 101, 141), (31, 41, 61, 101, 141), (31, 41, 61, 101)),
    g1_grid=(0, 201, 151), g1_chains=16, components=(4, 8, 16, 32), em_checkpoints=(10, 20, 50, 100, 200),
    em_max=200, pseudo=1e-3, var_floor=1e-4, threads=1,
)
QUICK = dict(seeds=(0,), sizes=(64,), n_test=6, n_val=32, ref_grid=(41, 31, 21),
             ladder=((21, 31, 41), (21, 31), (15, 21)), g1_grid=(0, 41, 25), g1_chains=3, components=(2, 4),
             em_checkpoints=(2, 4), em_max=4)


# ---------------------------------------------------------------------------------------- the chain and its kernels

def ar_coefs(p):
    phi = -np.poly(ROOTS[p])[1:]
    psi = [1.0]
    for k in range(1, 4000):
        psi.append(sum(phi[i] * psi[k - 1 - i] for i in range(min(p, k))))
    return phi, float(np.sqrt(1.0 / np.sum(np.square(psi))))


def simulate(v, p, burn):
    phi, s = ar_coefs(p)
    n, T = v.shape
    a = np.zeros((n, T))
    for t in range(p, T):
        a[:, t] = sum(phi[i] * a[:, t - 1 - i] for i in range(p)) + s * v[:, t]
    return a[:, burn:]


def draw(cfg, kind, p, seed, n, levels):
    rng = rng_for(f"e102-{kind}", p, seed)
    v = cc.draw_v(rng, (n, int(cfg["burn"]) + L_SITES))
    z = rng.standard_normal((len(T_SCHEDULE), n, L_SITES)) if levels else None
    return simulate(v, p, int(cfg["burn"])), z


def test_bundle(cfg, p, seed):
    A, z = draw(cfg, "test", p, seed, int(cfg["n_test"]), True)
    out = {}
    for i, t in enumerate(T_SCHEDULE):
        al, de = alpha_delta(t)
        out[t] = al * A + np.sqrt(de) * z[i]
    return out, A


def true_log_kernel(grid, w, p):
    """p = 1: K[out, in]; p = 2: log_k2[k, j, i] (pair_bp's newest-first order); p = 3: log_k3[i, j, k, l] (triple_bp's
    natural order), each normalised over the new value with the trapezoid weights. Built one slice at a time."""
    phi, s = ar_coefs(p)
    g = np.asarray(grid, dtype=float)
    if p == 1:
        return cc._normalise(cc._log_mix((g[:, None] - phi[0] * g[None, :]) / s), w, 0)
    if p == 2:
        e = (g[:, None, None] - phi[0] * g[None, :, None] - phi[1] * g[None, None, :]) / s
        return cc._normalise(cc._log_mix(e), w, 0)
    out = np.empty((len(g),) * 4)
    for i, gi in enumerate(g):                                                   # a_{t-3} = u_i
        e = (g[None, None, :] - phi[0] * g[None, :, None] - phi[1] * g[:, None, None] - phi[2] * gi) / s
        out[i] = cc._normalise(cc._log_mix(e), w, 2)
    return out


def dense_means(grid, w, lk, p, Xs, rows=None):
    """{t: E[a | x]} by order-p grid BP with the discretised chain's stationary initial law."""
    if p == 1:
        mu = np.log(np.maximum(stationary_law(lk, w), 1e-300))
        fn = lambda X, al, de: grid_bp_batch(grid, w, lk, X, al, de, mu)[0]          # noqa: E731
    elif p == 2:
        mu = np.log(np.maximum(stationary_pair(lk, w), 1e-300))
        fn = lambda X, al, de: pair_bp_batch(grid, w, lk, X, al, de, mu)[0]          # noqa: E731
    else:
        mu = np.log(np.maximum(stationary_triple(lk, w), 1e-300))
        fn = lambda X, al, de: triple_bp_batch(grid, w, lk, X, al, de, mu)[0]        # noqa: E731
    t0 = time.perf_counter()
    out = {t: fn(Xs[t] if rows is None else Xs[t][rows], *alpha_delta(t)) for t in T_SCHEDULE}
    return out, time.perf_counter() - t0


# ---------------------------------------------------------------------------------------- metrics and rows

def _hash(Xs) -> str:
    h = hashlib.sha256()
    for t in sorted(Xs):
        h.update(np.ascontiguousarray(Xs[t], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def _pairs(m, ref, Xs, rows=None):
    out = []
    for t in T_SCHEDULE:
        X, r = (Xs[t], ref[t]) if rows is None else (Xs[t][rows], ref[t][rows])
        out.append(e03._sq(m[t], r, X, t, slice(None)))
    return out


def _dsm(m, Xs, A):
    """Per level (sum ||s_hat - s_c||^2, sum ||s_c||^2) with s_c = -(x - alpha a) / Delta: the DSM loss against the clean
    chains, which the exact score minimises (P1's error)."""
    out = []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        s_hat, s_c = -(Xs[t] - al * m[t]) / de, -(Xs[t] - al * A) / de
        out.append((float(((s_hat - s_c) ** 2).sum()), float((s_c ** 2).sum())))
    return out


def _rows(base, arm, pairs, dsm, info):
    pooled = e03._risk(pairs)
    dsm_pooled = float(sum(a for a, _ in dsm) / sum(b for _, b in dsm)) if dsm else np.nan
    dsm = dsm or [(np.nan, np.nan)] * len(T_SCHEDULE)
    return [{**base, "arm": arm, "t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan,
             "risk_pooled": pooled, "dsm_err": de_, "dsm_den": dd, "dsm_pooled": dsm_pooled, "failed": 0, **info}
            for t, (e, r), (de_, dd) in zip(T_SCHEDULE, pairs, dsm)]


def _failed(base, arm, exc):
    print(f"  [E102] {base} {arm} FAILED: {exc}", flush=True)
    return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"{type(exc).__name__}: {exc}",
             "risk_pooled": np.nan} for t in T_SCHEDULE]


def _ref_path(cfg, p, seed) -> Path:
    return Path(cfg["_out"]) / "refs" / f"p{p}_s{seed}.npz"


def load_ref(cfg, p, seed):
    z = np.load(_ref_path(cfg, p, seed))
    return {t: z[f"m{i}"] for i, t in enumerate(T_SCHEDULE)}


def _n_sites(cfg):
    return int(cfg["n_test"]) * L_SITES * len(T_SCHEDULE)


# ---------------------------------------------------------------------------------------- cells

def _ref_cell(cfg, p, seed):
    Xs, A = test_bundle(cfg, p, seed)
    G = int(cfg["ref_grid"][p - 1])
    grid, w = make_grid(cfg["half_width"], G)
    m, wall = dense_means(grid, w, true_log_kernel(grid, w, p), p, Xs)
    path = _ref_path(cfg, p, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"m{i}": m[t] for i, t in enumerate(T_SCHEDULE)})
    base = {"part": "ref", "p": p, "seed": seed, "grid": G, "test_bundle": _hash(Xs)}
    print(f"  [E102] ref p={p} seed={seed} done ({wall:.0f} s)", flush=True)
    return _rows(base, "ref", _pairs(m, m, Xs), _dsm(m, Xs, A),
                 {"wall": wall, "wall_per_site": wall / _n_sites(cfg), "msg_floats": G ** p})


def _dense_cell(cfg, p, G, seed):
    Xs, A = test_bundle(cfg, p, seed)
    grid, w = make_grid(cfg["half_width"], G)
    m, wall = dense_means(grid, w, true_log_kernel(grid, w, p), p, Xs)
    base = {"part": "arms", "p": p, "seed": seed, "grid": G, "test_bundle": _hash(Xs)}
    print(f"  [E102] dense p={p} G={G} seed={seed} done ({wall:.0f} s)", flush=True)
    return _rows(base, "dense", _pairs(m, load_ref(cfg, p, seed), Xs), _dsm(m, Xs, A),
                 {"wall": wall, "wall_per_site": wall / _n_sites(cfg), "msg_floats": G ** p})


def _hmm_cell(cfg, p, q, C, seed, n):
    Xs, A_test = test_bundle(cfg, p, seed)
    base = {"part": "arms", "p": p, "q": q, "C": C, "seed": seed, "n_chains": n, "test_bundle": _hash(Xs)}
    try:
        A, _ = draw(cfg, "train", p, seed, max(int(s) for s in cfg["sizes"]), False)
        V, _ = draw(cfg, "val", p, seed, int(cfg["n_val"]), False)
        A = A[:n]
        m0 = oh.OrderHMM.init(A, C, q, rng_for("e102-init", p, q, C, seed, n))
        t0 = time.perf_counter()
        k, info = oh.fit_em(m0, A, V, cfg["em_checkpoints"], int(cfg["em_max"]), pseudo=float(cfg["pseudo"]),
                            var_floor=float(cfg["var_floor"]))
        fit_wall = time.perf_counter() - t0
        t0 = time.perf_counter()
        m = {t: oh.posterior_means(k, Xs[t], *alpha_delta(t)) for t in T_SCHEDULE}
        wall = time.perf_counter() - t0
        if not all(np.all(np.isfinite(v)) for v in m.values()):
            raise FloatingPointError("non-finite posterior mean")
    except (FloatingPointError, ValueError) as exc:
        return _failed(base, "hmm", exc)
    print(f"  [E102] hmm p={p} q={q} C={C} seed={seed} n={n} done ({fit_wall:.0f} s fit)", flush=True)
    info.update(fit_wall=fit_wall, wall=wall, wall_per_site=wall / _n_sites(cfg), n_params=k.n_params,
                msg_floats=C ** q)
    return _rows(base, "hmm", _pairs(m, load_ref(cfg, p, seed), Xs), _dsm(m, Xs, A_test), info)


def _g1_cell(cfg, p):
    Xs, _ = test_bundle(cfg, p, 0)
    rows = np.arange(int(cfg["g1_chains"]))
    lo, hi = int(cfg["ref_grid"][p - 1]), int(cfg["g1_grid"][p - 1])
    t0 = time.perf_counter()
    g, w = make_grid(cfg["half_width"], lo)
    m_lo, _ = dense_means(g, w, true_log_kernel(g, w, p), p, Xs, rows)
    g, w = make_grid(cfg["half_width"], hi)
    m_hi, _ = dense_means(g, w, true_log_kernel(g, w, p), p, Xs, rows)
    Xr = {t: Xs[t][rows] for t in T_SCHEDULE}
    base = {"part": "g1", "p": p, "seed": 0, "grid": lo, "grid_hi": hi, "chains": len(rows), "test_bundle": _hash(Xs)}
    print(f"  [E102] G1 p={p} done", flush=True)
    return _rows(base, "g1", _pairs(m_lo, m_hi, Xr), None, {"wall": time.perf_counter() - t0})


def _cell(args):
    kind, cfg, *rest = args
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(int(cfg["threads"]))
    with threadpool_limits(int(cfg["threads"])):
        return {"ref": _ref_cell, "dense": _dense_cell, "hmm": _hmm_cell, "g1": _g1_cell}[kind](cfg, *rest)


def _key(c):
    kind, _, *r = c
    if kind == "ref":
        return f"ref_p{r[0]}_s{r[1]}"
    if kind == "dense":
        return f"dense_p{r[0]}_G{r[1]}_s{r[2]}"
    if kind == "hmm":
        return f"hmm_p{r[0]}_q{r[1]}_C{r[2]}_s{r[3]}_n{r[4]}"
    return f"g1_p{r[0]}"


def ref_cells(cfg):
    return [("ref", cfg, p, s) for p in sorted(cfg["orders"], reverse=True) for s in cfg["seeds"]]


def arm_cells(cfg):
    """Slowest first."""
    orders = sorted(cfg["orders"], reverse=True)
    Cs, sizes = sorted(cfg["components"], reverse=True), sorted(cfg["sizes"], reverse=True)
    out = [("g1", cfg, p) for p in orders if p >= 2 and int(cfg["g1_grid"][p - 1]) > 0]
    hmm = [("hmm", cfg, p, q, C, s, n) for n in sizes for C in Cs for p in orders for q in (p, p - 1) if q >= 1
           for s in cfg["seeds"]]
    hmm.sort(key=lambda c: -(c[4] ** (c[3] + 1)) * c[6])                           # C^(q+1) n: the EM cost
    dense = [("dense", cfg, p, int(G), s) for p in orders for G in sorted(cfg["ladder"][p - 1], reverse=True)
             if int(G) != int(cfg["ref_grid"][p - 1]) for s in cfg["seeds"]]
    return out + hmm[:len(hmm) // 4] + dense + hmm[len(hmm) // 4:]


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
    parser = experiment_parser("e102_order_scaling", "order-p chains: dense grid cost curve and discrete-state kernels")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"ref": ("order-p references", lambda c, o: part_ref(c, o, w)),
             "arms": ("dense ladder, discrete-state HMMs, G1", lambda c, o: part_arms(c, o, w))}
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
