#!/usr/bin/env python
"""E132 — the predeclared read (experiments/registry/E132.json): gates G1-G4, predictions P1-P5, rule R1, D1-D4.

The kernel's BP score plus a linear filter over the whole window (hybrid_linear), trained with E100's recipe.
Panel A = E100's cells (fGn H 0.6/0.7/0.8 on E83's first kernel; the hairpin; calcium), compared with E100's frozen
base, hybrid_window and hybrid_bigru rows. Panel B = fGn H 0.4-0.6, n 2048, on E129's direct kernel, arms base,
hybrid_linear, hybrid_bigru.

Written on 20 Dec 2026 BEFORE any E132 output was fetched (job 845764 was running; nothing of it had been seen).

Inputs (frozen): outputs/hpc_E132/{e132.csv, gen/}; outputs/hpc_E100/{e100.csv, gen/}; outputs/hpc_E129/e129.csv;
outputs/E132_inputs/e129_fgn_direct.csv (gate G4).

Conventions fixed here, before the data:
  * 'test' is a row's test metric: fGn E83's pooled relative risk, hairpin and calcium the mean DSM over the twelve
    levels. Panel A's base, window and BiGRU values are E100's frozen rows of the same (family, key, seed, n).
  * fGn and the hairpin are compared per seed (0-7); calcium per dataset (1-10) on seed means over seeds 0-3.
  * 'Improves' means a strictly lower test value. P1's 5% at H = 0.5: (median_base - median_hybrid) / median_base.
  * P4's 'half of the BiGRU gain': (base - linear) >= 0.5 (base - bigru) on the dataset's seed means; where the BiGRU
    gain is not positive, the dataset counts iff (base - linear) >= 0.
  * C(r) of generated sequences is the 'gen_acf' column (pooled over sequences); fGn's reference is the exact
    C(r) = (|r+1|^2H - 2 r^2H + |r-1|^2H) / 2 (C(8) = 0.209 at H = 0.8).
  * The filter column holds w[level, j] for the twelve levels in increasing t and j = -R..R (R = 31).
  * D1's exact correction (Panel B): for Gaussian data the exact noise prediction is sqrt(Delta) Q_t^-1 x with
    Q_t = alpha^2 Sigma_H + Delta I; the kernel's is sqrt(Delta) P_t^-1 x with P_t from the chain a_1 ~ N(0, 1),
    a_{k+1} = rho a_k + s eps, rho = C(1), s^2 = 1 - rho^2 (the direct fit's Gaussian target, E133). The exact
    correction's bulk row is row 16 of sqrt(Delta) (Q_t^-1 - P_t^-1), compared with the learned w on j = -15..15.
  * D3 recomputes E117's mem_metrics (f_mem, med_ratio, nn_kl) on 32-site windows of the generated sequences, against
    the training windows (rebuilt by the source drivers) and held-out windows (hairpin: E98's clean test blocks, as
    E117; fGn: E83's test windows). If the data are not available locally it prints 'not computed'.
  * A missing or FAILED cell counts AGAINST every prediction it enters.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e132.py
"""
from __future__ import annotations

import csv
import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

OUT = ROOT / "outputs" / "hpc_E132"
E100 = ROOT / "outputs" / "hpc_E100"
E129 = ROOT / "outputs" / "hpc_E129" / "e129.csv"
INPUTS = ROOT / "outputs" / "E132_inputs" / "e129_fgn_direct.csv"
SEEDS8 = tuple(range(8))
SEEDS4 = (0, 1, 2, 3)
DATASETS = tuple(range(1, 11))
A_FGN_H, A_FGN_N = (0.6, 0.7, 0.8), (512, 2048)
A_HAIR_N, A_CAL_N = (16, 256), (16, 512)
B_H, B_N, B_ARMS = (0.4, 0.45, 0.5, 0.55, 0.6), 2048, ("base", "hybrid_linear", "hybrid_bigru")
T_LEVELS = (0.05, 0.0725, 0.1053, 0.1527, 0.2216, 0.3215, 0.4665, 0.6769, 0.9821, 1.425, 2.0676, 3.0)
RADIUS = 31


def exact_acf(H: float, rmax: int) -> np.ndarray:
    r = np.arange(rmax + 1, dtype=float)
    c = 0.5 * (np.abs(r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))
    c[0] = 1.0
    return c


def parse(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) and s else np.array([])


def load():
    for p in (OUT / "e132.csv", E100 / "e100.csv", E129, INPUTS):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    d = pd.read_csv(OUT / "e132.csv", low_memory=False)
    if "failed" in d:
        d = d[d.failed.fillna(0) == 0]
    old = pd.read_csv(E100 / "e100.csv", low_memory=False)
    e129 = pd.read_csv(E129, low_memory=False)
    return d, old, e129[(e129.family == "fgn") & (e129.kind == "fit") & (e129.fit == "direct")]


def row(d, fam, key, seed, n, arm, panel=None):
    m = (d.family == fam) & np.isclose(d.key.astype(float), float(key)) & (d.seed == seed) & (d.n == n) & (d.arm == arm)
    if panel is not None:
        m &= d.panel == panel
    r = d[m]
    return r.iloc[0] if len(r) == 1 else None


def val(d, fam, key, seed, n, arm, panel=None, col="test") -> float:
    r = row(d, fam, key, seed, n, arm, panel)
    return float(r[col]) if r is not None and pd.notna(r[col]) else np.nan


def seed_mean(d, fam, key, n, arm, panel=None) -> float:
    v = [val(d, fam, key, s, n, arm, panel) for s in SEEDS4]
    return float(np.mean(v)) if all(np.isfinite(v)) else np.nan


def a_cells():
    return ([("fgn", H, s, n) for H in A_FGN_H for n in A_FGN_N for s in SEEDS8]
            + [("hairpin", 0, s, n) for n in A_HAIR_N for s in SEEDS8]
            + [("calcium", k, s, n) for k in DATASETS for n in A_CAL_N for s in SEEDS4])


def b_cells():
    return [(H, s, arm) for H in B_H for s in SEEDS8 for arm in B_ARMS]


def gen_name(panel, fam, key, seed, n, arm) -> str:
    k = f"{float(key)}" if fam == "fgn" else f"{int(key)}"
    return f"{panel}_{fam}_{k}_s{seed}_n{n}_{arm}.npy"


# ============================================================================================ gates

def gate_g1(d, old):
    worst, miss = 0.0, 0
    for fam, key, s, n in a_cells():
        a = val(d, fam, key, s, n, "hybrid_linear", "A", "test_ckpt0")
        b = val(old, fam, key, s, n, "base")
        if not (np.isfinite(a) and np.isfinite(b)):
            miss += 1
            continue
        worst = max(worst, abs(a / b - 1.0))
    return miss == 0 and worst <= 1e-6, f"{len(a_cells()) - miss}/{len(a_cells())} cells, max rel {worst:.1e}"


def gate_g2(d, e129):
    worst, miss = 0.0, 0
    for H in B_H:
        for s in SEEDS8:
            a = val(d, "fgn", H, s, B_N, "base", "B")
            r = e129[np.isclose(e129.hurst, H) & (e129.seed == s) & (e129.n == B_N)]
            if not np.isfinite(a) or len(r) != 1:
                miss += 1
                continue
            worst = max(worst, abs(a / float(r.test_risk.iloc[0]) - 1.0))
    return miss == 0 and worst <= 1e-6, f"{len(B_H) * 8 - miss}/{len(B_H) * 8} base cells, max rel {worst:.1e}"


def gate_g3(d):
    need = ([("A", f, k, s, n, "hybrid_linear") for f, k, s, n in a_cells()]
            + [("B", "fgn", H, s, B_N, arm) for H, s, arm in b_cells()])
    rows = [x for x in need if row(d, x[1], x[2], x[3], x[4], x[5], x[0]) is None]
    gens = [x for x in need if x[1] in ("fgn", "hairpin") and not (OUT / "gen" / gen_name(*x)).exists()]
    n_gen = sum(1 for x in need if x[1] in ("fgn", "hairpin"))
    return not rows and not gens, (f"{len(need) - len(rows)}/{len(need)} rows, "
                                   f"{n_gen - len(gens)}/{n_gen} generation files")


def gate_g4():
    csv.field_size_limit(sys.maxsize)
    with INPUTS.open(newline="") as fh:
        a = list(csv.DictReader(fh))
    with E129.open(newline="") as fh:
        b = [r for r in csv.DictReader(fh) if r["family"] == "fgn" and r["kind"] == "fit" and r["fit"] == "direct"]
    return a == b, f"{len(a)} copied rows, {len(b)} frozen rows"


# ============================================================================================ predictions

def p1(d):
    bad, msg = [], []
    for H in B_H:
        base = np.array([val(d, "fgn", H, s, B_N, "base", "B") for s in SEEDS8])
        lin = np.array([val(d, "fgn", H, s, B_N, "hybrid_linear", "B") for s in SEEDS8])
        if H != 0.5:
            c = int(np.sum(np.isfinite(base) & np.isfinite(lin) & (lin < base)))
            msg.append(f"H {H}: {c}/8")
            if c < 7:
                bad.append(f"H {H}")
        else:
            for arm in ("hybrid_linear", "hybrid_bigru"):
                h = np.array([val(d, "fgn", H, s, B_N, arm, "B") for s in SEEDS8])
                if not (np.isfinite(base).all() and np.isfinite(h).all()):
                    msg.append(f"H 0.5 {arm}: missing")
                    bad.append(f"H 0.5 {arm}")
                    continue
                g = (np.median(base) - np.median(h)) / np.median(base)
                msg.append(f"H 0.5 {arm}: gain {100 * g:+.1f}%")
                if g > 0.05:
                    bad.append(f"H 0.5 {arm}")
    return verdict("P1 panel B: linear below its kernel in >= 7/8 seeds at H != 0.5; at H 0.5 no hybrid gains > 5%",
                   not bad, "; ".join(msg))


def p2(d, old):
    bad, msg = [], []
    for H in (0.7, 0.8):
        lin = [val(d, "fgn", H, s, 2048, "hybrid_linear", "A") for s in SEEDS8]
        bg = [val(old, "fgn", H, s, 2048, "hybrid_bigru") for s in SEEDS8]
        if not (all(np.isfinite(lin)) and all(np.isfinite(bg))):
            bad.append(f"H {H}: missing")
            continue
        q = np.median(lin) / np.median(bg)
        msg.append(f"H {H}: linear {np.median(lin):.4f} / BiGRU {np.median(bg):.4f} = {q:.2f}")
        if q > 1.25:
            bad.append(f"H {H}")
    return verdict("P2 panel A fGn n 2048: linear risk <= 1.25 x BiGRU's at H 0.7 and 0.8 (seed medians)", not bad,
                   "; ".join(msg + bad))


def p3(d):
    c = [parse(row(d, "fgn", 0.8, s, 2048, "hybrid_linear", "A").gen_acf) if row(d, "fgn", 0.8, s, 2048,
         "hybrid_linear", "A") is not None else np.array([]) for s in SEEDS8]
    v = [x[8] if len(x) > 8 else np.nan for x in c]
    ex = exact_acf(0.8, 8)[8]
    m = float(np.median(v)) if all(np.isfinite(v)) else np.nan
    return verdict("P3 panel A fGn H 0.8 n 2048: linear's generated C(8) within 0.03 of the exact",
                   np.isfinite(m) and abs(m - ex) <= 0.03, f"seed median {m:.3f}, exact {ex:.3f}")


def half_gain(b: float, lin: float, bg: float) -> int:
    """P4's rule: 1 if the linear hybrid recovers at least half the BiGRU's gain over the kernel; where the BiGRU does
    not gain, 1 iff the linear hybrid does not lose."""
    gl, gb = b - lin, b - bg
    return int(gl >= 0.5 * gb) if gb > 0 else int(gl >= 0)


def p4(d, old):
    below, half, msg = 0, 0, []
    for k in DATASETS:
        b, lin, bg = (seed_mean(old, "calcium", k, 512, "base"), seed_mean(d, "calcium", k, 512, "hybrid_linear", "A"),
                      seed_mean(old, "calcium", k, 512, "hybrid_bigru"))
        if not all(np.isfinite([b, lin, bg])):
            msg.append(f"k{k} missing")
            continue
        below += int(lin < b)
        gl, gb = b - lin, b - bg
        half += half_gain(b, lin, bg)
        msg.append(f"k{k} {gl / gb:+.2f}" if gb > 0 else f"k{k} (BiGRU gain <= 0)")
    return verdict("P4 calcium n 512: linear below its kernel in >= 8/10 and >= half the BiGRU gain in >= 5/10",
                   below >= 8 and half >= 5, f"below {below}/10, half-gain {half}/10; linear/BiGRU gain " + " ".join(msg))


def p5(d, old):
    worst, big, miss = 0.0, 0, 0
    for n in A_HAIR_N:
        for s in SEEDS8:
            a, b = val(d, "hairpin", 0, s, n, "hybrid_linear", "A"), val(old, "hairpin", 0, s, n, "base")
            if not (np.isfinite(a) and np.isfinite(b)):
                miss += 1
                continue
            r = abs(a / b - 1.0)
            worst = max(worst, r)
            big += int(r >= 0.01)
    return verdict("P5 hairpin: linear changes the kernel's test DSM by < 1% in every seed at n 16 and 256",
                   big == 0 and miss == 0, f"max change {100 * worst:.2f}%, {big} cells at or above 1%, {miss} missing")


def r1(ok1, ok2, ok3, ok4):
    print("R1 fGn: " + ("the linear filter is the readable replacement of the network" if ok1 and ok2 and ok3
                        else "the network's gain is recorded as nonlinear (P1-P3 do not all hold)"))
    print("R1 calcium: " + ("the linear filter is the readable replacement of the network" if ok4
                            else "the network's gain is recorded as nonlinear (P4 fails)"))


# ============================================================================================ descriptive

def filters(d, panel, fam, key, n, seeds) -> np.ndarray | None:
    W = []
    for s in seeds:
        r = row(d, fam, key, s, n, "hybrid_linear", panel)
        if r is not None and isinstance(r["filter"], str):
            W.append(parse(r["filter"]).reshape(len(T_LEVELS), 2 * RADIUS + 1))
    return np.median(W, axis=0) if W else None


def exact_correction(H: float, t: float, L: int = 32, site: int = 16) -> np.ndarray:
    """Row `site` of sqrt(Delta) (Q^-1 - P^-1): w_exact[j] for j = -site..L-1-site."""
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    c = exact_acf(H, L)
    S = c[np.abs(i - j)]
    rho = c[1]
    v = np.ones(L)                                   # stationary from site 1: Var = 1 at every site
    P0 = rho ** np.abs(i - j) * v[np.minimum(i, j)]
    a2, de = np.exp(-2 * t), 1 - np.exp(-2 * t)
    Q, P = a2 * S + de * np.eye(L), a2 * P0 + de * np.eye(L)
    return np.sqrt(de) * (np.linalg.inv(Q) - np.linalg.inv(P))[site]


def d1(d):
    show = (0, 1, 2, 4, 8, 16)
    idx = (0, 5, 11)
    print("\nD1 learned filter w_j(t), seed medians (j = 0, +-1, +-2, +-4, +-8, +-16 as (j+, j-)); levels t = "
          + ", ".join(f"{T_LEVELS[i]}" for i in idx))
    for panel, key, n in [("B", H, B_N) for H in B_H] + [("A", H, 2048) for H in A_FGN_H]:
        W = filters(d, panel, "fgn", key, n, SEEDS8)
        if W is None:
            print(f"   {panel} fGn H {key}: no filters")
            continue
        for li in idx:
            w = W[li]
            cells = " ".join(f"{w[RADIUS + j]:+.3f}" if j == 0 else f"({w[RADIUS + j]:+.3f},{w[RADIUS - j]:+.3f})"
                             for j in show)
            line = f"   {panel} H {key} t {T_LEVELS[li]:<6} sum {w.sum():+.3f} | {cells}"
            if panel == "B":
                ex = exact_correction(key, T_LEVELS[li])
                js = np.arange(-15, 16)
                le, xe = w[RADIUS + js], ex[16 + js]
                corr = float(np.corrcoef(le, xe)[0, 1]) if np.std(le) > 0 and np.std(xe) > 0 else np.nan
                line += f" | exact w0 {xe[15]:+.3f} w1 {xe[16]:+.3f}, corr {corr:+.2f}, |w|/|exact| " \
                        f"{np.linalg.norm(le) / max(np.linalg.norm(xe), 1e-12):.2f}"
            print(line)
    sums = {li: [] for li in idx}
    for k in DATASETS:
        W = filters(d, "A", "calcium", k, 512, SEEDS4)
        if W is not None:
            for li in idx:
                sums[li].append(W[li].sum())
    print("   calcium n 512, median over datasets of sum_j w_j: "
          + ", ".join(f"t {T_LEVELS[li]}: {np.median(v):+.3f}" if v else f"t {T_LEVELS[li]}: -" for li, v in sums.items()))


def d2(d, old):
    lags = (1, 2, 4, 8, 16)
    print("\nD2 generated C(r), seed medians, r = " + ", ".join(map(str, lags)) + " (fGn, exact first):")

    def med(df, key, n, arm, panel=None):
        v = [parse(r.gen_acf) for s in SEEDS8 if (r := row(df, "fgn", key, s, n, arm, panel)) is not None]
        v = [x[list(lags)] for x in v if len(x) > max(lags)]
        return np.median(v, axis=0) if v else None

    for H in B_H:
        print(f"   B H {H}: exact " + " ".join(f"{x:+.3f}" for x in exact_acf(H, 16)[list(lags)]))
        for arm in B_ARMS:
            m = med(d, H, B_N, arm, "B")
            print(f"        {arm:13s} " + (" ".join(f"{x:+.3f}" for x in m) if m is not None else "-"))
    for H in A_FGN_H:
        for n in A_FGN_N:
            print(f"   A H {H} n {n}: exact " + " ".join(f"{x:+.3f}" for x in exact_acf(H, 16)[list(lags)]))
            for arm, df, panel in (("base", old, None), ("hybrid_window", old, None), ("hybrid_bigru", old, None),
                                   ("hybrid_linear", d, "A")):
                m = med(df, H, n, arm, panel)
                print(f"        {arm:13s} " + (" ".join(f"{x:+.3f}" for x in m) if m is not None else "-"))


def d3():
    print("\nD3 memorization (E117's mem_metrics on 32-site windows: f_mem, med_ratio, nn_kl; seed medians):")
    try:
        sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
        import e83_fgn as e83
        import e98_hairpin as e98
        import e100_calcium_residual as e100
        import e117_memorization_dynamics as e117
        from markov_score.utils import rng_for
    except Exception as exc:                                       # noqa: BLE001
        print(f"   not computed: {exc}")
        return
    arms = (("base", E100 / "gen", "{fam}_{key}_s{s}_n{n}_base.npy"),
            ("hybrid_window", E100 / "gen", "{fam}_{key}_s{s}_n{n}_hybrid_window.npy"),
            ("hybrid_bigru", E100 / "gen", "{fam}_{key}_s{s}_n{n}_hybrid_bigru.npy"),
            ("hybrid_linear", OUT / "gen", "A_{fam}_{key}_s{s}_n{n}_hybrid_linear.npy"))
    cells = [("hairpin", 0, 16)] + [("fgn", H, 512) for H in A_FGN_H]
    try:
        c98 = dict(e98.SETTINGS, data_dir=e100.SETTINGS["hairpin_dir"])
        hp = e98.load(c98)
    except Exception as exc:                                       # noqa: BLE001
        print(f"   hairpin not computed: {exc}")
        hp = None
    for fam, key, n in cells:
        for arm, folder, pat in arms:
            out = []
            for s in SEEDS8:
                p = folder / pat.format(fam=fam, key=key, s=s, n=n)
                if not p.exists():
                    continue
                G = np.load(p).astype(float).reshape(-1, 32)
                if fam == "hairpin":
                    if hp is None:
                        continue
                    A, Hd = e98.train_set(c98, hp, s, n), e98.blocks(hp["test"])
                else:
                    A = e83.sample(key, rng_for("e83-train", key, s, n), n)
                    Hd = e83.sample(key, rng_for("e83-test", key, s), int(e83.SETTINGS["n_test"]))
                m = e117.mem_metrics(G, A, Hd, 10)
                out.append((m["f_mem"], m["med_ratio"], m["nn_kl"]))
            if out:
                f, r, k = np.median(out, axis=0)
                print(f"   {fam:7s} {key} n {n:3d} {arm:13s} f_mem {f:.3f}  med_ratio {r:.2f}  nn_kl {k:.3f}  ({len(out)} seeds)")
            else:
                print(f"   {fam:7s} {key} n {n:3d} {arm:13s} -")


def d4(d):
    print("\nD4 parameters, selected checkpoints, at-cap counts, wall (hybrid rows):")
    h = d[d.arm != "base"]
    for (panel, fam, arm), g in h.groupby(["panel", "family", "arm"]):
        print(f"   {panel} {fam:7s} {arm:13s} params {int(g.n_params.median())}, checkpoint median "
              f"{g.checkpoint.median():.0f}, at cap {int(g.at_cap.sum())}/{len(g)}, at 0 {int((g.checkpoint == 0).sum())}, "
              f"wall median {g.fit_wall.median() / 60:.0f} min")


def main() -> int:
    d, old, e129 = load()
    checks = [("G1 panel A checkpoint 0 = E100's base", gate_g1(d, old)), ("G2 panel B base = E129's direct fit",
              gate_g2(d, e129)), ("G3 coverage", gate_g3(d)), ("G4 inputs = E129's frozen rows", gate_g4())]
    for name, (ok, msg) in checks:
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    ok1, ok2, ok3 = p1(d), p2(d, old), p3(d)
    ok4 = p4(d, old)
    p5(d, old)
    r1(ok1, ok2, ok3, ok4)
    d1(d)
    d2(d, old)
    d3()
    d4(d)
    ok = all(c[1][0] for c in checks)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
