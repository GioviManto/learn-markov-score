#!/usr/bin/env python
"""E125 — the predeclared read (experiments/registry/E125.json): gates G1-G6, predictions P1-P6, rules R1-R2, D1-D3.

Inputs (frozen): outputs/hpc_E125/{check.csv, check_g1.npz, e125.csv, samples/*.npz}; E110's
outputs/hpc_E110_hairpin/samples/hairpin_k0_s0_n256.npz (G1) and E98's outputs/hpc_E98_kern/kernels.csv (G5).

Arms: D = diffusion fit + diffusion sampler, A = direct fit + chain, P = direct + diffusion, X = diffusion fit + chain.
'D closer than A' on a statistic means a smaller absolute error to the reference in at least 7 of 8 seeds, paired by
seed; a missing or FAILED cell counts against the prediction it enters. Exit status 1 if any gate fails or an input is
missing, else 0; the predictions and rules are verdicts, printed, and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e125.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import dwell_stats as ds  # noqa: E402

SEEDS = tuple(range(8))
KNOBS = {"knob000": 0.0, "knob015": 0.15, "knob030": 0.3, "knob060": 0.6}
DATASETS = ("real", "real01", "twin") + tuple(KNOBS)
SIZES = {"real": (934, 256), "real01": (934, 256), "twin": (934, 256), **{k: (934,) for k in KNOBS}}
SEQ_LEN = {"real01": 8192}
FITS = ("direct", "diffusion")
ARMS = {"D": ("diffusion", "diffusion"), "A": ("direct", "chain"), "P": ("direct", "diffusion"),
        "X": ("diffusion", "chain")}
N_SEQ = 32
STATES = ("low", "high")


def acf(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")])


def stat(row, name, ref=None, lags=None) -> float:
    """A scalar statistic of a row; for name 'acf' the mean |C(r) - C_ref(r)| over r in lags (inclusive)."""
    if name == "acf":
        c, cr = acf(row["acf"]), acf(ref["acf"])
        r0, r1 = lags
        return float(np.mean(np.abs(c[r0:r1 + 1] - cr[r0:r1 + 1])))
    return float(row[name])


def err(row, ref, name, lags=None) -> float:
    if name == "acf":
        return stat(row, "acf", ref, lags)
    return abs(stat(row, name) - stat(ref, name))


def gens(e: pd.DataFrame, dsn: str, n: int, arm: str) -> dict:
    fit, sampler = ARMS[arm]
    g = e[(e.kind == "gen") & (e.dataset == dsn) & (e.n == n) & (e.fit == fit) & (e.sampler == sampler)]
    return {int(r.seed): r for _, r in g.iterrows() if not r.get("failed", 0)}


def closer(e, dsn, n, ref, name, lags=None, a="D", b="A") -> int:
    """Seeds where arm a has the smaller error to ref; a seed missing in either arm counts as a closer (against
    'a is not closer than b')."""
    ga, gb = gens(e, dsn, n, a), gens(e, dsn, n, b)
    k = 0
    for s in SEEDS:
        if s not in ga or s not in gb:
            k += 1
        elif err(ga[s], ref, name, lags) < err(gb[s], ref, name, lags):
            k += 1
    return k


def closer_strict(e, dsn, n, ref, name, lags=None, a="D", b="A") -> int:
    """As closer() but a missing seed does NOT count for a (for 'a is closer' claims, missing counts against)."""
    ga, gb = gens(e, dsn, n, a), gens(e, dsn, n, b)
    return sum(1 for s in SEEDS if s in ga and s in gb and err(ga[s], ref, name, lags) < err(gb[s], ref, name, lags))


def med(rows: dict, name) -> float:
    v = [float(r[name]) for r in rows.values()]
    return float(np.median(v)) if v else np.nan


# ============================================================================================ gates

def gate_g1(out: Path) -> tuple[bool, str]:
    f_new, f_old = out / "hpc_E125" / "check_g1.npz", out / "hpc_E110_hairpin" / "samples" / "hairpin_k0_s0_n256.npz"
    if not f_new.exists() or not f_old.exists():
        return False, f"G1 missing {f_new if not f_new.exists() else f_old}"
    a, b = np.load(f_new), np.load(f_old)
    msgs, ok = [], True
    for key in ("kernel_L2048", "kernel_chain_L2048"):
        if key not in a or key not in b or a[key].shape != b[key].shape:
            return False, f"G1 {key}: missing or shape mismatch"
        d = float(np.max(np.abs(a[key] - b[key])))
        ok &= d <= 1e-8
        msgs.append(f"{key} max|diff| {d:.2e}")
    return ok, "G1 E110's sequences: " + ", ".join(msgs) + (" -> ok" if ok else " -> FAIL")


def gate_g2(check: pd.DataFrame) -> tuple[bool, str]:
    r = check[check.kind == "G2"]
    if len(r) != 1:
        return False, "G2 row missing"
    r = r.iloc[0]
    ok = bool(int(r["ok"]) == 1)
    return ok, (f"G2 dwell code: low {r['low_mean']:.2f} (expected {r['low_expected']:.1f}), high {r['high_mean']:.2f} "
                f"(expected {r['high_expected']:.1f}) -> {'ok' if ok else 'FAIL'}")


def gate_g3(e: pd.DataFrame) -> tuple[bool, str]:
    missing = []
    for dsn in DATASETS:
        for n in SIZES[dsn]:
            for s in SEEDS:
                for fit in FITS:
                    f = e[(e.kind == "fit") & (e.dataset == dsn) & (e.n == n) & (e.seed == s) & (e.fit == fit)]
                    if len(f) != 1 or int(f.iloc[0].get("failed", 0) or 0):
                        missing.append(f"{dsn}/n{n}/s{s}/{fit}")
                        continue
                    for sampler in ("diffusion", "chain"):
                        g = e[(e.kind == "gen") & (e.dataset == dsn) & (e.n == n) & (e.seed == s) & (e.fit == fit)
                              & (e.sampler == sampler)]
                        if (len(g) != 1 or int(g.iloc[0]["n_seq"]) != N_SEQ
                                or int(g.iloc[0]["seq_len"]) != SEQ_LEN.get(dsn, 2048)):
                            missing.append(f"{dsn}/n{n}/s{s}/{fit}/{sampler}")
    ok = not missing
    return ok, f"G3 coverage: {len(missing)} missing or failed {missing[:5]} -> {'ok' if ok else 'FAIL'}"


def gate_g4(check: pd.DataFrame) -> tuple[bool, str]:
    p = check[check.kind == "G4_post"]
    t = check[(check.kind == "data") & (check.dataset == "twin") & (check.part == "train")]
    if len(p) != 1 or len(t) != 1:
        return False, "G4 rows missing"
    rel = abs(float(t.iloc[0]["sigma"]) / float(t.iloc[0]["sigma_gen"]) - 1)
    ok = bool(int(p.iloc[0]["ok"]) == 1 and rel <= 0.10)
    return ok, f"G4 post-processing bit for bit {int(p.iloc[0]['ok'])}, twin sigma off by {100 * rel:.1f}% -> {'ok' if ok else 'FAIL'}"


def gate_g5(e: pd.DataFrame, e98: pd.DataFrame) -> tuple[bool, str]:
    g = e[e.kind == "G5"]
    ref = e98[(e98.arm == "energy") & (e98.seed == 0) & (e98.n_req == 256) & (e98.level == -1) & (e98.metric == "dsm")]
    if len(g) != 1 or len(ref) != 1:
        return False, "G5 rows missing"
    g, ref = g.iloc[0], ref.iloc[0]
    rel = abs(float(g["test_dsm"]) / float(ref["value"]) - 1)
    ok = bool(int(g["checkpoint"]) == int(ref["checkpoint"]) and rel <= 1e-6)
    return ok, (f"G5 E98's cell refitted: checkpoint {int(g['checkpoint'])} vs {int(ref['checkpoint'])}, test DSM rel "
                f"{rel:.2e} -> {'ok' if ok else 'FAIL'}")


def gate_g6(check: pd.DataFrame) -> tuple[bool, str]:
    t = check[check.kind == "truth"].set_index("dataset")
    h = check[check.kind == "truth_hidden"].set_index("dataset")
    if "knob000" not in t.index or "knob060" not in t.index or "knob000" not in h.index:
        return False, "G6 truth rows missing"
    cv0 = [float(t.loc["knob000", f"q30_{s}_cv"]) for s in STATES]
    cv6 = [float(t.loc["knob060", f"q30_{s}_cv"]) for s in STATES]
    c = acf(h.loc["knob000", "acf"])
    ratios = c[2:10] / c[1:9]
    spread = float(ratios.max() - ratios.min())
    ok = all(0.9 <= v <= 1.1 for v in cv0) and all(v >= 1.5 for v in cv6) and spread < 0.02
    return ok, (f"G6 knob truth: CV at 0 {np.round(cv0, 3).tolist()}, at 0.6 {np.round(cv6, 3).tolist()}, hidden ratio "
                f"spread {spread:.4f} -> {'ok' if ok else 'FAIL'}")


# ============================================================================================ predictions

def ref_row(check, dsn, part):
    r = check[(check.kind.isin(["data", "truth"])) & (check.dataset == dsn) & (check.part == part)]
    return r.iloc[0] if len(r) else None


def p1(e) -> str:
    out, ok = [], True
    for n in (256, 934):
        P, A = gens(e, "real", n, "P"), gens(e, "real", n, "A")
        both = [s for s in SEEDS if s in P and s in A]
        dw = sum(1 for s in both if all(abs(float(P[s][f"q30_{st}_mean"]) / float(A[s][f"q30_{st}_mean"]) - 1) <= 0.05
                                       for st in STATES))
        vr = sum(1 for s in both if 0.005 <= 1 - float(P[s]["var"]) / float(A[s]["var"]) <= 0.02)
        ok &= dw >= 7 and vr >= 7
        out.append(f"n={n}: dwells within 5% in {dw}/8, variance 0.5-2% lower in {vr}/8")
    return f"P1 sampler: {'CONFIRMED' if ok else 'FALSIFIED'} " + "; ".join(out)


P2_STATS = (("q30_low_mean", None), ("q30_high_mean", None), ("q30_low_cv", None), ("q30_high_cv", None),
            ("acf", (1, 64)))


def p2(e, check) -> str:
    ref = ref_row(check, "real", "test")
    if ref is None:
        return "P2: test block row missing -> FALSIFIED"
    out, ok = [], True
    for n in (934, 256):
        ks = [closer(e, "real", n, ref, nm, lg) for nm, lg in P2_STATS]
        ok &= all(k < 7 for k in ks)
        out.append(f"n={n}: D closer in " + ", ".join(f"{nm if nm != 'acf' else 'C(1-64)'} {k}/8"
                                                     for (nm, _), k in zip(P2_STATS, ks)))
    return f"P2 Marc's question (real): {'CONFIRMED' if ok else 'FALSIFIED'} " + "; ".join(out)


def p3(e, check) -> str:
    truth = ref_row(check, "twin", "truth")
    if truth is None:
        return "P3: twin truth row missing -> FALSIFIED"
    A, D = gens(e, "twin", 934, "A"), gens(e, "twin", 934, "D")
    msgs, ok = [], True
    for st in STATES:
        tm = float(truth[f"q30_{st}_mean"])
        ea, ed = abs(med(A, f"q30_{st}_mean") / tm - 1), abs(med(D, f"q30_{st}_mean") / tm - 1)
        k = closer(e, "twin", 934, truth, f"q30_{st}_mean")
        ok &= ea <= 0.05 and ed <= 0.10 and k < 7
        msgs.append(f"{st}: A {100 * ea:.1f}%, D {100 * ed:.1f}% off the truth, D closer {k}/8")
    return f"P3 twin n=934: {'CONFIRMED' if ok else 'FALSIFIED'} " + "; ".join(msgs)


def survival(d: np.ndarray, T: np.ndarray) -> np.ndarray:
    d = np.asarray(d, float)
    return np.array([np.mean(d > t) for t in T]) if len(d) else np.full(len(T), np.nan)


def p4(e, check, out: Path) -> str:
    ref = ref_row(check, "real", "test")
    if ref is None:
        return "P4: test block row missing -> FALSIFIED"
    lo, hi = (float(x) for x in str(ref["thresholds"]).split(";")[0].split(","))
    ok, msgs = True, []
    rng = np.random.default_rng(0)
    for st in STATES:
        td = np.array([int(x) for x in str(ref[f"q30_{st}_dwells"]).split(";") if x != ""])
        T = np.quantile(td, [0.25, 0.5, 0.75, 0.9])
        boot = np.array([survival(td[rng.integers(0, len(td), len(td))], T) for _ in range(2000)])
        band = np.quantile(boot, [0.05, 0.95], axis=0)
        for arm in ("A", "D"):
            fit, sampler = ARMS[arm]
            curves, cvs = [], []
            for s in SEEDS:
                f = out / "hpc_E125" / "samples" / f"real_n934_s{s}_{fit}.npz"
                if not f.exists():
                    continue
                a, b = ds.pooled_dwells(np.load(f)[sampler], lo, hi)
                d = a if st == "low" else b
                curves.append(survival(d, T))
                cvs.append(np.std(d) / np.mean(d) if len(d) else np.nan)
            if len(curves) < 8:
                ok = False
                msgs.append(f"{st} {arm}: {len(curves)}/8 sample files")
                continue
            m = np.median(np.array(curves), axis=0)
            inside = bool(np.all((m >= band[0]) & (m <= band[1])))
            cv = float(np.median(cvs))
            ok &= inside and 0.8 <= cv <= 1.2
            msgs.append(f"{st} {arm}: survival inside band {inside}, CV {cv:.2f}")
    return f"P4 data vs models (real, n=934): {'CONFIRMED' if ok else 'FALSIFIED'} " + "; ".join(msgs)


def p5(e, check) -> str:
    ok, msgs = True, []
    for knob, kappa in KNOBS.items():
        truth = ref_row(check, knob, "truth")
        if truth is None:
            return f"P5: {knob} truth missing -> FALSIFIED"
        ks = [closer(e, knob, 934, truth, f"q30_{st}_{w}") for st in STATES for w in ("mean", "cv")]
        ok &= all(k < 7 for k in ks)
        line = f"{knob}: D closer (mean/cv lo, hi) {ks[0]},{ks[1]},{ks[2]},{ks[3]}/8"
        if kappa >= 0.3:
            tcv = [float(truth[f"q30_{st}_cv"]) for st in STATES]
            acv = [med(gens(e, knob, 934, "A"), f"q30_{st}_cv") for st in STATES]
            dcv = [med(gens(e, knob, 934, "D"), f"q30_{st}_cv") for st in STATES]
            ok &= all(v >= 1.3 for v in tcv) and all(v <= 1.15 for v in acv + dcv)
            line += f"; truth CV {np.round(tcv, 2).tolist()}, A {np.round(acv, 2).tolist()}, D {np.round(dcv, 2).tolist()}"
        msgs.append(line)
    return f"P5 knob: {'CONFIRMED' if ok else 'FALSIFIED'} " + "; ".join(msgs)


def p6(e, check) -> str:
    ref = ref_row(check, "real01", "test")
    if ref is None:
        return "P6: real01 test row missing -> FALSIFIED"
    ks = [closer(e, "real01", 934, ref, "acf", (4, 256))] + [closer(e, "real01", 934, ref, f"q30_{st}_mean") for st in STATES]
    cr = acf(ref["acf"])
    rise = {}
    for arm in ("A", "D"):
        g = gens(e, "real01", 934, arm)
        rise[arm] = sum(1 for s, r in g.items() if all(acf(r["acf"])[k] / acf(r["acf"])[1] < cr[k] / cr[1] for k in (2, 3)))
    ok = all(k < 7 for k in ks) and all(v >= 7 for v in rise.values())
    return (f"P6 0.1 ms n=934: {'CONFIRMED' if ok else 'FALSIFIED'} D closer C(4-256) {ks[0]}/8, dwell lo {ks[1]}/8, "
            f"hi {ks[2]}/8; decays below the data at r=2,3: A {rise['A']}/8, D {rise['D']}/8")


def rule(e, check, dsn, ref_part, control, control_part, lags, n=934) -> tuple[bool, str]:
    ref, cref = ref_row(check, dsn, ref_part), ref_row(check, control, control_part)
    if ref is None or cref is None:
        return False, f"{dsn}: reference rows missing"
    found, parts = False, []
    for nm, lg in (("q30_low_mean", None), ("q30_high_mean", None), ("acf", lags)):
        k = closer_strict(e, dsn, n, ref, nm, lg)
        kc = closer(e, control, n, cref, nm, lg)
        hit = k >= 7 and kc < 7
        found |= hit
        parts.append(f"{nm if nm != 'acf' else f'C({lg[0]}-{lg[1]})'}: D closer {k}/8 (control {kc}/8)")
    return found, f"{dsn} vs {control}: " + "; ".join(parts)


def d1(e, check) -> list[str]:
    lines = []
    for dsn in DATASETS:
        for n in SIZES[dsn]:
            parts = []
            for arm in ("A", "P", "X", "D"):
                g = gens(e, dsn, n, arm)
                if not g:
                    continue
                v = {st: np.array([float(r[f"q30_{st}_mean"]) for r in g.values()]) for st in STATES}
                cv = {st: np.array([float(r[f"q30_{st}_cv"]) for r in g.values()]) for st in STATES}
                parts.append(f"{arm} dwell lo {np.median(v['low']):.1f} [{np.quantile(v['low'], .1):.1f}, "
                             f"{np.quantile(v['low'], .9):.1f}] hi {np.median(v['high']):.1f} cv {np.median(cv['low']):.2f}/"
                             f"{np.median(cv['high']):.2f}")
            refs = []
            for part in ("test", "truth"):
                r = ref_row(check, dsn, part)
                if r is not None:
                    refs.append(f"{part} dwell lo {float(r['q30_low_mean']):.1f} hi {float(r['q30_high_mean']):.1f} cv "
                                f"{float(r['q30_low_cv']):.2f}/{float(r['q30_high_cv']):.2f}")
            lines.append(f"D1 {dsn} n={n}: " + " | ".join(parts + refs))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = ap.parse_args(argv)
    csv.field_size_limit(sys.maxsize)
    need = [args.outputs / "hpc_E125" / "e125.csv", args.outputs / "hpc_E125" / "check.csv",
            args.outputs / "hpc_E98_kern" / "kernels.csv"]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        print(f"missing inputs: {miss}")
        return 1
    e = pd.read_csv(need[0], low_memory=False)
    check = pd.read_csv(need[1], low_memory=False)
    e98 = pd.read_csv(need[2], low_memory=False)
    gates = [gate_g1(args.outputs), gate_g2(check), gate_g3(e), gate_g4(check), gate_g5(e, e98), gate_g6(check)]
    for _, msg in gates:
        print(msg)
    passed = all(ok for ok, _ in gates)
    for line in (p1(e), p2(e, check), p3(e, check), p4(e, check, args.outputs), p5(e, check), p6(e, check)):
        print(line)
    f1, m1 = rule(e, check, "real", "test", "twin", "truth", (8, 64))
    print(f"R1 (decides the framing): Marc's effect {'FOUND' if f1 else 'NOT FOUND'} -- {m1}")
    r2 = [rule(e, check, "real01", "test", "twin", "truth", (32, 256))]
    r2 += [rule(e, check, k, "truth", "knob000", "truth", (8, 64)) for k in ("knob015", "knob030", "knob060")]
    for f, m in r2:
        print(f"R2 (reported beside R1): {'found' if f else 'not found'} -- {m}")
    for line in d1(e, check):
        print(line)
    print("(gates passed: verdicts stand only if G1-G6 passed)" if passed else "GATES FAILED: verdicts do not stand")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
