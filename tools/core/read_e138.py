#!/usr/bin/env python
"""E138 — the predeclared read (experiments/registry/E138.json): gates G1-G4, the reproduction check, P1-P7, D1-D4.

The kernel plus a learned correction on real calcium (E100's hybrids, refitted): generation at n = 512 with E131's t6
sampler (arms base, base_kde, hybrid_bigru, hybrid_window; gate arm base_e131) and memorization at n = 16 over
training time (arms base, hybrid_bigru, bigru; E117's metrics).

Written on 21 Dec 2026 BEFORE any E138 output existed (the job had not been submitted).

Inputs (frozen): outputs/hpc_E138/{e138.csv, samples/, arrays/}; outputs/hpc_E100/e100.csv (G1, reproduction);
outputs/hpc_E131/samples/calcium_k*_s0_direct_t6.npy and e131.csv (G3, D2); outputs/hpc_E129/e129.csv (G3);
outputs/hpc_E96_nets/nets.csv (reproduction of the bigru).

Conventions fixed here, before the data:
  * C(r) is a row's 'acf' column (r = 0..64). dist(arm, dataset) = mean over seeds 0-3 of the mean over r = 1..64 of
    |C_arm(r) - C_ref(r)|, C_ref = E138's ref row of the same (dataset, seed) (= E129's, gate G3); E129's D1.
  * 'selected' and 'last' are the mem fit row's columns; last = 128,000 for the trained arms.
  * Seed medians per dataset; a missing or FAILED cell makes its dataset count AGAINST the prediction.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e138.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, verdict  # noqa: E402

DATASETS = tuple(range(1, 11))
SEEDS = (0, 1, 2, 3)
GEN_ARMS = ("base", "base_kde", "hybrid_bigru", "hybrid_window")
HYBRIDS_GEN = ("hybrid_bigru", "hybrid_window")
MEM_ARMS = ("base", "hybrid_bigru", "bigru")
LADDER = {"base": (0,), "hybrid_bigru": (0, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000),
          "bigru": (250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000)}
GEN_N, MEM_N, N_SEQ, SEQ_LEN, N_GEN = 512, 16, 64, 512, 256
LAGS = np.arange(1, 65)


def acf(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) else np.full(65, np.nan)


class Data:
    def __init__(self, outputs: Path):
        self.o = outputs
        self.out = outputs / "hpc_E138"
        need = [self.out / "e138.csv", outputs / "hpc_E100" / "e100.csv", outputs / "hpc_E129" / "e129.csv",
                outputs / "hpc_E131" / "e131.csv", outputs / "hpc_E96_nets" / "nets.csv"]
        miss = [p for p in need if not p.exists()]
        if miss:
            print("missing input: " + ", ".join(map(str, miss)))
            sys.exit(1)
        d = pd.read_csv(self.out / "e138.csv", low_memory=False)
        if "failed" not in d:
            d["failed"] = 0
        self.d = d
        self.ok = d[d.failed.fillna(0) == 0]
        self.e100 = pd.read_csv(outputs / "hpc_E100" / "e100.csv", low_memory=False)
        self.e129 = pd.read_csv(outputs / "hpc_E129" / "e129.csv", low_memory=False)
        self.e131 = pd.read_csv(outputs / "hpc_E131" / "e131.csv", low_memory=False)
        self.e96 = pd.read_csv(outputs / "hpc_E96_nets" / "nets.csv", low_memory=False)

    def gen(self, k, s, arm):
        r = self.ok[(self.ok.part == "gen") & (self.ok.kind == "run") & (self.ok.k == k) & (self.ok.seed == s)
                    & (self.ok.arm == arm)]
        return r.iloc[0] if len(r) == 1 else None

    def ref(self, k, s):
        r = self.ok[(self.ok.part == "gen") & (self.ok.kind == "ref") & (self.ok.k == k) & (self.ok.seed == s)]
        return r.iloc[0] if len(r) == 1 else None

    def mem_fit(self, k, s, arm):
        r = self.ok[(self.ok.part == "mem") & (self.ok.kind == "fit") & (self.ok.k == k) & (self.ok.seed == s)
                    & (self.ok.arm == arm)]
        return r.iloc[0] if len(r) == 1 else None

    def mem_curve(self, k, s, arm) -> pd.DataFrame:
        r = self.ok[(self.ok.part == "mem") & (self.ok.kind == "curve") & (self.ok.k == k) & (self.ok.seed == s)
                    & (self.ok.arm == arm)]
        return r.sort_values("step")

    def mem_at(self, k, s, arm, which, col):
        f = self.mem_fit(k, s, arm)
        if f is None:
            return np.nan
        c = self.mem_curve(k, s, arm)
        r = c[c.step == int(f[which])]
        return float(r[col].iloc[0]) if len(r) == 1 else np.nan

    def e100_row(self, k, s, n, arm):
        e = self.e100
        r = e[(e.family == "calcium") & (e.key == k) & (e.seed == s) & (e.n == n) & (e.arm == arm)]
        return r.iloc[0] if len(r) == 1 else None


def seed_median(vals) -> float:
    v = np.asarray(vals, float)
    return float(np.median(v)) if len(v) and np.all(np.isfinite(v)) else np.nan


# ============================================================================================ gates

def gate_g1(D: Data):
    rel, bad = [], 0
    for n in (MEM_N, GEN_N):
        for k in DATASETS:
            for s in SEEDS:
                r = D.gen(k, s, "base") if n == GEN_N else D.mem_fit(k, s, "base")
                o = D.e100_row(k, s, n, "base")
                if r is None or o is None:
                    bad += 1
                    continue
                rel.append(abs(float(r.test_dsm) / float(o.test) - 1.0))
    mx = max(rel) if rel else np.inf
    ok = bad == 0 and mx <= 1e-9
    return ok, f"{len(rel)}/80 base cells, max rel {mx:.1e}, {bad} missing"


def gate_g2(D: Data):
    rel, bad = [], 0
    cells = [(k, s, a, GEN_N) for a in HYBRIDS_GEN for k in DATASETS for s in SEEDS]
    cells += [(k, s, "hybrid_bigru", MEM_N) for k in DATASETS for s in SEEDS]
    for k, s, a, n in cells:
        h = D.gen(k, s, a) if n == GEN_N else D.mem_fit(k, s, a)
        b = D.gen(k, s, "base") if n == GEN_N else D.mem_fit(k, s, "base")
        if h is None or b is None:
            bad += 1
            continue
        rel.append(abs(float(h.test_ckpt0) / float(b.test_dsm) - 1.0))
    mx = max(rel) if rel else np.inf
    return bad == 0 and mx <= 1e-6, f"{len(rel)}/{len(cells)} hybrids, max rel {mx:.1e}, {bad} missing"


def gate_g3(D: Data):
    diffs, bad = [], 0
    for k in DATASETS:
        a = D.out / "samples" / f"calcium_k{k}_s0_base_e131_t6.npy"
        b = D.o / "hpc_E131" / "samples" / f"calcium_k{k}_s0_direct_t6.npy"
        if not a.exists() or not b.exists() or D.gen(k, 0, "base_e131") is None:
            bad += 1
            continue
        x, y = np.load(a), np.load(b)
        diffs.append(float(np.abs(x - y).max()) if x.shape == y.shape else np.inf)
    old = D.e129[(D.e129.family == "calcium") & (D.e129.kind == "ref")]
    rd, rbad = [], 0
    for k in DATASETS:
        for s in SEEDS:
            r, o = D.ref(k, s), old[(old.k == k) & (old.seed == s)]
            if r is None or len(o) != 1:
                rbad += 1
                continue
            x, y = acf(r.acf), acf(o.iloc[0].acf)
            rd.append(float(np.abs(x - y).max()) if x.shape == y.shape else np.inf)
    mx, rmx = (max(diffs) if diffs else np.inf), (max(rd) if rd else np.inf)
    ok = bad == 0 and rbad == 0 and mx < 1e-4 and rmx <= 1e-6
    return ok, f"base_e131 {len(diffs)}/10 max abs {mx:.1e}; ref rows {len(rd)}/40 max |dC| {rmx:.1e}"


def gate_g4(D: Data):
    miss = []
    for k in DATASETS:
        for s in SEEDS:
            arms = GEN_ARMS + (("base_e131",) if s == 0 else ())
            for a in arms:
                r = D.gen(k, s, a)
                f = D.out / "samples" / f"calcium_k{k}_s{s}_{a}_t6.npy"
                if r is None or int(r.n_seq) != N_SEQ or int(r.seq_len) != SEQ_LEN or not f.exists():
                    miss.append(f"gen k{k} s{s} {a}")
            if D.ref(k, s) is None:
                miss.append(f"ref k{k} s{s}")
            for a in MEM_ARMS:
                c = D.mem_curve(k, s, a)
                p = D.out / "arrays" / f"mem_k{k}_s{s}_n{MEM_N}_{a}.npz"
                good = D.mem_fit(k, s, a) is not None and p.exists()
                good = good and tuple(int(x) for x in c.step) == LADDER[a] and bool((c.n_gen == N_GEN).all())
                if good:
                    z = np.load(p)
                    good = all(f"ck{st}_d1" in z.files and len(z[f"ck{st}_d1"]) == N_GEN for st in LADDER[a])
                if not good:
                    miss.append(f"mem k{k} s{s} {a}")
    failed = int((D.d.failed.fillna(0) != 0).sum())
    need = 10 * 4 * (len(GEN_ARMS) + 1 + len(MEM_ARMS)) + 10
    return not miss and failed == 0, f"{need - len(miss)}/{need} cells, {failed} failed" + (
        f"; first missing: {', '.join(miss[:4])}" if miss else "")


def reproduction(D: Data):
    print("\nReproduction check (reported, not a gate): refits against E100 / E96 frozen rows")
    for a, n in (("hybrid_bigru", GEN_N), ("hybrid_window", GEN_N), ("hybrid_bigru", MEM_N)):
        rel, same, cnt = [], 0, 0
        for k in DATASETS:
            for s in SEEDS:
                h = D.gen(k, s, a) if n == GEN_N else D.mem_fit(k, s, a)
                o = D.e100_row(k, s, n, a)
                if h is None or o is None:
                    continue
                ck = h.checkpoint if n == GEN_N else h.selected
                cnt += 1
                same += int(int(ck) == int(o.checkpoint))
                rel.append(float(h.test_dsm) / float(o.test) - 1.0)
        if rel:
            print(f"   {a:13s} n {n:3d}: same checkpoint {same}/{cnt}; test rel diff median {np.median(rel):+.2e}, "
                  f"max |.| {np.max(np.abs(rel)):.2e}")
    e = D.e96[(D.e96.arm == "bigru") & (D.e96.n_req == MEM_N) & (D.e96.level == -1) & (D.e96.metric == "dsm")]
    rel, same, cnt = [], 0, 0
    for k in DATASETS:
        for s in SEEDS:
            h, o = D.mem_fit(k, s, "bigru"), e[(e.dataset == k) & (e.seed == s)]
            if h is None or len(o) != 1:
                continue
            cnt += 1
            same += int(int(h.selected) == int(o.iloc[0].checkpoint))
            rel.append(float(h.test_dsm) / float(o.iloc[0].value) - 1.0)
    if rel:
        print(f"   bigru         n  16: same checkpoint {same}/{cnt}; test rel diff median {np.median(rel):+.2e}, "
              f"max |.| {np.max(np.abs(rel)):.2e} (construction seeded here, not in E96)")


# ============================================================================================ predictions

def dist(D: Data, k, arm) -> float:
    v = []
    for s in SEEDS:
        r, c = D.gen(k, s, arm), D.ref(k, s)
        if r is None or c is None:
            return np.nan
        x, y = acf(r.acf), acf(c.acf)
        if len(x) <= LAGS[-1] or len(y) <= LAGS[-1]:
            return np.nan
        v.append(float(np.mean(np.abs(x[LAGS] - y[LAGS]))))
    return float(np.mean(v))


def closer(D: Data, a, b, name, need=7):
    n, per = 0, []
    for k in DATASETS:
        x, y = dist(D, k, a), dist(D, k, b)
        n += int(np.isfinite(x) and np.isfinite(y) and x < y)
        per.append(f"k{k} {x:.3f}/{y:.3f}")
    return verdict(f"{name} {a} closer than {b} to the test C(r) in >= {need}/10", n >= need,
                   f"{n}/10; " + " ".join(per))


def p3(D: Data):
    v = [D.mem_at(k, s, "hybrid_bigru", "selected", "f_mem") for k in DATASETS for s in SEEDS]
    n = sum(1 for x in v if np.isfinite(x) and x <= 0.01)
    return verdict("P3 mem n 16: hybrid_bigru f_mem <= 0.01 at the selected checkpoint in 40/40 cells", n == 40,
                   f"{n}/40; max {np.nanmax(v) if np.any(np.isfinite(v)) else np.nan:.3f}")


def per_dataset(D: Data, arm, which, col) -> dict:
    return {k: seed_median([D.mem_at(k, s, arm, which, col) for s in SEEDS]) for k in DATASETS}


def p4(D: Data):
    f = per_dataset(D, "bigru", "last", "f_mem")
    n = sum(1 for x in f.values() if np.isfinite(x) and x >= 0.10)
    return verdict("P4 mem n 16: bigru at 128,000 steps, seed-median f_mem >= 0.10 in >= 5/10", n >= 5,
                   f"{n}/10; " + " ".join(f"k{k} {x:.3f}" for k, x in f.items()))


def p5(D: Data):
    h, b = per_dataset(D, "hybrid_bigru", "last", "nn_kl"), per_dataset(D, "bigru", "last", "nn_kl")
    n = sum(1 for k in DATASETS if np.isfinite(h[k]) and np.isfinite(b[k]) and h[k] < b[k])
    return verdict("P5 mem n 16, 128,000 steps: hybrid_bigru nn_kl below bigru's in >= 7/10", n >= 7,
                   f"{n}/10; " + " ".join(f"k{k} {h[k]:.2f}/{b[k]:.2f}" for k in DATASETS))


def p6(D: Data):
    f = per_dataset(D, "hybrid_bigru", "last", "f_mem")
    n = sum(1 for x in f.values() if np.isfinite(x) and x <= 0.05)
    return verdict("P6 mem n 16, 128,000 steps: hybrid_bigru seed-median f_mem <= 0.05 in >= 8/10", n >= 8,
                   f"{n}/10; " + " ".join(f"k{k} {x:.3f}" for k, x in f.items()))


# ============================================================================================ descriptive

def d1(D: Data):
    print("\nD1 memorization over training (median over datasets of seed medians):")
    print("   arm            step     f_mem   nn_kl  med_ratio  val-train")
    for a in MEM_ARMS:
        for st in LADDER[a]:
            cols = {c: [] for c in ("f_mem", "nn_kl", "med_ratio", "gap")}
            for k in DATASETS:
                vals = {c: [] for c in cols}
                for s in SEEDS:
                    c = D.mem_curve(k, s, a)
                    r = c[c.step == st]
                    if len(r) == 1:
                        r = r.iloc[0]
                        vals["f_mem"].append(r.f_mem)
                        vals["nn_kl"].append(r.nn_kl)
                        vals["med_ratio"].append(r.med_ratio)
                        vals["gap"].append(r.val - r.train_dsm)
                for c in cols:
                    if vals[c]:
                        cols[c].append(np.median(vals[c]))
            if cols["f_mem"]:
                print(f"   {a:13s} {st:6d}  " + "  ".join(f"{np.median(cols[c]):8.4f}" for c in cols))
    same = []
    for k in DATASETS:
        for s in SEEDS:
            p, q = (D.out / "arrays" / f"mem_k{k}_s{s}_n{MEM_N}_{a}.npz" for a in ("hybrid_bigru", "base"))
            if p.exists() and q.exists():
                x, y = np.load(p), np.load(q)
                if "ck0_d1" in x.files and "ck0_d1" in y.files:
                    same.append(float(np.abs(x["ck0_d1"] - y["ck0_d1"]).max()))
    if same:
        print(f"   check: hybrid checkpoint 0 generation = base generation, max |d1 diff| {max(same):.1e} "
              f"({len(same)} cells)")


def d2(D: Data):
    show = [1, 2, 4, 8, 16, 32, 64]
    print("\nD2 generation (n 512, t6): C(r) at r = " + ", ".join(map(str, show))
          + "; var and between-sequence variance over the test windows' (medians over datasets of seed medians)")

    def med(values_of):
        """Median over datasets of the seed medians of values_of(row, ref row); None if no dataset has a value."""
        per = []
        for k in DATASETS:
            v = []
            for s in SEEDS:
                row, ref = values_of[0](k, s), D.ref(k, s)
                if row is not None and ref is not None:
                    v.append(values_of[1](row, ref))
            if v:
                per.append(np.median(np.asarray(v, float), axis=0))
        return np.median(per, axis=0) if per else None

    t = med((D.ref, lambda row, ref: acf(ref.acf)[show]))
    if t is not None:
        print("   test windows   " + " ".join(f"{x:+.3f}" for x in t))
    for a in GEN_ARMS:
        get = (lambda k, s, a=a: D.gen(k, s, a))
        c = med((get, lambda row, ref: acf(row.acf)[show]))
        q = med((get, lambda row, ref: [float(row["var"]) / float(ref["var"]),
                                        float(row["between"]) / float(ref["between"])]))
        if c is not None:
            print(f"   {a:13s}  " + " ".join(f"{x:+.3f}" for x in c)
                  + (f"   var {q[0]:.2f}  between {q[1]:.2f}" if q is not None else "")
                  + f"   dist median {np.nanmedian([dist(D, k, a) for k in DATASETS]):.3f}")
    e = D.e131[(D.e131.fit == "direct") & (D.e131.failed.fillna(0) == 0)]
    for smp in ("chain", "t6"):
        per = []
        for k in DATASETS:
            v = [acf(r.acf)[show] for _, r in e[(e.k == k) & (e.sampler == smp)].iterrows()]
            if v:
                per.append(np.median(v, axis=0))
        if per:
            print(f"   E131 direct {smp:5s} " + " ".join(f"{x:+.3f}" for x in np.median(per, axis=0)))
    a, b = [], []
    for k in DATASETS:
        r, q, c = D.gen(k, 0, "base"), D.gen(k, 0, "base_e131"), D.ref(k, 0)
        if r is not None and q is not None and c is not None:
            a.append(np.mean(np.abs(acf(r.acf)[LAGS] - acf(c.acf)[LAGS])))
            b.append(np.mean(np.abs(acf(q.acf)[LAGS] - acf(c.acf)[LAGS])))
    if a:
        print(f"   seed 0: dist base {np.median(a):.3f}, base_e131 {np.median(b):.3f} (first-site law and stream)")


def d3(D: Data):
    print("\nD3 test DSM over the kernel's (medians over datasets of seed medians) and selected checkpoints:")
    for a, n in (("hybrid_bigru", GEN_N), ("hybrid_window", GEN_N), ("hybrid_bigru", MEM_N), ("bigru", MEM_N)):
        rat, cks = [], []
        for k in DATASETS:
            v = []
            for s in SEEDS:
                h = D.gen(k, s, a) if n == GEN_N else D.mem_fit(k, s, a)
                b = D.gen(k, s, "base") if n == GEN_N else D.mem_fit(k, s, "base")
                if h is not None and b is not None:
                    v.append(float(h.test_dsm) / float(b.test_dsm))
                    cks.append(int(h.checkpoint) if n == GEN_N else int(h.selected))
            if v:
                rat.append(np.median(v))
        if rat:
            print(f"   {a:13s} n {n:3d}: ratio {np.median(rat):.3f} (range {min(rat):.3f}-{max(rat):.3f}); "
                  f"checkpoints {sorted(set(cks))}")


def d4(D: Data):
    print("\nD4 wall time per cell (median, minutes):")
    for part, kind in (("gen", "run"), ("mem", "fit")):
        r = D.ok[(D.ok.part == part) & (D.ok.kind == kind)]
        for a, g in r.groupby("arm"):
            print(f"   {part} {a:13s} {g.wall.median() / 60:7.1f}  (n = {len(g)})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    D = Data(Path(ap.parse_args(argv).outputs))
    checks = [("G1 base test DSM = E100's", gate_g1(D)), ("G2 hybrid checkpoint 0 = base", gate_g2(D)),
              ("G3 base_e131 = E131's samples; ref = E129's", gate_g3(D)), ("G4 coverage", gate_g4(D))]
    for name, (ok, msg) in checks:
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    reproduction(D)
    print()
    closer(D, "hybrid_bigru", "base", "P1")
    closer(D, "hybrid_window", "base", "P2")
    p3(D)
    p4(D)
    p5(D)
    p6(D)
    closer(D, "hybrid_bigru", "base_kde", "P7")
    d1(D)
    d2(D)
    d3(D)
    d4(D)
    ok = all(c[1][0] for c in checks)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
