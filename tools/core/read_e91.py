"""Read E91 (stalled clean neural-kernel fits of E58, rerun) against experiments/registry/E91.json.

    python tools/core/read_e91.py

Written 21 Nov 2026 after the r0 job finished and BEFORE its output was fetched or looked at. Decisions fixed here:

* STALLED (registered rule, amended threshold): final learning rate < 1e-6, or pooled test error >= 0.95 x the best
  linear denoiser's while the ideal (true-kernel) error is below half of the linear one; the linear and ideal errors
  are E58's frozen rows of the same (cell, seed, n), exactly as tools/core/e91_stalled.py applies the rule. A FAILED or
  missing rerun counts as STALLED (against).
* "Rerun" is the fresh_on_reject run with E58's initialisation (restart index 0, outputs/hpc_E91_r0), as the hypothesis
  words it ("Rerun every stalled fit with fresh_on_reject; if still stalled, restart ..."). P1 is read on those reruns.
* Restarts: a pair still STALLED after r0 gets restart 1 (outputs/hpc_E91_r1); still STALLED, restart 2
  (outputs/hpc_E91_r2); at most two (budget rule). The fit kept for the pair is the attempt with the lowest validation
  error (val_risk) among the attempts made. If a pair needs a restart that has not run, the list of such pairs is
  written to outputs/E91_list/restart<k>.csv and P2-P3 are NOT evaluated (exit code 2): they need the procedure finished.
* G1: the stalled list recomputed now from the frozen E58 rows equals outputs/E91_list/stalled.csv, and that file is
  byte-identical in the deployed commit (6a2e28a), so it was written before submission.
* P2: Laplace, E86's seeds 0-7, n = 8192: seed mean of E86's EM neural kernel / seed mean of E58's clean neural kernel
  with the kept reruns in place of the stalled fits, strictly above 2 ("above 2"). Metric as in E86: pooled error.
* P3: field T0.3_h1_L32, seeds 0-7, every n of E85: the clean neural kernel (kept reruns in place) below the
  transformer AND the BiGRU of E85 in every seed (8/8 for each n and each network). Metric as in E85: pooled error.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, csvs, one_per_fit, seed_mean, seed_values, verdict, wins  # noqa: E402

import e91_stalled  # noqa: E402

KEY = ["cell", "seed", "n_chains"]
DEPLOY_COMMIT = "6a2e28a"
LIST = ROOT / "outputs" / "E91_list" / "stalled.csv"
SEEDS = tuple(range(8))
FIELD = "T0.3_h1_L32"
FIELD_SIZES = (32, 128, 512, 2048, 8192, 32768)


def g1() -> bool:
    now = e91_stalled.stalled(e91_stalled.load())[KEY].sort_values(KEY).reset_index(drop=True)
    listed = pd.read_csv(LIST)[KEY].sort_values(KEY).reset_index(drop=True)
    same = now.equals(listed)
    rel = LIST.relative_to(ROOT).as_posix()
    shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{DEPLOY_COMMIT}:{rel}"], capture_output=True)
    deployed = shown.returncode == 0 and shown.stdout == LIST.read_bytes()
    print(f"G1 stalled list: {len(listed)} pairs; recomputed from frozen E58 = file: {same}; "
          f"identical in deployed commit {DEPLOY_COMMIT}: {deployed} -> {'pass' if same and deployed else 'FAIL'}")
    return same and deployed


def frozen_floors() -> pd.DataFrame:
    """E58's frozen linear and ideal errors per (cell, seed, n)."""
    d = e91_stalled.load()
    lin = d[d.arm == "lmmse"].set_index(KEY)["risk_pooled"].rename("lin")
    ideal = d[d.arm == "ideal"].set_index(KEY)["risk_pooled"].rename("ideal")
    return pd.concat([lin, ideal], axis=1)


def attempts(k: int) -> pd.DataFrame | None:
    """The energy_h16 fits of restart index k (None if that restart has not run), with the STALLED flag."""
    d = csvs(f"outputs/hpc_E91_r{k}/kernels.csv", required=False)
    if d is None:
        return None
    d = d[d.arm == "energy_h16"].drop_duplicates(KEY).set_index(KEY).join(frozen_floors(), how="left")
    failed = d.failed.fillna(1).astype(int) == 1
    lr_rule = d.final_lr < 1e-6
    floor_rule = (d.risk_pooled >= 0.95 * d.lin) & (d.ideal < 0.5 * d.lin)
    d["stalled"] = failed | lr_rule | floor_rule | d.risk_pooled.isna()
    d["restart"] = k
    return d.reset_index()


def kept_fits(listed: pd.DataFrame):
    """The registered procedure: r0 for every listed pair, restarts 1 and 2 while STALLED; keep the lowest val_risk."""
    tries = {k: attempts(k) for k in (0, 1, 2)}
    rows, pending = [], {}
    for pair in listed[KEY].itertuples(index=False):
        made = []
        for k in (0, 1, 2):
            t = tries[k]
            hit = None if t is None else t[(t.cell == pair.cell) & (t.seed == pair.seed) & (t.n_chains == pair.n_chains)]
            if hit is None or hit.empty:
                if k == 0 or made[-1].stalled:            # needed and not run
                    pending.setdefault(k, []).append(pair)
                break
            made.append(hit.iloc[0])
            if not made[-1].stalled:
                break
        if made:
            best = min(made, key=lambda r: (np.inf if pd.isna(r.val_risk) else r.val_risk))
            rows.append(dict(cell=pair.cell, seed=pair.seed, n_chains=pair.n_chains, attempts=len(made),
                             r0_stalled=bool(made[0].stalled), kept_restart=int(best.restart),
                             risk_after=(np.nan if int(0 if pd.isna(best.failed) else best.failed) == 1
                                         else float(best.risk_pooled)),
                             kept_stalled=bool(best.stalled), final_lr_after=float(best.final_lr),
                             val_risk_after=float(best.val_risk)))
    return pd.DataFrame(rows), pending, tries[0]


def with_reruns(d58: pd.DataFrame, kept: pd.DataFrame) -> pd.DataFrame:
    d = d58.copy()
    for r in kept.itertuples():
        m = (d.cell == r.cell) & (d.arm == "energy_h16") & (d.seed == r.seed) & (d.n_chains == r.n_chains)
        assert m.sum() == 1, f"no single E58 row for {r.cell} s{r.seed} n{r.n_chains}"
        d.loc[m, "risk"] = r.risk_after
    return d


def main() -> int:
    ok_g1 = g1()
    listed = pd.read_csv(LIST)
    kept, pending, r0 = kept_fits(listed)

    # P1: every r0 rerun of a listed pair exists and ends not STALLED
    n_r0 = 0 if r0 is None else len(r0.merge(listed[KEY], on=KEY))
    n_ok = 0 if r0 is None else int((~r0.merge(listed[KEY], on=KEY).stalled).sum())
    verdict("P1", n_r0 == len(listed) and n_ok == len(listed),
            f"{n_ok}/{len(listed)} reruns not STALLED ({n_r0} present)")

    # D1: before/after
    before = listed.rename(columns={"risk_pooled": "risk_before", "final_lr": "final_lr_before"})
    d1 = before.merge(kept, on=KEY, how="left")
    print("\nD1 replaced fits, before (E58) and after (kept attempt):")
    with pd.option_context("display.width", 200):
        print(d1[KEY + ["rule", "risk_before", "final_lr_before", "attempts", "kept_restart", "risk_after",
                        "final_lr_after", "kept_stalled", "ideal", "lin"]].to_string(index=False, float_format="%.4g"))

    if pending:
        for k, pairs in pending.items():
            if k == 0:
                print(f"\nr0 rerun missing for {len(pairs)} pair(s): {pairs}")
                continue
            out = ROOT / "outputs" / "E91_list" / f"restart{k}.csv"
            pd.DataFrame(pairs, columns=KEY).to_csv(out, index=False)
            print(f"\nrestart {k} needed and not run for {len(pairs)} pair(s) -> {out.relative_to(ROOT)}")
        print("P2, P3 not evaluated: the registered restart procedure is not finished.")
        return 2

    import read_e58
    d58 = with_reruns(read_e58.load(), kept)

    # P2: E86's EM neural kernel / clean neural kernel at n = 8192, seed means over 0-7, above 2
    k86 = one_per_fit(csvs("outputs/hpc_E86_n*/kernels.csv"), ["seed", "n_chains", "arm"])
    k86 = k86[k86.arm == "energy"]
    em = seed_values(k86, SEEDS, n_chains=8192)
    clean = seed_values(d58[d58.cell == "laplace"], SEEDS, arm="energy_h16", n_chains=8192)
    ratio = seed_mean(em) / seed_mean(clean)
    verdict("P2", np.isfinite(ratio) and ratio > 2, f"n=8192 EM/clean seed-mean ratio {ratio:.2f} "
            f"(EM {seed_mean(em):.4g}, clean {seed_mean(clean):.4g})")

    # P3: clean neural kernel below the transformer and the BiGRU on the field at every n, every seed
    e85 = one_per_fit(csvs("outputs/hpc_E85/nets.csv"), ["cell", "seed", "n_chains", "arm"])
    f58 = d58[d58.cell == FIELD]
    det, ok = [], True
    for n in FIELD_SIZES:
        c = seed_values(f58, SEEDS, arm="energy_h16", n_chains=n)
        for net in ("transformer", "bigru"):
            w = wins(c, seed_values(e85, SEEDS, arm=net, n_chains=n))
            ok &= w == len(SEEDS)
            det.append(f"n={n} <{net} {w}/8")
    verdict("P3", ok, "; ".join(det))
    return 0 if ok_g1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
