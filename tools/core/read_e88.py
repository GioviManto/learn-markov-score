#!/usr/bin/env python
"""Read E88 (real calcium imaging, Spikefinder) against experiments/registry/E88.json (amendments 1 and 2).

    python tools/core/read_e88.py

Inputs: the amendment-2 directories outputs/hpc_E88_{check2,base2,kern_a2,kern_b2,nets2}; the first deployment's
outputs were discarded unread. Written 24 Nov 2026 after the fetch and the freeze and BEFORE any E88 value was read
(seen: coverage only -- 10 datasets x 2 seeds for every arm and size; 3 FAILED kernel rows, all the Gaussian chain on
dataset 8: n = 2048 seeds 0 and 1, n = 256 seed 0; the G1/G2 'ok' flags of check.csv). Conventions fixed here:
  * "n = 256 / 2048" is the requested size n_req (a small dataset trains on fewer windows, recorded in n_train);
  * a fit's test DSM loss is its level = -1 row (the mean over the twelve levels); seed means over seeds 0 and 1; a
    failed or missing fit makes that seed mean NaN, and a comparison with a NaN side counts AGAINST the prediction;
  * P1: energy below BOTH networks (window, bigru) at n = 256 in >= 7 of the 10 datasets;
  * P2: energy below gauss at n = 2048 in all 10 datasets;  P3: energy AND mixture below gauss in NLL at n = 2048 in
    all 10 datasets;
  * P4/P5: the spike correlations pooled over every test neuron of both seeds (the (dataset, seed, neuron) keys of the
    baselines file); a missing or NaN value is replaced by the value least favourable to the prediction: -1 for the
    energy kernel, +1 for a comparator (gauss, raw, oasis). P4: median(energy, n = 2048) > median(gauss, n = 2048) and
    > median(raw). P5: median(energy) >= median(oasis) - 0.05. The medians over the neurons where every arm has a value
    are printed too (not used);
  * G1: every dataset's check row ok (>= 3 neurons, >= 300 windows, equal lengths); G2: the check file's G2 row ok
    (moment estimator within 15% of the true sigma); G3: ll_monotone_drop <= 1e-6 for every non-failed mixture and
    Gaussian fit (one row per fit).
Descriptive: D1 test DSM loss per dataset, arm and n (seed means); D3 median spike correlation per dataset and method;
D4 sigma (median over the dataset's neurons) and t0 = log(1 + sigma^2) / 2.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, verdict

DATASETS = tuple(range(1, 11))
SEEDS = (0, 1)
NETS = ("window", "bigru")


def load():
    o = ROOT / "outputs"
    k = pd.concat([pd.read_csv(o / f"hpc_E88_kern_{p}2" / "kernels.csv") for p in ("a", "b")], ignore_index=True)
    n = pd.read_csv(o / "hpc_E88_nets2" / "nets.csv")
    b = pd.read_csv(o / "hpc_E88_base2" / "baselines.csv")
    c = pd.read_csv(o / "hpc_E88_check2" / "check.csv")
    k["failed"] = k["failed"].fillna(0).astype(int)
    return k, n, b, c


def fit_table(k, n, metric):
    """One value per (dataset, seed, n_req, arm): level -1 rows of `metric`; failed kernel fits are NaN."""
    kk = k[(k.metric == metric) & (k.level == -1) & (k.failed == 0)][["dataset", "seed", "n_req", "arm", "value"]]
    parts = [kk]
    if metric == "dsm":
        parts.append(n[(n.metric == "dsm") & (n.level == -1)][["dataset", "seed", "n_req", "arm", "value"]])
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "seed", "n_req", "arm"], keep="last")
    return d.set_index(["dataset", "seed", "n_req", "arm"]).value


def seed_mean(t, ds, n, arm):
    v = [t.get((ds, s, n, arm), np.nan) for s in SEEDS]
    return float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")


def below(a, b):
    return bool(np.isfinite(a) and np.isfinite(b) and a < b)


def spikes(k, b):
    keys = b[b.arm == "raw"][["dataset", "seed", "neuron"]].drop_duplicates()
    idx = pd.MultiIndex.from_frame(keys)
    sk = k[(k.metric == "spike_corr") & (k.n_req == 2048)]
    out = {}
    for arm in ("energy", "gauss", "mixture"):
        s = sk[sk.arm == arm].drop_duplicates(["dataset", "seed", "neuron"]).set_index(["dataset", "seed", "neuron"]).value
        out[arm] = s.reindex(idx)
    for arm in ("raw", "oasis"):
        s = b[b.arm == arm].drop_duplicates(["dataset", "seed", "neuron"]).set_index(["dataset", "seed", "neuron"]).value
        out[arm] = s.reindex(idx)
    return pd.DataFrame(out, index=idx)


def main() -> int:
    k, n, b, c = load()
    print(f"coverage: kernel rows {len(k)} (failed fits {int((k.metric == 'failed').sum())}), net rows {len(n)}, "
          f"baseline rows {len(b)}")

    print("E88 gates")
    g1 = c[c.gate == "G1"]
    ok1 = set(g1.dataset) == set(DATASETS) and bool((g1.ok == 1).all())
    print(f"  G1 data: {int((g1.ok == 1).sum())}/{len(DATASETS)} datasets ok "
          f"(neurons {int(g1.n_neurons.min())}-{int(g1.n_neurons.max())}, windows {int(g1.n_windows.min())}-{int(g1.n_windows.max())}) "
          f"-> {'ok' if ok1 else 'FAIL'}")
    g2 = c[c.gate == "G2"]
    ok2 = len(g2) == 1 and int(g2.ok.iloc[0]) == 1
    print(f"  G2 noise estimator on synthetic calcium_a (truth 0.3): {float(g2.sigma_med.iloc[0]):.3f} -> {'ok' if ok2 else 'FAIL'}")
    fits = k[(k.failed == 0) & (k.metric != "failed") & k.arm.isin(["mixture", "gauss"])].drop_duplicates(["dataset", "seed", "n_req", "arm"])
    worst = float(fits.ll_monotone_drop.max())
    ok3 = worst <= 1e-6
    print(f"  G3 EM monotone (mixture, gauss; {len(fits)} fits): worst drop {worst:.1e} -> {'ok' if ok3 else 'FAIL'}")

    dsm, nll = fit_table(k, n, "dsm"), fit_table(k, n, "nll")
    print("E88 predictions")
    p1 = [ds for ds in DATASETS if all(below(seed_mean(dsm, ds, 256, "energy"), seed_mean(dsm, ds, 256, net)) for net in NETS)]
    verdict("P1", len(p1) >= 7, f"energy below window and BiGRU at n = 256 in {len(p1)}/10 datasets {p1}")
    p2 = [ds for ds in DATASETS if below(seed_mean(dsm, ds, 2048, "energy"), seed_mean(dsm, ds, 2048, "gauss"))]
    verdict("P2", len(p2) == 10, f"energy below gauss in DSM at n = 2048 in {len(p2)}/10 datasets; not: "
            f"{[ds for ds in DATASETS if ds not in p2]}")
    p3 = [ds for ds in DATASETS if all(below(seed_mean(nll, ds, 2048, a), seed_mean(nll, ds, 2048, "gauss")) for a in ("energy", "mixture"))]
    verdict("P3", len(p3) == 10, f"energy and mixture below gauss in NLL at n = 2048 in {len(p3)}/10 datasets; not: "
            f"{[ds for ds in DATASETS if ds not in p3]}")

    sp = spikes(k, b)
    worst_case = sp.copy()
    worst_case["energy"] = worst_case["energy"].fillna(-1.0)
    for a in ("gauss", "raw", "oasis", "mixture"):
        worst_case[a] = worst_case[a].fillna(1.0)
    med = worst_case.median()
    verdict("P4", med.energy > med.gauss and med.energy > med.raw,
            f"median spike correlation over {len(sp)} test neurons: energy {med.energy:.3f}, gauss {med.gauss:.3f}, raw {med.raw:.3f} "
            f"(missing: energy {int(sp.energy.isna().sum())}, gauss {int(sp.gauss.isna().sum())}, raw {int(sp.raw.isna().sum())})")
    verdict("P5", med.energy >= med.oasis - 0.05, f"energy {med.energy:.3f} vs OASIS {med.oasis:.3f} - 0.05")
    common = sp.dropna()
    print(f"  (not used) medians over the {len(common)} neurons where every method has a value: "
          + ", ".join(f"{a} {common[a].median():.3f}" for a in sp.columns))
    print(f"\n(gates {'passed' if ok1 and ok2 and ok3 else 'NOT all passed'}: verdicts stand only if every gate passed)")

    print("\nD1 test DSM loss, seed means (rows dataset; columns n_req / arm)")
    arms = ("gauss", "mixture", "energy", "window", "bigru")
    d1 = pd.DataFrame({(nn, a): [seed_mean(dsm, ds, nn, a) for ds in DATASETS] for nn in (256, 2048) for a in arms},
                      index=pd.Index(DATASETS, name="dataset"))
    with pd.option_context("display.width", 220):
        print(d1.to_string(float_format=lambda v: f"{v:.4f}"))
        print("\nD3 median spike correlation per dataset (n = 2048 for the kernels)")
        print(sp.groupby(level="dataset").median().to_string(float_format=lambda v: f"{v:.3f}"))
    g1s = g1.set_index("dataset").sigma_med
    print("\nD4 sigma, t0 per dataset: " + ", ".join(f"{ds}: {g1s[ds]:.2f}, {np.log1p(g1s[ds] ** 2) / 2:.3f}" for ds in DATASETS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
