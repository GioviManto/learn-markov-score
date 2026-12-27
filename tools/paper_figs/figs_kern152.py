"""E152's kernels (the stall repaired, caps that do not bind) in place of the old ones, for every figure: those learned by EM,
and those learned from clean sequences at d = 32.

`kernels(ctx)` answers pandas.read_csv for the frozen tables that hold EM kernels: the same table, its rows of the neural
kernel, the mixture and the MDN replaced by E152's. Nothing else of a table changes, and a cell that E152 lacks raises.
Not replaced, because E152 does not refit them: E118's kernels (windows of 128 sites of the recordings), the fractional-noise
kernels (E83/E127), alanine (maximum likelihood), and the kernels behind generated sequences, forecasts and memorization
(E152's D4 says whether that matters).
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

_read_csv = pd.read_csv


def part(ctx, name: str) -> pd.DataFrame:
    """One part of E152, failed fits dropped."""
    f = Path(os.environ.get("MSD_V8_ROOT", ctx.REPO / "outputs")) / "hpc_E152" / f"{name}.csv"
    d = _read_csv(f, low_memory=False, dtype={"dataset": str})
    return d[d.failed == 0]


def chosen_mdn(d: pd.DataFrame) -> pd.DataFrame:
    """Per data set, n and seed the MDN with the lowest validation loss (as tools/core/read_e152.choose_mdn)."""
    m = d[d.arm == "mdn"].sort_values(["val", "C", "version"])
    return m.groupby(["dataset", "n", "seed"], as_index=False).first()


def _need(new: pd.DataFrame, old: pd.DataFrame, keys: list, what: str) -> None:
    a, b = ({tuple(map(str, r)) for r in x[keys].itertuples(index=False)} for x in (new, old))
    if not b <= a:
        raise ValueError(f"{what}: E152 lacks {len(b - a)} of {len(b)} cells, e.g. {sorted(b - a)[:3]}")


def _e93(ctx, t):
    m = part(ctx, "main")
    pairs = {(str(r.dataset), int(r.d), int(r.n)) for r in t[["dataset", "d", "n"]].drop_duplicates().itertuples()}
    m = m[[(r.dataset, int(r.d), int(r.n)) in pairs for r in m.itertuples()]]
    arms = {"neural": "kernel_em", "mixture": "mixture_em"}
    new = m.assign(arm=m.arm.map(arms), d=m.d.astype(int))[["dataset", "d", "n", "seed", "arm", "excess", "bayes", "dsm", "failed"]]
    gone = t.arm.isin(arms.values())
    if gone.any():
        _need(new, t[gone], ["dataset", "d", "n", "seed", "arm"], "E93")
        return pd.concat([t[~gone], new], ignore_index=True)
    return t


def _e94(ctx, t):
    seeds = set(t.seed)
    rows = [dict(seed=r.seed, arm={"neural": "energy_em", "mixture": "mixture_em"}[r.arm], checkpoint=int(a), excess=float(b), failed=0)
            for r in part(ctx, "curves").itertuples() if r.seed in seeds for a, b in (x.split(":") for x in r.test_curve.split(";"))]
    gone = t.arm.isin(["energy_em", "mixture_em"])
    _need(pd.DataFrame(rows), t[gone], ["seed", "arm"], "E94")
    return pd.concat([t[~gone], pd.DataFrame(rows)], ignore_index=True)


def _e55(ctx, t):
    m = part(ctx, "main")
    m = m[(m.dataset == "field") & (m.d == 32) & (m.n == 2048) & (m.arm == "neural")]
    new = pd.DataFrame(dict(seed=m.seed, n_chains=2048, arm="em_energy", selection="risk", hp=json.dumps({"hidden": 16}), theta=m.theta, failed=0))
    gone = (t.n_chains == 2048) & (t.selection == "risk")
    _need(new, t[gone], ["seed"], "E55")
    return pd.concat([t[t.n_chains != 2048], new], ignore_index=True)


def _recording(name, keys):
    def f(ctx, t):
        m = part(ctx, name)
        m = m[m.arm == "neural"]
        if "dataset" in t:
            m = m.assign(dataset=m.dataset.astype(int))
            m = m[m.dataset.isin(set(t.dataset))]
        gone = t.arm == "energy"
        base = m.rename(columns={"n": "n_req"}).assign(arm="energy", metric="dsm", failed=0, neuron=-1)
        cols = [c for c in (*keys, "arm", "metric", "failed", "neuron", "n_train", "theta") if c in base and c in t]
        lv = [base[cols].assign(level=-1, value=base.dsm)]
        L = np.array([[float(x) for x in s.split(";")] for s in base.levels])
        ts = sorted(t.level[gone & (t.metric == "dsm") & (t.level >= 0)].unique())       # the noise times, as the frozen table has them
        if len(ts) != L.shape[1]:
            raise ValueError(f"{name}: {len(ts)} noise levels in the frozen table, {L.shape[1]} in E152")
        lv += [base[cols].assign(level=x, value=L[:, i]) for i, x in enumerate(ts)]
        new = pd.concat(lv, ignore_index=True)
        _need(new, t[gone & (t.failed.fillna(0) == 0)], keys, name)
        return pd.concat([t[~gone], new], ignore_index=True)
    return f


def _mdn_hairpin(ctx, t):
    """The chosen MDNs only, named after their number of components, so that read_e115.choose returns them."""
    m = chosen_mdn(part(ctx, "hairpin").assign(dataset="hairpin"))
    C = m.C.astype(float).astype(int)
    new = pd.DataFrame(dict(seed=m.seed, n_req=m.n, arm=[f"mdn{c}" for c in C], components=C, metric="dsm", level=-1, value=m.dsm,
                            val_curve=[f"0:{v:.8g}" for v in m.val], failed=0))
    _need(new, t[t.failed.fillna(0) == 0], ["seed", "n_req"], "E115 hairpin")
    return new


def _e130(ctx, t):
    """The kernels learned from clean sequences at d = 32, fitted again on the EM fits' ladder."""
    c = part(ctx, "clean")
    ds, = t.dataset.unique()
    new = c[c.dataset == ds].assign(arm="kernel_clean")[["dataset", "d", "n", "seed", "arm", "excess", "bayes", "dsm", "failed"]]
    gone = (t.arm == "kernel_clean") & (t.d == 32)
    _need(new, t[gone], ["dataset", "d", "n", "seed", "arm"], "E130")
    return pd.concat([t[~gone], new.assign(d=new.d.astype(int))], ignore_index=True)


TABLES = (("hpc_E93_", "rows.csv", _e93), ("hpc_E130", "clean_laplace.csv", _e130), ("hpc_E130", "clean_field.csv", _e130), ("hpc_E94_s", "rows.csv", _e94), ("hpc_E55_kern_T0.3_h1_L32", "kernels.csv", _e55),
          ("hpc_E98_kern", "kernels.csv", _recording("hairpin", ["seed", "n_req"])),
          ("hpc_E96_kern_", "kernels.csv", _recording("calcium", ["dataset", "seed", "n_req"])),
          ("hpc_E115_hairpin", "hairpin.csv", _mdn_hairpin))


@contextlib.contextmanager
def kernels(ctx):
    def read_csv(f, *a, **kw):
        t = _read_csv(f, *a, **kw)
        p = Path(str(f))
        for folder, name, fn in TABLES:
            if p.name == name and p.parent.name.startswith(folder):
                return fn(ctx, t)
        return t
    old, pd.read_csv = pd.read_csv, read_csv
    try:
        yield
    finally:
        pd.read_csv = old
