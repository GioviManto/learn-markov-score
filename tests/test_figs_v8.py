"""figs_v8 swaps the networks of every figure for E147's and changes nothing else: fed with the OLD networks' frozen
numbers in the new files' format, each figure must print exactly the numbers its figs_v7 (or v6) version prints."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NEEDED = ["hpc_E93_laplace_d32/rows.csv", "hpc_E126/e126.csv", "E89/dsm.csv", "E127_dsm/dsm.csv", "hpc_E130/clean_laplace.csv",
          "hpc_E94_s0/rows.csv", "hpc_E112_synth/samples/laplace_k0_s0_n2048.npz", "hpc_E119_real/e119.csv", "hpc_E96_nets/nets.csv"]
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not all((OUT / f).exists() for f in NEEDED), reason="frozen outputs not here")]
sys.path[:0] = [str(ROOT / "tools" / "paper_figs"), str(ROOT / "tools" / "core"), str(ROOT / "experiments")]
NETS3 = ("mlp", "window", "transformer")


def _read(pattern):
    return pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(OUT.glob(pattern))], ignore_index=True)


def fake_root(dst: Path) -> None:
    """The old networks, written as E147_read/chosen.csv, E149_read/*.csv and hpc_E148/."""
    import figs_v7 as v7
    import read_e96 as r96
    import read_e98 as r98
    import read_e106 as r106

    class Ctx:
        REPO = ROOT
    parts = []

    def add(family, key, seed, n, arm, test):
        parts.append(pd.DataFrame(dict(family=family, key=key, seed=seed, n=n, arm=arm, test=test)))
    for d, fam, ns in ((32, "synth", None), (128, "long_synth", (32, 2048))):
        e = _read(f"hpc_E93_*_d{d}*/rows.csv")
        e = e[(e.d == d) & (e.failed.fillna(0) == 0) & e.arm.isin(NETS3) & (e.n.isin(ns) if ns else True)]
        add(fam, e.dataset, e.seed, e.n, e.arm, e.excess)
    f = v7.fgn_rows(Ctx)
    f = f[f.arm.isin(NETS3)]
    add("fgn", f.H.map(lambda h: f"{h:.2f}"), f.seed, 2048, f.arm, f.excess)
    e = pd.read_csv(OUT / "E89/dsm.csv", low_memory=False)
    e = e[(e.source == "E87") & (e.cell == "laplace") & e.arm.isin((*NETS3, "tcn", "bigru", "unet"))]
    add("laplace03", "laplace", e.seed, e.n_chains, e.arm, e.excess)
    t = r98.table(*r98.load()[:2])
    t = t[(t.level == -1) & t.arm.isin((*NETS3, "bigru"))]
    add("hairpin", "13.24", t.seed, t.n_req, t.arm, t.value)
    t = r96.table(*r96.load()[:2]).value
    rows = [(str(ds), sd, n, a, v) for (ds, sd, n, a), v in t.items() if a in (*NETS3, "bigru")]
    add("calcium", *(list(x) for x in zip(*rows)))
    t = r106.dsm_table(r106.load()[1])
    rows = [(s, n, r106.val(t, "alanine", s, n, "tfm_rel", r106.D)) for s in r106.SEEDS for n in r106.SIZES]
    add("alanine", "alanine", [r[0] for r in rows], [r[1] for r in rows], "transformer", [r[2] for r in rows])
    for fam, pat in (("long_hairpin", "hpc_E118_hairpin/hairpin.csv"), ("long_calcium", "hpc_E118_calcium_*/calcium.csv")):
        d = _read(pat)
        d = d[(d.train_d == 128) & (d.test_d == 128) & (d["mode"] == "direct") & (d.failed.fillna(0) == 0) & d.arm.isin(NETS3)]
        add(fam, "13.24" if fam == "long_hairpin" else d.k.astype(str), d.seed, d.n, d.arm, d.dsm)
    (dst / "E147_read").mkdir(parents=True)
    pd.concat(parts, ignore_index=True).to_csv(dst / "E147_read/chosen.csv", index=False)
    tm = pd.read_csv(OUT / "hpc_E63/timing.csv")
    tm = tm[tm.n_chains == 2048].assign(size="", batch=0)
    (dst / "E149_read").mkdir()
    tm[["what", "arm", "size", "batch", "seconds"]].to_csv(dst / "E149_read/seconds.csv", index=False)
    e = _read("hpc_E94_s*/rows.csv")
    e = e[(e.failed == 0) & e.arm.isin(NETS3)]
    sec = tm[tm.what == "update"].set_index("arm").seconds
    pd.DataFrame(dict(arm=e.arm, size="M", lr=1e-3, step=e.checkpoint, seconds=e.checkpoint * e.arm.map(sec), seed=e.seed,
                      excess=e.excess)).to_csv(dst / "E149_read/curves.csv", index=False)
    g = dst / "hpc_E148"
    (g / "samples").mkdir(parents=True)
    (g / "cond_samples").mkdir()
    e110, e119, e112 = _read("hpc_E110_*/e110.csv"), _read("hpc_E119_*/e119.csv"), _read("hpc_E112_*/e112.csv")
    pd.concat([e110[(e110.kind == "dsm") & (e110.arm == "window")], e119[(e119.kind == "dsm")]]).to_csv(g / "dsm.csv", index=False)
    pd.concat([e112[(e112.kind == "cond") & (e112.arm == "transformer_replace") & (e112.task != "forecast_long")],
               e119[(e119.kind == "cond") & (e119.task == "forecast_long") & (e119.arm == "tfm_slide_replace")]]).to_csv(g / "cond.csv", index=False)
    for f in OUT.glob("hpc_E126/samples/*.npz"):
        os.symlink(f, g / "samples" / f.name)
    for f in OUT.glob("hpc_E112_*/samples/*.npz"):
        os.symlink(f, g / "cond_samples" / f.name)
    m = dst / "hpc_E150"
    (m / "arrays_dyn").mkdir(parents=True)
    dyn, e117 = _read("hpc_E120_dyn_*/*_dyn.csv"), _read("hpc_E117_hairpin/hairpin.csv")
    pd.concat([dyn[(dyn.arm != "kernel") & ((dyn.dataset == "laplace") | (dyn.kind == "mem"))],
               e117[(e117.arm != "kernel") & (e117.n == 16) & (e117.kind != "mem")]]).to_csv(m / "memo.csv", index=False)
    for f in [*OUT.glob("hpc_E120_laplace/arrays/*_n32_*.npz"), *OUT.glob("hpc_E120_hairpin/arrays/*_n16_*.npz")]:
        os.symlink(f, m / "arrays_dyn" / f.name)
    fake_e152(dst / "hpc_E152")
    fake_e153_e154(dst, e110, e112)


def fake_e153_e154(dst: Path, e110, e112) -> None:
    """The old kernels, written as E153's and E154's tables and samples."""
    import read_e106 as r106
    t = r106.dsm_table(r106.load()[1])
    (dst / "hpc_E153").mkdir()
    rows = [dict(n=n, seed=s, budget=b, val=v, failed=0, dsm_32=r106.val(t, "alanine", s, n, "ours", r106.D) * f)
            for n in r106.SIZES for s in r106.SEEDS for b, v, f in ((4000, 0.1, 1.0), (16000, 0.2, 9.0))]
    pd.DataFrame(rows).to_csv(dst / "hpc_E153/fits.csv", index=False)
    g = dst / "hpc_E154"
    (g / "gen_samples").mkdir(parents=True)
    (g / "cond_samples").mkdir()
    e110[(e110.kind == "dsm") & (e110.arm == "kernel")].to_csv(g / "dsm.csv", index=False)
    big = e112.n == e112.dataset.map({"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512})
    e112[(e112.kind == "cond") & e112.arm.isin(["kernel_cond", "kernel_exact"]) & big].to_csv(g / "cond.csv", index=False)
    for f in OUT.glob("hpc_E126/samples/*.npz"):
        new = OUT / "hpc_E130/samples" / f.name
        os.symlink(new if new.exists() and not f.name.startswith("field") else f, g / "gen_samples" / f.name)
    for f in OUT.glob("hpc_E112_*/samples/*.npz"):
        os.symlink(f, g / "cond_samples" / f.name)


def fake_e152(g: Path) -> None:
    """The old kernels learned by EM, written as E152's tables."""
    import numpy as np
    import read_e115 as r115
    (g / "kernels").mkdir(parents=True)
    arm = {"kernel_em": "neural", "mixture_em": "mixture", "energy_em": "neural", "energy": "neural"}
    keep = ["dataset", "d", "n", "seed", "arm", "excess", "bayes", "dsm", "theta", "failed"]
    e = pd.concat([_read(f"hpc_E93_{c}_d{d}/rows.csv") for c in ("laplace", "field") for d in ("32", "32_n32768", "128")])
    e = e[e.arm.isin(arm) & (e.failed.fillna(0) == 0)].assign(arm=lambda x: x.arm.map(arm), failed=0, theta="")
    k55 = pd.read_csv(OUT / "hpc_E55_kern_T0.3_h1_L32/kernels.csv", low_memory=False)
    k55 = k55[(k55.selection == "risk") & (k55.n_chains == 2048)].drop_duplicates("seed", keep="last").set_index("seed").theta
    sel = (e.dataset == "field") & (e.d == 32) & (e.n == 2048) & (e.arm == "neural")
    e.loc[sel, "theta"] = e.seed[sel].map(k55)
    e[keep].to_csv(g / "main.csv", index=False)
    k = pd.concat([_read(f"hpc_E130/clean_{c}.csv") for c in ("laplace", "field")])
    k = k[(k.arm == "kernel_clean") & (k.d == 32) & (k.failed.fillna(0) == 0)].assign(arm="neural", failed=0, theta="")
    k[keep].to_csv(g / "clean.csv", index=False)
    c = _read("hpc_E94_s*/rows.csv")
    c = c[(c.failed == 0) & c.arm.isin(["energy_em", "mixture_em"])].sort_values("checkpoint")
    pd.DataFrame([dict(dataset="laplace", seed=s, arm=arm[a], failed=0, test_curve=";".join(f"{int(k)}:{v!r}" for k, v in zip(x.checkpoint, x.excess)))
                  for (s, a), x in c.groupby(["seed", "arm"])]).to_csv(g / "curves.csv", index=False)
    dens = _read("hpc_E56_s*/densities.csv")
    dens = dens[(dens.arm == "energy") & (dens.what == "log_K") & (dens.a.abs() < 1e-9)].sort_values("x")
    rows = []
    for (s, n), x in dens.groupby(["seed", "n_chains"]):
        np.savez(g / "kernels" / f"{s}_{n}_neural.npz", grid=x.x, log_k=np.stack([x.value * 0, x.value, x.value * 0]))
        for old, new in (("em_bp", "mixture"), ("mdn", "mdn4own")):
            z = np.load(OUT / f"hpc_E113/kernels/{s}_{n}_{old}.npz")
            j = [int(np.argmin(np.abs(z["slice_a"] - a))) for a in (-1.0, 0.0, 1.0)]
            np.savez(g / "kernels" / f"{s}_{n}_{new}.npz", grid=z["grid"], log_k=z["log_k_slices"][j])
        rows.append(dict(dataset="laplace", n=n, seed=s, arm="mdn", name="mdn4own", C=4, version="own", val=1.0, failed=0))
    pd.DataFrame(rows).to_csv(g / "shapes.csv", index=False)

    def recording(d, extra):
        d = d[(d.arm == "energy") & (d.metric == "dsm") & (d.failed.fillna(0) == 0)]
        d = d[d.neuron == -1] if "neuron" in d else d
        out = []
        for key, x in d.groupby([*extra, "seed", "n_req"]):
            lv = x[x.level >= 0].sort_values("level").value
            out.append(dict(zip((*extra, "seed", "n"), key), arm="neural", C="", version="", val=0.0, failed=0, theta=x.theta.iloc[0], n_train=x.n_train.iloc[0],
                            dsm=float(x[x.level == -1].value.iloc[0]), levels=";".join(repr(float(v)) for v in lv)))
        return pd.DataFrame(out)
    m = r115.choose(r115.real_cells(_read("hpc_E115_hairpin/hairpin.csv")))
    mdn = pd.DataFrame(dict(seed=m.seed, n=m.n, arm="mdn", C=m.components, version="own", val=m.val, dsm=m.test, failed=0, theta="", levels=""))
    pd.concat([recording(_read("hpc_E98_kern/kernels.csv"), []), mdn]).assign(dataset="hairpin").to_csv(g / "hairpin.csv", index=False)
    recording(_read("hpc_E96_kern_*/kernels.csv"), ["dataset"]).to_csv(g / "calcium.csv", index=False)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    d = tmp_path_factory.mktemp("v8") / "root"
    fake_root(d)
    return d


def numbers(name: str, out: Path, root: Path | None = None) -> list[str]:
    env = dict(os.environ, MSD_NSYM="n", MSD_TIME="t/T", PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1")
    if root:
        env["MSD_V8_ROOT"] = str(root)
    r = subprocess.run([sys.executable, "tools/paper_figs/make_paper_figures.py", "--layout", "twocol", "--font", "times", "--out",
                        str(out), name], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return [line for line in r.stdout.splitlines() if line.startswith("  ") and not line.endswith(".pdf")]


# fig_generation's panel (a) drew E110/E119's seed-0 sequences and now draws the same models' from E126/E148; it prints nothing
PAIRS = (("fig_results_all_v3", "fig_results_all_v2"), ("fig_nonmarkov_fgn_v3", "fig_nonmarkov_fgn_v2"),
         ("fig_other_laplace_v3", "fig_other_laplace_v2"), ("fig_length_dsm_v3", "fig_length_dsm_v2"),
         ("fig_summary_v11", "fig_summary_v10"), ("fig_wall_v3", "fig_wall_v2"), ("fig_generation_v3", "fig_generation_v2"),
         ("fig_forecast_v8", "fig_forecast_v7"), ("fig_memorization_v8", "fig_memorization_v7"),
         ("fig_nn_distributions_v3", "fig_nn_distributions_v2"), ("fig_clean_vs_em_v3", "fig_clean_vs_em_v2"),
         ("fig_kernels_v10", "fig_kernels_v9"))


@pytest.mark.parametrize("new, old", PAIRS)
def test_same_numbers_from_the_old_networks(new, old, fake, tmp_path):
    a, b = numbers(new, tmp_path, fake), numbers(old, tmp_path)
    assert a and a == b


def test_other_real_only_loses_the_absolute_positions(fake, tmp_path):
    a, b = numbers("fig_other_real_v3", tmp_path, fake), numbers("fig_other_real_v2", tmp_path)
    assert a == [re.sub(r"'tfm_abs': \{[^}]*\}, ", "", x) for x in b]


def test_d128_keeps_the_smallest_and_the_largest_n(fake, tmp_path):
    a, b = numbers("fig_d128_v3", tmp_path, fake), numbers("fig_d128_v2", tmp_path)
    keep = lambda x: re.sub(r"(128|512|8192): [\d.e-]+(, )?", "", x) if "Laplace" in x or "Allen" in x else x  # noqa: E731
    assert [re.sub(r", \}", "}", x) for x in a] == [re.sub(r", \}", "}", keep(x)) for x in b]


def test_applications_runs(fake, tmp_path):
    numbers("fig_applications_v5", tmp_path, fake)
    assert (tmp_path / "fig_applications_v5.pdf").exists()


def test_every_figure_of_the_module_is_tested():
    import figs_v8
    assert set(figs_v8.NAMES) == {n for n, _ in PAIRS} | {"fig_other_real_v3", "fig_d128_v3", "fig_applications_v5", "fig_kernel_vs_data_v2"}


def test_kernel_vs_data_runs(fake, tmp_path):
    assert numbers("fig_kernel_vs_data_v2", tmp_path, fake)


def test_the_kernel_switch_changes_only_the_em_kernels(fake, monkeypatch):
    """Fed with the old kernels, every table comes back with the same values; a missing cell raises; outside, nothing is patched."""
    import figs_kern152 as k152
    monkeypatch.setenv("MSD_V8_ROOT", str(fake))

    class Ctx:
        REPO = ROOT
    plain = pd.read_csv
    for f, keys, val in (("hpc_E93_field_d32/rows.csv", ["dataset", "d", "n", "seed", "arm"], "excess"),
                         ("hpc_E94_s3/rows.csv", ["seed", "arm", "checkpoint"], "excess"),
                         ("hpc_E130/clean_field.csv", ["dataset", "d", "n", "seed", "arm"], "excess"),
                         ("hpc_E98_kern/kernels.csv", ["seed", "n_req", "arm", "metric", "level"], "value")):
        a = plain(OUT / f, low_memory=False)
        with k152.kernels(Ctx):
            b = pd.read_csv(OUT / f, low_memory=False)
        a, b = (x[(x.failed.fillna(0) == 0) & x[val].notna()].drop_duplicates(keys, keep="last").set_index(keys)[val].astype(float) for x in (a, b))
        if "metric" in keys:
            a = a[a.index.get_level_values("metric") == "dsm"]
            b = b[b.index.get_level_values("metric") == "dsm"]
        assert len(a) == len(b) and (a.reindex(b.index) / b - 1).abs().max() < 1e-12, f
    assert pd.read_csv is plain
    t = plain(OUT / "hpc_E93_field_d32/rows.csv", low_memory=False)
    monkeypatch.setattr(k152, "part", lambda ctx, name: plain(fake / "hpc_E152" / f"{name}.csv").query("seed > 0"))
    with pytest.raises(ValueError, match="lacks"):
        k152._e93(Ctx, t)


def test_the_pair_law_has_exact_cells_and_equal_seeds():
    """A kernel with a trap near -14 weighs as much as one without it and gives the same law; with noise wide against a
    cell the law is v7's midpoint rule, with narrow noise it is not."""
    import figs_v7 as v7
    import figs_v8 as v8
    import numpy as np
    grid = np.linspace(-14.0, 14.0, 281)
    w = np.full(281, 0.1)
    good = -0.5 * ((grid[:, None] - 0.8 * grid[None, :]) / 0.6) ** 2
    low = grid < -8
    trap = good.copy()
    trap[:, low] = -0.5 * ((grid[:, None] + 12.0) / 0.5) ** 2 * np.ones((1, int(low.sum())))
    bins = np.linspace(-3.0, 6.0, 31)
    a = (grid, w, [(0.3, 1.0)], bins)
    one = v8.pair_law_drawn([good], *a)
    assert abs(one.sum() - 1) < 1e-12
    assert np.abs(v7._pair_law([trap], *a) - v7._pair_law([good], *a)).max() > 1e-3
    assert np.abs(v8.pair_law_drawn([good, trap], *a) - one).max() < 1e-6
    unit = lambda P: P / P.sum()  # noqa: E731
    wide = (grid, w, [(0.8, 1.0)], np.linspace(-3.0, 3.0, 121))
    assert np.abs(v8.pair_law_drawn([good], *wide) / unit(v7._pair_law([good], *wide)) - 1).max() < 5e-3
    thin = (grid, w, [(0.04, 1.0)], np.arange(-3.03, 3.0, 0.25))
    assert np.abs(v8.pair_law_drawn([good], *thin) / unit(v7._pair_law([good], *thin)) - 1).max() > 0.1
