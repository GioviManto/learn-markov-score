# The paper's figures: code and data

Every figure that `draft.tex` includes can be rebuilt from this repository with one command. On 14 Dec 2026, a clean
checkout gave pixel-identical PDFs and byte-identical `.tikz` files to the copies in the Overleaf project. The paper's
one table (`tab:networks`, App. C) is typed in `draft.tex`; no script writes it.

## Setup

```bash
make install && .venv/bin/pip install -e ".[nn]"
python tools/fetch_data.py       # the three public data sets behind Fig. 6 (~50 MB) -> ../data-external, checksums checked
brew install tectonic            # only for the three TikZ diagrams
```

Only Figure 6 (`fig_applications_v4`) needs data that is not in git. `tools/fetch_data.py` downloads it into
`../data-external` (next to the repository, where the builder looks; elsewhere: `--dest DIR` and
`export MSD_DATA_EXTERNAL=DIR`) and checks every file against the checksum the experiments registered:

| folder | source | used by |
|---|---|---|
| `pymbar-hairpin-20R55_4T/` | [pymbar](https://github.com/choderalab/pymbar) constant-force optical-trap example (MIT licence) | E98, E106, E109, Fig. 6(b) |
| `spikefinder/` | Spikefinder training set (Berens et al. 2018), `spikefinder.train.zip`, unzipped | E88, E96, E97, E99, E109, Fig. 6(c) |
| `mdshare-alanine-dipeptide/` | mdshare, alanine dipeptide backbone dihedrals (FU Berlin) | E106, E109, Fig. 6(d) |
| `zenodo-14931759-colloid-periodic/` | Zenodo 14931759, with `--with-colloid` (a 510 MB archive) | E106 only |

## Build

```bash
make paper-figures               # writes reports/paper-figures/twocol/
```

This runs `tools/paper_figs/make_paper_figures.py --layout twocol --font times` on the nineteen figures, with the
paper's notation (`MSD_NSYM=n`: n samples and d sites; `MSD_TIME=t/T`: time axes in t/T). One figure can be rebuilt by
name:

```bash
MSD_NSYM=n MSD_TIME=t/T .venv/bin/python tools/paper_figs/make_paper_figures.py --layout twocol --font times fig_results_all
```

Each generator prints the numbers it draws. The Overleaf project keeps its copies under `figures/<folder>/`, and the
build writes them to `reports/paper-figures/twocol/<file>`; the table below pairs the two.

## Map

Every input listed is in git under `outputs/`. Most are frozen run outputs, whose hashes `make check` verifies. Three
are DSM rescorings of frozen runs, written by `tools/core/e86_dsm.py`, `e91_dsm.py` and `read_e108.py` (`E86_dsm`,
`E91_dsm`, `E108_dsm`). The run ids (E55, E93, …) are described in `experiments/registry/<id>.json` and
`docs/EXPERIMENT_REGISTRY.md`. Figures 1–6 are in the body, 7–19 in the appendices.

| paper | file in Overleaf | builder name → output | code | inputs |
|---|---|---|---|---|
| Fig. 1 `fig:summary` | `draft-dec06/fig_summary.pdf` | `fig_summary_v9` → `fig_summary_v9.pdf` | `figs_v5.py:1659` | `hpc_E55_kern_T0.3_h1_L32/kernels.csv`, `hpc_E93_{laplace,field}_d32*/rows.csv`, `hpc_E94_s*/rows.csv` |
| Fig. 2 `fig:locality` | `draft-27nov/fig_locality.pdf` | `fig_locality` | `make_paper_figures.py:126` | none (closed form) |
| Fig. 3 `fig:em-loop` | `draft/fig_em_loop.tikz` | `fig_em_loop` | `figs_v2.py:133` | none (TikZ) |
| Fig. 4 `fig:results` | `draft-dec14/fig_results_all.pdf` | `fig_results_all` | `figs_v6.py:238` | `hpc_E93_{laplace,field}_d32*/rows.csv`; `hpc_E98_kern/kernels.csv`, `hpc_E98_nets/{nets,ref,check}.csv`; `hpc_E96_kern_{a,b}/kernels.csv`, `hpc_E96_nets/nets.csv`, `hpc_E96_ref/ref.csv`; `hpc_E106_*/**/{check,oracle,ref,kernels,nets}.csv` |
| Fig. 5 `fig:nonmarkov-fgn` | `draft-dec06/fig_nonmarkov_fgn.pdf` | `fig_nonmarkov_fgn_dsm` → `fig_nonmarkov_fgn.pdf` | `figs_v5.py:778` | `E89/dsm.csv`, `E86_dsm/dsm.csv`, `E91_dsm/dsm.csv`, `E108_dsm/dsm.csv` |
| Fig. 6 `fig:applications` | `draft-dec13/fig_applications_v4.pdf` | `fig_applications_v4` | `figs_app.py:353` | `hpc_E55_kern_T0.3_h1_L32`, `hpc_E96_kern_{a,b}`, `hpc_E98_kern` (`kernels.csv`); `hpc_E109_{synth,real,ala}/long/`; `hpc_E119_{synth,real}/samples/` (checked against `hpc_E110_*/samples/`); the raw data above |
| Fig. 7 `fig:grid-vs-gaussian` | `draft-27nov/fig_closure_cost.pdf` | `fig_closure_cost` | `figs_v5.py:657` | none (computed on the fly) |
| Fig. 8 `fig:factor-graph` | `draft/fig_factor_graph.tikz` | `fig_factor_graph` | `figs_v2.py:128` | none (TikZ) |
| Fig. 9 `fig:routes` | `draft/fig_routes.tikz` | `fig_routes` | `figs_v2.py:137` | none (TikZ) |
| Fig. 10 `fig:families-main` | `draft-dec13/fig_kernels_v8.pdf` | `fig_kernels_v8` | `figs_v6.py:283` | `hpc_E113/kernels/{0}_{n}_{em_bp,mdn}.npz`, `hpc_E56_s*/densities.csv` |
| Fig. 11 `fig:clean-vs-em` | `draft-dec06/fig_clean_vs_em.pdf` | `fig_clean_vs_em_e93` → `fig_clean_vs_em_e93.pdf` | `figs_v5.py:1144` | `hpc_E93_{laplace,field}_d32*/rows.csv` |
| Fig. 12 `fig:wall` | `draft-updated/fig_wall.pdf` | `fig_wall_dsm` → `fig_wall.pdf` | `figs_v5.py:1066` (draws with `_step_figure_dsm`, l. 1031) | `hpc_E63/timing.csv`, `hpc_E94_s*/rows.csv` |
| Fig. 13 `fig:other-laplace` | `draft-dec14/fig_other_laplace.pdf` | `fig_other_laplace` | `figs_v6.py:329` | `E89/dsm.csv` |
| Fig. 14 `fig:other-real` | `draft-dec14/fig_other_real.pdf` | `fig_other_real` | `figs_v6.py:366` | Fig. 4's real-data inputs, plus `hpc_E115_hairpin/hairpin.csv` |
| Fig. 15 `fig:length` | `draft-dec14/fig_length_dsm.pdf` | `fig_length_dsm` | `figs_v6.py:403` | `hpc_E110_*/e110.csv`, `hpc_E119_{synth,real}/e119.csv` |
| Fig. 16 `fig:d128` | `draft-dec14/fig_d128.pdf` | `fig_d128` | `figs_v6.py:444` | `hpc_E93_{laplace,field}_d128*/rows.csv`, `hpc_E118_hairpin/hairpin.csv`, `hpc_E118_calcium_{a,b}/calcium.csv` |
| Fig. 17 `fig:generation` | `draft-dec14/fig_generation.pdf` | `fig_generation` | `figs_v6_gen.py:71` | `hpc_E110_*/samples/`, `hpc_E119_{synth,real}/samples/` (seed 0, the largest n) |
| Fig. 18 `fig:forecast` | `draft-dec14/fig_forecast_v7.pdf` | `fig_forecast_v7` | `figs_v6_gen.py:161` | `hpc_E112_{synth,real}/e112.csv` and `samples/`, `hpc_E119_{synth,real}/e119.csv` |
| Fig. 19 `fig:memorization-time` | `draft-dec14/fig_memorization_v5.pdf` | `fig_memorization_v5` | `figs_v6_gen.py:245` | `hpc_E117_{laplace,hairpin}/{laplace,hairpin}.csv` |

All code paths are under `tools/paper_figs/`.

## Versions of 28 December 2026 (not yet in the paper)

The networks and the EM kernels behind the figures above were trained again (E145–E153). `make paper-figures-new` first
computes the readers' tables (`outputs/E*_read`, not in git; it needs the raw recordings from `tools/fetch_data.py`) and then draws the new versions, with
`tools/paper_figs/figs_v8.py`; the kernels come from `figs_kern152.py`.

| figure of the paper | new version | networks | kernels |
|---|---|---|---|
| Fig. 1 | `fig_summary_v11` | E147 | E152 |
| Fig. 4 | `fig_results_all_v3` | E147 | E152, alanine E153 |
| Fig. 5 | `fig_nonmarkov_fgn_v3` | E147 | E83, E127 |
| Fig. 10 | `fig_kernels_v10` | none | E152 |
| Fig. 11 | `fig_clean_vs_em_v3` | none | E152 |
| Fig. 12 | `fig_wall_v3` | E147, times E149 | E152 |
| Figs. 13, 14 | `fig_other_laplace_v3`, `fig_other_real_v3` | E147 | E152, E153 |
| Fig. 16 | `fig_d128_v3` | E147 | E152 on the synthetic data, E118 on the recordings |
| Fig. 19 | `fig_memorization_v8`, `fig_nn_distributions_v3` | E150 | E117, E130 |
| new | `fig_kernel_vs_data_v2` (the learned kernel beside the data's histogram) | none | E152 |
| Figs. 6, 15, 17, 18 | `fig_applications_v5`, `fig_length_dsm_v3`, `fig_generation_v3`, `fig_forecast_v8` | E148 | E154, still running |

## Earlier figures and tables

The builders of earlier drafts still run, but `draft.tex` no longer includes what they write: `fig_results_e93` (the
results figure until 14 Dec, now `fig_results_all`), `fig_families_main` (now `fig_kernels_v8`), `fig_applications`
and `fig_applications_v2` (now `fig_applications_v4`), and the table scripts `tab_all.py` (Table 1; `--with-calcium`
adds a calcium-imaging row), `tab_networks.py`, `tab_real.py`, `tab_e106.py` and `tab_e109.py`.

## Style

Shared settings (fonts, panel boxes, colours, the save step that rejects prose inside a chart) live in
`tools/figstyle.py` and at the top of `make_paper_figures.py`; the rules are in `docs/FIGURE_TABLE_STANDARDS.md`. The
December figures (`figs_v6.py`, `figs_v6_gen.py`) add a box style on top: ticks inward on all four sides, minor ticks,
the interquartile range over seeds as a band around each curve, and the reference (the Bayes loss subtracted, or the
linear denoiser) as a dashed line. A figure is copied to Overleaf by hand, into the folder the table above names. The
paper never edits a generated file: change the generator, rebuild, copy.
