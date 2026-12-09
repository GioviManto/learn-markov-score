# The paper's figures and tables: code and data

Every figure and table that `draft.tex` includes can be rebuilt from this repository with one command. On 9 Dec 2026, a clean
checkout gave pixel-identical PDFs and byte-identical `.tex`/`.tikz` files to the copies in the Overleaf project.

## Setup

```bash
make install && .venv/bin/pip install -e ".[nn]"
python tools/fetch_data.py       # the three public data sets behind Fig. 8 (~50 MB) -> ../data-external, checksums checked
brew install tectonic            # only for the three TikZ diagrams
```

Only Figure 8 (`fig_applications`) needs data that is not in git. `tools/fetch_data.py` downloads it into
`../data-external` (next to the repository, where the builder looks; elsewhere: `--dest DIR` and
`export MSD_DATA_EXTERNAL=DIR`) and checks every file against the checksum the experiments registered:

| folder | source | used by |
|---|---|---|
| `pymbar-hairpin-20R55_4T/` | [pymbar](https://github.com/choderalab/pymbar) constant-force optical-trap example (MIT licence) | E98, E106, E109, Fig. 8(b) |
| `spikefinder/` | Spikefinder training set (Berens et al. 2018), `spikefinder.train.zip`, unzipped | E88, E96, E97, E99, E109, Fig. 8(c) |
| `mdshare-alanine-dipeptide/` | mdshare, alanine dipeptide backbone dihedrals (FU Berlin) | E106, E109, Fig. 8(d) |
| `zenodo-14931759-colloid-periodic/` | Zenodo 14931759, with `--with-colloid` (a 510 MB archive) | E106 only |

## Build

```bash
make paper-figures               # writes reports/paper-figures/twocol/
```

This runs `tools/paper_figs/make_paper_figures.py --layout twocol --font times` on the twelve figures, with the paper's
notation (`MSD_NSYM=n`: n samples and d sites; `MSD_TIME=t/T`: time axes in t/T), then the four table scripts. One
figure can be rebuilt by name:

```bash
MSD_NSYM=n MSD_TIME=t/T .venv/bin/python tools/paper_figs/make_paper_figures.py --layout twocol --font times fig_results_e93
```

Each generator prints the numbers it draws. The Overleaf project keeps its copies under `figures/<folder>/`, and the
build writes them to `reports/paper-figures/twocol/<file>`; the table below pairs the two.

## Map

Every input listed is in git under `outputs/`. Most are frozen run outputs, whose hashes `make check` verifies. Three
are DSM rescorings of frozen runs, written by `tools/core/e86_dsm.py`, `e91_dsm.py` and `read_e108.py` (`E86_dsm`,
`E91_dsm`, `E108_dsm`), and `frozen/exp_18` comes from the thesis archive. The run ids (E55, E93, …) are described in
`experiments/registry/<id>.json` and `docs/EXPERIMENT_REGISTRY.md`.

| paper | file in Overleaf | builder name → output | code | inputs |
|---|---|---|---|---|
| Fig. 1 `fig:summary` | `draft-dec06/fig_summary.pdf` | `fig_summary_v9` → `fig_summary_v9.pdf` | `figs_v5.py:1659` | `hpc_E55_kern_T0.3_h1_L32/kernels.csv`, `hpc_E93_{laplace,field}_d32*/rows.csv`, `hpc_E94_s*/rows.csv` |
| Fig. 2 `fig:locality` | `draft-27nov/fig_locality.pdf` | `fig_locality` | `make_paper_figures.py:126` | none (closed form) |
| Fig. 3 `fig:grid-vs-gaussian` | `draft-27nov/fig_closure_cost.pdf` | `fig_closure_cost` | `figs_v5.py:657` | none (computed on the fly) |
| Fig. 4 `fig:em-loop` | `draft/fig_em_loop.tikz` | `fig_em_loop` | `figs_v2.py:133` | none (TikZ) |
| Fig. 5 `fig:families-main` | `draft-updated/fig_families_main.pdf` | `fig_families_main` | `figs_v3.py:150` | `hpc_E56_s{0,4,8,12}/densities.csv`, `frozen/exp_18/innovation_density.csv` |
| Fig. 6 `fig:results` | `draft-dec06/fig_results.pdf` | `fig_results_e93` → `fig_results_e93.pdf` | `figs_v5.py:1134` (draws with `_fig_results`, l. 350) | `hpc_E93_{laplace,field}_d32*/rows.csv` |
| Fig. 7 `fig:nonmarkov-fgn` | `draft-dec06/fig_nonmarkov_fgn.pdf` | `fig_nonmarkov_fgn_dsm` → `fig_nonmarkov_fgn.pdf` | `figs_v5.py:778` | `E89/dsm.csv`, `E86_dsm/dsm.csv`, `E91_dsm/dsm.csv`, `E108_dsm/dsm.csv` |
| Fig. 8 `fig:applications` | `draft-dec08/fig_applications.pdf` | `fig_applications` | `figs_app.py:178` | `hpc_E55_kern_T0.3_h1_L32`, `hpc_E96_kern_{a,b}`, `hpc_E98_kern` (`kernels.csv`), and the raw data above |
| Table 1 `tab:all` | `draft-dec08/tab_all_dsm.tex` | `tab_all.py` → `tab_all_dsm.tex` | `tab_all.py` | `hpc_E93_*_d32*/rows.csv`, `hpc_E98_kern/kernels.csv`, `hpc_E98_nets/{nets,ref,check}.csv` |
| App. `fig:factor-graph` | `draft/fig_factor_graph.tikz` | `fig_factor_graph` | `figs_v2.py:128` | none (TikZ) |
| App. `fig:routes` | `draft/fig_routes.tikz` | `fig_routes` | `figs_v2.py:137` | none (TikZ) |
| App. `fig:clean-vs-em` | `draft-dec06/fig_clean_vs_em.pdf` | `fig_clean_vs_em_e93` → `fig_clean_vs_em_e93.pdf` | `figs_v5.py:1144` | `hpc_E93_{laplace,field}_d32*/rows.csv` |
| App. `fig:wall` | `draft-updated/fig_wall.pdf` | `fig_wall_dsm` → `fig_wall.pdf` | `figs_v5.py:1066` (draws with `_step_figure_dsm`, l. 1031) | `hpc_E63/timing.csv`, `hpc_E94_s*/rows.csv` |
| App. `tab:six-networks` | `draft-dec08/tab_networks.tex` | `tab_networks.py` | `tab_networks.py` | `E89/dsm.csv` |
| App. `tab:hairpin`, `tab:calcium` | `draft-dec05/tab_{hairpin,calcium}_dsm.tex` | `tab_real.py` | `tab_real.py` | `hpc_E98_kern`, `hpc_E98_nets`, `hpc_E96_kern_{a,b}`, `hpc_E96_nets`, `hpc_E96_ref` |
| App. `tab:alanine` | `draft-dec08/tab_alanine_dsm.tex` | `tab_e106.py` → `tab_alanine_dsm.tex` | `tab_e106.py` | `hpc_E106_{kern_1d,kern_2d,prep,tfm,unet_a,unet_b}` |

All code paths are under `tools/paper_figs/`. The appendix table `tab:networks` is typed in `draft.tex`; no script
writes it.

`tab_all.py --with-calcium` writes `tab_all_dsm_calcium.tex`: Table 1 with a calcium-imaging row (E96, median over 4
seeds per recording, mean over the 10 recordings).

## Proposed updates, not yet in draft.tex

| what | builder | inputs |
|---|---|---|
| Table 1 with a calcium-imaging row | `tab_all.py --with-calcium` → `tab_all_dsm_calcium.tex` | as Table 1, plus `hpc_E96_kern_{a,b}`, `hpc_E96_nets`, `hpc_E96_ref` |
| Fig. 8 with a row generated by the neural kernel, Allen–Cahn in 1-D | `fig_applications_v2` (`figs_app.py`) | as Fig. 8, plus E109's `long/` sequences (`outputs/hpc_E109_*`, once E109 is frozen) |
| generation: kernel against transformer, d = 32 and 128 | `tab_e109.py` → `tab_e109_gen{,_d128}.tex` | E109's `e109.csv`, through `tools/core/read_e109.py` |

## Style

Shared settings (fonts, panel boxes, colours, the save step that rejects prose inside a chart) live in
`tools/figstyle.py` and at the top of `make_paper_figures.py`; the rules are in `docs/FIGURE_TABLE_STANDARDS.md`. A
figure is copied to Overleaf by hand, into the folder the table above names. The paper never edits a generated file:
change the generator, rebuild, copy.
