# Learning a Markov kernel through the noise

[![ci](https://github.com/GioviManto/learn-markov-score/actions/workflows/ci.yml/badge.svg)](https://github.com/GioviManto/learn-markov-score/actions/workflows/ci.yml)

Research code for the paper on **belief propagation (BP) around a learned Markov kernel**. Diffusion noise hides the
local dependencies of a first-order Markov chain, but the posterior of the clean sequence given the noisy one keeps a
tree-shaped factor graph, so BP computes the exact, Bayes-optimal score for any transition kernel. With the messages on
a grid, the denoiser needs only the kernel, which is learned from noisy sequences by expectation–maximisation, possibly
as a small neural network. On Laplace chains it needs three to four times fewer training sequences than the best of six
deep denoisers, although it learns from noisy sequences and they learn from clean ones; from the same clean sequences the
gap grows to a factor of about thirty on small training sets. On the stochastic Allen–Cahn field the picture is similar
from 128 sequences on. It is also applied to real recordings: a DNA hairpin in an optical trap, calcium imaging and alanine
dipeptide.

**New here, or working with an agent? Start from [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md):** the latest results, where
each one is, how to check it, and which older numbers are superseded.

The paper is written by hand in a separate Overleaf-synced repository
([GioviManto/learn-markov-score-paper](https://github.com/GioviManto/learn-markov-score-paper)). This repository holds
the code, the experiments and the frozen evidence behind every number in it.

## Getting started

```bash
make install                         # .venv with the library and the test tools
.venv/bin/pip install -e ".[nn]"     # PyTorch (CPU), for the networks and the neural kernel's training
make test-fast                       # ~1 min
make check                           # every frozen output still matches its registered SHA-256
python tools/fetch_data.py           # the public real-data sets that are not in git (~50 MB) -> ../data-external
                                     # (E123's smFRET zip, Zenodo 7273266: set MSD_SMFRET_DIR)
make paper-figures                   # every figure of the paper -> reports/paper-figures/twocol/
make note-figures                    # the results since 16 Dec 2026 -> reports/note-2026-12-28/
```

[docs/PAPER_FIGURES.md](docs/PAPER_FIGURES.md) maps each figure of the paper to its code and data.
`make paper-figures` reproduces the copies in the paper exactly (checked from a clean checkout on 14 Dec 2026). TikZ
figures need `tectonic`. The networks and kernels behind them have been trained again since: `make paper-figures-new`
draws the versions that will replace them.

To re-run or extend an experiment: each `experiments/eNN_*.py` takes `--quick` for a smoke pass; full runs go to the
cluster ([hpc/README.md](hpc/README.md)); every experiment is registered in `experiments/registry/` before it runs
([docs/REGISTRY_INDEX.md](docs/REGISTRY_INDEX.md)), and its reader is `tools/core/read_eNN.py`.

## Read the code in this order

| step | file | what you learn |
|---|---|---|
| 1 | [bp_minimal.py](src/markov_score/bp_minimal.py) | the whole algorithm in 30 lines: sum-product on a chain, messages on a grid |
| 2 | [test_bp_minimal.py](tests/test_bp_minimal.py) | it equals the production BP to 1e-10 and the closed form on the Gaussian chain |
| 3 | [noising.py](src/markov_score/noising.py), [priors.py](src/markov_score/priors.py) | the Ornstein–Uhlenbeck channel and the clean chains (Gaussian, Laplace, mixture) |
| 4 | [bp_grid.py](src/markov_score/bp_grid.py) | production BP: messages as densities on a truncated grid |
| 5 | [em.py](src/markov_score/em.py), [kernels.py](src/markov_score/kernels.py) | EM through BP: E-step statistics (Fisher's identity) and the kernel M-steps |
| 6 | [energy_kernel.py](src/markov_score/energy_kernel.py) | the paper's neural kernel: K(a′\|a) ∝ exp(−E_θ(a, a′)), normalised over the grid (a softmax) |
| 7 | [field.py](src/markov_score/field.py), [pair_energy_kernel.py](src/markov_score/pair_energy_kernel.py) | the Allen–Cahn chain and its 5-parameter site-energy kernel |
| 8 | [make_paper_figures.py](tools/paper_figs/make_paper_figures.py) | how each paper figure is produced from frozen outputs |

[src/markov_score/README.md](src/markov_score/README.md) says what "exact" means here and what is only a quadrature.
[examples/minimal](examples/minimal) is a ten-minute self-contained demonstration.

## Generation and memorization

| file | what it does |
|---|---|
| [e109_generation_paper.py](experiments/e109_generation_paper.py) | the diffusion sampler shared by every model; for the kernel, the posterior mean by grid BP (`grid_pm`, `measured_pm`) |
| [e112_conditional_generation.py](experiments/e112_conditional_generation.py) | gap filling and forecasting: the condition enters BP exactly |
| [e117_memorization_dynamics.py](experiments/e117_memorization_dynamics.py) | training far past the selected checkpoint; copies, distance ratio and the nearest-neighbour divergence |
| [e120_nn_distributions.py](experiments/e120_nn_distributions.py) | App. B.4 of Garnier-Brun et al. (2026): generation at every checkpoint, every nearest-training distance kept (E121 reuses it across n) |
| [e122_sample_split.py](experiments/e122_sample_split.py) | two models trained on disjoint data (Kadkhodaie et al., 2024), and noise-and-denoise U-turns |
| [e124_end_prior.py](experiments/e124_end_prior.py) | the law of the first site in the sampler: the kernel's stationary law can sit at the grid edge; N(0, 1), the training law, does not |

## Layout

```
src/markov_score/   the library (BP, EM, kernels, priors, field, baselines)
experiments/        one script per registered experiment, frozen_config.py, registry/<id>.json (the ledger)
outputs/            frozen/ (imported evidence) and <id>/ (registered runs, hash-pinned by the registry)
tests/              the executable audit: identities, oracles, provenance, one test per claim that was once wrong
tools/              freeze.py + registry.py (the evidence gates), paper_figs/ (the paper's figures), core/ (readers per
                    experiment), fetch_data.py (the external data sets)
hpc/                SLURM submit/deploy/fetch for the Bocconi cluster (cluster coordinates come from the environment)
reports/            core/ (tables and figures of the paper's core), numbers/, paper-figures/ (generated PDFs)
docs/               the ledgers: registry, contract, metrics, notation, theory notes, negative results, paper core
examples/minimal/   the 10-minute demonstration
archive/            everything not in the working paper (kept, restorable with one `git mv`; see archive/README.md)
calls/              local only, gitignored: what Jérôme and Marc asked for
```

## The rules that keep the evidence honest

1. **A number enters the paper only from a frozen output** (`docs/EXPERIMENTAL_CONTRACT.md`). `tools/freeze.py`
   pins each file by SHA-256; `make check` fails on any byte change.
2. **A re-run is a new experiment id, never an overwrite.** Do not edit a script that produced a frozen output; even a
   comment makes the provenance check report a dirty tree.
3. **Before moving or deleting anything under `outputs/`, run `make check`** and again afterwards.
4. Figures and tables follow [docs/FIGURE_TABLE_STANDARDS.md](docs/FIGURE_TABLE_STANDARDS.md).

## What is where in the science

[docs/PAPER_FIGURES.md](docs/PAPER_FIGURES.md) maps the paper's figures to their experiments and frozen outputs.
[docs/REGISTRY_INDEX.md](docs/REGISTRY_INDEX.md) lists every registered experiment with its stage and verdict,
generated from `experiments/registry/<id>.json`, which holds each one's hypothesis, predictions, outcome and file
hashes.
[docs/THEORY_NOTES.md](docs/THEORY_NOTES.md) and [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md) hold the
derivations and the hypotheses that failed.

Licence: see [LICENSE-NOTE.md](LICENSE-NOTE.md).
