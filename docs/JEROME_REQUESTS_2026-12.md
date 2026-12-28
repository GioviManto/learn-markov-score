# Requests of 9 Dec 2026 (Jérôme): status and where everything is

> **Superseded in part on 28 Dec 2026.** Every network was trained again, and the network numbers below are too high. The
> transformer's rise from 32 to 128 sites (section 8) came from position biases that were never trained. The current state,
> with the requests of 16 December, is in [AGENT_GUIDE.md](AGENT_GUIDE.md).

Eight requests about the paper (the neural Markov kernel learned through BP, against a transformer). For each: what was
asked, what was done, the files, and the status. Status words: **done** = frozen and read (passes `make check`);
**running** = registered and submitted, no results yet; **paper** = a decision for the paper draft, which is not in
this repository.

Every experiment follows docs/EXPERIMENTAL_CONTRACT.md: registered in `experiments/registry/EXXX.json` (hypothesis,
predictions, gates) before any code; outputs frozen by hash; read by `tools/core/read_eXXX.py`, which was written
before the data existed. A registry's `status` and `outcome` fields hold the verdicts.

## 1. Repository up to date, data to remake the figures (done)

```
make install && .venv/bin/pip install -e ".[nn]"
make check                    # every frozen output matches its registry hash
python tools/fetch_data.py    # the public real data (hairpin, calcium, alanine; ~50 MB), checksums checked
make paper-figures            # every figure and table of the paper, into reports/paper-figures/twocol/
```

`docs/PAPER_FIGURES.md` maps each figure and table to the function that draws it and the result files it reads.
On a fresh clone the output is identical to the paper's copies.

## 2. draft-updated.tex is obsolete (paper)

It's a file in the paper's Overleaf project, not in this repo.

## 3. Meeting with Marc (not a repository item)

## 4. Why the Gibbs form K(a'|a) ∝ exp(−E_θ(a, a')); is it standard? Try an MDN (done, no new run)

- **Why:** on the grid the Gibbs form is a softmax over the grid points, so positivity and the normaliser are exact (a finite sum). It is a conditional energy-based model.
- **Precedent:** the closest precedent is HMMs with locally normalised log-linear or neural transitions trained by EM. Their M-step gradient is observed minus expected features, as here (Berg-Kirkpatrick et al., NAACL 2010; Tran et al., 2016).
- **MDN:** already run.
  - Allen–Cahn (E95: `outputs/hpc_E95_*`, n = 2048, four temperatures, 8 seeds): an MDN with a-dependent weights, means and widths has 2.2–3.1× the kernel's excess loss. The kernel is lower in 7–8 of 8 seeds, with 337 parameters against 1,516. The MDN still beats the transformer by 2–4×.
  - Laplace chain (E56: `outputs/hpc_E56_*`): the kernel beats the MDN in 16 of 16 seeds.

## 5. Generate samples with the Table 1 kernel and transformer, including calcium (done: E109)

- **Code and data:** `experiments/e109_generation_paper.py`, registry `E109.json`, reader `tools/core/read_e109.py`; outputs in `outputs/hpc_E109_{synth,real,ala}/` (`e109.csv`; `samples/`, `long/` and `models/` hold the sequences and networks).
- **Protocol:** the same sampler for both models: 400 levels from t = 3 to 0.005. The transformer is the paper's, retrained with t log-uniform on [0.005, 3] so that it can sample.
- **Score:** `pair_sw2` is the sliced W2 between generated and held-out pairs of consecutive values. The floor is the same distance between two independent held-out sets.
- **Table:** `reports/paper-figures/twocol/tab_e109_gen.tex` (from `tools/paper_figs/tab_e109.py`). Windows of 32, seed medians, lower is better:

| data, n | kernel | transformer | floor |
|---|---|---|---|
| Laplace, 32 / 2048 | 0.134 / 0.048 | 0.272 / 0.200 | 0.035 / 0.031 |
| Allen–Cahn 1-D, 32 / 2048 | 0.117 / 0.027 | 0.245 / 0.109 | 0.019 / 0.024 |
| hairpin, 16 / 256 | 0.340 / 0.205 | 0.481 / 0.258 | 0.162 |
| calcium, 16 / 512 | 0.674 / 0.277 | 0.447 / 0.200 | 0.164 |
| alanine, 16 / 4096 | 0.322 / 0.251 | 0.414 / 0.274 | 0.136 |

- **Reading:** the kernel is better on 4 of 5 datasets; on calcium the transformer is better, which fits calcium not being first-order.
- **Caveats** (E109.json `outcome`):
  - Seed-paired wins are 5–7 of 8 on the synthetic data, not unanimous.
  - Gate G2 failed slightly: with the true kernel the sampler sits above the floor on Allen–Cahn. So the synthetic generation verdicts are provisional.

## 6. Calcium in Table 1 (done; paper)

`python tools/paper_figs/tab_all.py --with-calcium` writes `reports/paper-figures/twocol/tab_all_dsm_calcium.tex`. DSM loss, mean over the 10 recordings:

| n | kernel | MLP | window CNN | transformer |
|---|---|---|---|---|
| 16 | **0.166** | 0.247 | 0.181 | 0.170 |
| 512 | 0.161 | 0.161 | 0.164 | **0.145** |

It's not yet in the paper draft.

## 7. Fig. 8 with a row of generated series and Allen–Cahn in 1-D (done; paper)

`reports/paper-figures/twocol/fig_applications_v2.pdf`, drawn by `fig_applications_v2` in `tools/paper_figs/figs_app.py`. The generated row is one long sequence from the d = 32 kernel at each panel's length (200 to 750 steps), from E109's `long/`. The calcium row is the weakest: its transients are smaller and noisier than the real ones. It's not yet in the paper draft.

## 8. d = 32 windows are small: use d = 128, or reuse the kernel at longer lengths (done to 128; running beyond)

The kernel is the same at every link, so a kernel learned on d = 32 runs at any length without retraining.

- **E109, denoising:** from d = 32 to d = 128 (DSM, largest n), the kernel stays flat or drops slightly; the transformer rises on every dataset.

| data | kernel 32 → 128 | transformer 32 → 128 |
|---|---|---|
| Laplace | 0.2740 → 0.2701 | 0.2757 → 0.3513 |
| Allen–Cahn | 0.2635 → 0.2619 | 0.2648 → 0.4646 |
| hairpin | 0.2486 → 0.2426 | 0.2538 → 0.3495 |
| calcium | 0.1653 → 0.1564 | 0.1575 → 0.3103 |
| alanine | 0.2565 → 0.2545 | 0.2584 → 0.2970 |

  On synthetic data the d = 32 kernel scored at d = 128 is within 0.11% (Laplace) and 0.04% (Allen–Cahn) of a kernel trained at d = 128 (E93).
- **E109, generation at 128 sites:** the kernel is better on every dataset at both n (`tab_e109_gen_d128.tex`). Examples at the largest n: Laplace 0.035 vs 0.457, Allen–Cahn 0.042 vs 0.300, hairpin 0.168 vs 0.560. On alanine the transformer's long samples get stuck in one basin.
- **Running** (registered 10 Dec 2026, submitted to the cluster; no results yet). Each experiment has its registry, driver and reader:
  - **E110, long sequences** (`e110_long_sequences.py`):
    - d = 32 kernel at L = 128, 512, 2048 on all five datasets.
    - Rivals: the transformer trained at 32, a window CNN, and transformers trained at 128 and 512 (synthetic).
    - Measures: DSM loss and generation at each L, autocorrelation to lag 256, and dwell-time laws.
  - **E111, position-dependent kernels** (`e111_position_kernels.py`):
    - Chains whose law changes along the sequence: stationary, drift, switch, period 8 and period 12.
    - Kernels: a shared kernel, and kernels taking the position as relative (stretched), absolute (continued) or periodic (Fourier) input.
    - Networks: CNN and transformer, each with and without position input.
    - Measures: generation at L = 32 and extrapolation to 128.
  - **E112, conditional generation** (`e112_conditional_generation.py`):
    - Tasks: forecasting, gap-filling and long forecasting.
    - Methods: the kernel conditioned exactly by BP (`src/markov_score/grid_condition.py`), against the replacement method for the transformer.
    - Scores: CRPS, energy score, and in-range coverage (calibration).

## References

- T. Berg-Kirkpatrick, A. Bouchard-Côté, J. DeNero, D. Klein. Painless unsupervised learning with features. NAACL 2010.
- K. M. Tran, Y. Bisk, A. Vaswani, D. Marcu, K. Knight. Unsupervised neural hidden Markov models. SPNLP workshop, 2016.
