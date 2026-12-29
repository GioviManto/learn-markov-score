# Guide for an agent (or a person) opening this repository

State of 29 December 2026. It covers what was asked in the call of 16 December 2026 and in Jérôme's email of the same day,
where each answer is, how to check it, and what must not be quoted any more.

**The project in three lines.** The clean sequences are a Markov chain. The denoiser is belief propagation (BP) on a grid
around a learned transition kernel K(a′|a), a network of 337 parameters. The question is when this beats standard denoisers,
and what happens when the data are not first order.

## 1. Set up and check

```bash
make install && .venv/bin/pip install -e ".[nn]"
make check            # every frozen output still has its registered SHA-256
make test-fast        # about a minute
make note-figures     # simpler versions of Figs. 1, 5, 7 and 11 of the note of 29 December, from the frozen outputs
```

"Note" below is the PDF of 29 December that Giovanni sent. Its main numbers come from [note_2026_12_28.py](../tools/paper_figs/note_2026_12_28.py), which
prints them. Its figures are in [reports/note-2026-12-28](../reports/note-2026-12-28).

Every experiment `EN` has the same four pieces, so any row below can be checked in the same way:

| piece | where |
|---|---|
| question, predictions, outcome | `experiments/registry/EN.json` (index: [REGISTRY_INDEX.md](REGISTRY_INDEX.md)) |
| code that produced the data | `experiments/eN_*.py` |
| frozen data | `outputs/hpc_EN*/` |
| reader, committed before the data | `PYTHONPATH=src .venv/bin/python tools/core/read_eN.py` |

A reader exits with status 1 when a gate fails. On a fresh clone four of those named below do, all for known reasons:

- **E127**: its networks differed from E83's on another machine. They are replaced by E145 and E147; its kernels reproduce exactly.
- **E138 and E146**: they need arrays that are not in git (section 6, point 5). With the files they pass.
- **E152**: gate G4 fails as worded; the reason, and why the results are used, are in its registry entry.

## 2. What was asked, and the answer

"Direct" means the kernel fitted by maximum likelihood on clean sequences and run forward as a chain. "Through diffusion"
means the same kernel fitted by EM on noised sequences and sampled by reverse diffusion.

| request | answer | figure | experiments |
|---|---|---|---|
| Marc: does diffusion with our kernel capture more than the same kernel fitted directly? | No on the DNA hairpin (0.4 ms steps) and on fractional Gaussian noise with 0.4 < H < 0.6: the same correlations and the same folded and unfolded times within the errors. On calcium the difference is too small to claim. | note, Figs. 1 and 2 | E125, E129, E131 |
| Jérôme: can the two still differ in practice? | A little. The sampler loses 1–2% of the variance. At equal n the kernel fitted through diffusion has the larger error; both go to the best first-order chain. | note, Fig. 2 | E133, E135, [e133_dsm.py](../tools/core/e133_dsm.py) |
| The same where first order is clearly wrong | The two fits differ: through diffusion the long time scales are better and the short ones worse (hairpin at 0.1 ms, turbulence at small steps). It is another compromise, not extra memory. | | E125, E134 (branch, section 5) |
| Jérôme: add a small global correction to the local denoiser | It works. Seven numbers measured on the training sequences put the first-order kernel below every network on fractional noise for H from 0.3 to 0.7 (8 of 8 seeds), not at 0.8 and 0.9. It costs nothing on the Laplace chain, the field and the hairpin. On calcium it helps on 3 of 10 datasets. | note, Figs. 4 and 5 | E155, [autocorr_correction.py](../src/markov_score/autocorr_correction.py) |
| The correction as a small network | Also works: on calcium with 512 windows the loss falls by about 10%, to the level of the best network. Its generated calcium sequences vary too much, so it is a good denoiser but not yet a good generator. | note, Fig. 6 | E100, E138, [hybrid.py](../src/markov_score/hybrid.py) |
| Fractional noise close to H = 1/2 | The plain first-order kernel is the best model only at H = 1/2. | note, Fig. 3 | E127, E145, E147 |
| Dwell times, folded and unfolded | Mean folded time 28.6 ms (direct), 29.5 (diffusion), 22.8 ± 4.1 (data); unfolded 27.3, 28.2, 29.3 ± 5.2. | note, Fig. 1(b, c, e) | E125, [dwell_stats.py](../experiments/dwell_stats.py) |
| Jérôme: the full distribution of distances to the training set | The kernel and the window CNN do not copy. The transformer and the global MLP do after very long training, but not at the checkpoints we use. | note, Figs. 10 and 11 | E120, E130, E150, E151 |
| Error bars on every curve; the learned kernel beside the data's histogram; the number of parameters | Done in the new figures (section 4). | note, Figs. 8 and 9 | E147–E153 |
| Marc: Lagrangian turbulence | At time steps of about 5 τ_η a first-order chain is nearly enough. At 1 τ_η it is not. | note, Fig. 12 | E134 (branch, section 5) |

## 3. The networks were trained again, and the main claim changed

Until 26 December the networks kept their last weights, with no running average, and had one size. Some EM fits of the kernel
had also stopped too early. Everything was trained again: three sizes, three step sizes, averaged weights, the checkpoint
chosen on validation sequences (E145–E149), and new kernels (E152, E153). The networks are now much better (note, Fig. 7).

Best network against the kernel, sequences of 32 sites, n from 32 to 2,048 (excess DSM = loss minus Bayes loss):

| the kernel learned from | Laplace chain (six networks) | Allen–Cahn field (three networks so far) |
|---|---|---|
| noisy sequences (EM) | excess 2.4–3.0 times higher; needs 3–4 times the sequences | slightly better at n = 32; from n = 128, excess 1.8–2.8 times higher; needs 2–4 times the sequences |
| the same clean sequences | excess 13–17 times higher; needs about 32 times the sequences at n = 32 | excess 6–40 times higher; needs 24 and 40 times the sequences at n = 32 and 128 |

So "one to two orders of magnitude fewer sequences" holds only when both learn from the same clean sequences. On the hairpin
the kernel is the best model up to 64 windows. On calcium it ties with the transformer at 16 windows, and the best network is
better from 32 on.

**Do not quote these any more:**

- Any network number from E57–E59, E61, E62, E64–E67, E69, E72–E74, E81–E83, E92–E96, E98, E106, E108, E110–E112, E118, E119,
  E121, E122, E127 and E138. Where a comparison was run again it is in E145–E151. The other results of these experiments (kernels,
  exact scores, data statistics) stand, except the EM kernels of E56 and E93–E95, replaced by E152, and the alanine kernels of
  E106 and E109, replaced by E153.
- The transformer's sharp rise beyond the length it was trained on (E109, E110): it came from position biases that were never
  trained (E119, then E148).
- The comparisons with networks now in the paper draft.

## 4. Figures

| command | what it draws |
|---|---|
| `make note-figures` | simpler versions of Figs. 1, 5, 7 and 11 of the note |
| `make paper-figures` | the figures as they are in the paper draft today (networks before the retraining) |
| `make paper-figures-new` | the versions that will replace them, into `reports/paper-figures/twocol/` |

`fig_kernel_vs_data_v2` and Figure 6 also need the raw recordings: run `python tools/fetch_data.py` first. The new
figures on longer sequences, generation, forecasts and applications use the kernels of E154 and the networks of E148.
[PAPER_FIGURES.md](PAPER_FIGURES.md) maps every figure to its code and inputs.

## 5. Not finished, or not on `main`

| what | state on 29 December |
|---|---|
| E147x: the networks with the most data, trained four times longer | read on 29 December, after the note was sent; it changes a few numbers of the note: on the field the best network needs 2–4 times the sequences (the note says 2–5); from the same clean sequences 32 times on the Laplace chain at n = 32 (33) and 40 on the field at n = 128 (43); and with 32,768 sequences the transformer's excess loss is 8 and 15 times lower than in the draft (7 and 12). With 32,768 sequences the networks are still improving slowly |
| E156: three more networks (BiGRU, TCN, U-Net) on the field | running; until it is read, write "three networks" for the field |
| E101: a two-dimensional hidden state for calcium | running |
| E134: Lagrangian turbulence | read; branch `claude/e134-turbulence-2026-12-20` |
| `gridbp`, a fast package with a kernel that chooses itself (E139–E144; note, Figs. 13 to 15) | read; branch `claude/adaptive-bp-2026-12-22` |
| Notebooks that follow the paper, and pilots on real data | branch `claude/notebooks-pilots-2026-12-28` |

An experiment that is registered but not read has no result. Do not infer one from files in `outputs/`.

## 6. Rules when working here

1. Numbers come from frozen outputs. `make check` must pass before and after a change.
2. Do not edit a script that produced a frozen output, and do not overwrite an output. A new run is a new experiment id,
   registered in `experiments/registry/` before its code, with its reader committed before the data.
3. The measure is the DSM loss, or the DSM loss minus the Bayes loss. Memorization uses the distance to the nearest training
   window, always next to the same distance for new data.
4. All models of a figure share the test sequences, the seeds and the numbers of training sequences.
5. Large arrays are not in git. Their checksums are in each folder's `manifest.sha256` or in
   [outputs/LOCAL_ONLY.sha256](../outputs/LOCAL_ONLY.sha256). Ask Giovanni for the files.

Read next: the code tour in the [README](../README.md), the definitions in [NOTATION.md](NOTATION.md), and the full rules in
[EXPERIMENTAL_CONTRACT.md](EXPERIMENTAL_CONTRACT.md).
