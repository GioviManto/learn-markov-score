# gridbp

Exact denoising of Markov chains under diffusion noise. A clean chain `a_1, ..., a_L` with transition kernel `K` is seen as
`x_i = alpha a_i + sqrt(delta) z_i`; belief propagation on a grid gives `E[a | x]`, and so the score, without a trained network.
When `K` is unknown, EM learns it from the noisy sequences alone.

```bash
pip install -e packages/gridbp        # numpy and torch
```

## Use

```python
import gridbp

model = gridbp.fit_auto(X, alpha, delta)      # X (n, L) noisy sequences; alpha, delta: one number, or one per sequence
a_hat = model.denoise(Y, alpha, delta)        # posterior means
score = model.score(Y, alpha, delta)          # (alpha E[a | y] - y) / delta
model.report                                  # what was chosen, and the evidence of every candidate
```

`delta` is the total noise variance: with measurement noise of variance `s2` on the clean values, pass `delta + alpha**2 * s2`.

| Choice | How it is made |
|---|---|
| half-width of the grid | range of the least noisy quarter of the sequences and of any value that stands clear of its noise, plus a margin; widened later if a sequence to denoise leaves it |
| number of points | one step per noise width, three per typical jump of the chain; doubled until the held-out score stops moving, at most `max_points` |
| kernel family and size | best score on held-out sequences, five folds; `criterion` says which score |
| number of EM steps | the same score, at a ladder of steps |
| shared grid or one window per site | per call: windows when the noise is too small for a shared grid |
| order of the chain (`max_order=2`) | second order if a correction that sees one more step back beats the same correction without it by two standard errors of held-out evidence |

Three scores, none of which needs clean data:

- `"evidence"` (the default): the probability the kernel gives the held-out sequences.
- `"denoising"`: noise the held-out sequences once more, to the levels the model will be used at (`levels=[(alpha, delta), ...]`), and
  predict the noise that was added.
- `"noisy evidence"`: the probability of those noisier copies.

Experiment E143 compared them on the same fits. Evidence and denoising choose equally well on the synthetic chains, and no score is clearly
better on real data, so the default is the evidence, which needs no levels. A hand-set kernel that stops its training on 256 validation
sequences is still a little better: 6% of the excess loss on the synthetic chains, 1% of the loss on real data (0.4% above 16 training
sequences; E143 with the ten refits of E144). With such a validation set, choosing among the same families by its denoising loss is better
than either: 39% below the hand-set kernel's excess on the synthetic chains, 1% below its loss on real data. `model.report["grid_settled"]` is false, with a warning, when the answer still depended on the grid at `max_points`.

No mixture component may be narrower than the grid spacing. A narrower one no longer has mass one on the grid (up to 20 was seen), so its
evidence is too high, and data with long flat stretches drive EM exactly there. The other families are normalised on the grid itself.

Kernel families (`gridbp.families.make`): `mixtureC` (autoregressive, C Gaussian components), `energyH` (neural kernel, two layers of H
units), `mdnC`, `fourierM` and `splineM` (free shift densities), `tiltCxH` (a fitted mixture times a neural factor).

## Many fits at once

`em.fit` takes a list of problems (datasets, seeds, training sizes, folds) and runs them as one batch, each with its own grid and
parameters. The results are the same as one by one.

**One GPU: stack.** A small fit cannot fill a GPU. Time of one E-step per fit, 401 points, 32 sites, double precision, on an H200:

| Training sequences | alone | stacked |
|---|---|---|
| 32 | 4.65 ms | 0.16 ms (128 fits) |
| 512 | 4.66 ms | 1.19 ms (128 fits) |
| 2,048 | 7.1 ms | 4.6 ms (32 fits) |

**Several GPUs: one process per device**, each taking the next stack nobody has claimed (a lock file in a shared folder). Two H200s
running side by side each kept the speed of one alone, 1.19 ms per fit. Workers can join, leave or restart at any time.
`experiments/e139_kernel_choice.py` and `hpc/gridbp.sbatch` are a complete example.

**CPU: many processes with one or two threads each.** Stacking does not help there, and one process with many threads wastes most of
the cores. EM iterations per second for the neural kernel, 32 training sequences (`bench/bench_cpu.py`):

| Machine | Points | 1 process, all threads | many processes |
|---|---|---|---|
| laptop, 4 cores (Apple M1) | 101 | 27 | 60 (4 x 1 thread) |
| | 401 | 2.2 | 3.4 (4 x 1 thread) |
| 32 cores (Xeon Silver 4316) | 101 | 24 | 229 (16 x 2 threads) |
| | 401 | 8.5 | 20 (16 x 2 threads) |
| one H100, 32 fits stacked | 101 | | about 900 |
| | 401 | | about 180 |

So one GPU does the work of about four such nodes on a 101-point grid and nine on a 401-point one. Fits on small grids do not fill a GPU
either: run several worker processes on it (`WORKERS=4` in `hpc/gridbp.sbatch`).

The number of points matters more than anything else: the cost grows with its square.

**Engines tried.** Milliseconds per fit for one E-step, 512 sequences of 32 sites, double precision:

| Engine | 101 points, one fit | 16 stacked | 64 stacked | 401 points, one fit | 16 stacked | 64 stacked |
|---|---|---|---|---|---|---|
| the project's earlier CuPy path, H100 | 160 | | | 166 | | |
| torch (this package), H100 | 5.3 | 0.41 | 0.32 | 5.3 | 1.61 | 1.58 |
| JAX, compiled, H100 | 1.3 | 0.24 | 0.21 | 2.3 | 1.14 | 1.15 |
| torch, 4 CPU threads (Apple M1) | | | | 153 | | |
| JAX, compiled, same laptop | | | | 146 | | |

For one fit torch is 30 times faster than the earlier path; stacking makes that 100 to 500 times. Compiled JAX gives the same
numbers to 13 digits and takes 27 to 43% less time on stacked fits (a quarter to half the time on a single one), but without the protection
against underflow, which costs torch 7 to 14% here. `torch.compile` did not help. The package stays with torch; a JAX E-step is
the first thing to try if speed becomes the limit (`bench/bench_jax.py`).

Memory: `engine.choose_seq_chunk` splits the sequences so that an E-step fits a given number of bytes; results do not depend on it.
Second-order fits are also split into groups that fit it (`order2.passes`).

Long fits: `fit_auto(..., checkpoint="fit.pt")` keeps what is finished in a file. If the call is interrupted, run the same line again; it ends
with the same numbers. With `checkpoint.Checkpoint(path, deadline=...)` it stops by itself before a cluster's time limit.

Apple GPUs have no double precision, so the package uses the CPU there.

## Small noise

A shared grid needs a spacing below the noise width `sqrt(delta) / alpha`. `local.posterior` gives each site its own window instead,
centred on its observation. Largest error of the predicted noise over four true and four learned kernels (E140; 1 is the size of the noise):

| Diffusion time | 401 shared points | 801 shared points | 65 points per site |
|---|---|---|---|
| 1e-5 | 2.5 | 0.9 | 2e-7 |
| 1e-4 | 0.3 | 5e-4 | 2e-7 |
| 1e-3 | 6e-4 | 9e-5 | 4e-6 |
| 0.05 | 5e-5 | 1e-5 | 8e-5 |
| 0.5 | 3e-5 | 6e-6 | 4e-3 |

Use the shared grid wherever its spacing is below the noise width, and the windows only below that. They are accurate there, not fast: 65 points
per site take about as long as 801 shared points on a GPU (0.9 to 1.6 times) and 2.6 times as long on one CPU core.

## Limits

Chains of scalars, first or second order, the same kernel at every step. The cost per site is (points)^2 at first order and (points)^3 at
second (on an H200, 0.4 to 0.5 s per EM step for eleven stacked fits at 101 points, 3.3 s at 285), so second order is practical up to a few hundred points, and a third order or vectors of more than two components are out of reach.

A transition more than 690 nats less likely than the best way into the same point (a jump of about 37 standard deviations) is counted as 690:
the result stays finite but is no longer exact. Shorter jumps are exact, whatever a whole spike costs.

## Tests

```bash
cd packages/gridbp && python -m pytest -q
```

They take about five minutes on a laptop, less with the files split over a few processes. They check the E-step and the EM steps against the project's original code, stacked fits against single ones, local windows against fine
shared grids, and `fit_auto` against the true kernel.
