# Notebooks

Four notebooks follow the paper's four parts in order. Each one is stored with its outputs, so it can be read without being run. Each one runs on a laptop in a few minutes.

| Notebook | Paper | What it shows | Run time |
|---|---|---|---|
| `01_gaussian_and_laplace.ipynb` | §2–3, §4 (known kernel) | Diffusion makes the Gaussian chain's score non-local (largest at $t^\star\simeq0.075$), so a windowed denoiser has an error floor. The Laplace chain has the same covariance but a nonlinear score, and the best linear denoiser is about 24% wrong at $t=0.05$. | 10 s |
| `02_belief_propagation.ipynb` | §4, App. A | The posterior is a tree, so BP is exact (checked by brute force and against Kalman). How accurate grid BP is, and what it costs. One kernel gives the score at every $t$. It also gives the pair posteriors that EM needs. | 15 s |
| `03_em_bp_vs_networks.ipynb` | §5 | EM through BP with the mixture kernel, live, against a global MLP and a window CNN. The paper's figure from the frozen E02a/E03 runs, and the kernel families from E56. | 2.5 min |
| `04_allen_cahn_neural_kernel.ipynb` | §6, E58 | The Allen–Cahn field as a chain, and why shift kernels fail on it. The neural energy kernel learned by ML on clean data and by EM on noisy data. The paper's field table, rebuilt from the frozen E33/E43 rows, and E58. | 2 min |
| `neural_kernel_bp_walkthrough.ipynb` | — | The neural kernel on the Laplace chain in detail: BP in log space, autograd through the evidence, ML against EM. | 1 min |

`chainlab.py` holds the code the notebooks share: the chains, the noise, grid BP with pair counts, and the score error. It follows the paper's notation and grid convention.

## Rebuilding

    .venv/bin/python tools/notebooks/nb01_gaussian_laplace.py
    .venv/bin/python tools/notebooks/nb02_belief_propagation.py
    .venv/bin/python tools/notebooks/nb03_em_vs_networks.py
    .venv/bin/python tools/notebooks/nb04_allen_cahn.py

The builders do three things:
- run the cells in order, without a Jupyter kernel;
- store the printed output and the figures in the notebook;
- refuse any figure that breaks the paper's figure rules (`tools/figstyle.py`, `docs/FIGURE_TABLE_STANDARDS.md`).

Edit the builder, not the notebook: a rebuild overwrites the notebook.

The "paper's numbers" sections of notebooks 3 and 4 read the frozen outputs in `outputs/` (E02a, E03, E56, E33, E43, E58), so those folders must be present. To run a notebook interactively in VS Code, the virtual environment needs `ipykernel`.
