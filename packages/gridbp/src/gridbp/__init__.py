"""gridbp: exact denoising of Markov chains under diffusion noise, with the kernel learned from noisy data.

    fit_auto     noisy sequences -> a denoiser, every setting chosen from the data
    engine       exact forward-backward for many fits at once, CPU or GPU
    families     transition kernels: mixtures, neural energies, mixture density networks, spline and Fourier shifts
    em           stacked EM with held-out checkpoints
    grids, local grids set from the data; per-site windows for small noise
    select       choose among fitted kernels, or combine them
"""
from gridbp.auto import AutoModel, fit_auto
from gridbp.engine import EStepResult, estep, estep_chunked, posterior_mean

__all__ = ["AutoModel", "EStepResult", "estep", "estep_chunked", "fit_auto", "posterior_mean"]
__version__ = "0.1.0"
