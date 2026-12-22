"""gridbp: exact grid BP on chains under diffusion noise, batched over many fits, on CPU or GPU."""
from gridbp.engine import EStepResult, estep, estep_chunked, posterior_mean

__all__ = ["EStepResult", "estep", "estep_chunked", "posterior_mean"]
__version__ = "0.1.0"
