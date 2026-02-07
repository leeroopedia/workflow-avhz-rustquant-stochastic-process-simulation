"""
Merton Jump-Diffusion Process.

    dX_t = mu * X_t * dt + sigma * X_t * dW_t + J * dN_t

Extends Geometric Brownian Motion by adding Poisson-driven jumps with
normally-distributed jump sizes. This captures the heavy tails and
sudden moves observed in real financial data.

Parameters:
    mu     -- drift rate
    sigma  -- diffusion volatility
    lam    -- Poisson jump intensity (lambda)
    jump_mean -- mean of log-normal jump size
    jump_std  -- standard deviation of log-normal jump size
"""

from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from src.processes.base import StochasticProcess


class MertonJumpDiffusion(StochasticProcess):
    """Merton jump-diffusion process.

    Args:
        mu: Drift coefficient.
        sigma: Diffusion coefficient.
        lam: Poisson jump intensity.
        jump_mean: Mean of the Gaussian jump-size distribution.
        jump_std: Standard deviation of the Gaussian jump-size distribution.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.05,
        sigma: Union[float, Callable[[float], float]] = 0.5,
        lam: float = 30.0,
        jump_mean: float = 0.0,
        jump_std: float = 5.0,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma
        self._lam = lam
        self._jump_mean = jump_mean
        self._jump_std = jump_std
        self._rng = np.random.default_rng()

    def drift(self, x: float, t: float) -> float:
        return self._mu(t) * x

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t) * x

    def jump(self, x: float, t: float) -> Optional[float]:
        return float(self._rng.normal(self._jump_mean, self._jump_std))

    def jump_intensity(self) -> Optional[float]:
        return self._lam

    def name(self) -> str:
        return "Merton Jump-Diffusion"
