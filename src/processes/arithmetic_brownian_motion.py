"""
Arithmetic Brownian Motion (ABM).

    dX_t = mu * dt + sigma * dW_t

A process with constant drift and constant diffusion. Unlike GBM,
the increments are additive rather than multiplicative, so the process
can become negative.

Parameters:
    mu    -- drift rate
    sigma -- volatility (must be non-negative)
"""

from __future__ import annotations

from typing import Callable, Union

from src.processes.base import StochasticProcess


class ArithmeticBrownianMotion(StochasticProcess):
    """Arithmetic Brownian Motion.

    Args:
        mu: Drift coefficient.
        sigma: Diffusion coefficient.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.05,
        sigma: Union[float, Callable[[float], float]] = 0.2,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma

    def drift(self, x: float, t: float) -> float:
        return self._mu(t)

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t)

    def name(self) -> str:
        return "Arithmetic Brownian Motion"
