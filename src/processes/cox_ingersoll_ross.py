"""
Cox-Ingersoll-Ross (CIR) Process.

    dX_t = theta * (mu - X_t) * dt + sigma * sqrt(X_t) * dW_t

A mean-reverting process where the diffusion is proportional to the square
root of the state. This ensures non-negativity (under the Feller condition
2*theta*mu >= sigma^2). Widely used for modeling interest rates.

Parameters:
    mu    -- long-run mean level
    sigma -- volatility
    theta -- mean-reversion speed
"""

from __future__ import annotations

from math import sqrt
from typing import Callable, Union

from src.processes.base import StochasticProcess


class CoxIngersollRoss(StochasticProcess):
    """Cox-Ingersoll-Ross process.

    Args:
        mu: Long-run mean.
        sigma: Diffusion coefficient.
        theta: Mean-reversion speed.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.05,
        sigma: Union[float, Callable[[float], float]] = 0.9,
        theta: Union[float, Callable[[float], float]] = 0.1,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma
        self._theta = theta if callable(theta) else lambda _t: theta

    def drift(self, x: float, t: float) -> float:
        return self._theta(t) * (self._mu(t) - x)

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t) * sqrt(max(x, 0.0))

    def name(self) -> str:
        return "Cox-Ingersoll-Ross"
