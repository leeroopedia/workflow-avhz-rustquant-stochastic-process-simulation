"""
Heston Stochastic Volatility Model (variance process only).

    dv_t = kappa * (theta - v_t) * dt + xi * sqrt(v_t) * dW_t

This simulates the variance process of the Heston model as a CIR-type
process. The full two-factor Heston model (with correlated asset and
variance processes) requires a dedicated two-dimensional simulation.

Parameters:
    v0    -- initial variance
    theta -- long-run variance
    kappa -- mean-reversion speed
    xi    -- volatility of volatility
"""

from __future__ import annotations

from math import sqrt
from typing import Callable, Union

from src.processes.base import StochasticProcess


class Heston(StochasticProcess):
    """Heston stochastic volatility model (variance process).

    Args:
        v0: Initial variance.
        theta: Long-run variance level.
        kappa: Mean-reversion speed.
        xi: Volatility of volatility (vol-of-vol).
    """

    def __init__(
        self,
        v0: float = 0.04,
        theta: Union[float, Callable[[float], float]] = 0.04,
        kappa: Union[float, Callable[[float], float]] = 2.0,
        xi: Union[float, Callable[[float], float]] = 0.3,
    ) -> None:
        self._v0 = v0
        self._theta = theta if callable(theta) else lambda _t: theta
        self._kappa = kappa if callable(kappa) else lambda _t: kappa
        self._xi = xi if callable(xi) else lambda _t: xi

    def drift(self, x: float, t: float) -> float:
        return self._kappa(t) * (self._theta(t) - x)

    def diffusion(self, x: float, t: float) -> float:
        return self._xi(t) * sqrt(max(x, 0.0))

    def name(self) -> str:
        return "Heston (Variance Process)"
