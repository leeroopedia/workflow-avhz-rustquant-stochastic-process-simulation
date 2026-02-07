"""
Ho-Lee Short-Rate Model.

    dX_t = theta(t) * dt + sigma * dW_t

The simplest no-arbitrage short-rate model. It has no mean-reversion,
which means rates can become arbitrarily large or negative.

Parameters:
    theta -- time-dependent drift function
    sigma -- volatility
"""

from __future__ import annotations

from typing import Callable, Union

from src.processes.base import StochasticProcess


class HoLee(StochasticProcess):
    """Ho-Lee short-rate model.

    Args:
        theta: Drift (can be time-dependent).
        sigma: Diffusion coefficient.
    """

    def __init__(
        self,
        theta: Union[float, Callable[[float], float]] = 0.2,
        sigma: Union[float, Callable[[float], float]] = 0.1,
    ) -> None:
        self._theta = theta if callable(theta) else lambda _t: theta
        self._sigma = sigma if callable(sigma) else lambda _t: sigma

    def drift(self, x: float, t: float) -> float:
        return self._theta(t)

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t)

    def name(self) -> str:
        return "Ho-Lee"
