"""
Hull-White Short-Rate Model.

    dX_t = (theta(t) - alpha * X_t) * dt + sigma * dW_t

An extension of the Vasicek model with a time-dependent mean-reversion
level, allowing the model to exactly fit the initial term structure.

Parameters:
    alpha -- mean-reversion speed
    sigma -- volatility
    theta -- time-dependent mean-reversion level
"""

from __future__ import annotations

from typing import Callable, Union

from src.processes.base import StochasticProcess


class HullWhite(StochasticProcess):
    """Hull-White one-factor short-rate model.

    Args:
        alpha: Mean-reversion speed.
        sigma: Diffusion coefficient.
        theta: Mean-reversion level (can be time-dependent).
    """

    def __init__(
        self,
        alpha: Union[float, Callable[[float], float]] = 0.1,
        sigma: Union[float, Callable[[float], float]] = 0.2,
        theta: Union[float, Callable[[float], float]] = 0.1,
    ) -> None:
        self._alpha = alpha if callable(alpha) else lambda _t: alpha
        self._sigma = sigma if callable(sigma) else lambda _t: sigma
        self._theta = theta if callable(theta) else lambda _t: theta

    def drift(self, x: float, t: float) -> float:
        return self._theta(t) - self._alpha(t) * x

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t)

    def name(self) -> str:
        return "Hull-White"
