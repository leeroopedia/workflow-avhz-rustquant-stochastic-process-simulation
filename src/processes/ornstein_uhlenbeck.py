"""
Ornstein-Uhlenbeck Process.

    dX_t = theta * (mu - X_t) * dt + sigma * dW_t

A mean-reverting Gaussian process. Used for modeling interest rates,
volatility, and any quantity that reverts to a long-run level.

Parameters:
    mu    -- long-run mean level
    sigma -- volatility
    theta -- mean-reversion speed (higher = faster reversion)
"""

from __future__ import annotations

from typing import Callable, Union

from src.processes.base import StochasticProcess


class OrnsteinUhlenbeck(StochasticProcess):
    """Ornstein-Uhlenbeck mean-reverting process.

    Args:
        mu: Long-run mean.
        sigma: Diffusion coefficient.
        theta: Mean-reversion speed.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.15,
        sigma: Union[float, Callable[[float], float]] = 0.45,
        theta: Union[float, Callable[[float], float]] = 0.01,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma
        self._theta = theta if callable(theta) else lambda _t: theta

    def drift(self, x: float, t: float) -> float:
        return self._theta(t) * (self._mu(t) - x)

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t)

    def name(self) -> str:
        return "Ornstein-Uhlenbeck"
