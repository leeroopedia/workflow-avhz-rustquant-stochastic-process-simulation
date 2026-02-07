"""
Geometric Brownian Motion (GBM).

    dX_t = mu * X_t * dt + sigma * X_t * dW_t

The standard model for equity price dynamics under the Black-Scholes
framework. The process is log-normal: ln(X_t) follows a normal distribution.

Parameters:
    mu    -- drift rate (expected return)
    sigma -- volatility (must be non-negative)
"""

from __future__ import annotations

from typing import Callable, Optional, Union

from src.processes.base import StochasticProcess


class GeometricBrownianMotion(StochasticProcess):
    """Geometric Brownian Motion.

    Args:
        mu: Drift coefficient. Either a constant or a callable ``f(t) -> float``.
        sigma: Diffusion coefficient. Either a constant or a callable ``f(t) -> float``.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.05,
        sigma: Union[float, Callable[[float], float]] = 0.2,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma

    def drift(self, x: float, t: float) -> float:
        return self._mu(t) * x

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t) * x

    def name(self) -> str:
        return "Geometric Brownian Motion"
