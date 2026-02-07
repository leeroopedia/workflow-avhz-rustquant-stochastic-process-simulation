"""
Constant Elasticity of Variance (CEV) Model.

    dX_t = mu * X_t * dt + sigma * X_t^beta * dW_t

A generalization of GBM where the diffusion coefficient depends on the
state raised to a power beta. When beta = 1, this reduces to GBM.
When beta < 1, volatility increases as the price decreases (leverage
effect).

Parameters:
    mu    -- drift rate
    sigma -- volatility scaling
    beta  -- elasticity parameter (can be constant or time-dependent)
"""

from __future__ import annotations

from math import pow as fpow
from typing import Callable, Union

from src.processes.base import StochasticProcess


class ConstantElasticityOfVariance(StochasticProcess):
    """Constant Elasticity of Variance (CEV) model.

    Args:
        mu: Drift coefficient.
        sigma: Diffusion scaling coefficient.
        beta: Elasticity parameter. Can be a constant or a callable ``f(t) -> float``.
    """

    def __init__(
        self,
        mu: Union[float, Callable[[float], float]] = 0.05,
        sigma: Union[float, Callable[[float], float]] = 0.9,
        beta: Union[float, Callable[[float], float]] = 0.5,
    ) -> None:
        self._mu = mu if callable(mu) else lambda _t: mu
        self._sigma = sigma if callable(sigma) else lambda _t: sigma
        self._beta = beta if callable(beta) else lambda _t: beta

    def drift(self, x: float, t: float) -> float:
        return self._mu(t) * x

    def diffusion(self, x: float, t: float) -> float:
        return self._sigma(t) * fpow(max(x, 0.0), self._beta(t))

    def name(self) -> str:
        return "Constant Elasticity of Variance"
