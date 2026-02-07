"""
Standard Brownian Motion (Wiener Process).

    dX_t = dW_t

A zero-drift, unit-diffusion process. The fundamental building block
for continuous-time stochastic models.
"""

from __future__ import annotations

from src.processes.base import StochasticProcess


class BrownianMotion(StochasticProcess):
    """Standard Brownian Motion (Wiener process)."""

    def drift(self, x: float, t: float) -> float:
        return 0.0

    def diffusion(self, x: float, t: float) -> float:
        return 1.0

    def name(self) -> str:
        return "Brownian Motion"
