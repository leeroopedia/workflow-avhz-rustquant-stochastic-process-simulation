"""
Abstract base class for all stochastic processes.

Mirrors the RustQuant `StochasticProcess` trait, requiring subclasses
to define drift, diffusion, and optional jump coefficients. The `generate`
method delegates to the simulation engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.simulation.config import StochasticProcessConfig
    from src.simulation.trajectories import Trajectories


class StochasticProcess(ABC):
    """Base class for stochastic processes of the form:

        dX_t = drift(X_t, t) dt + diffusion(X_t, t) dW_t + jump(X_t, t) dN_t

    Subclasses must implement `drift` and `diffusion`. Override `jump` and
    `jump_intensity` for jump-diffusion processes.
    """

    @abstractmethod
    def drift(self, x: float, t: float) -> float:
        """Compute the drift coefficient at state *x* and time *t*."""
        ...

    @abstractmethod
    def diffusion(self, x: float, t: float) -> float:
        """Compute the diffusion coefficient at state *x* and time *t*."""
        ...

    def jump(self, x: float, t: float) -> Optional[float]:
        """Compute the jump size at state *x* and time *t*.

        Returns ``None`` if the process has no jump component.
        """
        return None

    def jump_intensity(self) -> Optional[float]:
        """Return the Poisson jump intensity (lambda), or ``None``."""
        return None

    @abstractmethod
    def name(self) -> str:
        """Return a human-readable name for this process."""
        ...

    def generate(self, config: StochasticProcessConfig) -> Trajectories:
        """Simulate sample paths using the given configuration.

        Args:
            config: Simulation parameters (initial value, time range,
                    discretization scheme, number of paths, etc.).

        Returns:
            A ``Trajectories`` object containing the time grid and
            all simulated paths.
        """
        from src.simulation.engine import simulate

        return simulate(self, config)
