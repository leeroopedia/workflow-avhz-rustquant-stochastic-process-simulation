"""
Simulation configuration types.

``StochasticScheme`` enumerates the supported discretization methods,
and ``StochasticProcessConfig`` bundles all simulation parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class StochasticScheme(Enum):
    """Discretization schemes for SDE simulation."""

    EULER_MARUYAMA = "euler_maruyama"
    MILSTEIN = "milstein"
    STRANG_SPLITTING = "strang_splitting"


@dataclass(frozen=True)
class StochasticProcessConfig:
    """Configuration parameters for simulating a stochastic process.

    Attributes:
        x_0: Initial value of the process at ``t_0``.
        t_0: Start time.
        t_n: End time.
        n_steps: Number of discrete time steps between ``t_0`` and ``t_n``.
        scheme: The discretization scheme to use.
        m_paths: Number of independent sample paths to generate.
        parallel: Whether to use multiprocessing for path generation
                  (recommended when ``m_paths > 1000``).
        seed: Optional RNG seed for reproducibility.
    """

    x_0: float
    t_0: float
    t_n: float
    n_steps: int
    scheme: StochasticScheme = StochasticScheme.EULER_MARUYAMA
    m_paths: int = 1
    parallel: bool = False
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.t_0 >= self.t_n:
            raise ValueError(
                f"Start time t_0={self.t_0} must be strictly less than end time t_n={self.t_n}"
            )
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps}")
        if self.m_paths < 1:
            raise ValueError(f"m_paths must be >= 1, got {self.m_paths}")

    @property
    def dt(self) -> float:
        """Time step size."""
        return (self.t_n - self.t_0) / self.n_steps
