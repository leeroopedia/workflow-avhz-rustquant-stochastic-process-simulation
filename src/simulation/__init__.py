"""
Simulation engine for stochastic processes.

Provides the core simulation loop with support for Euler-Maruyama,
Milstein, and Strang Splitting discretization schemes, along with
configuration and trajectory data structures.
"""

from src.simulation.config import StochasticProcessConfig, StochasticScheme
from src.simulation.engine import simulate
from src.simulation.trajectories import Trajectories

__all__ = [
    "StochasticProcessConfig",
    "StochasticScheme",
    "simulate",
    "Trajectories",
]
