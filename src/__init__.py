"""
Stochastic process simulation library for quantitative finance.

A Python implementation inspired by the RustQuant stochastics module,
providing a unified interface for simulating a wide range of stochastic
processes used in financial modeling.
"""

from src.processes import (
    GeometricBrownianMotion,
    ArithmeticBrownianMotion,
    BrownianMotion,
    OrnsteinUhlenbeck,
    CoxIngersollRoss,
    HullWhite,
    HoLee,
    MertonJumpDiffusion,
    Heston,
    ConstantElasticityOfVariance,
)
from src.simulation.config import StochasticProcessConfig, StochasticScheme
from src.simulation.trajectories import Trajectories

__all__ = [
    "GeometricBrownianMotion",
    "ArithmeticBrownianMotion",
    "BrownianMotion",
    "OrnsteinUhlenbeck",
    "CoxIngersollRoss",
    "HullWhite",
    "HoLee",
    "MertonJumpDiffusion",
    "Heston",
    "ConstantElasticityOfVariance",
    "StochasticProcessConfig",
    "StochasticScheme",
    "Trajectories",
]
