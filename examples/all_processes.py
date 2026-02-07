#!/usr/bin/env python3
"""
Simulate all available stochastic processes and print summary statistics.

Mirrors the RustQuant `stochastic_processes.rs` example, demonstrating
every process in the library with default parameters.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.config import StochasticProcessConfig, StochasticScheme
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

INITIAL_VALUE = 10.0
START_TIME = 0.0
END_TIME = 1.0
NUM_STEPS = 252
NUM_SIMS = 1000
SEED = 42

processes = [
    ("ABM",  ArithmeticBrownianMotion(mu=0.05, sigma=0.9), INITIAL_VALUE),
    ("BM",   BrownianMotion(), 0.0),
    ("GBM",  GeometricBrownianMotion(mu=0.05, sigma=0.9), INITIAL_VALUE),
    ("CIR",  CoxIngersollRoss(mu=0.05, sigma=0.9, theta=0.1), INITIAL_VALUE),
    ("OU",   OrnsteinUhlenbeck(mu=0.05, sigma=0.9, theta=0.1), INITIAL_VALUE),
    ("HW",   HullWhite(alpha=0.1, sigma=0.2, theta=0.1), INITIAL_VALUE),
    ("HL",   HoLee(theta=0.2, sigma=0.1), INITIAL_VALUE),
    ("MJD",  MertonJumpDiffusion(mu=0.05, sigma=0.5, lam=30.0, jump_mean=0.0, jump_std=5.0), INITIAL_VALUE),
    ("Heston (var)", Heston(v0=0.04, theta=0.04, kappa=2.0, xi=0.3), 0.04),
    ("CEV",  ConstantElasticityOfVariance(mu=0.05, sigma=0.9, beta=0.5), INITIAL_VALUE),
]

print(f"{'Process':<20} {'E[X_T]':>12} {'Std[X_T]':>12} {'Min':>12} {'Max':>12}")
print("-" * 70)

for label, process, x0 in processes:
    config = StochasticProcessConfig(
        x_0=x0,
        t_0=START_TIME,
        t_n=END_TIME,
        n_steps=NUM_STEPS,
        scheme=StochasticScheme.EULER_MARUYAMA,
        m_paths=NUM_SIMS,
        seed=SEED,
    )

    traj = process.generate(config)
    s = traj.summary()
    print(f"{label:<20} {s['mean']:>12.4f} {s['std']:>12.4f} {s['min']:>12.4f} {s['max']:>12.4f}")

print("\nDone.")
