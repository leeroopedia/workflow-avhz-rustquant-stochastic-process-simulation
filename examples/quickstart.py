#!/usr/bin/env python3
"""
Quickstart example: simulate Geometric Brownian Motion and inspect results.

This minimal example demonstrates the four workflow steps:
1. Select a stochastic process
2. Configure simulation parameters
3. Generate sample paths
4. Consume the output
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.processes import GeometricBrownianMotion
from src.simulation.config import StochasticProcessConfig, StochasticScheme

# Step 1: Select a stochastic process
gbm = GeometricBrownianMotion(mu=0.05, sigma=0.20)

# Step 2: Configure simulation parameters
config = StochasticProcessConfig(
    x_0=100.0,          # initial stock price
    t_0=0.0,            # start time
    t_n=1.0,            # end time (1 year)
    n_steps=252,         # daily steps
    scheme=StochasticScheme.EULER_MARUYAMA,
    m_paths=10_000,      # number of Monte Carlo paths
    seed=42,             # reproducible results
)

# Step 3: Generate sample paths
trajectories = gbm.generate(config)

# Step 4: Inspect results
summary = trajectories.summary()
print(f"Process: {gbm.name()}")
print(f"Paths: {summary['n_paths']}, Steps: {summary['n_steps']}")
print(f"Terminal mean:   {summary['mean']:.4f}")
print(f"Terminal std:    {summary['std']:.4f}")
print(f"Terminal range:  [{summary['min']:.4f}, {summary['max']:.4f}]")

# Expected: E[X_T] = X_0 * exp(mu * T) = 100 * exp(0.05) ~ 105.13
print(f"\nTheoretical E[X_T] = {100.0 * 2.718281828 ** 0.05:.4f}")
