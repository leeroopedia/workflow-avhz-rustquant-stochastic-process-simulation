#!/usr/bin/env python3
"""
Compare multiple stochastic processes side-by-side.

Usage:
    python scripts/compare_processes.py
    python scripts/compare_processes.py --paths 500 --steps 252 --seed 42

Generates a grid of plots showing different process families with
identical simulation parameters for easy comparison.
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    ConstantElasticityOfVariance,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compare stochastic processes.")
    parser.add_argument("--paths", type=int, default=200, help="Number of paths per process")
    parser.add_argument("--steps", type=int, default=252, help="Number of time steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save", type=str, default="output/comparison.png", help="Output file")
    args = parser.parse_args()

    processes = [
        ("Geometric Brownian Motion", GeometricBrownianMotion(mu=0.05, sigma=0.2), 100.0),
        ("Arithmetic Brownian Motion", ArithmeticBrownianMotion(mu=0.05, sigma=5.0), 100.0),
        ("Brownian Motion", BrownianMotion(), 0.0),
        ("Ornstein-Uhlenbeck", OrnsteinUhlenbeck(mu=5.0, sigma=0.5, theta=2.0), 10.0),
        ("Cox-Ingersoll-Ross", CoxIngersollRoss(mu=0.05, sigma=0.1, theta=0.5), 0.03),
        ("Hull-White", HullWhite(alpha=0.1, sigma=0.01, theta=0.05), 0.03),
        ("Ho-Lee", HoLee(theta=0.01, sigma=0.01), 0.03),
        ("Merton Jump-Diffusion", MertonJumpDiffusion(mu=0.05, sigma=0.2, lam=5.0, jump_mean=0.0, jump_std=2.0), 100.0),
        ("CEV (beta=0.5)", ConstantElasticityOfVariance(mu=0.05, sigma=0.9, beta=0.5), 100.0),
    ]

    n_cols = 3
    n_rows = (len(processes) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    axes = axes.flatten()

    for idx, (name, process, x0) in enumerate(processes):
        ax = axes[idx]
        config = StochasticProcessConfig(
            x_0=x0,
            t_0=0.0,
            t_n=1.0,
            n_steps=args.steps,
            scheme=StochasticScheme.EULER_MARUYAMA,
            m_paths=args.paths,
            seed=args.seed + idx,
        )

        logger.info("Simulating %s...", name)
        traj = process.generate(config)

        n_plot = min(traj.n_paths, 30)
        alpha_val = max(0.1, 10.0 / n_plot)
        for i in range(n_plot):
            ax.plot(traj.times, traj.paths[i], alpha=alpha_val, linewidth=0.7)

        mean = traj.mean_path()
        ax.plot(traj.times, mean, color="black", linewidth=1.5, label="Mean")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # Hide unused axes
    for idx in range(len(processes), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Stochastic Process Comparison", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save, dpi=150, bbox_inches="tight")
    logger.info("Comparison plot saved to %s", args.save)


if __name__ == "__main__":
    main()
