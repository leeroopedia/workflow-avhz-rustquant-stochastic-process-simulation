#!/usr/bin/env python3
"""
Compare discretization schemes for a given process.

Usage:
    python scripts/compare_schemes.py
    python scripts/compare_schemes.py --process gbm --paths 500 --seed 42

Shows how Euler-Maruyama, Milstein, and Strang Splitting differ
for the same underlying stochastic process.
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.config import StochasticProcessConfig, StochasticScheme
from src.processes import GeometricBrownianMotion, CoxIngersollRoss, OrnsteinUhlenbeck

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROCESS_PRESETS = {
    "gbm": ("Geometric Brownian Motion", GeometricBrownianMotion(mu=0.05, sigma=0.3), 100.0),
    "cir": ("Cox-Ingersoll-Ross", CoxIngersollRoss(mu=0.05, sigma=0.1, theta=0.5), 0.03),
    "ou": ("Ornstein-Uhlenbeck", OrnsteinUhlenbeck(mu=5.0, sigma=0.5, theta=2.0), 10.0),
}


def main():
    parser = argparse.ArgumentParser(description="Compare discretization schemes.")
    parser.add_argument("--process", type=str, default="gbm", choices=list(PROCESS_PRESETS.keys()))
    parser.add_argument("--paths", type=int, default=500, help="Number of paths")
    parser.add_argument("--steps", type=int, default=252, help="Number of time steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save", type=str, default="output/scheme_comparison.png")
    args = parser.parse_args()

    proc_name, process, x0 = PROCESS_PRESETS[args.process]
    schemes = [
        ("Euler-Maruyama", StochasticScheme.EULER_MARUYAMA),
        ("Milstein", StochasticScheme.MILSTEIN),
        ("Strang Splitting", StochasticScheme.STRANG_SPLITTING),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for idx, (scheme_name, scheme) in enumerate(schemes):
        ax = axes[idx]
        config = StochasticProcessConfig(
            x_0=x0,
            t_0=0.0,
            t_n=1.0,
            n_steps=args.steps,
            scheme=scheme,
            m_paths=args.paths,
            seed=args.seed,
        )

        logger.info("Simulating %s with %s...", proc_name, scheme_name)
        traj = process.generate(config)

        n_plot = min(traj.n_paths, 30)
        for i in range(n_plot):
            ax.plot(traj.times, traj.paths[i], alpha=0.3, linewidth=0.7)

        mean = traj.mean_path()
        std = traj.std_path()
        ax.plot(traj.times, mean, color="black", linewidth=1.5, label="Mean")
        ax.fill_between(traj.times, mean - 2 * std, mean + 2 * std, alpha=0.15, color="blue")

        terminal = traj.terminal_values()
        ax.set_title(f"{scheme_name}\nE[X_T]={np.mean(terminal):.4f}, Std={np.std(terminal):.4f}", fontsize=10)
        ax.set_xlabel("Time")
        if idx == 0:
            ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"{proc_name} — Discretization Scheme Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save, dpi=150, bbox_inches="tight")
    logger.info("Plot saved to %s", args.save)


if __name__ == "__main__":
    main()
