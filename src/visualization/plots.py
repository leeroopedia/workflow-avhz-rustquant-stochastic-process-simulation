"""
Plotting utilities for stochastic process trajectories.

Uses matplotlib for static plots. All functions accept ``Trajectories``
objects and return matplotlib figure/axes for further customization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from src.simulation.trajectories import Trajectories


def plot_trajectories(
    trajectories: Trajectories,
    title: str = "Simulated Paths",
    max_paths: int = 50,
    show_mean: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot simulated sample paths.

    Args:
        trajectories: Simulation output.
        title: Plot title.
        max_paths: Maximum number of individual paths to draw (to avoid
                   visual clutter).
        show_mean: Whether to overlay the mean path.
        save_path: If provided, save the figure to this file path.

    Returns:
        The matplotlib ``Figure`` object.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    n_plot = min(trajectories.n_paths, max_paths)
    alpha = max(0.05, min(0.8, 10.0 / n_plot))

    for i in range(n_plot):
        ax.plot(trajectories.times, trajectories.paths[i], alpha=alpha, linewidth=0.8)

    if show_mean and trajectories.n_paths > 1:
        mean = trajectories.mean_path()
        ax.plot(trajectories.times, mean, color="black", linewidth=2.0, label="Mean path")
        ax.legend()

    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_summary_statistics(
    trajectories: Trajectories,
    title: str = "Path Distribution Over Time",
    percentiles: tuple = (5, 25, 75, 95),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot mean path with confidence bands.

    Args:
        trajectories: Simulation output.
        title: Plot title.
        percentiles: Percentile levels for the shaded bands.
        save_path: If provided, save the figure to this file path.

    Returns:
        The matplotlib ``Figure`` object.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    mean = trajectories.mean_path()
    ax.plot(trajectories.times, mean, color="blue", linewidth=2.0, label="Mean")

    bands = np.percentile(trajectories.paths, percentiles, axis=0)
    colors = ["#cce5ff", "#99ccff"]

    # Outer band
    ax.fill_between(
        trajectories.times,
        bands[0],
        bands[3],
        alpha=0.3,
        color=colors[0],
        label=f"{percentiles[0]}th-{percentiles[3]}th percentile",
    )
    # Inner band
    ax.fill_between(
        trajectories.times,
        bands[1],
        bands[2],
        alpha=0.5,
        color=colors[1],
        label=f"{percentiles[1]}th-{percentiles[2]}th percentile",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
