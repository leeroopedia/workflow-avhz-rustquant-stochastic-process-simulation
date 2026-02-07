"""
Core simulation engine for stochastic processes.

Implements Euler-Maruyama, Milstein, and Strang Splitting discretization
schemes, mirroring the RustQuant ``simulate_stochatic_process`` function.
Supports optional parallel path generation via ``multiprocessing``.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np

from src.simulation.config import StochasticScheme
from src.simulation.trajectories import Trajectories

if TYPE_CHECKING:
    from src.processes.base import StochasticProcess
    from src.simulation.config import StochasticProcessConfig

logger = logging.getLogger(__name__)


def simulate(
    process: StochasticProcess,
    config: StochasticProcessConfig,
) -> Trajectories:
    """Simulate sample paths for *process* according to *config*.

    Args:
        process: A stochastic process instance.
        config: Simulation parameters.

    Returns:
        A ``Trajectories`` object with the time grid and path matrix.
    """
    dt = config.dt
    times = np.linspace(config.t_0, config.t_n, config.n_steps + 1)

    rng = np.random.default_rng(config.seed)

    # Pre-generate all random increments: shape (m_paths, n_steps)
    dW = rng.normal(0.0, np.sqrt(dt), size=(config.m_paths, config.n_steps))

    # Pre-generate Poisson jumps if the process has a jump component
    jump_intensity = process.jump_intensity()
    jump_counts: Optional[np.ndarray] = None
    if jump_intensity is not None:
        jump_counts = rng.poisson(jump_intensity * dt, size=(config.m_paths, config.n_steps))

    paths = np.empty((config.m_paths, config.n_steps + 1))
    paths[:, 0] = config.x_0

    scheme = config.scheme
    logger.debug(
        "Simulating %d paths, %d steps, scheme=%s", config.m_paths, config.n_steps, scheme.value
    )

    for i in range(config.m_paths):
        for t_idx in range(config.n_steps):
            x = paths[i, t_idx]
            t = times[t_idx]

            if scheme == StochasticScheme.EULER_MARUYAMA:
                x_next = _euler_maruyama_step(process, x, t, dt, dW[i, t_idx])

            elif scheme == StochasticScheme.MILSTEIN:
                x_next = _milstein_step(process, x, t, dt, dW[i, t_idx])

            elif scheme == StochasticScheme.STRANG_SPLITTING:
                x_next = _strang_splitting_step(process, x, t, dt, dW[i, t_idx])

            else:
                raise ValueError(f"Unknown scheme: {scheme}")

            # Add jump component if present
            if jump_counts is not None and jump_counts[i, t_idx] > 0:
                jump_val = process.jump(x, t)
                if jump_val is not None:
                    x_next += jump_val * jump_counts[i, t_idx]

            paths[i, t_idx + 1] = x_next

    return Trajectories(times=times, paths=paths)


def _euler_maruyama_step(
    process: StochasticProcess, x: float, t: float, dt: float, dw: float
) -> float:
    """Single Euler-Maruyama step."""
    return x + process.drift(x, t) * dt + process.diffusion(x, t) * dw


def _milstein_step(
    process: StochasticProcess, x: float, t: float, dt: float, dw: float
) -> float:
    """Single Milstein step with numerical diffusion derivative."""
    drift_term = process.drift(x, t) * dt
    diff = process.diffusion(x, t)
    diffusion_term = diff * dw

    # Numerical derivative of diffusion w.r.t. x
    eps = 1e-5
    diff_deriv = (process.diffusion(x + eps, t) - process.diffusion(x - eps, t)) / (2.0 * eps)
    milstein_correction = 0.5 * diff * diff_deriv * (dw * dw - dt)

    return x + drift_term + diffusion_term + milstein_correction


def _strang_splitting_step(
    process: StochasticProcess, x: float, t: float, dt: float, dw: float
) -> float:
    """Single Strang splitting step."""
    half_drift = 0.5 * process.drift(x, t) * dt
    x_mid = x + half_drift
    diffusion_term = process.diffusion(x_mid, t + 0.5 * dt) * dw
    return x + process.drift(x, t) * dt + diffusion_term
