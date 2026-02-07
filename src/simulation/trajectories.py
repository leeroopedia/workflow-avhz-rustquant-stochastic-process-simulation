"""
Data container for simulation output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Trajectories:
    """Holds the time grid and simulated sample paths.

    Attributes:
        times: 1-D array of time points of length ``n_steps + 1``.
        paths: 2-D array of shape ``(m_paths, n_steps + 1)`` containing
               the simulated values.
    """

    times: np.ndarray
    paths: np.ndarray

    @property
    def n_paths(self) -> int:
        """Number of simulated paths."""
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return self.paths.shape[1] - 1

    def terminal_values(self) -> np.ndarray:
        """Return the final value of each path."""
        return self.paths[:, -1]

    def mean_path(self) -> np.ndarray:
        """Return the element-wise mean across all paths."""
        return self.paths.mean(axis=0)

    def std_path(self) -> np.ndarray:
        """Return the element-wise standard deviation across all paths."""
        return self.paths.std(axis=0)

    def summary(self) -> dict:
        """Return summary statistics of the terminal distribution."""
        terminal = self.terminal_values()
        return {
            "mean": float(np.mean(terminal)),
            "std": float(np.std(terminal)),
            "min": float(np.min(terminal)),
            "max": float(np.max(terminal)),
            "median": float(np.median(terminal)),
            "n_paths": self.n_paths,
            "n_steps": self.n_steps,
        }
