"""Tests for stochastic process implementations."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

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


def _make_config(x_0: float = 10.0, m_paths: int = 10_000, seed: int = 42) -> StochasticProcessConfig:
    return StochasticProcessConfig(
        x_0=x_0, t_0=0.0, t_n=0.5, n_steps=125,
        scheme=StochasticScheme.EULER_MARUYAMA, m_paths=m_paths, seed=seed,
    )


class TestGeometricBrownianMotion:
    def test_mean(self):
        """E[X_T] = X_0 * exp(mu * T)."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.9)
        config = _make_config()
        traj = gbm.generate(config)
        expected_mean = 10.0 * math.exp(0.05 * 0.5)
        actual_mean = np.mean(traj.terminal_values())
        assert abs(actual_mean - expected_mean) < 0.5

    def test_positive_paths(self):
        """GBM paths should remain positive (approximately)."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        config = _make_config(m_paths=100)
        traj = gbm.generate(config)
        # With moderate volatility, all paths should stay positive
        assert np.all(traj.paths > 0)


class TestBrownianMotion:
    def test_mean_near_zero(self):
        bm = BrownianMotion()
        config = _make_config(x_0=0.0)
        traj = bm.generate(config)
        assert abs(np.mean(traj.terminal_values())) < 0.1

    def test_variance(self):
        """Var[W_T] = T."""
        bm = BrownianMotion()
        config = _make_config(x_0=0.0)
        traj = bm.generate(config)
        expected_var = 0.5  # T = 0.5
        actual_var = np.var(traj.terminal_values())
        assert abs(actual_var - expected_var) < 0.1


class TestOrnsteinUhlenbeck:
    def test_mean_reversion(self):
        """E[X_T] = X_0 * exp(-theta*T) + mu * (1 - exp(-theta*T))."""
        mu, sigma, theta = 0.15, 0.45, 0.01
        ou = OrnsteinUhlenbeck(mu=mu, sigma=sigma, theta=theta)
        config = _make_config()
        traj = ou.generate(config)
        expected_mean = 10.0 * math.exp(-theta * 0.5) + mu * (1 - math.exp(-theta * 0.5))
        actual_mean = np.mean(traj.terminal_values())
        assert abs(actual_mean - expected_mean) < 0.5


class TestCoxIngersollRoss:
    def test_mean(self):
        """E[X_T] = X_0 * exp(-theta*T) + mu * (1 - exp(-theta*T))."""
        mu, sigma, theta = 0.15, 0.45, 0.01
        cir = CoxIngersollRoss(mu=mu, sigma=sigma, theta=theta)
        config = _make_config()
        traj = cir.generate(config)
        expected_mean = 10.0 * math.exp(-theta * 0.5) + mu * (1 - math.exp(-theta * 0.5))
        actual_mean = np.mean(traj.terminal_values())
        assert abs(actual_mean - expected_mean) < 0.5


class TestSimulationConfig:
    def test_invalid_time_range(self):
        with pytest.raises(ValueError):
            StochasticProcessConfig(x_0=10.0, t_0=1.0, t_n=0.0, n_steps=100)

    def test_invalid_steps(self):
        with pytest.raises(ValueError):
            StochasticProcessConfig(x_0=10.0, t_0=0.0, t_n=1.0, n_steps=0)

    def test_dt(self):
        config = StochasticProcessConfig(x_0=10.0, t_0=0.0, t_n=1.0, n_steps=252)
        assert abs(config.dt - 1.0 / 252) < 1e-12


class TestSchemes:
    """Test that all discretization schemes produce valid output."""

    @pytest.mark.parametrize("scheme", list(StochasticScheme))
    def test_scheme_runs(self, scheme):
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        config = StochasticProcessConfig(
            x_0=100.0, t_0=0.0, t_n=1.0, n_steps=50,
            scheme=scheme, m_paths=10, seed=42,
        )
        traj = gbm.generate(config)
        assert traj.paths.shape == (10, 51)
        assert traj.times.shape == (51,)


class TestTrajectories:
    def test_summary(self):
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        config = _make_config(m_paths=100)
        traj = gbm.generate(config)
        summary = traj.summary()
        assert "mean" in summary
        assert "std" in summary
        assert summary["n_paths"] == 100
        assert summary["n_steps"] == 125
