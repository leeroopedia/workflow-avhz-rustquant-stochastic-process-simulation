#!/usr/bin/env python3
"""
Simulate stochastic processes from the command line.

Usage:
    python scripts/simulate.py --config config/default.yaml
    python scripts/simulate.py --process gbm --mu 0.05 --sigma 0.2 --paths 1000
    python scripts/simulate.py --help

This is the main entry point for running stochastic process simulations.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
import numpy as np

# Allow running from repo root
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
from src.visualization.plots import plot_trajectories, plot_summary_statistics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROCESS_MAP = {
    "geometric_brownian_motion": GeometricBrownianMotion,
    "gbm": GeometricBrownianMotion,
    "arithmetic_brownian_motion": ArithmeticBrownianMotion,
    "abm": ArithmeticBrownianMotion,
    "brownian_motion": BrownianMotion,
    "bm": BrownianMotion,
    "ornstein_uhlenbeck": OrnsteinUhlenbeck,
    "ou": OrnsteinUhlenbeck,
    "cox_ingersoll_ross": CoxIngersollRoss,
    "cir": CoxIngersollRoss,
    "hull_white": HullWhite,
    "hw": HullWhite,
    "ho_lee": HoLee,
    "hl": HoLee,
    "merton_jump_diffusion": MertonJumpDiffusion,
    "mjd": MertonJumpDiffusion,
    "heston": Heston,
    "cev": ConstantElasticityOfVariance,
}

SCHEME_MAP = {
    "euler_maruyama": StochasticScheme.EULER_MARUYAMA,
    "milstein": StochasticScheme.MILSTEIN,
    "strang_splitting": StochasticScheme.STRANG_SPLITTING,
}


def build_process(name: str, params: dict):
    """Instantiate a stochastic process from its name and parameter dict."""
    cls = PROCESS_MAP.get(name.lower())
    if cls is None:
        available = ", ".join(sorted(set(PROCESS_MAP.keys())))
        raise ValueError(f"Unknown process '{name}'. Available: {available}")

    if cls is BrownianMotion:
        return cls()

    return cls(**params)


def load_config(path: str) -> dict:
    """Load a YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Simulate stochastic processes for quantitative finance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  python scripts/simulate.py --config config/default.yaml

  # Quick GBM simulation
  python scripts/simulate.py --process gbm --mu 0.05 --sigma 0.2 --paths 500 --steps 252

  # Ornstein-Uhlenbeck with Milstein scheme
  python scripts/simulate.py --process ou --mu 0.05 --sigma 0.15 --theta 2.0 --scheme milstein

Available processes: gbm, abm, bm, ou, cir, hw, hl, mjd, heston, cev
        """,
    )
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")
    parser.add_argument("--process", type=str, help="Process name (overrides config)")
    parser.add_argument("--mu", type=float, help="Drift parameter")
    parser.add_argument("--sigma", type=float, help="Volatility parameter")
    parser.add_argument("--theta", type=float, help="Mean-reversion speed")
    parser.add_argument("--alpha", type=float, help="Mean-reversion speed (Hull-White)")
    parser.add_argument("--x0", type=float, help="Initial value")
    parser.add_argument("--t0", type=float, default=0.0, help="Start time")
    parser.add_argument("--tn", type=float, default=1.0, help="End time")
    parser.add_argument("--steps", type=int, help="Number of time steps")
    parser.add_argument("--paths", type=int, help="Number of sample paths")
    parser.add_argument("--scheme", type=str, choices=list(SCHEME_MAP.keys()), help="Discretization scheme")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--save-plot", type=str, help="Save plot to file path")
    parser.add_argument("--save-csv", type=str, help="Save paths to CSV file")
    parser.add_argument("--no-summary", action="store_true", help="Skip printing summary statistics")

    args = parser.parse_args()

    # Load base config from file if provided
    cfg = {}
    if args.config:
        cfg = load_config(args.config)

    # Resolve simulation parameters (CLI overrides config)
    sim_cfg = cfg.get("simulation", {})
    x_0 = args.x0 if args.x0 is not None else sim_cfg.get("initial_value", 100.0)
    t_0 = args.t0 if args.t0 != 0.0 else sim_cfg.get("start_time", 0.0)
    t_n = args.tn if args.tn != 1.0 else sim_cfg.get("end_time", 1.0)
    n_steps = args.steps if args.steps is not None else sim_cfg.get("n_steps", 252)
    m_paths = args.paths if args.paths is not None else sim_cfg.get("m_paths", 1000)
    scheme_name = args.scheme if args.scheme else sim_cfg.get("scheme", "euler_maruyama")
    seed = args.seed if args.seed is not None else sim_cfg.get("seed", None)

    scheme = SCHEME_MAP[scheme_name]

    # Resolve process
    proc_cfg = cfg.get("process", {})
    process_name = args.process if args.process else proc_cfg.get("name", "gbm")
    process_params = proc_cfg.get("params", {})

    # Override process params from CLI
    for key in ("mu", "sigma", "theta", "alpha"):
        val = getattr(args, key, None)
        if val is not None:
            process_params[key] = val

    logger.info("Process: %s", process_name)
    logger.info("Parameters: %s", process_params)
    logger.info(
        "Simulation: x_0=%.4f, t=[%.2f, %.2f], steps=%d, paths=%d, scheme=%s, seed=%s",
        x_0, t_0, t_n, n_steps, m_paths, scheme_name, seed,
    )

    process = build_process(process_name, process_params)

    config = StochasticProcessConfig(
        x_0=x_0,
        t_0=t_0,
        t_n=t_n,
        n_steps=n_steps,
        scheme=scheme,
        m_paths=m_paths,
        seed=seed,
    )

    logger.info("Generating %d sample paths...", m_paths)
    trajectories = process.generate(config)

    # Print summary statistics
    if not args.no_summary:
        summary = trajectories.summary()
        logger.info("Simulation complete.")
        print("\n--- Terminal Distribution Summary ---")
        print(f"  Process:    {process.name()}")
        print(f"  Paths:      {summary['n_paths']}")
        print(f"  Steps:      {summary['n_steps']}")
        print(f"  Mean:       {summary['mean']:.6f}")
        print(f"  Std Dev:    {summary['std']:.6f}")
        print(f"  Min:        {summary['min']:.6f}")
        print(f"  Max:        {summary['max']:.6f}")
        print(f"  Median:     {summary['median']:.6f}")
        print("------------------------------------\n")

    # Save outputs
    output_cfg = cfg.get("output", {})

    plot_path = args.save_plot or (
        output_cfg.get("plot_path") if output_cfg.get("save_plot") else None
    )
    if plot_path:
        Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
        plot_trajectories(trajectories, title=f"{process.name()} Simulation", save_path=plot_path)
        logger.info("Plot saved to %s", plot_path)

        # Also save summary statistics plot
        stats_path = str(Path(plot_path).with_name(Path(plot_path).stem + "_stats.png"))
        plot_summary_statistics(
            trajectories, title=f"{process.name()} Distribution", save_path=stats_path
        )
        logger.info("Statistics plot saved to %s", stats_path)

    csv_path = args.save_csv or (
        output_cfg.get("csv_path") if output_cfg.get("save_csv") else None
    )
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        # Save as CSV with times as first column
        data = np.column_stack([trajectories.times] + [trajectories.paths[i] for i in range(trajectories.n_paths)])
        header = "time," + ",".join(f"path_{i}" for i in range(trajectories.n_paths))
        np.savetxt(csv_path, data, delimiter=",", header=header, comments="")
        logger.info("Paths saved to %s", csv_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
