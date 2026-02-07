# Stochastic Process Simulation

> Simulate, compare, and visualize stochastic processes used in quantitative finance, powered by the same models behind the RustQuant library.

## Overview

### What is this?

A Python toolkit for generating sample paths from stochastic differential equations (SDEs) commonly used in financial modeling. It provides a unified interface for 10 process families — from basic Brownian motion to jump-diffusion and stochastic volatility models — with support for multiple discretization schemes.

### Why use this?

Building correct SDE simulators from scratch requires careful handling of discretization, random number generation, and numerical stability. This library packages battle-tested process definitions (mirroring the [RustQuant](https://github.com/avhz/RustQuant) stochastics module) into a clean Python API so you can focus on analysis rather than implementation details.

### When to use this?

Use this workflow when you need to:

- Generate Monte Carlo price paths for option pricing or risk analysis
- Simulate interest rate trajectories for fixed-income modeling
- Compare how different SDE models behave under identical parameters
- Test discretization schemes (Euler-Maruyama vs. Milstein vs. Strang Splitting)
- Produce reproducible simulation data for research or backtesting

**Example use cases:**
- Monte Carlo pricing of path-dependent derivatives (Asian options, barrier options)
- Value-at-Risk estimation via simulated P&L scenarios
- Calibration target generation for testing parameter estimation routines
- Classroom demonstrations of SDE theory

---

## Quick Start

### Prerequisites

- Python 3.10+
- NumPy, Matplotlib, PyYAML (installed via requirements.txt)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-avhz-rustquant-stochastic-process-simulation.git
cd workflow-avhz-rustquant-stochastic-process-simulation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Simulate GBM with default config
python scripts/simulate.py --config config/default.yaml

# Quick GBM simulation from command line
python scripts/simulate.py --process gbm --mu 0.05 --sigma 0.2 --paths 1000 --seed 42

# Compare all processes side-by-side
python scripts/compare_processes.py --save output/comparison.png
```

### Minimal Python Example

```python
from src.processes import GeometricBrownianMotion
from src.simulation.config import StochasticProcessConfig, StochasticScheme

# 1. Select process
gbm = GeometricBrownianMotion(mu=0.05, sigma=0.20)

# 2. Configure simulation
config = StochasticProcessConfig(
    x_0=100.0, t_0=0.0, t_n=1.0,
    n_steps=252, m_paths=10_000, seed=42,
)

# 3. Generate paths
trajectories = gbm.generate(config)

# 4. Use results
print(trajectories.summary())
```

---

## Project Structure

```
workflow-avhz-rustquant-stochastic-process-simulation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default simulation parameters
├── src/
│   ├── __init__.py
│   ├── processes/                 # Stochastic process definitions
│   │   ├── __init__.py
│   │   ├── base.py               # StochasticProcess abstract base class
│   │   ├── geometric_brownian_motion.py
│   │   ├── arithmetic_brownian_motion.py
│   │   ├── brownian_motion.py
│   │   ├── ornstein_uhlenbeck.py
│   │   ├── cox_ingersoll_ross.py
│   │   ├── hull_white.py
│   │   ├── ho_lee.py
│   │   ├── merton_jump_diffusion.py
│   │   ├── heston.py
│   │   └── constant_elasticity_of_variance.py
│   ├── simulation/                # Simulation engine
│   │   ├── __init__.py
│   │   ├── config.py             # StochasticProcessConfig, StochasticScheme
│   │   ├── engine.py             # Core simulation loop (EM, Milstein, Strang)
│   │   └── trajectories.py       # Trajectories data container
│   └── visualization/            # Plotting utilities
│       ├── __init__.py
│       └── plots.py
├── scripts/                       # Command-line entry points
│   ├── simulate.py               # Main simulation script
│   ├── compare_processes.py      # Multi-process comparison
│   └── compare_schemes.py        # Discretization scheme comparison
├── examples/                      # Runnable examples
│   ├── quickstart.py
│   └── all_processes.py
└── tests/
    └── test_processes.py          # Statistical validation tests
```

**Why this structure?** The code is organized by responsibility: `processes/` defines the mathematical models (drift, diffusion, jump), `simulation/` handles the numerical integration engine, and `visualization/` produces plots. This separation means you can add a new process by creating a single file in `processes/` without touching the simulation engine. Scripts provide CLI entry points while examples demonstrate programmatic usage.

---

## Configuration

### YAML Configuration

The `config/default.yaml` file controls all simulation parameters:

```yaml
simulation:
  initial_value: 100.0
  start_time: 0.0
  end_time: 1.0
  n_steps: 252
  m_paths: 1000
  scheme: euler_maruyama
  seed: 42

process:
  name: geometric_brownian_motion
  params:
    mu: 0.05
    sigma: 0.20
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `initial_value` | Starting value of the process (X_0) | `100.0` |
| `n_steps` | Number of discrete time steps (252 = daily) | `252` |
| `m_paths` | Number of independent Monte Carlo paths | `1000` |
| `scheme` | Discretization method: `euler_maruyama`, `milstein`, `strang_splitting` | `euler_maruyama` |
| `seed` | RNG seed for reproducibility (null for random) | `42` |

---

## Available Processes

| Process | SDE | Typical Use |
|---------|-----|-------------|
| **Geometric Brownian Motion** | dX = μX dt + σX dW | Equity prices |
| **Arithmetic Brownian Motion** | dX = μ dt + σ dW | Spread modeling |
| **Brownian Motion** | dX = dW | Building block |
| **Ornstein-Uhlenbeck** | dX = θ(μ−X) dt + σ dW | Mean-reverting rates |
| **Cox-Ingersoll-Ross** | dX = θ(μ−X) dt + σ√X dW | Non-negative rates |
| **Hull-White** | dX = (θ(t)−αX) dt + σ dW | Term structure fitting |
| **Ho-Lee** | dX = θ(t) dt + σ dW | Simple short rates |
| **Merton Jump-Diffusion** | dX = μX dt + σX dW + J dN | Fat-tailed returns |
| **Heston** (variance) | dv = κ(θ−v) dt + ξ√v dW | Stochastic volatility |
| **CEV** | dX = μX dt + σX^β dW | Leverage effect |

All process parameters accept either constants or time-dependent callables `f(t) -> float`.

---

## Detailed Usage

### Step-by-Step Guide

**Step 1: Select a Stochastic Process**

```python
from src.processes import CoxIngersollRoss

# Constant parameters
cir = CoxIngersollRoss(mu=0.05, sigma=0.1, theta=0.5)

# Time-dependent parameters
cir_td = CoxIngersollRoss(mu=0.05, sigma=lambda t: 0.1 + 0.02 * t, theta=0.5)
```

**Step 2: Configure Simulation Parameters**

```python
from src.simulation.config import StochasticProcessConfig, StochasticScheme

config = StochasticProcessConfig(
    x_0=0.03,                              # initial short rate
    t_0=0.0,                               # start
    t_n=10.0,                              # 10-year horizon
    n_steps=2520,                           # daily for 10 years
    scheme=StochasticScheme.MILSTEIN,       # higher-order for sqrt diffusion
    m_paths=5000,
    seed=123,
)
```

**Step 3: Generate Sample Paths**

```python
trajectories = cir.generate(config)
# trajectories.times  -> shape (2521,)
# trajectories.paths  -> shape (5000, 2521)
```

**Step 4: Analyze Results**

```python
# Summary statistics
print(trajectories.summary())

# Terminal distribution
terminal = trajectories.terminal_values()

# Visualization
from src.visualization.plots import plot_trajectories
fig = plot_trajectories(trajectories, title="CIR Short Rate Paths")
```

### Advanced Options

```bash
# Milstein scheme for better accuracy with state-dependent diffusion
python scripts/simulate.py --process cir --scheme milstein --paths 5000

# Compare discretization schemes
python scripts/compare_schemes.py --process gbm --save output/schemes.png

# Save paths to CSV for external analysis
python scripts/simulate.py --process gbm --paths 100 --save-csv output/paths.csv
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

The test suite validates each process against known analytical moments (mean, variance) of the terminal distribution.

### Adding a New Process

1. Create `src/processes/my_process.py` implementing the `StochasticProcess` base class
2. Add the import to `src/processes/__init__.py`
3. Register the name in `scripts/simulate.py`'s `PROCESS_MAP`
4. Add tests in `tests/test_processes.py`

---

## References

- [RustQuant](https://github.com/avhz/RustQuant) — Original Rust implementation
- [RustQuant Documentation](https://docs.rs/RustQuant/latest/RustQuant/) — API reference
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
- Kloeden, P. E., & Platen, E. (1992). *Numerical Solution of Stochastic Differential Equations*. Springer.

---

## License

MIT
