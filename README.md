# Convex Workbench

[![CI](https://github.com/ArashA1/convex-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/ArashA1/convex-workbench/actions/workflows/ci.yml)

Typed NumPy implementations of first-order convex and nonsmooth optimization algorithms paired with three recorded convergence comparisons.

## Repository Structure

| Path | Contents |
|---|---|
| [`src/convex_workbench/objectives.py`](src/convex_workbench/objectives.py) | `QuadraticObjective`, `LassoObjective`, `soft_threshold`, simplex/box Euclidean projections, and linear minimization oracles (LMOs). |
| [`src/convex_workbench/solvers.py`](src/convex_workbench/solvers.py) | Fixed-step GD, exact line-search GD, projected GD, Frank–Wolfe (with duality-gap tracking), subgradient descent, and ISTA proximal gradient. |
| [`src/convex_workbench/experiments.py`](src/convex_workbench/experiments.py) | Runnable CLI comparing all three solver pairs. |
| [`tests/test_solvers.py`](tests/test_solvers.py) | Unit tests verifying convergence ordering, constraint feasibility, duality-gap decay, and sparsity recovery. |
| [`charts/`](charts) | Recorded plots from prior optimization runs (separate from the runnable CLI benchmark). |

## Setup and Verification

Requires Python 3.12 and `uv`.

```sh
uv sync --locked
uv run --locked python -m convex_workbench.experiments
uv run --locked pytest -v
```

CI runs Ruff formatting/linting, strict `mypy`, `pytest`, and the benchmark CLI.

## Recorded Convergence Figures

The figures below are saved plots from prior optimization experiments. The runnable NumPy package above implements the corresponding algorithms with reproducible synthetic test problems.

### Fixed Steps vs Exact Line Search

Exact line search reached lower suboptimality than fixed-step gradient descent over the displayed run.

![Gradient descent convergence for fixed steps and exact line search](charts/line-search.jpg)

### Projected Gradient vs Frank–Wolfe

Frank–Wolfe moved between extreme points of the feasible region; projected gradient took smaller projected steps toward the boundary optimum.

![Projected gradient and Frank–Wolfe paths in a two-dimensional feasible region](charts/feasible-paths.jpg)

### Subgradient vs Proximal Gradient

On the nonsmooth composite objective, the subgradient trace flattened while proximal gradient (ISTA) continued decreasing.

![Recorded subgradient and proximal-gradient objective traces](charts/proximal-and-subgradient.jpg)
