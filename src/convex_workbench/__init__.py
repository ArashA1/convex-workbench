"""First-order convex and nonsmooth optimization solvers."""

from convex_workbench.objectives import (
    LassoObjective,
    QuadraticObjective,
    lmo_box,
    lmo_simplex,
    project_box,
    project_simplex,
)
from convex_workbench.solvers import (
    OptimizationTrace,
    frank_wolfe,
    gradient_descent_exact_line_search,
    gradient_descent_fixed_step,
    projected_gradient_descent,
    proximal_gradient_ista,
    subgradient_descent,
)

__all__ = [
    "LassoObjective",
    "OptimizationTrace",
    "QuadraticObjective",
    "frank_wolfe",
    "gradient_descent_exact_line_search",
    "gradient_descent_fixed_step",
    "lmo_box",
    "lmo_simplex",
    "project_box",
    "project_simplex",
    "projected_gradient_descent",
    "proximal_gradient_ista",
    "subgradient_descent",
]
