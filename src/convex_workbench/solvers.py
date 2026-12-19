"""First-order solvers with per-iteration objective and gap traces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from convex_workbench.objectives import (
    FloatArray,
    LassoObjective,
    QuadraticObjective,
    soft_threshold,
)


@dataclass(frozen=True)
class OptimizationTrace:
    """Recorded iterates and diagnostics for a single optimization run."""

    iterates: tuple[FloatArray, ...]
    values: tuple[float, ...]
    gaps: tuple[float, ...] = ()

    @property
    def final_x(self) -> FloatArray:
        return self.iterates[-1]

    @property
    def final_value(self) -> float:
        return self.values[-1]

    @property
    def best_value(self) -> float:
        return min(self.values)


def gradient_descent_fixed_step(
    objective: QuadraticObjective,
    x0: FloatArray,
    *,
    step_size: float,
    max_iter: int,
) -> OptimizationTrace:
    """Run gradient descent with a constant step size."""
    x = x0.astype(np.float64).copy()
    iterates = [x.copy()]
    values = [objective.value(x)]
    for _ in range(max_iter):
        x = x - step_size * objective.gradient(x)
        iterates.append(x.copy())
        values.append(objective.value(x))
    return OptimizationTrace(iterates=tuple(iterates), values=tuple(values))


def gradient_descent_exact_line_search(
    objective: QuadraticObjective,
    x0: FloatArray,
    *,
    max_iter: int,
) -> OptimizationTrace:
    """Run steepest descent with closed-form exact line search on a quadratic objective."""
    x = x0.astype(np.float64).copy()
    iterates = [x.copy()]
    values = [objective.value(x)]
    for _ in range(max_iter):
        direction = -objective.gradient(x)
        if float(np.linalg.norm(direction)) == 0.0:
            iterates.append(x.copy())
            values.append(objective.value(x))
            continue
        step = objective.exact_line_search_step(x, direction)
        x = x + step * direction
        iterates.append(x.copy())
        values.append(objective.value(x))
    return OptimizationTrace(iterates=tuple(iterates), values=tuple(values))


def projected_gradient_descent(
    objective: QuadraticObjective,
    x0: FloatArray,
    *,
    projector: Callable[[FloatArray], FloatArray],
    step_size: float,
    max_iter: int,
) -> OptimizationTrace:
    """Run projected gradient descent over a closed convex constraint set."""
    x = projector(x0.astype(np.float64).copy())
    iterates = [x.copy()]
    values = [objective.value(x)]
    for _ in range(max_iter):
        x = projector(x - step_size * objective.gradient(x))
        iterates.append(x.copy())
        values.append(objective.value(x))
    return OptimizationTrace(iterates=tuple(iterates), values=tuple(values))


def frank_wolfe(
    objective: QuadraticObjective,
    x0: FloatArray,
    *,
    lmo: Callable[[FloatArray], FloatArray],
    max_iter: int,
    exact_step: bool = True,
) -> OptimizationTrace:
    """Run conditional gradient (Frank-Wolfe) with duality-gap tracking."""
    x = x0.astype(np.float64).copy()
    iterates = [x.copy()]
    values = [objective.value(x)]
    gaps: list[float] = []

    for k in range(max_iter):
        grad = objective.gradient(x)
        vertex = lmo(grad)
        direction = vertex - x
        gap = float(grad @ (x - vertex))
        gaps.append(gap)
        if gap <= 1e-12:
            iterates.append(x.copy())
            values.append(objective.value(x))
            continue
        if exact_step:
            raw_step = objective.exact_line_search_step(x, direction)
            step = float(np.clip(raw_step, 0.0, 1.0))
        else:
            step = 2.0 / (k + 2.0)
        x = x + step * direction
        iterates.append(x.copy())
        values.append(objective.value(x))

    return OptimizationTrace(
        iterates=tuple(iterates),
        values=tuple(values),
        gaps=tuple(gaps),
    )


def subgradient_descent(
    objective: LassoObjective,
    x0: FloatArray,
    *,
    initial_step: float,
    max_iter: int,
) -> OptimizationTrace:
    """Run diminishing-step subgradient descent tracking the best objective seen."""
    x = x0.astype(np.float64).copy()
    iterates = [x.copy()]
    values = [objective.value(x)]

    for k in range(1, max_iter + 1):
        subgrad = objective.subgradient(x)
        norm = float(np.linalg.norm(subgrad))
        if norm > 0.0:
            step = initial_step / np.sqrt(k)
            x = x - step * (subgrad / norm)
        iterates.append(x.copy())
        values.append(objective.value(x))

    return OptimizationTrace(iterates=tuple(iterates), values=tuple(values))


def proximal_gradient_ista(
    objective: LassoObjective,
    x0: FloatArray,
    *,
    step_size: float | None = None,
    max_iter: int,
) -> OptimizationTrace:
    """Run Iterative Shrinkage-Thresholding Algorithm (ISTA) for composite LASSO."""
    x = x0.astype(np.float64).copy()
    alpha = (1.0 / objective.smooth_lipschitz()) if step_size is None else step_size
    threshold = alpha * objective.reg
    iterates = [x.copy()]
    values = [objective.value(x)]

    for _ in range(max_iter):
        grad_step = x - alpha * objective.smooth_gradient(x)
        x = soft_threshold(grad_step, threshold)
        iterates.append(x.copy())
        values.append(objective.value(x))

    return OptimizationTrace(iterates=tuple(iterates), values=tuple(values))
