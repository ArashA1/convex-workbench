"""Unit tests verifying convergence, feasibility, and optimality invariants."""

from __future__ import annotations

import numpy as np

from convex_workbench.objectives import (
    LassoObjective,
    QuadraticObjective,
    lmo_box,
    lmo_simplex,
    project_box,
    project_simplex,
)
from convex_workbench.solvers import (
    frank_wolfe,
    gradient_descent_exact_line_search,
    gradient_descent_fixed_step,
    projected_gradient_descent,
    proximal_gradient_ista,
    subgradient_descent,
)


def test_exact_line_search_outperforms_fixed_step_on_ill_conditioned_quadratic() -> None:
    quad = QuadraticObjective(
        matrix=np.diag(np.array([1.0, 20.0], dtype=np.float64)),
        linear=np.array([2.0, -4.0], dtype=np.float64),
    )
    x_star = quad.optimum()
    f_star = quad.value(x_star)
    x0 = np.array([10.0, 10.0], dtype=np.float64)

    fixed = gradient_descent_fixed_step(
        quad,
        x0,
        step_size=1.0 / quad.lipschitz_constant(),
        max_iter=50,
    )
    exact = gradient_descent_exact_line_search(quad, x0, max_iter=50)

    assert exact.final_value - f_star < fixed.final_value - f_star
    assert np.allclose(exact.final_x, x_star, atol=1e-4)
    assert all(b <= a + 1e-12 for a, b in zip(exact.values, exact.values[1:], strict=False))


def test_projected_gradient_and_frank_wolfe_stay_feasible_and_converge() -> None:
    quad = QuadraticObjective(
        matrix=np.array([[2.0, 0.5], [0.5, 4.0]], dtype=np.float64),
        linear=np.array([1.2, 2.4], dtype=np.float64),
    )
    x0 = np.array([1.0, 0.0], dtype=np.float64)

    pgd = projected_gradient_descent(
        quad,
        x0,
        projector=project_simplex,
        step_size=1.0 / quad.lipschitz_constant(),
        max_iter=80,
    )
    fw = frank_wolfe(quad, x0, lmo=lmo_simplex, max_iter=80, exact_step=True)

    for x in (*pgd.iterates, *fw.iterates):
        assert np.all(x >= -1e-12)
        assert abs(float(np.sum(x)) - 1.0) <= 1e-10

    assert abs(pgd.final_value - fw.final_value) < 1e-6
    assert fw.gaps[-1] < 1e-5


def test_box_constrained_solvers_agree() -> None:
    quad = QuadraticObjective(
        matrix=np.array([[3.0, -0.5], [-0.5, 2.0]], dtype=np.float64),
        linear=np.array([5.0, -4.0], dtype=np.float64),
    )
    x0 = np.array([0.0, 0.0], dtype=np.float64)

    pgd = projected_gradient_descent(
        quad,
        x0,
        projector=lambda v: project_box(v, -1.0, 1.0),
        step_size=1.0 / quad.lipschitz_constant(),
        max_iter=60,
    )
    fw = frank_wolfe(
        quad,
        x0,
        lmo=lambda g: lmo_box(g, -1.0, 1.0),
        max_iter=60,
        exact_step=True,
    )

    assert np.allclose(pgd.final_x, np.array([1.0, -1.0]), atol=1e-6)
    assert np.allclose(fw.final_x, np.array([1.0, -1.0]), atol=1e-4)
    assert fw.gaps[-1] < 1e-4


def test_ista_outperforms_subgradient_on_lasso_and_recovers_sparsity() -> None:
    rng = np.random.default_rng(7)
    design = rng.normal(size=(40, 12))
    truth = np.zeros(12, dtype=np.float64)
    truth[[1, 4, 9]] = np.array([2.5, -1.8, 1.2])
    target = design @ truth
    lasso = LassoObjective(design=design, target=target, reg=2.0)
    x0 = np.zeros(12, dtype=np.float64)

    subg = subgradient_descent(lasso, x0, initial_step=1.0, max_iter=200)
    ista = proximal_gradient_ista(lasso, x0, max_iter=200)

    assert ista.final_value < subg.best_value
    assert int(np.sum(np.abs(ista.final_x) < 1e-6)) >= 5
