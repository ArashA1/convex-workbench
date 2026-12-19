"""Runnable benchmark comparing the three first-order solver pairs."""

from __future__ import annotations

import numpy as np

from convex_workbench.objectives import (
    LassoObjective,
    QuadraticObjective,
    lmo_simplex,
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


def main() -> None:
    # 1. Ill-conditioned quadratic: fixed step vs exact line search.
    quad = QuadraticObjective(
        matrix=np.diag(np.array([1.0, 20.0], dtype=np.float64)),
        linear=np.array([2.0, -4.0], dtype=np.float64),
    )
    x_star = quad.optimum()
    f_star = quad.value(x_star)
    x0 = np.array([10.0, 10.0], dtype=np.float64)
    fixed_step = 1.0 / quad.lipschitz_constant()

    gd_fixed = gradient_descent_fixed_step(quad, x0, step_size=fixed_step, max_iter=40)
    gd_exact = gradient_descent_exact_line_search(quad, x0, max_iter=40)

    # 2. Simplex-constrained quadratic: projected gradient vs Frank-Wolfe.
    constrained = QuadraticObjective(
        matrix=np.array([[2.0, 0.5], [0.5, 4.0]], dtype=np.float64),
        linear=np.array([1.2, 2.4], dtype=np.float64),
    )
    x0_simp = np.array([1.0, 0.0], dtype=np.float64)
    pgd = projected_gradient_descent(
        constrained,
        x0_simp,
        projector=project_simplex,
        step_size=1.0 / constrained.lipschitz_constant(),
        max_iter=40,
    )
    fw = frank_wolfe(constrained, x0_simp, lmo=lmo_simplex, max_iter=40, exact_step=True)

    # 3. Nonsmooth composite LASSO: subgradient vs proximal gradient (ISTA).
    rng = np.random.default_rng(7)
    design = rng.normal(size=(40, 12))
    truth = np.zeros(12, dtype=np.float64)
    truth[[1, 4, 9]] = np.array([2.5, -1.8, 1.2])
    target = design @ truth
    lasso = LassoObjective(design=design, target=target, reg=2.0)
    x0_lasso = np.zeros(12, dtype=np.float64)

    subg = subgradient_descent(lasso, x0_lasso, initial_step=1.0, max_iter=150)
    ista = proximal_gradient_ista(lasso, x0_lasso, max_iter=150)

    print("Convex Workbench — First-Order Solver Comparison")
    print(f"{'Experiment':<34} {'Metric':<18} {'Value':>14}")
    print("-" * 70)
    fixed_subopt = gd_fixed.final_value - f_star
    exact_subopt = gd_exact.final_value - f_star
    print(f"{'Quadratic (fixed step, 40 iters)':<34} {'suboptimality':<18} {fixed_subopt:>14.6e}")
    print(f"{'Quadratic (exact LS, 40 iters)':<34} {'suboptimality':<18} {exact_subopt:>14.6e}")
    print(f"{'Simplex (PGD, 40 iters)':<34} {'objective':<18} {pgd.final_value:>14.6f}")
    fw_gap = f"gap {fw.gaps[-1]:.2e}"
    print(
        f"{'Simplex (Frank-Wolfe, 40 iters)':<34} {'objective':<18} {fw.final_value:>14.6f} "
        f"({fw_gap})"
    )
    print(f"{'LASSO (subgradient, 150 iters)':<34} {'best objective':<18} {subg.best_value:>14.6f}")
    print(f"{'LASSO (ISTA, 150 iters)':<34} {'objective':<18} {ista.final_value:>14.6f}")


if __name__ == "__main__":
    main()
