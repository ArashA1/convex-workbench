"""Convex objective functions, projections, and linear minimization oracles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class QuadraticObjective:
    """Strongly convex quadratic objective f(x) = 0.5 * x^T A x - b^T x."""

    matrix: FloatArray
    linear: FloatArray

    def __post_init__(self) -> None:
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("matrix must be square")
        if self.linear.ndim != 1 or self.linear.shape[0] != self.matrix.shape[0]:
            raise ValueError("linear term dimension must match matrix")

    def value(self, x: FloatArray) -> float:
        return float(0.5 * x @ (self.matrix @ x) - self.linear @ x)

    def gradient(self, x: FloatArray) -> FloatArray:
        result: FloatArray = self.matrix @ x - self.linear
        return result

    def exact_line_search_step(self, x: FloatArray, direction: FloatArray) -> float:
        """Return argmin_t f(x + t * direction) for SPD matrix."""
        grad = self.gradient(x)
        denom = float(direction @ (self.matrix @ direction))
        if denom <= 0.0:
            raise ValueError("direction must have positive curvature")
        return float(-(grad @ direction) / denom)

    def optimum(self) -> FloatArray:
        result: FloatArray = np.linalg.solve(self.matrix, self.linear)
        return result

    def lipschitz_constant(self) -> float:
        return float(np.linalg.eigvalsh(self.matrix).max())


@dataclass(frozen=True)
class LassoObjective:
    """Composite convex objective f(x) = 0.5 * ||A x - b||_2^2 + lam * ||x||_1."""

    design: FloatArray
    target: FloatArray
    reg: float

    def __post_init__(self) -> None:
        if self.design.ndim != 2:
            raise ValueError("design matrix must be 2D")
        if self.target.ndim != 1 or self.target.shape[0] != self.design.shape[0]:
            raise ValueError("target dimension must match design rows")
        if self.reg < 0.0:
            raise ValueError("regularization weight must be non-negative")

    def smooth_value(self, x: FloatArray) -> float:
        residual = self.design @ x - self.target
        return float(0.5 * (residual @ residual))

    def smooth_gradient(self, x: FloatArray) -> FloatArray:
        residual = self.design @ x - self.target
        result: FloatArray = self.design.T @ residual
        return result

    def value(self, x: FloatArray) -> float:
        return self.smooth_value(x) + self.reg * float(np.sum(np.abs(x)))

    def subgradient(self, x: FloatArray) -> FloatArray:
        result: FloatArray = self.smooth_gradient(x) + self.reg * np.sign(x)
        return result

    def smooth_lipschitz(self) -> float:
        singular_max = float(np.linalg.svd(self.design, compute_uv=False).max())
        return singular_max * singular_max


def soft_threshold(x: FloatArray, threshold: float) -> FloatArray:
    """Element-wise proximal operator for threshold * ||x||_1."""
    result: FloatArray = np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)
    return result


def project_simplex(v: FloatArray, radius: float = 1.0) -> FloatArray:
    """Euclidean projection onto the simplex {x >= 0 : sum(x) = radius} (Duchi et al., 2008)."""
    if radius <= 0.0:
        raise ValueError("simplex radius must be positive")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - radius
    indices = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / indices > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho]) / (rho + 1)
    projected: FloatArray = np.maximum(v - theta, 0.0)
    return projected


def lmo_simplex(gradient: FloatArray, radius: float = 1.0) -> FloatArray:
    """Linear minimization oracle over {x >= 0 : sum(x) = radius}."""
    vertex = np.zeros_like(gradient, dtype=np.float64)
    vertex[int(np.argmin(gradient))] = radius
    return vertex


def project_box(v: FloatArray, lower: float, upper: float) -> FloatArray:
    """Euclidean projection onto the axis-aligned box [lower, upper]^d."""
    if lower > upper:
        raise ValueError("lower bound must not exceed upper bound")
    projected: FloatArray = np.clip(v, lower, upper)
    return projected


def lmo_box(gradient: FloatArray, lower: float, upper: float) -> FloatArray:
    """Linear minimization oracle over the axis-aligned box [lower, upper]^d."""
    result: FloatArray = np.where(gradient >= 0.0, lower, upper).astype(np.float64)
    return result
