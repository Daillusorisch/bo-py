"""Public eigenvalue solving and mode matching wrappers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bo.dispersion import DispersionOperator
from bo.solvers.base import _solve_eigenvalues


@dataclass(frozen=True)
class EigenResult:
    """Eigenvalues returned by a dispersion solve."""

    omega: np.ndarray
    operator: DispersionOperator

    @property
    def matrix_shape(self) -> tuple[int, int]:
        """Return the solved matrix shape."""
        return self.operator.matrix.shape


class ScipyEigenSolver:
    """Compatibility wrapper around the current SciPy eigenvalue routine."""

    def solve(self, operator: DispersionOperator) -> EigenResult:
        """Solve the operator eigenvalue problem."""
        sim = operator.config.to_legacy()
        nn = operator.matrix.shape[0]
        nw = nn if sim.sp == 0 else min(nn, 10)
        omega = _solve_eigenvalues(
            operator.matrix,
            operator.mass_matrix,
            sim.sp,
            nw,
            sim.wg0,
            sim.iem,
            nn,
        )
        return EigenResult(omega=omega, operator=operator)


@dataclass(frozen=True)
class Mode:
    """Selected wave mode."""

    omega: complex
    index: int


class ModeMatcher:
    """Simple mode selectors for EigenResult objects."""

    def select_growing(self, result: EigenResult) -> Mode:
        """Select the mode with maximum imaginary frequency."""
        idx = int(np.argmax(result.omega.imag))
        return Mode(omega=complex(result.omega[idx]), index=idx)

    def select_nearest(self, result: EigenResult, target: complex) -> Mode:
        """Select the mode nearest to a target complex frequency."""
        idx = int(np.argmin(np.abs(result.omega - target)))
        return Mode(omega=complex(result.omega[idx]), index=idx)
