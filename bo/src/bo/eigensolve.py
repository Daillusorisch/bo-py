"""Public eigenvalue solving and mode matching wrappers."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import numpy as np

from bo.core.runtime import runtime_config
from bo.dispersion import DispersionOperator
from bo.solvers.base import _solve_eigenvalues


@dataclass(frozen=True)
class EigenSolveOptions:
    """Options for public eigenvalue solving.

    Role:
        Lets callers choose dense vs sparse solving and sparse target
        parameters without mutating the simulation config.

    Formula:
        Dense solving computes all eigenvalues of M or the generalized Darwin
        pair. Sparse solving computes up to ``max_modes`` eigenvalues near
        ``sigma`` using the same shift-invert path as the current solver.

    Units:
        ``sigma`` is an angular frequency in the active BO unit system.

    Branch assumptions:
        ``use_sparse=False`` ignores ``max_modes`` because dense eigensolve
        returns the full spectrum. ``sigma=None`` falls back to the config's
        initial eigenvalue target.

    Reference:
        ``bo.solvers.base._solve_eigenvalues``.
    """

    max_modes: int = 100
    sigma: complex | None = None
    use_sparse: bool = True
    tolerance: float = 1e-8


@dataclass(frozen=True)
class EigenResult:
    """Eigenvalues returned by a dispersion solve."""

    omega: np.ndarray
    operator: DispersionOperator
    eigenvectors: np.ndarray | None = None

    @property
    def matrix_shape(self) -> tuple[int, int]:
        """Return the solved matrix shape."""
        return self.operator.matrix.shape


class ScipyEigenSolver:
    """Public wrapper around the current SciPy eigenvalue routine."""

    def __init__(self, options: EigenSolveOptions | None = None) -> None:
        self.options = options

    def solve(self, operator: DispersionOperator) -> EigenResult:
        """Solve the operator eigenvalue problem."""
        sim = runtime_config(operator.config)
        nn = operator.matrix.shape[0]
        options = self.options
        sp = sim.sparse_mode
        wg = sim.initial_guess
        nw = nn if sim.sparse_mode == 0 else min(nn, 10)
        if options is not None:
            sp = 1 if options.use_sparse else 0
            nw = nn if not options.use_sparse else min(nn, options.max_modes)
            wg = sim.initial_guess if options.sigma is None else options.sigma
        omega = _solve_eigenvalues(
            operator.matrix,
            operator.mass_matrix,
            sp,
            nw,
            wg,
            sim.model,
            nn,
        )
        return EigenResult(omega=omega, operator=operator)


@dataclass(frozen=True)
class Mode:
    """Selected wave mode."""

    omega: complex
    index: int
    residual: float | None = None
    label: str | None = None


class ModeMatcher:
    """Simple mode selectors for EigenResult objects."""

    def select_growing(
        self,
        result: EigenResult,
        real_abs_max: float | None = None,
        imag_min: float = 0.0,
    ) -> Mode:
        """Select the mode with maximum imaginary frequency."""
        mask = result.omega.imag >= imag_min
        if real_abs_max is not None:
            mask &= np.abs(result.omega.real) <= real_abs_max
        candidates = np.where(mask)[0]
        idx = int(candidates[np.argmax(result.omega[candidates].imag)]) if candidates.size else int(np.argmax(result.omega.imag))
        return Mode(omega=complex(result.omega[idx]), index=idx)

    def select_nearest(self, result: EigenResult, target: complex, use_imag: bool = True) -> Mode:
        """Select the mode nearest to a target complex frequency."""
        if use_imag:
            distance = np.abs(result.omega - target)
        else:
            distance = np.abs(result.omega.real - target.real)
        idx = int(np.argmin(distance))
        return Mode(omega=complex(result.omega[idx]), index=idx, residual=float(distance[idx]))


class JaxDenseEigenSolver:
    """Dense JAX eigensolver facade for EM3D/Darwin matrices."""

    def solve(self, operator: DispersionOperator) -> EigenResult:
        if operator.mass_matrix is not None:
            from qz_triton import generalized_eigvals_gpu, triton_available

            # qz-triton currently provides eigvals only.  Keep differentiable
            # generalized eigensolves on bo.backends.jax.eigvals_dense_generalized,
            # whose custom JVP still needs SciPy's left/right eigenvectors.
            if triton_available():
                omega = generalized_eigvals_gpu(operator.matrix, operator.mass_matrix)
            else:
                from bo.backends.jax import eigvals_dense_generalized

                omega = np.asarray(eigvals_dense_generalized(operator.matrix, operator.mass_matrix))
            omega = omega[np.isfinite(omega)]
        else:
            from bo.backends.jax import diffable_eigvals_dense

            omega = np.asarray(diffable_eigvals_dense(operator.matrix))
        return EigenResult(omega=omega, operator=operator)


def _register_public_submodules() -> None:
    scipy_module = types.ModuleType(f"{__name__}.scipy")
    scipy_module.EigenSolveOptions = EigenSolveOptions
    scipy_module.ScipyEigenSolver = ScipyEigenSolver
    sys.modules[scipy_module.__name__] = scipy_module

    matching_module = types.ModuleType(f"{__name__}.matching")
    matching_module.Mode = Mode
    matching_module.ModeMatcher = ModeMatcher
    sys.modules[matching_module.__name__] = matching_module


_register_public_submodules()
