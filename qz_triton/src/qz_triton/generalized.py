"""Generalized eigensolver API backed by the JAX-Triton QZ stage."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.active_qz import hessenberg_to_qz_active_eigvals_gpu
from qz_triton.lapack import generalized_hessenberg_lapack

ComplexMatrix = NDArray[np.complex128]


def generalized_eigvals_homogeneous_gpu(
    a: ComplexMatrix,
    b: ComplexMatrix,
    *,
    ilo: int = 0,
    ihi: int | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return homogeneous generalized eigenvalues ``(alpha, beta)``.

    The input pencil is ``A x = lambda B x``.  LAPACK-compatible CPU stages
    reduce the raw pencil to generalized Hessenberg form; the QZ iteration is
    then executed by the package's JAX-Triton active-QZ kernel.  The
    homogeneous return form preserves infinite eigenvalues from singular
    ``B`` matrices, which is important for BO's Darwin pencil.
    """
    a_np = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_np = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_inputs(a_np, b_np)
    n = a_np.shape[0]
    ihi = n - 1 if ihi is None else ihi
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")

    h, t = generalized_hessenberg_lapack(a_np, b_np, ilo=ilo, ihi=ihi)
    _, _, alpha, beta = hessenberg_to_qz_active_eigvals_gpu(h, t, ilo=ilo, ihi=ihi)
    return alpha, beta


def generalized_eigvals_gpu(
    a: ComplexMatrix,
    b: ComplexMatrix,
    *,
    ilo: int = 0,
    ihi: int | None = None,
) -> NDArray[np.complex128]:
    """Return generalized eigenvalues for ``A x = lambda B x``.

    Singular ``B`` produces infinite values.  Use
    ``generalized_eigvals_homogeneous_gpu`` when callers need to distinguish
    finite, infinite, and indeterminate homogeneous pairs explicitly.
    """
    alpha, beta = generalized_eigvals_homogeneous_gpu(a, b, ilo=ilo, ihi=ihi)
    with np.errstate(divide="ignore", invalid="ignore"):
        return alpha / beta


def _validate_inputs(a: ComplexMatrix, b: ComplexMatrix) -> None:
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected matching square matrices, got {a.shape} and {b.shape}")
