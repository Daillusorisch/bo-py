"""JAX-Triton active-Hessenberg stage built from rotation kernels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.kernels import (
    active_hessenberg_fused_planes,
    lapack_lartg_coeffs,
    planes_to_numpy,
    rotate_cols_with_coeffs_planes,
    rotate_rows_with_coeffs_planes,
    set_scalar_from_coeff_r_planes,
    set_scalar_zero_planes,
    to_planes,
)
from qz_triton.runtime import require_triton

ComplexMatrix = NDArray[np.complex128]


def generalized_hessenberg_active_gpu(
    a: ComplexMatrix,
    b: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Run the active-Hessenberg structural reduction through fused JAX-Triton.

    For singular BO pencils, tiny intermediate entries can choose different
    Givens phases than LAPACK/faer while still producing a valid Hessenberg /
    triangular pencil.  Downstream validation should therefore check Schur
    structure and eigenvalue residuals, not entrywise equality for pathological
    active blocks.
    """
    a_np = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_np = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_inputs(a_np, b_np, ilo, ihi)
    if ihi <= ilo + 1:
        return a_np, b_np

    require_triton()
    a_real, a_imag = to_planes(a_np)
    b_real, b_imag = to_planes(b_np)
    a_real, a_imag, b_real, b_imag = active_hessenberg_fused_planes(
        a_real, a_imag, b_real, b_imag, ilo=ilo, ihi=ihi
    )
    return planes_to_numpy(a_real, a_imag), planes_to_numpy(b_real, b_imag)


def generalized_hessenberg_active_gpu_iterative(
    a: ComplexMatrix,
    b: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Debug fallback for the active-Hessenberg stage through small Triton calls.

    The loop order mirrors the local faer fork's
    ``generalized_hessenberg_lapack_active_c64``.  This function keeps matrix
    state in JAX device arrays and dispatches Triton kernels for coefficient
    generation, scalar writes, and row/column rotations.
    """
    a_np = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_np = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_inputs(a_np, b_np, ilo, ihi)
    if ihi <= ilo + 1:
        return a_np, b_np

    require_triton()
    a_real, a_imag = to_planes(a_np)
    b_real, b_imag = to_planes(b_np)

    rows, cols = np.tril_indices(a_np.shape[0], k=-1)
    b_real = b_real.at[rows, cols].set(0.0)
    b_imag = b_imag.at[rows, cols].set(0.0)

    for jcol in range(ilo, ihi - 1):
        for jrow in range(ihi, jcol + 1, -1):
            coeffs = lapack_lartg_coeffs(a_real, a_imag, jrow - 1, jcol, jrow, jcol)
            a_real, a_imag = set_scalar_from_coeff_r_planes(
                a_real, a_imag, jrow - 1, jcol, coeffs
            )
            a_real, a_imag = set_scalar_zero_planes(a_real, a_imag, jrow, jcol)
            a_real, a_imag = rotate_rows_with_coeffs_planes(
                a_real, a_imag, jrow - 1, jrow, coeffs, start_col=jcol + 1
            )
            b_real, b_imag = rotate_rows_with_coeffs_planes(
                b_real, b_imag, jrow - 1, jrow, coeffs, start_col=jrow - 1
            )

            coeffs = lapack_lartg_coeffs(b_real, b_imag, jrow, jrow, jrow, jrow - 1)
            b_real, b_imag = set_scalar_from_coeff_r_planes(b_real, b_imag, jrow, jrow, coeffs)
            b_real, b_imag = set_scalar_zero_planes(b_real, b_imag, jrow, jrow - 1)
            a_real, a_imag = rotate_cols_with_coeffs_planes(
                a_real, a_imag, jrow, jrow - 1, coeffs, stop_row=ihi + 1
            )
            b_real, b_imag = rotate_cols_with_coeffs_planes(
                b_real, b_imag, jrow, jrow - 1, coeffs, stop_row=jrow
            )

    return planes_to_numpy(a_real, a_imag), planes_to_numpy(b_real, b_imag)


def _validate_inputs(a: ComplexMatrix, b: ComplexMatrix, ilo: int, ihi: int) -> None:
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError(f"expected square matching matrices, got {a.shape} and {b.shape}")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
