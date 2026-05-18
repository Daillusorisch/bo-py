"""NumPy references for the faer/LAPACK-active QZ stages being ported."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.givens import lapack_lartg

ComplexMatrix = NDArray[np.complex128]


def apply_row_rotation(
    a: ComplexMatrix,
    row_i: int,
    row_j: int,
    c: float,
    s: complex,
    start_col: int = 0,
    stop_col: int | None = None,
) -> None:
    """Apply faer's complex Givens rotation to rows ``row_i`` and ``row_j``."""
    stop_col = a.shape[1] if stop_col is None else stop_col
    x = a[row_i, start_col:stop_col].copy()
    y = a[row_j, start_col:stop_col].copy()
    a[row_i, start_col:stop_col] = c * x + s * y
    a[row_j, start_col:stop_col] = c * y - np.conj(s) * x


def apply_col_rotation(
    a: ComplexMatrix,
    col_i: int,
    col_j: int,
    c: float,
    s: complex,
    start_row: int = 0,
    stop_row: int | None = None,
) -> None:
    """Apply faer's transposed ``rot(c, s, x, y)`` to two columns in place."""
    stop_row = a.shape[0] if stop_row is None else stop_row
    x = a[start_row:stop_row, col_i].copy()
    y = a[start_row:stop_row, col_j].copy()
    a[start_row:stop_row, col_i] = c * x + s * y
    a[start_row:stop_row, col_j] = c * y - np.conj(s) * x


def active_hessenberg_step(
    a: ComplexMatrix,
    b: ComplexMatrix,
    jcol: int,
    jrow: int,
    ihi: int,
) -> None:
    """Run one faer active-Hessenberg row/column annihilation step in place."""
    c, s, r = lapack_lartg(a[jrow - 1, jcol], a[jrow, jcol])
    a[jrow - 1, jcol] = r
    a[jrow, jcol] = 0.0
    apply_row_rotation(a, jrow - 1, jrow, c, s, start_col=jcol + 1)
    apply_row_rotation(b, jrow - 1, jrow, c, s, start_col=jrow - 1)

    c, s, r = lapack_lartg(b[jrow, jrow], b[jrow, jrow - 1])
    b[jrow, jrow] = r
    b[jrow, jrow - 1] = 0.0
    apply_col_rotation(a, jrow, jrow - 1, c, s, stop_row=ihi + 1)
    apply_col_rotation(b, jrow, jrow - 1, c, s, stop_row=jrow)


def generalized_hessenberg_active(
    a: ComplexMatrix,
    b: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Reference active generalized-Hessenberg reduction from the faer fork.

    This starts after LAPACK-style active QR has made ``b`` upper triangular.
    It mirrors ``generalized_hessenberg_lapack_active_c64`` and is used as the
    CPU oracle while individual rotations are replaced by Triton kernels.
    """
    a_out = np.array(a, dtype=np.complex128, copy=True)
    b_out = np.array(b, dtype=np.complex128, copy=True)
    n = a_out.shape[0]
    if a_out.shape != (n, n) or b_out.shape != (n, n):
        raise ValueError(f"expected square matching matrices, got {a_out.shape} and {b_out.shape}")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
    if ihi <= ilo + 1:
        return a_out, b_out

    rows, cols = np.tril_indices(n, k=-1)
    b_out[rows, cols] = 0.0
    for jcol in range(ilo, ihi - 1):
        for jrow in range(ihi, jcol + 1, -1):
            active_hessenberg_step(a_out, b_out, jcol, jrow, ihi)
    return a_out, b_out
