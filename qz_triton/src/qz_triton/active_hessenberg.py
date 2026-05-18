"""GPU active-Hessenberg stage built from Triton rotation kernels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.givens import lapack_lartg
from qz_triton.kernels import rotate_cols_inplace, rotate_rows_inplace
from qz_triton.runtime import require_triton

ComplexMatrix = NDArray[np.complex128]


def generalized_hessenberg_active_gpu(
    a: ComplexMatrix,
    b: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Run the faer active-Hessenberg stage with Triton row/column updates.

    The loop order and rotations mirror the local faer fork's
    ``generalized_hessenberg_lapack_active_c64``.  The Givens coefficients are
    still computed on the host because the next piece of work is to port
    ``ZLARTG`` and the QZ deflation scalar logic.  Matrix updates stay on CUDA
    real/imag planes across the whole stage.
    """
    torch, _triton, _tl = require_triton()
    a_np = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_np = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_inputs(a_np, b_np, ilo, ihi)
    if ihi <= ilo + 1:
        return a_np, b_np

    a_real = torch.asarray(a_np.real.copy(), device="cuda")
    a_imag = torch.asarray(a_np.imag.copy(), device="cuda")
    b_real = torch.asarray(b_np.real.copy(), device="cuda")
    b_imag = torch.asarray(b_np.imag.copy(), device="cuda")

    rows, cols = torch.tril_indices(a_np.shape[0], a_np.shape[0], offset=-1, device="cuda")
    b_real[rows, cols] = 0.0
    b_imag[rows, cols] = 0.0

    for jcol in range(ilo, ihi - 1):
        for jrow in range(ihi, jcol + 1, -1):
            f = _scalar(a_real, a_imag, jrow - 1, jcol)
            g = _scalar(a_real, a_imag, jrow, jcol)
            c, s, r = lapack_lartg(f, g)
            _set_scalar(a_real, a_imag, jrow - 1, jcol, r)
            _set_scalar(a_real, a_imag, jrow, jcol, 0.0j)
            rotate_rows_inplace(a_real, a_imag, jrow - 1, jrow, c, s, start_col=jcol + 1)
            rotate_rows_inplace(b_real, b_imag, jrow - 1, jrow, c, s, start_col=jrow - 1)

            f = _scalar(b_real, b_imag, jrow, jrow)
            g = _scalar(b_real, b_imag, jrow, jrow - 1)
            c, s, r = lapack_lartg(f, g)
            _set_scalar(b_real, b_imag, jrow, jrow, r)
            _set_scalar(b_real, b_imag, jrow, jrow - 1, 0.0j)
            rotate_cols_inplace(a_real, a_imag, jrow, jrow - 1, c, s, stop_row=ihi + 1)
            rotate_cols_inplace(b_real, b_imag, jrow, jrow - 1, c, s, stop_row=jrow)

    return _planes_to_numpy(a_real, a_imag), _planes_to_numpy(b_real, b_imag)


def _validate_inputs(a: ComplexMatrix, b: ComplexMatrix, ilo: int, ihi: int) -> None:
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError(f"expected square matching matrices, got {a.shape} and {b.shape}")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")


def _scalar(real, imag, row: int, col: int) -> complex:
    return complex(float(real[row, col].item()), float(imag[row, col].item()))


def _set_scalar(real, imag, row: int, col: int, value: complex) -> None:
    real[row, col] = float(np.real(value))
    imag[row, col] = float(np.imag(value))


def _planes_to_numpy(real, imag) -> ComplexMatrix:
    return (real.cpu().numpy() + 1j * imag.cpu().numpy()).astype(np.complex128, copy=False)
