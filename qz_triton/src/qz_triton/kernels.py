"""Triton kernels for complex row/column rotations.

Complex128 matrices are represented as separate real and imaginary float64
planes.  This keeps the kernels simple and avoids relying on complex dtype
support in Triton code generation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.runtime import require_triton

ComplexMatrix = NDArray[np.complex128]


def rotate_rows(
    a: ComplexMatrix,
    row_i: int,
    row_j: int,
    c: float,
    s: complex,
    start_col: int = 0,
    stop_col: int | None = None,
) -> ComplexMatrix:
    """Return a copy of ``a`` with one row rotation performed on the GPU."""
    torch, triton, _tl = require_triton()
    out = np.array(a, dtype=np.complex128, order="C", copy=True)
    stop_col = out.shape[1] if stop_col is None else stop_col
    if stop_col <= start_col:
        return out

    real = torch.asarray(out.real.copy(), device="cuda")
    imag = torch.asarray(out.imag.copy(), device="cuda")
    rotate_rows_inplace(real, imag, row_i, row_j, c, s, start_col, stop_col)
    return _torch_planes_to_numpy(real, imag)


def rotate_rows_inplace(
    real,
    imag,
    row_i: int,
    row_j: int,
    c: float,
    s: complex,
    start_col: int = 0,
    stop_col: int | None = None,
) -> None:
    """Rotate rows of CUDA real/imag planes in place."""
    _torch, triton, _tl = require_triton()
    stop_col = real.shape[1] if stop_col is None else stop_col
    if stop_col <= start_col:
        return
    ncols = real.shape[1]
    length = stop_col - start_col
    block = triton.next_power_of_2(length)
    _rotate_rows_kernel[(1,)](
        real,
        imag,
        ncols,
        row_i,
        row_j,
        start_col,
        length,
        float(c),
        float(np.real(s)),
        float(np.imag(s)),
        BLOCK=block,
    )


def rotate_cols(
    a: ComplexMatrix,
    col_i: int,
    col_j: int,
    c: float,
    s: complex,
    start_row: int = 0,
    stop_row: int | None = None,
) -> ComplexMatrix:
    """Return a copy of ``a`` with one column rotation performed on the GPU."""
    torch, triton, _tl = require_triton()
    out = np.array(a, dtype=np.complex128, order="C", copy=True)
    stop_row = out.shape[0] if stop_row is None else stop_row
    if stop_row <= start_row:
        return out

    real = torch.asarray(out.real.copy(), device="cuda")
    imag = torch.asarray(out.imag.copy(), device="cuda")
    rotate_cols_inplace(real, imag, col_i, col_j, c, s, start_row, stop_row)
    return _torch_planes_to_numpy(real, imag)


def rotate_cols_inplace(
    real,
    imag,
    col_i: int,
    col_j: int,
    c: float,
    s: complex,
    start_row: int = 0,
    stop_row: int | None = None,
) -> None:
    """Rotate columns of CUDA real/imag planes in place."""
    _torch, triton, _tl = require_triton()
    stop_row = real.shape[0] if stop_row is None else stop_row
    if stop_row <= start_row:
        return
    ncols = real.shape[1]
    length = stop_row - start_row
    block = triton.next_power_of_2(length)
    _rotate_cols_kernel[(1,)](
        real,
        imag,
        ncols,
        col_i,
        col_j,
        start_row,
        length,
        float(c),
        float(np.real(s)),
        float(np.imag(s)),
        BLOCK=block,
    )


def _torch_planes_to_numpy(real, imag) -> ComplexMatrix:
    return (real.cpu().numpy() + 1j * imag.cpu().numpy()).astype(np.complex128, copy=False)


def _define_kernels():
    _torch, triton, tl = require_triton()

    @triton.jit
    def rotate_rows_kernel(
        real,
        imag,
        ncols,
        row_i,
        row_j,
        start_col,
        length,
        c,
        s_re,
        s_im,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < length
        cols = start_col + offsets
        x_idx = row_i * ncols + cols
        y_idx = row_j * ncols + cols

        xr = tl.load(real + x_idx, mask=mask)
        xi = tl.load(imag + x_idx, mask=mask)
        yr = tl.load(real + y_idx, mask=mask)
        yi = tl.load(imag + y_idx, mask=mask)

        # x' = c*x + s*y; y' = c*y - conj(s)*x.
        out_xr = c * xr + s_re * yr - s_im * yi
        out_xi = c * xi + s_re * yi + s_im * yr
        out_yr = c * yr - s_re * xr - s_im * xi
        out_yi = c * yi + s_im * xr - s_re * xi

        tl.store(real + x_idx, out_xr, mask=mask)
        tl.store(imag + x_idx, out_xi, mask=mask)
        tl.store(real + y_idx, out_yr, mask=mask)
        tl.store(imag + y_idx, out_yi, mask=mask)

    @triton.jit
    def rotate_cols_kernel(
        real,
        imag,
        ncols,
        col_i,
        col_j,
        start_row,
        length,
        c,
        s_re,
        s_im,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < length
        rows = start_row + offsets
        x_idx = rows * ncols + col_i
        y_idx = rows * ncols + col_j

        xr = tl.load(real + x_idx, mask=mask)
        xi = tl.load(imag + x_idx, mask=mask)
        yr = tl.load(real + y_idx, mask=mask)
        yi = tl.load(imag + y_idx, mask=mask)

        out_xr = c * xr + s_re * yr - s_im * yi
        out_xi = c * xi + s_re * yi + s_im * yr
        out_yr = c * yr - s_re * xr - s_im * xi
        out_yi = c * yi + s_im * xr - s_re * xi

        tl.store(real + x_idx, out_xr, mask=mask)
        tl.store(imag + x_idx, out_xi, mask=mask)
        tl.store(real + y_idx, out_yr, mask=mask)
        tl.store(imag + y_idx, out_yi, mask=mask)

    return rotate_rows_kernel, rotate_cols_kernel


class _LazyKernel:
    def __init__(self, index: int):
        self._index = index
        self._kernel = None

    def __getitem__(self, grid):
        if self._kernel is None:
            kernels = _define_kernels()
            self._kernel = kernels[self._index]
        return self._kernel[grid]


_rotate_rows_kernel = _LazyKernel(0)
_rotate_cols_kernel = _LazyKernel(1)
