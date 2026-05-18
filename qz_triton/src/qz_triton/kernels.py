"""JAX-Triton kernels for complex row/column rotations.

Complex128 matrices are represented as separate real and imaginary float64
planes.  Public functions are functional: they accept JAX arrays and return new
JAX arrays, which matches how BO will call the package from JAX code.
"""

from __future__ import annotations

import numpy as np
import triton
import triton.language as tl
from numpy.typing import NDArray

from qz_triton.runtime import require_triton

ComplexMatrix = NDArray[np.complex128]


def to_planes(a: ComplexMatrix):
    """Move a NumPy complex128 matrix to JAX real/imag float64 planes."""
    _jax, jnp, _jt, _triton, _tl = require_triton()
    out = np.array(a, dtype=np.complex128, order="C", copy=True)
    return jnp.asarray(out.real), jnp.asarray(out.imag)


def planes_to_numpy(real, imag) -> ComplexMatrix:
    """Move JAX real/imag planes back to a NumPy complex128 matrix."""
    real_np = np.asarray(real)
    imag_np = np.asarray(imag)
    return (real_np + 1j * imag_np).astype(np.complex128, copy=False)


def rotate_rows(
    a: ComplexMatrix,
    row_i: int,
    row_j: int,
    c: float,
    s: complex,
    start_col: int = 0,
    stop_col: int | None = None,
) -> ComplexMatrix:
    """Return a copy of ``a`` with one row rotation performed through JAX-Triton."""
    real, imag = to_planes(a)
    real, imag = rotate_rows_planes(real, imag, row_i, row_j, c, s, start_col, stop_col)
    return planes_to_numpy(real, imag)


def rotate_cols(
    a: ComplexMatrix,
    col_i: int,
    col_j: int,
    c: float,
    s: complex,
    start_row: int = 0,
    stop_row: int | None = None,
) -> ComplexMatrix:
    """Return a copy of ``a`` with one column rotation performed through JAX-Triton."""
    real, imag = to_planes(a)
    real, imag = rotate_cols_planes(real, imag, col_i, col_j, c, s, start_row, stop_row)
    return planes_to_numpy(real, imag)


def rotate_rows_planes(
    real,
    imag,
    row_i: int,
    row_j: int,
    c: float,
    s: complex,
    start_col: int = 0,
    stop_col: int | None = None,
):
    """Rotate rows of JAX real/imag planes and return updated planes."""
    _jax, jnp, _jt, _triton, _tl = require_triton()
    coeffs = jnp.asarray([float(c), float(np.real(s)), float(np.imag(s)), 0.0, 0.0])
    return rotate_rows_with_coeffs_planes(real, imag, row_i, row_j, coeffs, start_col, stop_col)


def rotate_cols_planes(
    real,
    imag,
    col_i: int,
    col_j: int,
    c: float,
    s: complex,
    start_row: int = 0,
    stop_row: int | None = None,
):
    """Rotate columns of JAX real/imag planes and return updated planes."""
    _jax, jnp, _jt, _triton, _tl = require_triton()
    coeffs = jnp.asarray([float(c), float(np.real(s)), float(np.imag(s)), 0.0, 0.0])
    return rotate_cols_with_coeffs_planes(real, imag, col_i, col_j, coeffs, start_row, stop_row)


def rotate_rows_with_coeffs_planes(
    real,
    imag,
    row_i: int,
    row_j: int,
    coeffs,
    start_col: int = 0,
    stop_col: int | None = None,
):
    """Rotate rows using a JAX coefficient buffer ``[c, s.real, s.imag, r...]``."""
    _jax, _jnp, jt, _triton, _tl = require_triton()
    stop_col = real.shape[1] if stop_col is None else stop_col
    if stop_col <= start_col:
        return real, imag
    length = stop_col - start_col
    block = triton.next_power_of_2(length)
    return jt.triton_call(
        real,
        imag,
        coeffs,
        kernel=_rotate_rows_kernel,
        out_shape=(real, imag),
        grid=(1,),
        ncols=real.shape[1],
        row_i=row_i,
        row_j=row_j,
        start_col=start_col,
        length=length,
        BLOCK=block,
        input_output_aliases={0: 0, 1: 1},
    )


def rotate_cols_with_coeffs_planes(
    real,
    imag,
    col_i: int,
    col_j: int,
    coeffs,
    start_row: int = 0,
    stop_row: int | None = None,
):
    """Rotate columns using a JAX coefficient buffer ``[c, s.real, s.imag, r...]``."""
    _jax, _jnp, jt, _triton, _tl = require_triton()
    stop_row = real.shape[0] if stop_row is None else stop_row
    if stop_row <= start_row:
        return real, imag
    length = stop_row - start_row
    block = triton.next_power_of_2(length)
    return jt.triton_call(
        real,
        imag,
        coeffs,
        kernel=_rotate_cols_kernel,
        out_shape=(real, imag),
        grid=(1,),
        ncols=real.shape[1],
        col_i=col_i,
        col_j=col_j,
        start_row=start_row,
        length=length,
        BLOCK=block,
        input_output_aliases={0: 0, 1: 1},
    )


def lapack_lartg_coeffs(real, imag, row_f: int, col_f: int, row_g: int, col_g: int):
    """Compute ``ZLARTG`` coefficients for two JAX matrix entries."""
    _jax, jnp, jt, _triton, _tl = require_triton()
    coeff_shape = jnp.empty((5,), dtype=real.dtype)
    return jt.triton_call(
        real,
        imag,
        kernel=_lartg_kernel,
        out_shape=coeff_shape,
        grid=(1,),
        ncols=real.shape[1],
        row_f=row_f,
        col_f=col_f,
        row_g=row_g,
        col_g=col_g,
    )


def set_scalar_from_coeff_r_planes(real, imag, row: int, col: int, coeffs):
    """Return planes with one entry set to ``r`` from a coefficient buffer."""
    _jax, _jnp, jt, _triton, _tl = require_triton()
    return jt.triton_call(
        real,
        imag,
        coeffs,
        kernel=_set_scalar_from_coeff_r_kernel,
        out_shape=(real, imag),
        grid=(1,),
        ncols=real.shape[1],
        row=row,
        col=col,
        input_output_aliases={0: 0, 1: 1},
    )


def set_scalar_zero_planes(real, imag, row: int, col: int):
    """Return planes with one complex matrix entry set to zero."""
    _jax, _jnp, jt, _triton, _tl = require_triton()
    return jt.triton_call(
        real,
        imag,
        kernel=_set_scalar_zero_kernel,
        out_shape=(real, imag),
        grid=(1,),
        ncols=real.shape[1],
        row=row,
        col=col,
        input_output_aliases={0: 0, 1: 1},
    )


@triton.jit
def _rotate_rows_kernel(
    real,
    imag,
    coeffs,
    out_real,
    out_imag,
    ncols: tl.constexpr,
    row_i: tl.constexpr,
    row_j: tl.constexpr,
    start_col: tl.constexpr,
    length: tl.constexpr,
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
    c = tl.load(coeffs + 0)
    s_re = tl.load(coeffs + 1)
    s_im = tl.load(coeffs + 2)

    out_xr = c * xr + s_re * yr - s_im * yi
    out_xi = c * xi + s_re * yi + s_im * yr
    out_yr = c * yr - s_re * xr - s_im * xi
    out_yi = c * yi + s_im * xr - s_re * xi

    tl.store(out_real + x_idx, out_xr, mask=mask)
    tl.store(out_imag + x_idx, out_xi, mask=mask)
    tl.store(out_real + y_idx, out_yr, mask=mask)
    tl.store(out_imag + y_idx, out_yi, mask=mask)


@triton.jit
def _rotate_cols_kernel(
    real,
    imag,
    coeffs,
    out_real,
    out_imag,
    ncols: tl.constexpr,
    col_i: tl.constexpr,
    col_j: tl.constexpr,
    start_row: tl.constexpr,
    length: tl.constexpr,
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
    c = tl.load(coeffs + 0)
    s_re = tl.load(coeffs + 1)
    s_im = tl.load(coeffs + 2)

    out_xr = c * xr + s_re * yr - s_im * yi
    out_xi = c * xi + s_re * yi + s_im * yr
    out_yr = c * yr - s_re * xr - s_im * xi
    out_yi = c * yi + s_im * xr - s_re * xi

    tl.store(out_real + x_idx, out_xr, mask=mask)
    tl.store(out_imag + x_idx, out_xi, mask=mask)
    tl.store(out_real + y_idx, out_yr, mask=mask)
    tl.store(out_imag + y_idx, out_yi, mask=mask)


@triton.jit
def _lartg_kernel(
    real,
    imag,
    out,
    ncols: tl.constexpr,
    row_f: tl.constexpr,
    col_f: tl.constexpr,
    row_g: tl.constexpr,
    col_g: tl.constexpr,
):
    f_idx = row_f * ncols + col_f
    g_idx = row_g * ncols + col_g
    f_re = tl.load(real + f_idx)
    f_im = tl.load(imag + f_idx)
    g_re = tl.load(real + g_idx)
    g_im = tl.load(imag + g_idx)

    f_zero = (f_re == 0.0) & (f_im == 0.0)
    g_zero = (g_re == 0.0) & (g_im == 0.0)
    f2 = f_re * f_re + f_im * f_im
    g2 = g_re * g_re + g_im * g_im
    h2 = f2 + g2
    f_abs = tl.sqrt(f2)
    g_abs = tl.sqrt(g2)
    h = tl.sqrt(h2)

    c_general = f_abs / h
    r_re_general = f_re / c_general
    r_im_general = f_im / c_general
    scale = 1.0 / tl.sqrt(f2 * h2)
    s_re_general = g_re * f_re * scale + g_im * f_im * scale
    s_im_general = g_re * f_im * scale - g_im * f_re * scale

    s_re_f_zero = g_re / g_abs
    s_im_f_zero = -g_im / g_abs
    c = tl.where(g_zero, 1.0, tl.where(f_zero, 0.0, c_general))
    s_re = tl.where(g_zero, 0.0, tl.where(f_zero, s_re_f_zero, s_re_general))
    s_im = tl.where(g_zero, 0.0, tl.where(f_zero, s_im_f_zero, s_im_general))
    r_re = tl.where(g_zero, f_re, tl.where(f_zero, g_abs, r_re_general))
    r_im = tl.where(g_zero, f_im, tl.where(f_zero, 0.0, r_im_general))

    tl.store(out + 0, c)
    tl.store(out + 1, s_re)
    tl.store(out + 2, s_im)
    tl.store(out + 3, r_re)
    tl.store(out + 4, r_im)


@triton.jit
def _set_scalar_from_coeff_r_kernel(
    real,
    imag,
    coeffs,
    out_real,
    out_imag,
    ncols: tl.constexpr,
    row: tl.constexpr,
    col: tl.constexpr,
):
    idx = row * ncols + col
    tl.store(out_real + idx, tl.load(coeffs + 3))
    tl.store(out_imag + idx, tl.load(coeffs + 4))


@triton.jit
def _set_scalar_zero_kernel(
    real,
    imag,
    out_real,
    out_imag,
    ncols: tl.constexpr,
    row: tl.constexpr,
    col: tl.constexpr,
):
    idx = row * ncols + col
    tl.store(out_real + idx, 0.0)
    tl.store(out_imag + idx, 0.0)
