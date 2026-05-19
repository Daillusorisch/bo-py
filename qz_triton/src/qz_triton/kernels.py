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
    out = np.empty(real_np.shape, dtype=np.complex128)
    out.real = real_np
    out.imag = imag_np
    return out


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


def active_hessenberg_fused_planes(
    real,
    imag,
    b_real,
    b_imag,
    ilo: int,
    ihi: int,
    *,
    chunk_cols: int = 256,
):
    """Run the active-Hessenberg loop through coarse fused JAX-Triton kernels."""
    _jax, _jnp, jt, triton, _tl = require_triton()
    n = real.shape[0]
    if (
        real.shape != (n, n)
        or imag.shape != (n, n)
        or b_real.shape != (n, n)
        or b_imag.shape != (n, n)
    ):
        raise ValueError("expected square matching real/imag planes")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
    if chunk_cols < 1:
        raise ValueError(f"chunk_cols must be positive, got {chunk_cols}")
    block = triton.next_power_of_2(n)
    jcol = ilo
    clear_lower = True
    while jcol < ihi - 1:
        jcol_stop = min(jcol + chunk_cols, ihi - 1)
        real, imag, b_real, b_imag = jt.triton_call(
            real,
            imag,
            b_real,
            b_imag,
            kernel=_active_hessenberg_kernel,
            out_shape=(real, imag, b_real, b_imag),
            grid=(1,),
            n=n,
            jcol_start=jcol,
            jcol_stop=jcol_stop,
            ihi=ihi,
            clear_lower=clear_lower,
            BLOCK=block,
            input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3},
        )
        clear_lower = False
        jcol = jcol_stop
    return real, imag, b_real, b_imag


def active_qz_eigvals_fused_planes(real, imag, b_real, b_imag, ilo: int, ihi: int):
    """Run an eigvals-only active QZ loop in one JAX-Triton kernel."""
    _jax, jnp, jt, triton, _tl = require_triton()
    n = real.shape[0]
    if (
        real.shape != (n, n)
        or imag.shape != (n, n)
        or b_real.shape != (n, n)
        or b_imag.shape != (n, n)
    ):
        raise ValueError("expected square matching real/imag planes")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
    block = triton.next_power_of_2(n)
    alpha_real = jnp.empty((n,), dtype=real.dtype)
    alpha_imag = jnp.empty((n,), dtype=real.dtype)
    beta_real = jnp.empty((n,), dtype=real.dtype)
    beta_imag = jnp.empty((n,), dtype=real.dtype)
    return jt.triton_call(
        real,
        imag,
        b_real,
        b_imag,
        kernel=_active_qz_eigvals_kernel,
        out_shape=(real, imag, b_real, b_imag, alpha_real, alpha_imag, beta_real, beta_imag),
        grid=(1,),
        n=n,
        ilo=ilo,
        ihi=ihi,
        BLOCK=block,
    )


@triton.jit
def _cadd(ar, ai, br, bi):
    return ar + br, ai + bi


@triton.jit
def _csub(ar, ai, br, bi):
    return ar - br, ai - bi


@triton.jit
def _cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


@triton.jit
def _cscale(ar, ai, scale):
    return ar * scale, ai * scale


@triton.jit
def _cdiv(ar, ai, br, bi):
    denom = br * br + bi * bi
    denom = tl.where(denom == 0.0, 1.0, denom)
    return (ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom


@triton.jit
def _cabs1(ar, ai):
    return tl.abs(ar) + tl.abs(ai)


@triton.jit
def _cabs(ar, ai):
    scale = tl.maximum(tl.abs(ar), tl.abs(ai))
    scale_safe = tl.where(scale == 0.0, 1.0, scale)
    sr = ar / scale_safe
    si = ai / scale_safe
    return scale * tl.sqrt(sr * sr + si * si)


@triton.jit
def _csqrt(ar, ai):
    mag = _cabs(ar, ai)
    real = tl.sqrt(tl.maximum((mag + ar) * 0.5, 0.0))
    imag_abs = tl.sqrt(tl.maximum((mag - ar) * 0.5, 0.0))
    imag = tl.where(ai < 0.0, -imag_abs, imag_abs)
    return real, imag


@triton.jit
def _loadc(real, imag, idx):
    return tl.load(real + idx), tl.load(imag + idx)


@triton.jit
def _storec(real, imag, idx, re, im):
    tl.store(real + idx, re)
    tl.store(imag + idx, im)


@triton.jit
def _rotate_vector_pair(xr, xi, yr, yi, c, s_re, s_im):
    return _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)


@triton.jit
def _normalize_qz_diag_kernel_values(h_re, h_im, t_re, t_im):
    safmin = 2.2250738585072014e-308
    absb = _cabs(t_re, t_im)
    sign_re = t_re / tl.where(absb == 0.0, 1.0, absb)
    sign_im = -t_im / tl.where(absb == 0.0, 1.0, absb)
    out_h_re, out_h_im = _cmul(h_re, h_im, sign_re, sign_im)
    use = absb > safmin
    return (
        tl.where(use, out_h_re, h_re),
        tl.where(use, out_h_im, h_im),
        tl.where(use, absb, 0.0),
        0.0,
    )


@triton.jit
def _copy_qz_inputs(
    a_real,
    a_imag,
    b_real,
    b_imag,
    out_a_real,
    out_a_imag,
    out_b_real,
    out_b_imag,
    n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    row = 0
    while row < n:
        mask = offsets < n
        idx = row * n + offsets
        tl.store(out_a_real + idx, tl.load(a_real + idx, mask=mask), mask=mask)
        tl.store(out_a_imag + idx, tl.load(a_imag + idx, mask=mask), mask=mask)
        tl.store(out_b_real + idx, tl.load(b_real + idx, mask=mask), mask=mask)
        tl.store(out_b_imag + idx, tl.load(b_imag + idx, mask=mask), mask=mask)
        row += 1
    tl.debug_barrier()


@triton.jit
def _qz_store_diag(
    a_real,
    a_imag,
    b_real,
    b_imag,
    alpha_real,
    alpha_imag,
    beta_real,
    beta_imag,
    n: tl.constexpr,
    j: tl.constexpr,
):
    idx = j * n + j
    h_re, h_im = _loadc(a_real, a_imag, idx)
    t_re, t_im = _loadc(b_real, b_imag, idx)
    h_re, h_im, t_re, t_im = _normalize_qz_diag_kernel_values(h_re, h_im, t_re, t_im)
    _storec(a_real, a_imag, idx, h_re, h_im)
    _storec(b_real, b_imag, idx, t_re, t_im)
    _storec(alpha_real, alpha_imag, j, h_re, h_im)
    _storec(beta_real, beta_imag, j, t_re, t_im)


@triton.jit
def _active_qz_eigvals_kernel(
    a_real,
    a_imag,
    b_real,
    b_imag,
    out_a_real,
    out_a_imag,
    out_b_real,
    out_b_imag,
    alpha_real,
    alpha_imag,
    beta_real,
    beta_imag,
    n: tl.constexpr,
    ilo: tl.constexpr,
    ihi: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _copy_qz_inputs(
        a_real, a_imag, b_real, b_imag, out_a_real, out_a_imag, out_b_real, out_b_imag, n, BLOCK
    )
    offsets = tl.arange(0, BLOCK)
    dtype_zero = tl.load(out_a_real + 0) * 0.0
    ulp = dtype_zero + 2.220446049250313e-16
    safmin = dtype_zero + 2.2250738585072014e-308

    # Frobenius norm of the active upper-Hessenberg windows, matching xzlanhs.
    assq = dtype_zero
    bssq = dtype_zero
    col = ilo
    while col <= ihi:
        rows = offsets
        mask = (rows >= ilo) & (rows <= tl.minimum(ihi, col + 1))
        idx = rows * n + col
        ar = tl.load(out_a_real + idx, mask=mask, other=0.0)
        ai = tl.load(out_a_imag + idx, mask=mask, other=0.0)
        br = tl.load(out_b_real + idx, mask=mask, other=0.0)
        bi = tl.load(out_b_imag + idx, mask=mask, other=0.0)
        assq += tl.sum(tl.where(mask, ar * ar + ai * ai, 0.0), axis=0)
        bssq += tl.sum(tl.where(mask, br * br + bi * bi, 0.0), axis=0)
        col += 1
    anorm = tl.sqrt(assq)
    bnorm = tl.sqrt(bssq)
    atol = tl.maximum(safmin, ulp * anorm)
    btol = tl.maximum(safmin, ulp * bnorm)
    ascale = 1.0 / tl.maximum(safmin, anorm)
    bscale = 1.0 / tl.maximum(safmin, bnorm)

    j = ihi + 1
    while j < n:
        _qz_store_diag(out_a_real, out_a_imag, out_b_real, out_b_imag, alpha_real, alpha_imag, beta_real, beta_imag, n, j)
        j += 1

    ilast = ihi
    ifrstm = ilo
    ilastm = ihi
    iiter = 0
    maxit = 30 * (ihi + 1 - ilo)
    eshift_re = dtype_zero
    eshift_im = dtype_zero
    it = 0
    while (it < maxit) & (ilast >= ilo):
        goto50 = False
        goto60 = False
        goto70 = False
        ifirst = ilo
        ilastm1 = ilast - 1

        if ilast == ilo:
            goto60 = True
        else:
            a_sub_re, a_sub_im = _loadc(out_a_real, out_a_imag, ilast * n + ilastm1)
            a_ii_re, a_ii_im = _loadc(out_a_real, out_a_imag, ilast * n + ilast)
            a_mm_re, a_mm_im = _loadc(out_a_real, out_a_imag, ilastm1 * n + ilastm1)
            small_a = _cabs1(a_sub_re, a_sub_im) <= tl.maximum(
                safmin, ulp * (_cabs1(a_ii_re, a_ii_im) + _cabs1(a_mm_re, a_mm_im))
            )
            if small_a:
                _storec(out_a_real, out_a_imag, ilast * n + ilastm1, 0.0, 0.0)
                goto60 = True
            else:
                b_ii_re, b_ii_im = _loadc(out_b_real, out_b_imag, ilast * n + ilast)
                if _cabs(b_ii_re, b_ii_im) <= btol:
                    _storec(out_b_real, out_b_imag, ilast * n + ilast, 0.0, 0.0)
                    goto50 = True
                else:
                    jj = ilastm1
                    found = False
                    while (jj >= ilo) & (~found):
                        jm1 = jj - 1
                        jp1 = jj + 1
                        if jj == ilo:
                            ilazro = True
                        else:
                            a_jm_re, a_jm_im = _loadc(out_a_real, out_a_imag, jj * n + jm1)
                            a_jj_re, a_jj_im = _loadc(out_a_real, out_a_imag, jj * n + jj)
                            a_mm_re, a_mm_im = _loadc(out_a_real, out_a_imag, jm1 * n + jm1)
                            ilazro = _cabs1(a_jm_re, a_jm_im) <= tl.maximum(
                                safmin, ulp * (_cabs1(a_jj_re, a_jj_im) + _cabs1(a_mm_re, a_mm_im))
                            )
                            if ilazro:
                                _storec(out_a_real, out_a_imag, jj * n + jm1, 0.0, 0.0)
                        b_jj_re, b_jj_im = _loadc(out_b_real, out_b_imag, jj * n + jj)
                        if _cabs(b_jj_re, b_jj_im) < btol:
                            _storec(out_b_real, out_b_imag, jj * n + jj, 0.0, 0.0)
                            if (not ilazro) & (jj > ilo):
                                a_jm_re, a_jm_im = _loadc(out_a_real, out_a_imag, jj * n + jm1)
                                a_pj_re, a_pj_im = _loadc(out_a_real, out_a_imag, jp1 * n + jj)
                                a_jj_re, a_jj_im = _loadc(out_a_real, out_a_imag, jj * n + jj)
                                ilazr2 = _cabs1(a_jm_re, a_jm_im) * (ascale * _cabs1(a_pj_re, a_pj_im)) <= (
                                    _cabs1(a_jj_re, a_jj_im) * (ascale * atol)
                                )
                            else:
                                ilazr2 = False
                            if ilazro | ilazr2:
                                jch = jj
                                jchm1 = jch - 1
                                split = False
                                while (jch < ilast) & (~split):
                                    jchp1 = jch + 1
                                    f_re, f_im = _loadc(out_a_real, out_a_imag, jch * n + jch)
                                    g_re, g_im = _loadc(out_a_real, out_a_imag, jchp1 * n + jch)
                                    c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
                                    _storec(out_a_real, out_a_imag, jch * n + jch, r_re, r_im)
                                    _storec(out_a_real, out_a_imag, jchp1 * n + jch, 0.0, 0.0)
                                    tl.debug_barrier()
                                    cols = offsets
                                    mask = (cols >= jch + 1) & (cols <= ilastm)
                                    x_idx = jch * n + cols
                                    y_idx = jchp1 * n + cols
                                    xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_a_real + x_idx, oxr, mask=mask)
                                    tl.store(out_a_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_a_real + y_idx, oyr, mask=mask)
                                    tl.store(out_a_imag + y_idx, oyi, mask=mask)
                                    mask = (cols >= jch + 1) & (cols <= ilastm)
                                    x_idx = jch * n + cols
                                    y_idx = jchp1 * n + cols
                                    xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_b_real + x_idx, oxr, mask=mask)
                                    tl.store(out_b_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_b_real + y_idx, oyr, mask=mask)
                                    tl.store(out_b_imag + y_idx, oyi, mask=mask)
                                    if ilazr2:
                                        idx = jch * n + jchm1
                                        ar = tl.load(out_a_real + idx)
                                        ai = tl.load(out_a_imag + idx)
                                        _storec(out_a_real, out_a_imag, idx, ar * c, ai * c)
                                    ilazr2 = False
                                    tl.debug_barrier()
                                    b_next_re, b_next_im = _loadc(out_b_real, out_b_imag, jchp1 * n + jchp1)
                                    if _cabs1(b_next_re, b_next_im) >= btol:
                                        if jchp1 >= ilast:
                                            goto60 = True
                                        else:
                                            ifirst = jchp1
                                            goto70 = True
                                        split = True
                                    else:
                                        _storec(out_b_real, out_b_imag, jchp1 * n + jchp1, 0.0, 0.0)
                                    jchm1 = jch
                                    jch = jchp1
                                if (~goto60) & (~goto70):
                                    goto50 = True
                            else:
                                jch = jj
                                jchm1 = jch - 1
                                while jch < ilast:
                                    jchp1 = jch + 1
                                    f_re, f_im = _loadc(out_b_real, out_b_imag, jch * n + jchp1)
                                    g_re, g_im = _loadc(out_b_real, out_b_imag, jchp1 * n + jchp1)
                                    c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
                                    _storec(out_b_real, out_b_imag, jch * n + jchp1, r_re, r_im)
                                    _storec(out_b_real, out_b_imag, jchp1 * n + jchp1, 0.0, 0.0)
                                    tl.debug_barrier()
                                    cols = offsets
                                    mask = (cols >= jchp1 + 1) & (cols <= ilastm) & (jch < ilastm - 1)
                                    x_idx = jch * n + cols
                                    y_idx = jchp1 * n + cols
                                    xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_b_real + x_idx, oxr, mask=mask)
                                    tl.store(out_b_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_b_real + y_idx, oyr, mask=mask)
                                    tl.store(out_b_imag + y_idx, oyi, mask=mask)
                                    mask = (cols >= jchm1) & (cols <= ilastm)
                                    x_idx = jch * n + cols
                                    y_idx = jchp1 * n + cols
                                    xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_a_real + x_idx, oxr, mask=mask)
                                    tl.store(out_a_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_a_real + y_idx, oyr, mask=mask)
                                    tl.store(out_a_imag + y_idx, oyi, mask=mask)
                                    tl.debug_barrier()
                                    f_re, f_im = _loadc(out_a_real, out_a_imag, jchp1 * n + jch)
                                    g_re, g_im = _loadc(out_a_real, out_a_imag, jchp1 * n + jchm1)
                                    c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
                                    _storec(out_a_real, out_a_imag, jchp1 * n + jch, r_re, r_im)
                                    _storec(out_a_real, out_a_imag, jchp1 * n + jchm1, 0.0, 0.0)
                                    rows = offsets
                                    mask = (rows >= ifrstm) & (rows <= jch)
                                    x_idx = rows * n + jch
                                    y_idx = rows * n + jchm1
                                    xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_a_real + x_idx, oxr, mask=mask)
                                    tl.store(out_a_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_a_real + y_idx, oyr, mask=mask)
                                    tl.store(out_a_imag + y_idx, oyi, mask=mask)
                                    mask = (rows >= ifrstm) & (rows <= jchm1)
                                    x_idx = rows * n + jch
                                    y_idx = rows * n + jchm1
                                    xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
                                    xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
                                    yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
                                    yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
                                    oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                                    tl.store(out_b_real + x_idx, oxr, mask=mask)
                                    tl.store(out_b_imag + x_idx, oxi, mask=mask)
                                    tl.store(out_b_real + y_idx, oyr, mask=mask)
                                    tl.store(out_b_imag + y_idx, oyi, mask=mask)
                                    tl.debug_barrier()
                                    jchm1 = jch
                                    jch = jchp1
                                goto50 = True
                            found = True
                        elif ilazro:
                            ifirst = jj
                            goto70 = True
                            found = True
                        jp1 = jj
                        jj -= 1

        if goto50:
            f_re, f_im = _loadc(out_a_real, out_a_imag, ilast * n + ilast)
            g_re, g_im = _loadc(out_a_real, out_a_imag, ilast * n + ilastm1)
            c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
            _storec(out_a_real, out_a_imag, ilast * n + ilast, r_re, r_im)
            _storec(out_a_real, out_a_imag, ilast * n + ilastm1, 0.0, 0.0)
            rows = offsets
            mask = (rows >= ifrstm) & (rows <= ilastm1)
            x_idx = rows * n + ilast
            y_idx = rows * n + ilastm1
            xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
            xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
            yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
            yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
            oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_a_real + x_idx, oxr, mask=mask)
            tl.store(out_a_imag + x_idx, oxi, mask=mask)
            tl.store(out_a_real + y_idx, oyr, mask=mask)
            tl.store(out_a_imag + y_idx, oyi, mask=mask)
            xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
            xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
            yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
            yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
            oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_b_real + x_idx, oxr, mask=mask)
            tl.store(out_b_imag + x_idx, oxi, mask=mask)
            tl.store(out_b_real + y_idx, oyr, mask=mask)
            tl.store(out_b_imag + y_idx, oyi, mask=mask)
            goto60 = True
            tl.debug_barrier()

        if goto60:
            _qz_store_diag(out_a_real, out_a_imag, out_b_real, out_b_imag, alpha_real, alpha_imag, beta_real, beta_imag, n, ilast)
            ilast -= 1
            iiter = 0
            eshift_re = dtype_zero
            eshift_im = dtype_zero
            ilastm = ilast
            if ifrstm > ilast:
                ifrstm = ilo
        elif goto70:
            iiter += 1
            ifrstm = ifirst
            if iiter % 10 != 0:
                # Wilkinson shift.
                br, bi = _loadc(out_b_real, out_b_imag, ilastm1 * n + ilast)
                cr, ci = _loadc(out_b_real, out_b_imag, ilast * n + ilast)
                u12_re, u12_im = _cdiv(br * bscale, bi * bscale, cr * bscale, ci * bscale)
                ar, ai = _loadc(out_a_real, out_a_imag, ilastm1 * n + ilastm1)
                br, bi = _loadc(out_b_real, out_b_imag, ilastm1 * n + ilastm1)
                ad11_re, ad11_im = _cdiv(ar * ascale, ai * ascale, br * bscale, bi * bscale)
                ar, ai = _loadc(out_a_real, out_a_imag, ilast * n + ilastm1)
                ad21_re, ad21_im = _cdiv(ar * ascale, ai * ascale, br * bscale, bi * bscale)
                ar, ai = _loadc(out_a_real, out_a_imag, ilastm1 * n + ilast)
                br2, bi2 = _loadc(out_b_real, out_b_imag, ilast * n + ilast)
                ad12_re, ad12_im = _cdiv(ar * ascale, ai * ascale, br2 * bscale, bi2 * bscale)
                ar, ai = _loadc(out_a_real, out_a_imag, ilast * n + ilast)
                ad22_re, ad22_im = _cdiv(ar * ascale, ai * ascale, br2 * bscale, bi2 * bscale)
                ur, ui = _cmul(u12_re, u12_im, ad21_re, ad21_im)
                abi22_re, abi22_im = _csub(ad22_re, ad22_im, ur, ui)
                ur, ui = _cmul(u12_re, u12_im, ad11_re, ad11_im)
                abi12_re, abi12_im = _csub(ad12_re, ad12_im, ur, ui)
                sr1, si1 = _csqrt(abi12_re, abi12_im)
                sr2, si2 = _csqrt(ad21_re, ad21_im)
                ctemp_re, ctemp_im = _cmul(sr1, si1, sr2, si2)
                shift_re = abi22_re
                shift_im = abi22_im
                if (ctemp_re != 0.0) | (ctemp_im != 0.0):
                    xr, xi = _csub(ad11_re, ad11_im, shift_re, shift_im)
                    xr, xi = _cscale(xr, xi, 0.5)
                    temp2 = _cabs1(xr, xi)
                    temp = tl.maximum(_cabs1(ctemp_re, ctemp_im), temp2)
                    xs_re, xs_im = _cscale(xr, xi, 1.0 / temp)
                    cs_re, cs_im = _cscale(ctemp_re, ctemp_im, 1.0 / temp)
                    y1_re, y1_im = _cmul(xs_re, xs_im, xs_re, xs_im)
                    y2_re, y2_im = _cmul(cs_re, cs_im, cs_re, cs_im)
                    yr, yi = _cadd(y1_re, y1_im, y2_re, y2_im)
                    yr, yi = _csqrt(yr, yi)
                    yr, yi = _cscale(yr, yi, temp)
                    dot = (xr / tl.where(temp2 == 0.0, 1.0, temp2)) * yr + (
                        xi / tl.where(temp2 == 0.0, 1.0, temp2)
                    ) * yi
                    if (temp2 > 0.0) & (dot < 0.0):
                        yr = -yr
                        yi = -yi
                    denom_re, denom_im = _cadd(xr, xi, yr, yi)
                    nr, ni = _cmul(ctemp_re, ctemp_im, ctemp_re, ctemp_im)
                    qr, qi = _cdiv(nr, ni, denom_re, denom_im)
                    shift_re, shift_im = _csub(shift_re, shift_im, qr, qi)
            else:
                ar, ai = _loadc(out_a_real, out_a_imag, ilast * n + ilastm1)
                br, bi = _loadc(out_b_real, out_b_imag, ilastm1 * n + ilastm1)
                qr, qi = _cdiv(ar * ascale, ai * ascale, br * bscale, bi * bscale)
                eshift_re, eshift_im = _cadd(eshift_re, eshift_im, qr, qi)
                shift_re = eshift_re
                shift_im = eshift_im

            istart = ifirst
            ar, ai = _loadc(out_a_real, out_a_imag, ifirst * n + ifirst)
            br, bi = _loadc(out_b_real, out_b_imag, ifirst * n + ifirst)
            ctemp_re, ctemp_im = _csub(ar * ascale, ai * ascale, shift_re * (br * bscale) - shift_im * (bi * bscale), shift_re * (bi * bscale) + shift_im * (br * bscale))
            jj = ilastm1
            done_start = False
            while (jj > ifirst) & (~done_start):
                jm1 = jj - 1
                jp1 = jj + 1
                istart = jj
                ar, ai = _loadc(out_a_real, out_a_imag, jj * n + jj)
                br, bi = _loadc(out_b_real, out_b_imag, jj * n + jj)
                pr, pi = _cmul(shift_re, shift_im, br * bscale, bi * bscale)
                ctemp_re, ctemp_im = _csub(ar * ascale, ai * ascale, pr, pi)
                temp = _cabs1(ctemp_re, ctemp_im)
                ar, ai = _loadc(out_a_real, out_a_imag, jp1 * n + jj)
                temp2 = ascale * _cabs1(ar, ai)
                tempr = tl.maximum(temp, temp2)
                if (tempr < 1.0) & (tempr != 0.0):
                    temp = temp / tempr
                    temp2 = temp2 / tempr
                ar, ai = _loadc(out_a_real, out_a_imag, jj * n + jm1)
                if _cabs1(ar, ai) * temp2 <= temp * atol:
                    done_start = True
                jj -= 1
            if not done_start:
                istart = ifirst
                ar, ai = _loadc(out_a_real, out_a_imag, ifirst * n + ifirst)
                br, bi = _loadc(out_b_real, out_b_imag, ifirst * n + ifirst)
                pr, pi = _cmul(shift_re, shift_im, br * bscale, bi * bscale)
                ctemp_re, ctemp_im = _csub(ar * ascale, ai * ascale, pr, pi)

            ar, ai = _loadc(out_a_real, out_a_imag, (istart + 1) * n + istart)
            c, s_re, s_im, _, _ = _lartg_values(ctemp_re, ctemp_im, ar * ascale, ai * ascale)
            jj = istart
            while jj < ilast:
                jp1 = jj + 1
                jm1 = jj - 1
                if jj > istart:
                    f_re, f_im = _loadc(out_a_real, out_a_imag, jj * n + jm1)
                    g_re, g_im = _loadc(out_a_real, out_a_imag, jp1 * n + jm1)
                    c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
                    _storec(out_a_real, out_a_imag, jj * n + jm1, r_re, r_im)
                    _storec(out_a_real, out_a_imag, jp1 * n + jm1, 0.0, 0.0)
                cols = offsets
                mask = (cols >= jj) & (cols <= ilastm)
                x_idx = jj * n + cols
                y_idx = jp1 * n + cols
                xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
                xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
                yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
                yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
                oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                tl.store(out_a_real + x_idx, oxr, mask=mask)
                tl.store(out_a_imag + x_idx, oxi, mask=mask)
                tl.store(out_a_real + y_idx, oyr, mask=mask)
                tl.store(out_a_imag + y_idx, oyi, mask=mask)
                xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
                xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
                yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
                yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
                oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                tl.store(out_b_real + x_idx, oxr, mask=mask)
                tl.store(out_b_imag + x_idx, oxi, mask=mask)
                tl.store(out_b_real + y_idx, oyr, mask=mask)
                tl.store(out_b_imag + y_idx, oyi, mask=mask)
                tl.debug_barrier()
                f_re, f_im = _loadc(out_b_real, out_b_imag, jp1 * n + jp1)
                g_re, g_im = _loadc(out_b_real, out_b_imag, jp1 * n + jj)
                c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
                _storec(out_b_real, out_b_imag, jp1 * n + jp1, r_re, r_im)
                _storec(out_b_real, out_b_imag, jp1 * n + jj, 0.0, 0.0)
                rows = offsets
                mask = (rows >= ifrstm) & (rows <= tl.minimum(jj + 2, ilast))
                x_idx = rows * n + jp1
                y_idx = rows * n + jj
                xr = tl.load(out_a_real + x_idx, mask=mask, other=0.0)
                xi = tl.load(out_a_imag + x_idx, mask=mask, other=0.0)
                yr = tl.load(out_a_real + y_idx, mask=mask, other=0.0)
                yi = tl.load(out_a_imag + y_idx, mask=mask, other=0.0)
                oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                tl.store(out_a_real + x_idx, oxr, mask=mask)
                tl.store(out_a_imag + x_idx, oxi, mask=mask)
                tl.store(out_a_real + y_idx, oyr, mask=mask)
                tl.store(out_a_imag + y_idx, oyi, mask=mask)
                mask = (rows >= ifrstm) & (rows <= jj)
                xr = tl.load(out_b_real + x_idx, mask=mask, other=0.0)
                xi = tl.load(out_b_imag + x_idx, mask=mask, other=0.0)
                yr = tl.load(out_b_real + y_idx, mask=mask, other=0.0)
                yi = tl.load(out_b_imag + y_idx, mask=mask, other=0.0)
                oxr, oxi, oyr, oyi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
                tl.store(out_b_real + x_idx, oxr, mask=mask)
                tl.store(out_b_imag + x_idx, oxi, mask=mask)
                tl.store(out_b_real + y_idx, oyr, mask=mask)
                tl.store(out_b_imag + y_idx, oyi, mask=mask)
                tl.debug_barrier()
                jj += 1
        it += 1

    j = 0
    while j < ilo:
        _qz_store_diag(out_a_real, out_a_imag, out_b_real, out_b_imag, alpha_real, alpha_imag, beta_real, beta_imag, n, j)
        j += 1
@triton.jit
def _lartg_values(f_re, f_im, g_re, g_im):
    f_zero = (f_re == 0.0) & (f_im == 0.0)
    g_zero = (g_re == 0.0) & (g_im == 0.0)
    f_scale = tl.maximum(tl.abs(f_re), tl.abs(f_im))
    g_scale = tl.maximum(tl.abs(g_re), tl.abs(g_im))
    scale = tl.maximum(f_scale, g_scale)
    scale_safe = tl.where(scale == 0.0, 1.0, scale)

    fs_re = f_re / scale_safe
    fs_im = f_im / scale_safe
    gs_re = g_re / scale_safe
    gs_im = g_im / scale_safe
    f2 = fs_re * fs_re + fs_im * fs_im
    g2 = gs_re * gs_re + gs_im * gs_im
    h2 = f2 + g2
    f_abs = tl.sqrt(f2)
    g_abs = tl.sqrt(g2)
    rtmin = 1.4916681462400413e-154

    c_general = f_abs / tl.sqrt(tl.where(h2 == 0.0, 1.0, h2))
    c_safe = tl.where(c_general == 0.0, 1.0, c_general)
    r_re_general = fs_re / c_safe * scale_safe
    r_im_general = fs_im / c_safe * scale_safe
    denom = tl.sqrt(tl.where(f2 * h2 == 0.0, 1.0, f2 * h2))
    s_re_general = (gs_re * fs_re + gs_im * fs_im) / denom
    s_im_general = (gs_re * fs_im - gs_im * fs_re) / denom

    # LAPACK's alternate branch is required when f is tiny relative to g.
    # Without it, a near-zero f/g pair gets the right annihilation but a
    # different phase, which derails later QZ/GEVD deflation decisions.
    d_alt = tl.sqrt(tl.where(f2 * h2 == 0.0, 1.0, f2 * h2))
    c_alt = f2 / d_alt
    r_re_alt = fs_re * (h2 / d_alt) * scale_safe
    r_im_alt = fs_im * (h2 / d_alt) * scale_safe
    s_re_alt = s_re_general
    s_im_alt = s_im_general
    use_alt = f2 < h2 * rtmin
    c_general = tl.where(use_alt, c_alt, c_general)
    r_re_general = tl.where(use_alt, r_re_alt, r_re_general)
    r_im_general = tl.where(use_alt, r_im_alt, r_im_general)
    s_re_general = tl.where(use_alt, s_re_alt, s_re_general)
    s_im_general = tl.where(use_alt, s_im_alt, s_im_general)

    g_abs_safe = tl.where(g2 == 0.0, 1.0, g_abs)
    s_re_f_zero = gs_re / g_abs_safe
    s_im_f_zero = -gs_im / g_abs_safe
    r_re_f_zero = g_abs * scale_safe
    c = tl.where(g_zero, 1.0, tl.where(f_zero, 0.0, c_general))
    s_re = tl.where(g_zero, 0.0, tl.where(f_zero, s_re_f_zero, s_re_general))
    s_im = tl.where(g_zero, 0.0, tl.where(f_zero, s_im_f_zero, s_im_general))
    r_re = tl.where(g_zero, f_re, tl.where(f_zero, r_re_f_zero, r_re_general))
    r_im = tl.where(g_zero, f_im, tl.where(f_zero, 0.0, r_im_general))
    return c, s_re, s_im, r_re, r_im


@triton.jit
def _rotate_pair(xr, xi, yr, yi, c, s_re, s_im):
    out_xr = c * xr + s_re * yr - s_im * yi
    out_xi = c * xi + s_re * yi + s_im * yr
    out_yr = c * yr - s_re * xr - s_im * xi
    out_yi = c * yi + s_im * xr - s_re * xi
    return out_xr, out_xi, out_yr, out_yi


@triton.jit
def _rotate_pair_trot(xr, xi, yr, yi, c, s_re, s_im):
    # Equivalent to _rotate_pair(..., conj(s)) for row rotations of columns.
    out_xr = c * xr + s_re * yr + s_im * yi
    out_xi = c * xi + s_re * yi - s_im * yr
    out_yr = c * yr - s_re * xr + s_im * xi
    out_yi = c * yi - s_im * xr - s_re * xi
    return out_xr, out_xi, out_yr, out_yi


@triton.jit
def _active_hessenberg_kernel(
    a_real,
    a_imag,
    b_real,
    b_imag,
    out_a_real,
    out_a_imag,
    out_b_real,
    out_b_imag,
    n: tl.constexpr,
    jcol_start: tl.constexpr,
    jcol_stop: tl.constexpr,
    ihi: tl.constexpr,
    clear_lower: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    # JAX-Triton output buffers must be treated as uninitialized.  The active
    # loop below reads its own previous writes, so first materialize the input
    # planes into the output planes and then operate on the outputs in place.
    row = 0
    while row < n:
        cols = offsets
        mask = cols < n
        idx = row * n + cols
        tl.store(out_a_real + idx, tl.load(a_real + idx, mask=mask), mask=mask)
        tl.store(out_a_imag + idx, tl.load(a_imag + idx, mask=mask), mask=mask)
        tl.store(out_b_real + idx, tl.load(b_real + idx, mask=mask), mask=mask)
        tl.store(out_b_imag + idx, tl.load(b_imag + idx, mask=mask), mask=mask)
        row += 1
    tl.debug_barrier()

    # Clear strict lower triangle of B, matching faer's active-Hessenberg helper.
    if clear_lower:
        row = 1
        while row < n:
            cols = offsets
            mask = cols < row
            idx = row * n + cols
            tl.store(out_b_real + idx, 0.0, mask=mask)
            tl.store(out_b_imag + idx, 0.0, mask=mask)
            row += 1

    jcol = jcol_start
    while jcol < jcol_stop:
        jrow = ihi
        while jrow > jcol + 1:
            # Left rotation annihilates A[jrow, jcol].
            f_idx = (jrow - 1) * n + jcol
            g_idx = jrow * n + jcol
            f_re = tl.load(out_a_real + f_idx)
            f_im = tl.load(out_a_imag + f_idx)
            g_re = tl.load(out_a_real + g_idx)
            g_im = tl.load(out_a_imag + g_idx)
            c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
            tl.store(out_a_real + f_idx, r_re)
            tl.store(out_a_imag + f_idx, r_im)
            tl.store(out_a_real + g_idx, 0.0)
            tl.store(out_a_imag + g_idx, 0.0)
            tl.debug_barrier()

            cols = offsets
            mask = (cols >= jcol + 1) & (cols < n)
            x_idx = (jrow - 1) * n + cols
            y_idx = jrow * n + cols
            xr = tl.load(out_a_real + x_idx, mask=mask)
            xi = tl.load(out_a_imag + x_idx, mask=mask)
            yr = tl.load(out_a_real + y_idx, mask=mask)
            yi = tl.load(out_a_imag + y_idx, mask=mask)
            out_xr, out_xi, out_yr, out_yi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_a_real + x_idx, out_xr, mask=mask)
            tl.store(out_a_imag + x_idx, out_xi, mask=mask)
            tl.store(out_a_real + y_idx, out_yr, mask=mask)
            tl.store(out_a_imag + y_idx, out_yi, mask=mask)

            mask = (cols >= jrow - 1) & (cols < n)
            x_idx = (jrow - 1) * n + cols
            y_idx = jrow * n + cols
            xr = tl.load(out_b_real + x_idx, mask=mask)
            xi = tl.load(out_b_imag + x_idx, mask=mask)
            yr = tl.load(out_b_real + y_idx, mask=mask)
            yi = tl.load(out_b_imag + y_idx, mask=mask)
            out_xr, out_xi, out_yr, out_yi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_b_real + x_idx, out_xr, mask=mask)
            tl.store(out_b_imag + x_idx, out_xi, mask=mask)
            tl.store(out_b_real + y_idx, out_yr, mask=mask)
            tl.store(out_b_imag + y_idx, out_yi, mask=mask)
            tl.debug_barrier()

            # Right rotation annihilates B[jrow, jrow - 1].
            f_idx = jrow * n + jrow
            g_idx = jrow * n + (jrow - 1)
            f_re = tl.load(out_b_real + f_idx)
            f_im = tl.load(out_b_imag + f_idx)
            g_re = tl.load(out_b_real + g_idx)
            g_im = tl.load(out_b_imag + g_idx)
            c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)
            tl.store(out_b_real + f_idx, r_re)
            tl.store(out_b_imag + f_idx, r_im)
            tl.store(out_b_real + g_idx, 0.0)
            tl.store(out_b_imag + g_idx, 0.0)
            tl.debug_barrier()

            rows = offsets
            mask = rows < ihi + 1
            x_idx = rows * n + jrow
            y_idx = rows * n + (jrow - 1)
            xr = tl.load(out_a_real + x_idx, mask=mask)
            xi = tl.load(out_a_imag + x_idx, mask=mask)
            yr = tl.load(out_a_real + y_idx, mask=mask)
            yi = tl.load(out_a_imag + y_idx, mask=mask)
            out_xr, out_xi, out_yr, out_yi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_a_real + x_idx, out_xr, mask=mask)
            tl.store(out_a_imag + x_idx, out_xi, mask=mask)
            tl.store(out_a_real + y_idx, out_yr, mask=mask)
            tl.store(out_a_imag + y_idx, out_yi, mask=mask)

            mask = rows < jrow
            x_idx = rows * n + jrow
            y_idx = rows * n + (jrow - 1)
            xr = tl.load(out_b_real + x_idx, mask=mask)
            xi = tl.load(out_b_imag + x_idx, mask=mask)
            yr = tl.load(out_b_real + y_idx, mask=mask)
            yi = tl.load(out_b_imag + y_idx, mask=mask)
            out_xr, out_xi, out_yr, out_yi = _rotate_pair(xr, xi, yr, yi, c, s_re, s_im)
            tl.store(out_b_real + x_idx, out_xr, mask=mask)
            tl.store(out_b_imag + x_idx, out_xi, mask=mask)
            tl.store(out_b_real + y_idx, out_yr, mask=mask)
            tl.store(out_b_imag + y_idx, out_yi, mask=mask)
            tl.debug_barrier()

            jrow -= 1
        jcol += 1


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

    c, s_re, s_im, r_re, r_im = _lartg_values(f_re, f_im, g_re, g_im)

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
