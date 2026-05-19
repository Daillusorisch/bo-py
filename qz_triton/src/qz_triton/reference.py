"""NumPy references for the faer/LAPACK-active QZ stages being ported."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from qz_triton.givens import lapack_lartg

ComplexMatrix = NDArray[np.complex128]


def _abs1(x: complex) -> float:
    return float(abs(np.real(x)) + abs(np.imag(x)))


def _complex_sqrt(x: complex) -> complex:
    return complex(np.sqrt(np.complex128(x)))


def _normalize_qz_diagonal(
    h: ComplexMatrix,
    t: ComplexMatrix,
    alpha: ComplexMatrix,
    beta: ComplexMatrix,
    j: int,
) -> None:
    safmin = np.finfo(np.float64).tiny
    absb = abs(t[j, j])
    if absb > safmin:
        signbc = np.conj(t[j, j]) / absb
        t[j, j] = complex(absb, 0.0)
        h[j, j] *= signbc
    else:
        t[j, j] = 0.0
    alpha[j] = h[j, j]
    beta[j] = t[j, j]


def _hessenberg_frobenius_norm(a: ComplexMatrix, ilo: int, ihi: int) -> float:
    total = 0.0
    for col in range(ilo, ihi + 1):
        row_stop = min(ihi, col + 1)
        values = a[ilo : row_stop + 1, col]
        total += float(np.sum(np.real(values) ** 2 + np.imag(values) ** 2))
    return float(np.sqrt(total))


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


def hessenberg_to_qz_active_eigvals(
    h: ComplexMatrix,
    t: ComplexMatrix,
    ilo: int,
    ihi: int,
) -> tuple[ComplexMatrix, ComplexMatrix, ComplexMatrix, ComplexMatrix]:
    """Reference eigvals-only active complex QZ iteration from the faer fork.

    This mirrors ``hessenberg_to_qz_unblocked_lapack_active_c64`` with
    ``eigvals_only = true``.  It returns the updated Schur-like pair and the
    homogeneous generalized eigenvalue representation ``alpha / beta``.
    """
    h_out = np.array(h, dtype=np.complex128, copy=True)
    t_out = np.array(t, dtype=np.complex128, copy=True)
    n = h_out.shape[0]
    if h_out.shape != (n, n) or t_out.shape != (n, n):
        raise ValueError(f"expected square matching matrices, got {h_out.shape} and {t_out.shape}")
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")

    alpha = np.zeros(n, dtype=np.complex128)
    beta = np.zeros(n, dtype=np.complex128)
    for j in range(ihi + 1, n):
        _normalize_qz_diagonal(h_out, t_out, alpha, beta, j)

    ulp = np.finfo(np.float64).eps
    safmin = np.finfo(np.float64).tiny
    ilast = ihi
    ifrstm = ilo
    ilastm = ihi
    iiter = 0
    maxit = 30 * (ihi + 1 - ilo)
    eshift = 0.0j
    anorm = _hessenberg_frobenius_norm(h_out, ilo, ihi)
    bnorm = _hessenberg_frobenius_norm(t_out, ilo, ihi)
    atol = max(safmin, ulp * anorm)
    btol = max(safmin, ulp * bnorm)
    ascale = 1.0 / max(safmin, anorm)
    bscale = 1.0 / max(safmin, bnorm)

    for _ in range(maxit):
        if ilast < ilo:
            break

        goto50 = False
        goto70 = False
        ifirst = ilo

        if ilast == ilo:
            pass
        elif _abs1(h_out[ilast, ilast - 1]) <= max(
            safmin, ulp * (_abs1(h_out[ilast, ilast]) + _abs1(h_out[ilast - 1, ilast - 1]))
        ):
            h_out[ilast, ilast - 1] = 0.0
        elif abs(t_out[ilast, ilast]) <= btol:
            t_out[ilast, ilast] = 0.0
            goto50 = True
        else:
            handled = False
            for j in range(ilast - 1, ilo - 1, -1):
                if j == ilo:
                    ilazro = True
                elif _abs1(h_out[j, j - 1]) <= max(
                    safmin, ulp * (_abs1(h_out[j, j]) + _abs1(h_out[j - 1, j - 1]))
                ):
                    h_out[j, j - 1] = 0.0
                    ilazro = True
                else:
                    ilazro = False

                if abs(t_out[j, j]) < btol:
                    t_out[j, j] = 0.0
                    ilazr2 = (
                        (not ilazro)
                        and _abs1(h_out[j, j - 1]) * (ascale * _abs1(h_out[j + 1, j]))
                        <= _abs1(h_out[j, j]) * (ascale * atol)
                    )
                    if ilazro or ilazr2:
                        split_bottom = False
                        for jch in range(j, ilast):
                            c, s, r = lapack_lartg(h_out[jch, jch], h_out[jch + 1, jch])
                            h_out[jch, jch] = r
                            h_out[jch + 1, jch] = 0.0
                            apply_row_rotation(
                                h_out, jch, jch + 1, c, s, start_col=jch + 1, stop_col=ilastm + 1
                            )
                            apply_row_rotation(
                                t_out, jch, jch + 1, c, s, start_col=jch + 1, stop_col=ilastm + 1
                            )
                            if ilazr2:
                                h_out[jch, jch - 1] *= c
                            ilazr2 = False
                            if _abs1(t_out[jch + 1, jch + 1]) >= btol:
                                if jch + 1 >= ilast:
                                    split_bottom = True
                                    handled = True
                                else:
                                    ifirst = jch + 1
                                    goto70 = True
                                    handled = True
                                break
                            t_out[jch + 1, jch + 1] = 0.0
                        if not handled and not split_bottom:
                            goto50 = True
                    else:
                        for jch in range(j, ilast):
                            c, s, r = lapack_lartg(t_out[jch, jch + 1], t_out[jch + 1, jch + 1])
                            t_out[jch, jch + 1] = r
                            t_out[jch + 1, jch + 1] = 0.0
                            if jch < ilastm - 1:
                                apply_row_rotation(
                                    t_out,
                                    jch,
                                    jch + 1,
                                    c,
                                    s,
                                    start_col=jch + 2,
                                    stop_col=ilastm + 1,
                                )
                            apply_row_rotation(
                                h_out, jch, jch + 1, c, s, start_col=jch - 1, stop_col=ilastm + 1
                            )
                            c, s, r = lapack_lartg(h_out[jch + 1, jch], h_out[jch + 1, jch - 1])
                            h_out[jch + 1, jch] = r
                            h_out[jch + 1, jch - 1] = 0.0
                            apply_col_rotation(
                                h_out, jch, jch - 1, c, s, start_row=ifrstm, stop_row=jch + 1
                            )
                            apply_col_rotation(
                                t_out, jch, jch - 1, c, s, start_row=ifrstm, stop_row=jch
                            )
                        goto50 = True
                    handled = True
                    break

                if ilazro:
                    ifirst = j
                    goto70 = True
                    handled = True
                    break
            if not handled:
                raise RuntimeError("active QZ failed to find a deflation point")

        if goto50:
            c, s, r = lapack_lartg(h_out[ilast, ilast], h_out[ilast, ilast - 1])
            h_out[ilast, ilast] = r
            h_out[ilast, ilast - 1] = 0.0
            apply_col_rotation(h_out, ilast, ilast - 1, c, s, start_row=ifrstm, stop_row=ilast)
            apply_col_rotation(t_out, ilast, ilast - 1, c, s, start_row=ifrstm, stop_row=ilast)

        if not goto70:
            _normalize_qz_diagonal(h_out, t_out, alpha, beta, ilast)
            ilast -= 1
            iiter = 0
            eshift = 0.0j
            ilastm = ilast
            if ifrstm > ilast:
                ifrstm = ilo
            continue

        iiter += 1
        ifrstm = ifirst
        if iiter % 10 != 0:
            u12 = (t_out[ilast - 1, ilast] * bscale) / (t_out[ilast, ilast] * bscale)
            ad11 = (h_out[ilast - 1, ilast - 1] * ascale) / (
                t_out[ilast - 1, ilast - 1] * bscale
            )
            ad21 = (h_out[ilast, ilast - 1] * ascale) / (
                t_out[ilast - 1, ilast - 1] * bscale
            )
            ad12 = (h_out[ilast - 1, ilast] * ascale) / (t_out[ilast, ilast] * bscale)
            ad22 = (h_out[ilast, ilast] * ascale) / (t_out[ilast, ilast] * bscale)
            abi22 = ad22 - u12 * ad21
            abi12 = ad12 - u12 * ad11
            ctemp = _complex_sqrt(abi12) * _complex_sqrt(ad21)
            shift = abi22
            if ctemp != 0.0:
                x = (ad11 - shift) * 0.5
                temp2 = _abs1(x)
                temp = max(_abs1(ctemp), temp2)
                x_scaled = x / temp
                ctemp_scaled = ctemp / temp
                y = _complex_sqrt(x_scaled * x_scaled + ctemp_scaled * ctemp_scaled) * temp
                if temp2 > 0.0 and (x.real / temp2) * y.real + (x.imag / temp2) * y.imag < 0.0:
                    y = -y
                shift -= ctemp * (ctemp / (x + y))
        else:
            eshift += (h_out[ilast, ilast - 1] * ascale) / (
                t_out[ilast - 1, ilast - 1] * bscale
            )
            shift = eshift

        istart = ifirst
        ctemp = h_out[ifirst, ifirst] * ascale - shift * (t_out[ifirst, ifirst] * bscale)
        for j in range(ilast - 1, ifirst, -1):
            istart = j
            ctemp = h_out[j, j] * ascale - shift * (t_out[j, j] * bscale)
            temp = _abs1(ctemp)
            temp2 = ascale * _abs1(h_out[j + 1, j])
            tempr = max(temp, temp2)
            if tempr < 1.0 and tempr != 0.0:
                temp /= tempr
                temp2 /= tempr
            if _abs1(h_out[j, j - 1]) * temp2 <= temp * atol:
                break
        else:
            istart = ifirst
            ctemp = h_out[ifirst, ifirst] * ascale - shift * (t_out[ifirst, ifirst] * bscale)

        c, s, _ = lapack_lartg(ctemp, h_out[istart + 1, istart] * ascale)
        for j in range(istart, ilast):
            if j > istart:
                c, s, r = lapack_lartg(h_out[j, j - 1], h_out[j + 1, j - 1])
                h_out[j, j - 1] = r
                h_out[j + 1, j - 1] = 0.0
            apply_row_rotation(h_out, j, j + 1, c, s, start_col=j, stop_col=ilastm + 1)
            apply_row_rotation(t_out, j, j + 1, c, s, start_col=j, stop_col=ilastm + 1)

            c, s, r = lapack_lartg(t_out[j + 1, j + 1], t_out[j + 1, j])
            t_out[j + 1, j + 1] = r
            t_out[j + 1, j] = 0.0
            apply_col_rotation(
                h_out, j + 1, j, c, s, start_row=ifrstm, stop_row=min(j + 3, ilast + 1)
            )
            apply_col_rotation(t_out, j + 1, j, c, s, start_row=ifrstm, stop_row=j + 1)
    else:
        raise RuntimeError("active QZ failed to converge")

    for j in range(ilo):
        _normalize_qz_diagonal(h_out, t_out, alpha, beta, j)
    return h_out, t_out, alpha, beta
