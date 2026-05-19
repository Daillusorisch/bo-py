"""Low-level LAPACK stages used around the Triton QZ kernel."""

from __future__ import annotations

import ctypes
import ctypes.util

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]
LAPACK_ROW_MAJOR = 101


def generalized_hessenberg_lapack(
    a: ComplexMatrix,
    b: ComplexMatrix,
    *,
    ilo: int,
    ihi: int,
    liblapacke: str | None = None,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Reduce ``A x = lambda B x`` to generalized Hessenberg form.

    This wraps the LAPACK stages that precede ``ZHGEQZ`` in the eigvals-only
    generalized eigensolver: QR-reduce the active block of ``B``, apply the
    resulting ``Q**H`` to ``A``, then run ``ZGGHRD``.  The QZ iteration itself is
    intentionally not called here so callers can use the JAX-Triton QZ kernel.
    """
    a_c = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_c = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_square_pair(a_c, b_c)
    n = a_c.shape[0]
    _validate_active_block(n, ilo, ihi)

    if ihi <= ilo:
        return a_c, b_c

    # ZGGEV's eigvals-only setup QR-reduces the full trailing block starting at
    # ILO.  IHI still bounds the later generalized-Hessenberg/QZ active block.
    qr_block, tau = zgeqrf(b_c[ilo:, ilo:], liblapacke=liblapacke)
    b_c[ilo:, ilo:] = qr_block
    a_c[ilo:, ilo:] = zunmqr_left_conj_trans(
        qr_block,
        tau,
        a_c[ilo:, ilo:],
        liblapacke=liblapacke,
    )
    return zgghrd(a_c, b_c, ilo=ilo, ihi=ihi, liblapacke=liblapacke)


def zgeqrf(
    a: ComplexMatrix,
    *,
    liblapacke: str | None = None,
) -> tuple[ComplexMatrix, NDArray[np.complex128]]:
    """Run LAPACKE ``ZGEQRF`` on a row-major complex128 matrix."""
    a_c = np.array(a, dtype=np.complex128, order="C", copy=True)
    m, n = a_c.shape
    tau = np.empty(min(m, n), dtype=np.complex128)
    fn = _lapacke(liblapacke).LAPACKE_zgeqrf
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    info = fn(
        LAPACK_ROW_MAJOR,
        m,
        n,
        a_c.ctypes.data_as(ctypes.c_void_p),
        n,
        tau.ctypes.data_as(ctypes.c_void_p),
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zgeqrf failed with info={info}")
    return a_c, tau


def zunmqr_left_conj_trans(
    qr: ComplexMatrix,
    tau: NDArray[np.complex128],
    c: ComplexMatrix,
    *,
    liblapacke: str | None = None,
) -> ComplexMatrix:
    """Apply the ``Q**H`` from a ``ZGEQRF`` factorization to ``C`` from the left."""
    qr_c = np.array(qr, dtype=np.complex128, order="C", copy=True)
    c_c = np.array(c, dtype=np.complex128, order="C", copy=True)
    m, n = c_c.shape
    k = tau.size
    fn = _lapacke(liblapacke).LAPACKE_zunmqr
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char,
        ctypes.c_char,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    info = fn(
        LAPACK_ROW_MAJOR,
        b"L",
        b"C",
        m,
        n,
        k,
        qr_c.ctypes.data_as(ctypes.c_void_p),
        qr_c.shape[1],
        tau.ctypes.data_as(ctypes.c_void_p),
        c_c.ctypes.data_as(ctypes.c_void_p),
        n,
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zunmqr failed with info={info}")
    return c_c


def zgghrd(
    a: ComplexMatrix,
    b: ComplexMatrix,
    *,
    ilo: int,
    ihi: int,
    liblapacke: str | None = None,
) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Run LAPACKE ``ZGGHRD`` with 0-based inclusive active-block indices."""
    a_c = np.array(a, dtype=np.complex128, order="C", copy=True)
    b_c = np.array(b, dtype=np.complex128, order="C", copy=True)
    _validate_square_pair(a_c, b_c)
    n = a_c.shape[0]
    _validate_active_block(n, ilo, ihi)
    q = np.empty((n, n), dtype=np.complex128, order="C")
    z = np.empty((n, n), dtype=np.complex128, order="C")
    fn = _lapacke(liblapacke).LAPACKE_zgghrd
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char,
        ctypes.c_char,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    info = fn(
        LAPACK_ROW_MAJOR,
        b"N",
        b"N",
        n,
        ilo + 1,
        ihi + 1,
        a_c.ctypes.data_as(ctypes.c_void_p),
        n,
        b_c.ctypes.data_as(ctypes.c_void_p),
        n,
        q.ctypes.data_as(ctypes.c_void_p),
        n,
        z.ctypes.data_as(ctypes.c_void_p),
        n,
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zgghrd failed with info={info}")
    return a_c, b_c


def zhgeqz(
    h: ComplexMatrix,
    t: ComplexMatrix,
    *,
    ilo: int,
    ihi: int,
    liblapack: str | None = None,
) -> tuple[ComplexMatrix, ComplexMatrix, NDArray[np.complex128], NDArray[np.complex128]]:
    """Run LAPACK ``ZHGEQZ`` with 0-based inclusive active-block indices."""
    h_f = np.array(h, dtype=np.complex128, order="F", copy=True)
    t_f = np.array(t, dtype=np.complex128, order="F", copy=True)
    _validate_square_pair(h_f, t_f)
    n = h_f.shape[0]
    _validate_active_block(n, ilo, ihi)

    liblapack = liblapack or ctypes.util.find_library("lapack") or "/usr/lib/liblapack.so"
    lapack = ctypes.CDLL(liblapack)
    fn = lapack.zhgeqz_
    int_p = ctypes.POINTER(ctypes.c_int)
    double_p = ctypes.POINTER(ctypes.c_double)
    void_p = ctypes.c_void_p
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        int_p,
        int_p,
        int_p,
        void_p,
        int_p,
        void_p,
        int_p,
        void_p,
        void_p,
        void_p,
        int_p,
        void_p,
        int_p,
        void_p,
        int_p,
        double_p,
        int_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]

    n_c = ctypes.c_int(n)
    ilo_c = ctypes.c_int(ilo + 1)
    ihi_c = ctypes.c_int(ihi + 1)
    ld = ctypes.c_int(max(1, n))
    ldqz = ctypes.c_int(1)
    alpha = np.empty(n, dtype=np.complex128)
    beta = np.empty(n, dtype=np.complex128)
    q = np.empty((1, 1), dtype=np.complex128, order="F")
    z = np.empty((1, 1), dtype=np.complex128, order="F")
    rwork = np.empty(max(1, n), dtype=np.float64)

    def call(work: NDArray[np.complex128], lwork: int) -> int:
        info = ctypes.c_int(0)
        fn(
            b"S",
            b"N",
            b"N",
            ctypes.byref(n_c),
            ctypes.byref(ilo_c),
            ctypes.byref(ihi_c),
            h_f.ctypes.data_as(void_p),
            ctypes.byref(ld),
            t_f.ctypes.data_as(void_p),
            ctypes.byref(ld),
            alpha.ctypes.data_as(void_p),
            beta.ctypes.data_as(void_p),
            q.ctypes.data_as(void_p),
            ctypes.byref(ldqz),
            z.ctypes.data_as(void_p),
            ctypes.byref(ldqz),
            work.ctypes.data_as(void_p),
            ctypes.byref(ctypes.c_int(lwork)),
            rwork.ctypes.data_as(double_p),
            ctypes.byref(info),
            1,
            1,
            1,
        )
        return info.value

    query_work = np.empty(1, dtype=np.complex128)
    info = call(query_work, -1)
    if info != 0:
        raise RuntimeError(f"ZHGEQZ workspace query failed with info={info}")
    work = np.empty(max(1, int(query_work[0].real)), dtype=np.complex128)
    info = call(work, work.size)
    if info != 0:
        raise RuntimeError(f"ZHGEQZ failed with info={info}")
    return h_f, t_f, alpha, beta


def _lapacke(liblapacke: str | None = None) -> ctypes.CDLL:
    library = liblapacke or ctypes.util.find_library("openblas") or "/usr/lib/libopenblas.so"
    return ctypes.CDLL(library)


def _validate_square_pair(a: ComplexMatrix, b: ComplexMatrix) -> None:
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected matching square matrices, got {a.shape} and {b.shape}")


def _validate_active_block(n: int, ilo: int, ihi: int) -> None:
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")
