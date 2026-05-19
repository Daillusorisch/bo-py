"""Low-level LAPACK oracles used while porting QZ kernels."""

from __future__ import annotations

import ctypes
import ctypes.util

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]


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
    if h_f.shape != t_f.shape or h_f.ndim != 2 or h_f.shape[0] != h_f.shape[1]:
        raise ValueError(f"expected matching square matrices, got {h_f.shape} and {t_f.shape}")
    n = h_f.shape[0]
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")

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
