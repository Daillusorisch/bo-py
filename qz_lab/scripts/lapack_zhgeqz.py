"""Run LAPACK ZHGEQZ directly on a saved generalized-Hessenberg pencil.

SciPy does not expose ZHGEQZ, while the BO QZ lab needs a low-level oracle to
separate QZ iteration differences from balancing and Hessenberg-reduction
differences. This script calls the system LAPACK shared library through ctypes.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import numpy as np


def _as_fortran_complex(a: np.ndarray) -> np.ndarray:
    return np.array(a, dtype=np.complex128, order="F", copy=True)


def zhgeqz(
    h: np.ndarray,
    t: np.ndarray,
    *,
    ilo: int,
    ihi: int,
    liblapack: str = "/usr/lib/liblapack.so",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(schur_h, schur_t, alpha, beta)`` from LAPACK ZHGEQZ.

    ``ilo`` and ``ihi`` use Python's 0-based inclusive convention; LAPACK
    receives the corresponding 1-based indices.
    """
    h_f = _as_fortran_complex(h)
    t_f = _as_fortran_complex(t)
    if h_f.shape != t_f.shape or h_f.ndim != 2 or h_f.shape[0] != h_f.shape[1]:
        raise ValueError(f"expected matching square matrices, got {h_f.shape} and {t_f.shape}")

    n = h_f.shape[0]
    if not 0 <= ilo <= ihi < n:
        raise ValueError(f"invalid active block {ilo}:{ihi} for n={n}")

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
    ldh = ctypes.c_int(max(1, n))
    ldt = ctypes.c_int(max(1, n))
    ldq = ctypes.c_int(1)
    ldz = ctypes.c_int(1)
    alpha = np.empty(n, dtype=np.complex128)
    beta = np.empty(n, dtype=np.complex128)
    q = np.empty((1, 1), dtype=np.complex128, order="F")
    z = np.empty((1, 1), dtype=np.complex128, order="F")
    rwork = np.empty(max(1, n), dtype=np.float64)

    def call(work: np.ndarray, lwork: int) -> int:
        info = ctypes.c_int(0)
        fn(
            b"S",
            b"N",
            b"N",
            ctypes.byref(n_c),
            ctypes.byref(ilo_c),
            ctypes.byref(ihi_c),
            h_f.ctypes.data_as(void_p),
            ctypes.byref(ldh),
            t_f.ctypes.data_as(void_p),
            ctypes.byref(ldt),
            alpha.ctypes.data_as(void_p),
            beta.ctypes.data_as(void_p),
            q.ctypes.data_as(void_p),
            ctypes.byref(ldq),
            z.ctypes.data_as(void_p),
            ctypes.byref(ldz),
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
    lwork = max(1, int(query_work[0].real))
    work = np.empty(lwork, dtype=np.complex128)
    info = call(work, lwork)
    if info != 0:
        raise RuntimeError(f"ZHGEQZ failed with info={info}")
    return h_f, t_f, alpha, beta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--ilo", type=int, required=True)
    parser.add_argument("--ihi", type=int, required=True)
    parser.add_argument("--a-name", default="faer_schur_a.npy")
    parser.add_argument("--b-name", default="faer_schur_b.npy")
    args = parser.parse_args()

    h = np.load(args.case_dir / args.a_name)
    t = np.load(args.case_dir / args.b_name)
    schur_h, schur_t, alpha, beta = zhgeqz(h, t, ilo=args.ilo, ihi=args.ihi)
    np.save(args.case_dir / "lapack_zhgeqz_a.npy", schur_h)
    np.save(args.case_dir / "lapack_zhgeqz_b.npy", schur_t)
    np.save(args.case_dir / "lapack_zhgeqz_alpha.npy", alpha)
    np.save(args.case_dir / "lapack_zhgeqz_beta.npy", beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = alpha / beta
    print("finite/inf/nan:", int(np.isfinite(omega).sum()), int(np.isinf(omega).sum()), int(np.isnan(omega).sum()))
    print("|beta| smallest:", np.sort(np.abs(beta))[:10])


if __name__ == "__main__":
    main()
