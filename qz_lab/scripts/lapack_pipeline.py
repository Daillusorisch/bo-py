"""Run low-level LAPACK stages for the BO QZ alignment lab.

This is a diagnostic oracle for the local faer fork. It intentionally calls
system LAPACK routines instead of SciPy's high-level ``eig``/``qz`` wrappers so
we can isolate QR, generalized-Hessenberg, and QZ-stage mismatches.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import numpy as np

LAPACK_ROW_MAJOR = 101


def _as_c_complex(a: np.ndarray) -> np.ndarray:
    return np.array(a, dtype=np.complex128, order="C", copy=True)


def _lapacke() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libopenblas.so")


def zgeqrf(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = _as_c_complex(a)
    m, n = a.shape
    tau = np.empty(min(m, n), dtype=np.complex128)
    fn = _lapacke().LAPACKE_zgeqrf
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
        a.ctypes.data_as(ctypes.c_void_p),
        n,
        tau.ctypes.data_as(ctypes.c_void_p),
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zgeqrf failed with info={info}")
    return a, tau


def zunmqr_left_conj_trans(qr: np.ndarray, tau: np.ndarray, c: np.ndarray) -> np.ndarray:
    qr = _as_c_complex(qr)
    c = _as_c_complex(c)
    m, n = c.shape
    k = tau.size
    fn = _lapacke().LAPACKE_zunmqr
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
        qr.ctypes.data_as(ctypes.c_void_p),
        qr.shape[1],
        tau.ctypes.data_as(ctypes.c_void_p),
        c.ctypes.data_as(ctypes.c_void_p),
        n,
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zunmqr failed with info={info}")
    return c


def zgghrd(a: np.ndarray, b: np.ndarray, *, ilo: int, ihi: int) -> tuple[np.ndarray, np.ndarray]:
    a = _as_c_complex(a)
    b = _as_c_complex(b)
    n = a.shape[0]
    q = np.empty((n, n), dtype=np.complex128, order="C")
    z = np.empty((n, n), dtype=np.complex128, order="C")
    fn = _lapacke().LAPACKE_zgghrd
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
        a.ctypes.data_as(ctypes.c_void_p),
        n,
        b.ctypes.data_as(ctypes.c_void_p),
        n,
        q.ctypes.data_as(ctypes.c_void_p),
        n,
        z.ctypes.data_as(ctypes.c_void_p),
        n,
    )
    if info != 0:
        raise RuntimeError(f"LAPACKE_zgghrd failed with info={info}")
    return a, b


def run_pipeline(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ilo: int,
    ihi: int,
    vectors: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the QR+GGHRD stages used by ZGGEV before ZHGEQZ."""
    lastcol = a.shape[0] - 1 if vectors else ihi
    qr_block, tau = zgeqrf(b[ilo : ihi + 1, ilo : lastcol + 1])
    b = b.copy()
    a = a.copy()
    b[ilo : ihi + 1, ilo : lastcol + 1] = qr_block
    a[ilo : ihi + 1, ilo : lastcol + 1] = zunmqr_left_conj_trans(
        qr_block,
        tau,
        a[ilo : ihi + 1, ilo : lastcol + 1],
    )
    return zgghrd(a, b, ilo=ilo, ihi=ihi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--ilo", type=int, required=True)
    parser.add_argument("--ihi", type=int, required=True)
    parser.add_argument("--vectors", action="store_true")
    parser.add_argument("--save-qr", action="store_true")
    args = parser.parse_args()
    a = np.load(args.case_dir / "A.npy")
    b = np.load(args.case_dir / "B.npy")
    if args.save_qr:
        lastcol = a.shape[0] - 1 if args.vectors else args.ihi
        qr, tau = zgeqrf(b[args.ilo : args.ihi + 1, args.ilo : lastcol + 1])
        b_qr = b.copy()
        a_qr = a.copy()
        b_qr[args.ilo : args.ihi + 1, args.ilo : lastcol + 1] = qr
        a_qr[args.ilo : args.ihi + 1, args.ilo : lastcol + 1] = (
            zunmqr_left_conj_trans(
                qr,
                tau,
                a[args.ilo : args.ihi + 1, args.ilo : lastcol + 1],
            )
        )
        np.save(args.case_dir / "lapack_qr_a.npy", a_qr)
        np.save(args.case_dir / "lapack_qr_b.npy", b_qr)

    h, t = run_pipeline(a, b, ilo=args.ilo, ihi=args.ihi, vectors=args.vectors)
    np.save(args.case_dir / "lapack_hess_a.npy", h)
    np.save(args.case_dir / "lapack_hess_b.npy", t)
    print("saved", args.case_dir / "lapack_hess_a.npy", args.case_dir / "lapack_hess_b.npy")


if __name__ == "__main__":
    main()
