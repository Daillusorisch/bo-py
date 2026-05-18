"""Compare LAPACK GEVD pipeline outputs across local implementations.

This diagnostic intentionally calls the Fortran LAPACK symbols directly via
``ctypes``.  That keeps the comparison close to ZGGEV's low-level stages:

1. QR-reduce the active part of B with ZGEQRF.
2. Apply Q**H to A with ZUNMQR.
3. Reduce the pair to generalized Hessenberg form with ZGGHRD.
4. Run QZ with ZHGEQZ.

The script is meant to quantify whether faer's remaining BO Darwin-pencil
offset is within normal LAPACK/BLAS implementation variation.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from compare_faer_scipy import (
    CASES,
    darwin_case,
    finite_omega,
    lapack_style_permute,
    max_nearest_relative,
    print_homogeneous_summary,
    run_faer,
)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LapackImpl:
    name: str
    library: Path


def _load_lapack(impl: LapackImpl) -> ctypes.CDLL:
    """Load one LAPACK implementation.

    MKL's runtime library discovers component libraries at dlopen time.  Loading
    those component libraries by hand is brittle because they intentionally
    contain unresolved cross-component symbols until ``libmkl_rt`` selects the
    interface and threading layers.
    """
    return ctypes.CDLL(str(impl.library), mode=ctypes.RTLD_GLOBAL)


def _as_fortran_complex(a: np.ndarray) -> np.ndarray:
    return np.array(a, dtype=np.complex128, order="F", copy=True)


def _int(value: int) -> ctypes.c_int:
    return ctypes.c_int(value)


def _char(value: bytes) -> ctypes.c_char_p:
    return ctypes.c_char_p(value)


def zgeqrf(lapack: ctypes.CDLL, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a_f = _as_fortran_complex(a)
    m, n = a_f.shape
    tau = np.empty(min(m, n), dtype=np.complex128)
    fn = lapack.zgeqrf_
    int_p = ctypes.POINTER(ctypes.c_int)
    void_p = ctypes.c_void_p
    fn.argtypes = [int_p, int_p, void_p, int_p, void_p, void_p, int_p, int_p]

    m_c = _int(m)
    n_c = _int(n)
    lda_c = _int(max(1, m))

    def call(work: np.ndarray, lwork: int) -> int:
        info = _int(0)
        lwork_c = _int(lwork)
        fn(
            ctypes.byref(m_c),
            ctypes.byref(n_c),
            a_f.ctypes.data_as(void_p),
            ctypes.byref(lda_c),
            tau.ctypes.data_as(void_p),
            work.ctypes.data_as(void_p),
            ctypes.byref(lwork_c),
            ctypes.byref(info),
        )
        return info.value

    query = np.empty(1, dtype=np.complex128)
    info = call(query, -1)
    if info != 0:
        raise RuntimeError(f"ZGEQRF workspace query failed with info={info}")
    work = np.empty(max(1, int(query[0].real)), dtype=np.complex128)
    info = call(work, work.size)
    if info != 0:
        raise RuntimeError(f"ZGEQRF failed with info={info}")
    return np.array(a_f, order="C", copy=True), tau


def zunmqr_left_conj_trans(
    lapack: ctypes.CDLL,
    qr: np.ndarray,
    tau: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    qr_f = _as_fortran_complex(qr)
    c_f = _as_fortran_complex(c)
    m, n = c_f.shape
    k = tau.size
    fn = lapack.zunmqr_
    int_p = ctypes.POINTER(ctypes.c_int)
    void_p = ctypes.c_void_p
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        int_p,
        int_p,
        int_p,
        void_p,
        int_p,
        void_p,
        void_p,
        int_p,
        void_p,
        int_p,
        int_p,
        ctypes.c_int,
        ctypes.c_int,
    ]

    m_c = _int(m)
    n_c = _int(n)
    k_c = _int(k)
    lda_c = _int(max(1, qr_f.shape[0]))
    ldc_c = _int(max(1, m))

    def call(work: np.ndarray, lwork: int) -> int:
        info = _int(0)
        lwork_c = _int(lwork)
        fn(
            _char(b"L"),
            _char(b"C"),
            ctypes.byref(m_c),
            ctypes.byref(n_c),
            ctypes.byref(k_c),
            qr_f.ctypes.data_as(void_p),
            ctypes.byref(lda_c),
            tau.ctypes.data_as(void_p),
            c_f.ctypes.data_as(void_p),
            ctypes.byref(ldc_c),
            work.ctypes.data_as(void_p),
            ctypes.byref(lwork_c),
            ctypes.byref(info),
            1,
            1,
        )
        return info.value

    query = np.empty(1, dtype=np.complex128)
    info = call(query, -1)
    if info != 0:
        raise RuntimeError(f"ZUNMQR workspace query failed with info={info}")
    work = np.empty(max(1, int(query[0].real)), dtype=np.complex128)
    info = call(work, work.size)
    if info != 0:
        raise RuntimeError(f"ZUNMQR failed with info={info}")
    return np.array(c_f, order="C", copy=True)


def zgghrd(
    lapack: ctypes.CDLL,
    a: np.ndarray,
    b: np.ndarray,
    *,
    ilo: int,
    ihi: int,
) -> tuple[np.ndarray, np.ndarray]:
    a_f = _as_fortran_complex(a)
    b_f = _as_fortran_complex(b)
    n = a_f.shape[0]
    q = np.empty((1, 1), dtype=np.complex128, order="F")
    z = np.empty((1, 1), dtype=np.complex128, order="F")
    fn = lapack.zgghrd_
    int_p = ctypes.POINTER(ctypes.c_int)
    void_p = ctypes.c_void_p
    fn.argtypes = [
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
        int_p,
        void_p,
        int_p,
        int_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    n_c = _int(n)
    ilo_c = _int(ilo + 1)
    ihi_c = _int(ihi + 1)
    lda_c = _int(max(1, n))
    ldb_c = _int(max(1, n))
    ldq_c = _int(1)
    ldz_c = _int(1)
    info = _int(0)
    fn(
        _char(b"N"),
        _char(b"N"),
        ctypes.byref(n_c),
        ctypes.byref(ilo_c),
        ctypes.byref(ihi_c),
        a_f.ctypes.data_as(void_p),
        ctypes.byref(lda_c),
        b_f.ctypes.data_as(void_p),
        ctypes.byref(ldb_c),
        q.ctypes.data_as(void_p),
        ctypes.byref(ldq_c),
        z.ctypes.data_as(void_p),
        ctypes.byref(ldz_c),
        ctypes.byref(info),
        1,
        1,
    )
    if info.value != 0:
        raise RuntimeError(f"ZGGHRD failed with info={info.value}")
    return np.array(a_f, order="C", copy=True), np.array(b_f, order="C", copy=True)


def zhgeqz(
    lapack: ctypes.CDLL,
    h: np.ndarray,
    t: np.ndarray,
    *,
    ilo: int,
    ihi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h_f = _as_fortran_complex(h)
    t_f = _as_fortran_complex(t)
    n = h_f.shape[0]
    alpha = np.empty(n, dtype=np.complex128)
    beta = np.empty(n, dtype=np.complex128)
    q = np.empty((1, 1), dtype=np.complex128, order="F")
    z = np.empty((1, 1), dtype=np.complex128, order="F")
    rwork = np.empty(max(1, n), dtype=np.float64)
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
    n_c = _int(n)
    ilo_c = _int(ilo + 1)
    ihi_c = _int(ihi + 1)
    ldh_c = _int(max(1, n))
    ldt_c = _int(max(1, n))
    ldq_c = _int(1)
    ldz_c = _int(1)

    def call(work: np.ndarray, lwork: int) -> int:
        info = _int(0)
        lwork_c = _int(lwork)
        fn(
            _char(b"S"),
            _char(b"N"),
            _char(b"N"),
            ctypes.byref(n_c),
            ctypes.byref(ilo_c),
            ctypes.byref(ihi_c),
            h_f.ctypes.data_as(void_p),
            ctypes.byref(ldh_c),
            t_f.ctypes.data_as(void_p),
            ctypes.byref(ldt_c),
            alpha.ctypes.data_as(void_p),
            beta.ctypes.data_as(void_p),
            q.ctypes.data_as(void_p),
            ctypes.byref(ldq_c),
            z.ctypes.data_as(void_p),
            ctypes.byref(ldz_c),
            work.ctypes.data_as(void_p),
            ctypes.byref(lwork_c),
            rwork.ctypes.data_as(double_p),
            ctypes.byref(info),
            1,
            1,
            1,
        )
        return info.value

    query = np.empty(1, dtype=np.complex128)
    info = call(query, -1)
    if info != 0:
        raise RuntimeError(f"ZHGEQZ workspace query failed with info={info}")
    work = np.empty(max(1, int(query[0].real)), dtype=np.complex128)
    info = call(work, work.size)
    if info != 0:
        raise RuntimeError(f"ZHGEQZ failed with info={info}")
    return (
        np.array(h_f, order="C", copy=True),
        np.array(t_f, order="C", copy=True),
        alpha,
        beta,
    )


def run_pipeline(
    lapack: ctypes.CDLL,
    a: np.ndarray,
    b: np.ndarray,
    *,
    ilo: int,
    ihi: int,
    vectors: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lastcol = a.shape[0] - 1 if vectors else ihi
    qr, tau = zgeqrf(lapack, b[ilo : ihi + 1, ilo : lastcol + 1])
    a_qr = a.copy()
    b_qr = b.copy()
    b_qr[ilo : ihi + 1, ilo : lastcol + 1] = qr
    a_qr[ilo : ihi + 1, ilo : lastcol + 1] = zunmqr_left_conj_trans(
        lapack,
        qr,
        tau,
        a[ilo : ihi + 1, ilo : lastcol + 1],
    )
    h, t = zgghrd(lapack, a_qr, b_qr, ilo=ilo, ihi=ihi)
    _, _, alpha, beta = zhgeqz(lapack, h, t, ilo=ilo, ihi=ihi)
    return h, t, alpha, beta


def _implementation_specs() -> list[LapackImpl]:
    impls = [
        LapackImpl("system-netlib", Path("/usr/lib/liblapack.so")),
        LapackImpl("system-openblas", Path("/usr/lib/libopenblas.so")),
    ]
    mkl = Path("/opt/cenvs/torch25/lib/libmkl_rt.so.2")
    if mkl.exists():
        impls.append(LapackImpl("mkl-rt", mkl))
    return [impl for impl in impls if impl.library.exists()]


def _implementation_by_name(name: str) -> LapackImpl:
    for impl in _implementation_specs():
        if impl.name == name:
            return impl
    known = ", ".join(impl.name for impl in _implementation_specs())
    raise ValueError(f"unknown LAPACK implementation {name!r}; known implementations: {known}")


def _print_pairwise(label_a: str, omega_a: np.ndarray, label_b: str, omega_b: np.ndarray) -> None:
    finite_a = omega_a[np.isfinite(omega_a)]
    finite_b = omega_b[np.isfinite(omega_b)]
    print(
        f"{label_a:15s} -> {label_b:15s}",
        "full",
        max_nearest_relative(finite_a, finite_b),
        "bound=1",
        max_nearest_relative(finite_a, finite_b, bound=1.0),
    )


def _case_from_args(theta: float, permute: bool) -> tuple[str, np.ndarray, np.ndarray, int, int]:
    a, b = darwin_case(theta)
    case_name = f"darwin_theta{theta:g}"
    if permute:
        a, b, ilo, ihi = lapack_style_permute(a, b)
        case_name = f"{case_name}_permuted"
    else:
        ilo = 0
        ihi = a.shape[0] - 1
    return case_name, a, b, ilo, ihi


def _run_one_impl(
    impl: LapackImpl,
    a: np.ndarray,
    b: np.ndarray,
    *,
    ilo: int,
    ihi: int,
    vectors: bool,
) -> tuple[np.ndarray, np.ndarray]:
    lapack = _load_lapack(impl)
    _, _, alpha, beta = run_pipeline(
        lapack,
        a,
        b,
        ilo=ilo,
        ihi=ihi,
        vectors=vectors,
    )
    return alpha, beta


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MKL_INTERFACE_LAYER", "LP64")
    env.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    env.setdefault("MKL_NUM_THREADS", "1")
    mkl_dir = Path("/opt/cenvs/torch25/lib")
    if mkl_dir.exists():
        env["LD_LIBRARY_PATH"] = f"{mkl_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _run_impl_subprocess(
    impl: LapackImpl,
    *,
    theta: float,
    permute: bool,
    vectors: bool,
    output: Path,
) -> None:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--theta",
        str(theta),
        "--only",
        impl.name,
        "--output",
        str(output),
    ]
    command.append("--permute" if permute else "--no-permute")
    command.append("--vectors" if vectors else "--no-vectors")
    subprocess.run(command, cwd=ROOT, env=_child_env(), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta", type=float, default=30.0)
    parser.add_argument("--permute", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vectors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-faer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", help="run a single LAPACK implementation in this process")
    parser.add_argument("--output", type=Path, help="save single-implementation alpha/beta to NPZ")
    args = parser.parse_args()

    # Keep MKL deterministic and on the LP64 Fortran ABI used by ctypes.c_int.
    os.environ.setdefault("MKL_INTERFACE_LAYER", "LP64")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    case_name, a, b, ilo, ihi = _case_from_args(args.theta, args.permute)

    case_dir = CASES / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    np.save(case_dir / "A.npy", a)
    np.save(case_dir / "B.npy", b)

    if args.only:
        impl = _implementation_by_name(args.only)
        alpha, beta = _run_one_impl(impl, a, b, ilo=ilo, ihi=ihi, vectors=args.vectors)
        if args.output is not None:
            np.savez(args.output, alpha=alpha, beta=beta)
        else:
            print_homogeneous_summary(f"{impl.name:15s}", alpha, beta)
        return

    print(f"case: {case_name}")
    print(f"shape: {a.shape}")
    print(f"active block: {ilo}:{ihi}")
    print(f"rank(B): {np.linalg.matrix_rank(b)} / {b.shape[0]}")

    omegas: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="bo-qz-lapack-") as tmp:
        tmp_dir = Path(tmp)
        for impl in _implementation_specs():
            output = tmp_dir / f"{impl.name}.npz"
            _run_impl_subprocess(
                impl,
                theta=args.theta,
                permute=args.permute,
                vectors=args.vectors,
                output=output,
            )
            data = np.load(output)
            alpha = data["alpha"]
            beta = data["beta"]
            print_homogeneous_summary(f"{impl.name:15s}", alpha, beta)
            omega = finite_omega(alpha, beta)
            omegas[impl.name] = omega
            bounded = omega[
                np.isfinite(omega)
                & (np.abs(omega.real) < 100.0)
                & (np.abs(omega.imag) < 100.0)
            ]
            print(f"{impl.name:15s} top bounded:", bounded[np.argsort(-bounded.imag)[:6]])

    if args.include_faer:
        alpha, beta, _ = run_faer(
            case_dir,
            compute_vectors=True,
            mode="active-qz",
            active_block=(ilo, ihi),
        )
        print_homogeneous_summary("faer-active    ", alpha, beta)
        omega = finite_omega(alpha, beta)
        omegas["faer-active"] = omega
        bounded = omega[
            np.isfinite(omega) & (np.abs(omega.real) < 100.0) & (np.abs(omega.imag) < 100.0)
        ]
        print("faer-active     top bounded:", bounded[np.argsort(-bounded.imag)[:6]])

    labels = list(omegas)
    print("pairwise nearest finite relative:")
    for i, label_a in enumerate(labels):
        for label_b in labels[i + 1 :]:
            _print_pairwise(label_a, omegas[label_a], label_b, omegas[label_b])
            _print_pairwise(label_b, omegas[label_b], label_a, omegas[label_a])


if __name__ == "__main__":
    main()
