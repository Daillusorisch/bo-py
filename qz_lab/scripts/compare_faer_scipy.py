"""Compare faer GEVD against SciPy/LAPACK on BO QZ test pencils."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from scipy.linalg import eig, qz

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "qz_lab"
CASES = LAB / "cases"
FAER_MANIFEST = LAB / "faer_gevd" / "Cargo.toml"


def random_case(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    b = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return a.astype(np.complex128), b.astype(np.complex128)


def darwin_case(theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    from bo.core.runtime import runtime_config
    from bo.core.solve import build_solver_matrix
    from bo.public import load_simulation_config

    config = load_simulation_config("examples/Darwin/parameters.toml")
    plasma = config.to_plasma_state().derive()
    runtime = runtime_config(config)
    k0 = 0.01 * plasma.normalization.wavenumber
    theta = np.deg2rad(theta_deg)
    kx = np.sin(theta) * k0
    kz = np.cos(theta) * k0
    matrix, mass = build_solver_matrix(runtime, plasma, kx, kz)
    return matrix.toarray().astype(np.complex128), mass.toarray().astype(np.complex128)


def scipy_homogeneous(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    homogeneous, left, right = eig(a, b, left=True, right=True, homogeneous_eigvals=True)
    alpha = homogeneous[0]
    beta = homogeneous[1]
    return alpha, beta, right


def scipy_qz_homogeneous(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    schur_a, schur_b, _, _ = qz(a, b, output="complex")
    return np.diag(schur_a), np.diag(schur_b)


def lapack_style_permute(
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Replicate the permutation-only part of LAPACK ZGGBAL('P').

    LAPACK isolates generalized eigenvalues whose row or column has a single
    nonzero in the combined sparsity pattern of (A, B). BO's Darwin pencil is
    structurally singular, so this is the first candidate difference between
    SciPy/LAPACK and faer's direct GEVD path.
    """
    a = a.copy()
    b = b.copy()
    n = a.shape[0]
    k = 0
    hi = n - 1

    while True:
        found = False
        for i in range(hi, -1, -1):
            cols = [j for j in range(hi + 1) if a[i, j] != 0 or b[i, j] != 0]
            if len(cols) == 1:
                j = cols[0]
                m = hi
                if i != m:
                    a[[i, m], k:] = a[[m, i], k:]
                    b[[i, m], k:] = b[[m, i], k:]
                if j != m:
                    a[: hi + 1, [j, m]] = a[: hi + 1, [m, j]]
                    b[: hi + 1, [j, m]] = b[: hi + 1, [m, j]]
                hi -= 1
                found = True
                break
        if found:
            if hi == 0:
                break
            continue

        found = False
        for j in range(k, hi + 1):
            rows = [i for i in range(k, hi + 1) if a[i, j] != 0 or b[i, j] != 0]
            if len(rows) == 1:
                i = rows[0]
                m = k
                if i != m:
                    a[[i, m], k:] = a[[m, i], k:]
                    b[[i, m], k:] = b[[m, i], k:]
                if j != m:
                    a[: hi + 1, [j, m]] = a[: hi + 1, [m, j]]
                    b[: hi + 1, [j, m]] = b[: hi + 1, [m, j]]
                k += 1
                found = True
                break
        if not found:
            break

    return a, b, k, hi


def finite_omega(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = alpha / beta
    return omega


def finite_mask(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    omega = finite_omega(alpha, beta)
    return np.isfinite(omega)


def max_nearest_relative(a: np.ndarray, b: np.ndarray, *, bound: float | None = None) -> float:
    if bound is not None:
        a = a[(np.abs(a.real) < bound) & (np.abs(a.imag) < bound)]
        b = b[(np.abs(b.real) < bound) & (np.abs(b.imag) < bound)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(max(np.min(np.abs(b - x)) / max(1.0, abs(x)) for x in a))


def max_nearest_homogeneous(
    alpha: np.ndarray,
    beta: np.ndarray,
    ref_alpha: np.ndarray,
    ref_beta: np.ndarray,
) -> float:
    pairs = np.stack([alpha, beta], axis=1)
    ref_pairs = np.stack([ref_alpha, ref_beta], axis=1)
    pairs = pairs / np.maximum(np.linalg.norm(pairs, axis=1, keepdims=True), 1e-300)
    ref_pairs = ref_pairs / np.maximum(np.linalg.norm(ref_pairs, axis=1, keepdims=True), 1e-300)
    return float(max(np.min(np.linalg.norm(ref_pairs - pair, axis=1)) for pair in pairs))


def print_homogeneous_summary(label: str, alpha: np.ndarray, beta: np.ndarray) -> None:
    omega = finite_omega(alpha, beta)
    finite = np.isfinite(omega)
    print(
        f"{label} finite/inf/nan:",
        int(finite.sum()),
        int(np.isinf(omega).sum()),
        int(np.isnan(omega).sum()),
    )
    print(f"{label} |beta| smallest:", np.sort(np.abs(beta))[:10])


def homogeneous_residuals(
    a: np.ndarray,
    b: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    residuals = []
    for i in range(alpha.size):
        x = right[:, i]
        numerator = np.linalg.norm(beta[i] * (a @ x) - alpha[i] * (b @ x))
        denominator = max(1.0, np.linalg.norm(a) * abs(beta[i]) + np.linalg.norm(b) * abs(alpha[i]))
        residuals.append(numerator / denominator)
    return np.asarray(residuals)


def run_faer(
    case_dir: Path,
    compute_vectors: bool,
    mode: str,
    active_block: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if active_block is not None:
        (case_dir / "active_block.txt").write_text(
            f"{active_block[0]} {active_block[1]}\n",
            encoding="utf-8",
        )
    subprocess.run(
        [
            "cargo",
            "run",
            "--manifest-path",
            str(FAER_MANIFEST),
            "-q",
            "--",
            str(case_dir / "A.npy"),
            str(case_dir / "B.npy"),
            str(case_dir),
            "1" if compute_vectors else "0",
            mode,
        ],
        cwd=ROOT,
        check=True,
    )
    alpha = np.load(case_dir / "faer_alpha.npy")
    beta = np.load(case_dir / "faer_beta.npy")
    right = np.load(case_dir / "faer_right.npy") if compute_vectors else None
    return alpha, beta, right


def maybe_print_faer_schur(case_dir: Path) -> None:
    schur_a_path = case_dir / "faer_schur_a.npy"
    schur_b_path = case_dir / "faer_schur_b.npy"
    if not schur_a_path.exists() or not schur_b_path.exists():
        return
    schur_a = np.load(schur_a_path)
    schur_b = np.load(schur_b_path)
    diag_alpha = np.diag(schur_a)
    diag_beta = np.diag(schur_b)
    print_homogeneous_summary("faer diag(A/B)  ", diag_alpha, diag_beta)
    lower_a = np.linalg.norm(np.tril(schur_a, -2))
    lower_b = np.linalg.norm(np.tril(schur_b, -1))
    print("faer schur lower norms:", float(lower_a), float(lower_b))


def run_faer_active_block(
    case_dir: Path,
    a: np.ndarray,
    b: np.ndarray,
    ilo: int,
    ihi: int,
    compute_vectors: bool,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    active = slice(ilo, ihi + 1)
    active_dir = case_dir / "active"
    active_dir.mkdir(parents=True, exist_ok=True)
    np.save(active_dir / "A.npy", a[active, active])
    np.save(active_dir / "B.npy", b[active, active])
    active_alpha, active_beta, active_right = run_faer(active_dir, compute_vectors, mode)

    alpha = np.diag(a).copy()
    beta = np.diag(b).copy()
    alpha[active] = active_alpha
    beta[active] = active_beta

    right = None
    if active_right is not None:
        right = np.eye(a.shape[0], dtype=np.complex128)
        right[active, active] = active_right
    return alpha, beta, right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["random", "darwin"], required=True)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theta", type=float, default=30.0)
    parser.add_argument("--vectors", action="store_true")
    parser.add_argument(
        "--faer-mode",
        choices=["auto", "unblocked", "active-qz", "hessenberg-only", "qr-only"],
        default="auto",
    )
    parser.add_argument("--permute", action="store_true")
    parser.add_argument("--active-only", action="store_true")
    args = parser.parse_args()

    if args.case == "random":
        a, b = random_case(args.seed, args.n)
        case_name = f"random_n{args.n}_seed{args.seed}"
    else:
        a, b = darwin_case(args.theta)
        case_name = f"darwin_theta{args.theta:g}"

    if args.permute:
        a, b, ilo, ihi = lapack_style_permute(a, b)
        case_name = f"{case_name}_permuted"
    else:
        ilo = 0
        ihi = a.shape[0] - 1

    case_dir = CASES / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    np.save(case_dir / "A.npy", a)
    np.save(case_dir / "B.npy", b)

    scipy_alpha, scipy_beta, scipy_right = scipy_homogeneous(a, b)
    scipy_qz_alpha, scipy_qz_beta = scipy_qz_homogeneous(a, b)
    if args.active_only:
        faer_alpha, faer_beta, faer_right = run_faer_active_block(
            case_dir,
            a,
            b,
            ilo,
            ihi,
            compute_vectors=args.vectors,
            mode=args.faer_mode,
        )
    else:
        faer_alpha, faer_beta, faer_right = run_faer(
            case_dir,
            compute_vectors=args.vectors,
            mode=args.faer_mode,
            active_block=(ilo, ihi)
            if args.faer_mode in {"active-qz", "hessenberg-only", "qr-only"}
            else None,
        )

    scipy_omega = finite_omega(scipy_alpha, scipy_beta)
    faer_omega = finite_omega(faer_alpha, faer_beta)
    scipy_finite = finite_mask(scipy_alpha, scipy_beta)
    faer_finite = finite_mask(faer_alpha, faer_beta)

    print(f"case: {case_name}")
    print(f"shape: {a.shape}")
    print(f"active block: {ilo}:{ihi}")
    print(f"rank(B): {np.linalg.matrix_rank(b)} / {b.shape[0]}")
    print_homogeneous_summary("SciPy eig", scipy_alpha, scipy_beta)
    print_homogeneous_summary("SciPy qz ", scipy_qz_alpha, scipy_qz_beta)
    active_label = "+active" if args.active_only else ""
    print_homogeneous_summary(f"faer {args.faer_mode + active_label:16s}", faer_alpha, faer_beta)
    print(
        "nearest homogeneous pair:",
        "faer->scipy",
        max_nearest_homogeneous(faer_alpha, faer_beta, scipy_alpha, scipy_beta),
        "scipy->faer",
        max_nearest_homogeneous(scipy_alpha, scipy_beta, faer_alpha, faer_beta),
    )

    scipy_finite_omega = scipy_omega[scipy_finite]
    faer_finite_omega = faer_omega[faer_finite]
    for bound in (None, 1e6, 1e3, 100.0, 1.0):
        print(
            f"nearest finite bound={bound}:",
            "faer->scipy",
            max_nearest_relative(faer_finite_omega, scipy_finite_omega, bound=bound),
            "scipy->faer",
            max_nearest_relative(scipy_finite_omega, faer_finite_omega, bound=bound),
        )

    scipy_top = scipy_finite_omega[
        (np.abs(scipy_finite_omega.real) < 100.0) & (np.abs(scipy_finite_omega.imag) < 100.0)
    ]
    faer_top = faer_finite_omega[
        (np.abs(faer_finite_omega.real) < 100.0) & (np.abs(faer_finite_omega.imag) < 100.0)
    ]
    print("SciPy top bounded:", scipy_top[np.argsort(-scipy_top.imag)[:6]])
    print("faer  top bounded:", faer_top[np.argsort(-faer_top.imag)[:6]])

    scipy_res = homogeneous_residuals(a, b, scipy_alpha, scipy_beta, scipy_right)
    print("SciPy homogeneous residual max:", float(np.nanmax(scipy_res)))
    if faer_right is not None:
        faer_res = homogeneous_residuals(a, b, faer_alpha, faer_beta, faer_right)
        print("faer homogeneous residual max:", float(np.nanmax(faer_res)))
    if not args.active_only:
        maybe_print_faer_schur(case_dir)


if __name__ == "__main__":
    main()
