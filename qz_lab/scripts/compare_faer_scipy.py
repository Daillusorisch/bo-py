"""Compare faer GEVD against SciPy/LAPACK on BO QZ test pencils."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from scipy.linalg import eig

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


def run_faer(case_dir: Path, compute_vectors: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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
        ],
        cwd=ROOT,
        check=True,
    )
    alpha = np.load(case_dir / "faer_alpha.npy")
    beta = np.load(case_dir / "faer_beta.npy")
    right = np.load(case_dir / "faer_right.npy") if compute_vectors else None
    return alpha, beta, right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["random", "darwin"], required=True)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theta", type=float, default=30.0)
    parser.add_argument("--vectors", action="store_true")
    args = parser.parse_args()

    if args.case == "random":
        a, b = random_case(args.seed, args.n)
        case_name = f"random_n{args.n}_seed{args.seed}"
    else:
        a, b = darwin_case(args.theta)
        case_name = f"darwin_theta{args.theta:g}"

    case_dir = CASES / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    np.save(case_dir / "A.npy", a)
    np.save(case_dir / "B.npy", b)

    scipy_alpha, scipy_beta, scipy_right = scipy_homogeneous(a, b)
    faer_alpha, faer_beta, faer_right = run_faer(case_dir, compute_vectors=args.vectors)

    scipy_omega = finite_omega(scipy_alpha, scipy_beta)
    faer_omega = finite_omega(faer_alpha, faer_beta)
    scipy_finite = finite_mask(scipy_alpha, scipy_beta)
    faer_finite = finite_mask(faer_alpha, faer_beta)

    print(f"case: {case_name}")
    print(f"shape: {a.shape}")
    print(f"rank(B): {np.linalg.matrix_rank(b)} / {b.shape[0]}")
    print(
        "SciPy finite/inf/nan:",
        int(scipy_finite.sum()),
        int(np.isinf(scipy_omega).sum()),
        int(np.isnan(scipy_omega).sum()),
    )
    print(
        "faer  finite/inf/nan:",
        int(faer_finite.sum()),
        int(np.isinf(faer_omega).sum()),
        int(np.isnan(faer_omega).sum()),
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


if __name__ == "__main__":
    main()
