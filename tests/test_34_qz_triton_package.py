"""qz-triton package smoke and reference tests."""

from __future__ import annotations

import numpy as np
import pytest
from qz_triton.givens import lapack_lartg
from qz_triton.reference import (
    apply_col_rotation,
    apply_row_rotation,
    generalized_hessenberg_active,
    hessenberg_to_qz_active_eigvals,
)
from qz_triton.runtime import triton_available
from scipy.linalg import eig as scipy_eig

import qz_triton


def test_public_import_does_not_import_torch():
    import sys

    assert "torch" not in sys.modules
    assert "generalized_hessenberg_active_gpu" in qz_triton.__all__


def test_lapack_lartg_annihilates_second_component():
    samples = [
        (1.0 + 2.0j, -3.0 + 0.5j),
        (0.0 + 0.0j, 2.0 - 1.0j),
        (1e-300 + 2e-300j, -3e-300 + 4e-300j),
        (1e200 - 2e200j, 3e200 + 4e200j),
    ]
    for f, g in samples:
        c, s, r = lapack_lartg(f, g)
        first = c * f + s * g
        second = c * g - np.conj(s) * f
        assert abs(first - r) <= 1e-12 * max(1.0, abs(r))
        assert abs(second) <= 1e-12 * max(1.0, abs(f), abs(g))
        assert abs(c * c + abs(s) ** 2 - 1.0) <= 1e-12


def test_reference_row_and_column_rotation_match_formula():
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(6, 7)) + 1j * rng.normal(size=(6, 7))
    c, s, _ = lapack_lartg(1.2 - 0.4j, -0.7 + 2.0j)

    rows = matrix.copy()
    x = rows[1, 2:].copy()
    y = rows[4, 2:].copy()
    apply_row_rotation(rows, 1, 4, c, s, start_col=2)
    np.testing.assert_allclose(rows[1, 2:], c * x + s * y)
    np.testing.assert_allclose(rows[4, 2:], c * y - np.conj(s) * x)

    cols = matrix.copy()
    x = cols[:5, 5].copy()
    y = cols[:5, 3].copy()
    apply_col_rotation(cols, 5, 3, c, s, stop_row=5)
    np.testing.assert_allclose(cols[:5, 5], c * x + s * y)
    np.testing.assert_allclose(cols[:5, 3], c * y - np.conj(s) * x)


def test_generalized_hessenberg_active_enforces_structure():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    b = np.triu(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))

    h, t = generalized_hessenberg_active(a, b, ilo=0, ihi=7)
    assert np.linalg.norm(np.tril(h, -2)) <= 1e-10 * max(1.0, np.linalg.norm(h))
    assert np.linalg.norm(np.tril(t, -1)) <= 1e-10 * max(1.0, np.linalg.norm(t))


def test_reference_active_qz_eigvals_enforces_triangular_structure():
    rng = np.random.default_rng(8)
    h = np.triu(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)), k=-1)
    t = np.triu(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))

    s, u, alpha, beta = hessenberg_to_qz_active_eigvals(h, t, ilo=0, ihi=6)

    assert np.linalg.norm(np.tril(s, -1)) <= 1e-10 * max(1.0, np.linalg.norm(s))
    assert np.linalg.norm(np.tril(u, -1)) <= 1e-10 * max(1.0, np.linalg.norm(u))
    np.testing.assert_allclose(alpha, np.diag(s), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(beta, np.diag(u), rtol=1e-12, atol=1e-12)


def test_reference_active_qz_darwin_matches_lapack_spectrum():
    from qz_triton.lapack import zhgeqz

    case_dir = "qz_lab/cases/darwin_theta30_permuted"
    h = np.load(f"{case_dir}/lapack_hess_a.npy")
    t = np.load(f"{case_dir}/lapack_hess_b.npy")
    ilo, ihi = np.loadtxt(f"{case_dir}/active_block.txt", dtype=int)

    s, u, alpha, beta = hessenberg_to_qz_active_eigvals(h, t, ilo=int(ilo), ihi=int(ihi))
    _, _, lapack_alpha, lapack_beta = zhgeqz(h, t, ilo=int(ilo), ihi=int(ihi))

    assert np.linalg.norm(np.tril(s, -1)) <= 1e-10 * max(1.0, np.linalg.norm(s))
    assert np.linalg.norm(np.tril(u, -1)) <= 1e-10 * max(1.0, np.linalg.norm(u))
    assert np.count_nonzero(np.abs(beta) <= 1e-12) == np.count_nonzero(
        np.abs(lapack_beta) <= 1e-12
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = alpha / beta
        lapack_omega = lapack_alpha / lapack_beta
    finite = np.isfinite(omega) & np.isfinite(lapack_omega)
    np.testing.assert_allclose(
        np.sort_complex(omega[finite]),
        np.sort_complex(lapack_omega[finite]),
        rtol=1e-8,
        atol=1e-5,
    )


def test_lapack_zhgeqz_oracle_matches_saved_darwin_fixture():
    from qz_triton.lapack import zhgeqz

    case_dir = "qz_lab/cases/darwin_theta30_permuted"
    h = np.load(f"{case_dir}/lapack_hess_a.npy")
    t = np.load(f"{case_dir}/lapack_hess_b.npy")
    ilo, ihi = np.loadtxt(f"{case_dir}/active_block.txt", dtype=int)
    expected_h = np.load(f"{case_dir}/lapack_zhgeqz_a.npy")
    expected_t = np.load(f"{case_dir}/lapack_zhgeqz_b.npy")
    expected_alpha = np.load(f"{case_dir}/lapack_zhgeqz_alpha.npy")
    expected_beta = np.load(f"{case_dir}/lapack_zhgeqz_beta.npy")

    actual_h, actual_t, actual_alpha, actual_beta = zhgeqz(h, t, ilo=int(ilo), ihi=int(ihi))

    np.testing.assert_allclose(actual_h, expected_h, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actual_t, expected_t, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actual_alpha, expected_alpha, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actual_beta, expected_beta, rtol=0.0, atol=0.0)


def test_lapack_generalized_hessenberg_setup_matches_saved_fixture():
    from qz_triton.lapack import generalized_hessenberg_lapack

    case_dir = "qz_lab/cases/darwin_theta30_permuted"
    a = np.load(f"{case_dir}/A.npy")
    b = np.load(f"{case_dir}/B.npy")
    ilo, ihi = np.loadtxt(f"{case_dir}/active_block.txt", dtype=int)
    expected_h = np.load(f"{case_dir}/lapack_hess_a.npy")
    expected_t = np.load(f"{case_dir}/lapack_hess_b.npy")

    h, t = generalized_hessenberg_lapack(a, b, ilo=int(ilo), ihi=int(ihi))

    np.testing.assert_allclose(h, expected_h, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(t, expected_t, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_rotation_kernels_match_reference():
    from qz_triton.kernels import rotate_cols, rotate_rows

    rng = np.random.default_rng(11)
    matrix = (rng.normal(size=(9, 10)) + 1j * rng.normal(size=(9, 10))).astype(np.complex128)
    c, s, _ = lapack_lartg(0.8 + 0.3j, -1.1 + 0.7j)

    expected = matrix.copy()
    apply_row_rotation(expected, 2, 7, c, s, start_col=3, stop_col=9)
    actual = rotate_rows(matrix, 2, 7, c, s, start_col=3, stop_col=9)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    expected = matrix.copy()
    apply_col_rotation(expected, 8, 1, c, s, start_row=2, stop_row=8)
    actual = rotate_cols(matrix, 8, 1, c, s, start_row=2, stop_row=8)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_lartg_coefficients_match_reference():
    from qz_triton.kernels import lapack_lartg_coeffs, to_planes

    matrix = np.asarray(
        [
            [1.2 - 0.4j, -0.3 + 0.8j],
            [-0.7 + 2.0j, 0.5 - 1.1j],
        ],
        dtype=np.complex128,
    )
    real, imag = to_planes(matrix)

    coeffs = np.asarray(lapack_lartg_coeffs(real, imag, 0, 0, 1, 0))
    c, s, r = lapack_lartg(matrix[0, 0], matrix[1, 0])
    expected = np.asarray([c, s.real, s.imag, r.real, r.imag])
    np.testing.assert_allclose(coeffs, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_active_hessenberg_stage_matches_reference():
    from qz_triton.active_hessenberg import generalized_hessenberg_active_gpu

    rng = np.random.default_rng(12)
    a = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    b = np.triu(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))

    expected = generalized_hessenberg_active(a, b, ilo=0, ihi=6)
    actual = generalized_hessenberg_active_gpu(a, b, ilo=0, ihi=6)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_active_hessenberg_darwin_fixture_has_valid_structure():
    from qz_triton.active_hessenberg import generalized_hessenberg_active_gpu

    a = np.load("qz_lab/cases/darwin_theta30_permuted/lapack_qr_a.npy")
    b = np.load("qz_lab/cases/darwin_theta30_permuted/lapack_qr_b.npy")
    ilo, ihi = np.loadtxt("qz_lab/cases/darwin_theta30_permuted/active_block.txt", dtype=int)

    h, t = generalized_hessenberg_active_gpu(a, b, int(ilo), int(ihi))

    assert np.isfinite(h).all()
    assert np.isfinite(t).all()
    assert np.linalg.norm(np.tril(h, -2)) <= 1e-10 * max(1.0, np.linalg.norm(h))
    assert np.linalg.norm(np.tril(t, -1)) <= 1e-10 * max(1.0, np.linalg.norm(t))


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_active_qz_eigvals_matches_reference_small_case():
    from qz_triton.active_qz import hessenberg_to_qz_active_eigvals_gpu

    rng = np.random.default_rng(13)
    h = np.triu(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)), k=-1)
    t = np.triu(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
    expected = hessenberg_to_qz_active_eigvals(h, t, ilo=0, ihi=5)

    actual = hessenberg_to_qz_active_eigvals_gpu(h, t, ilo=0, ihi=5)

    assert np.linalg.norm(np.tril(actual[0], -1)) <= 1e-10 * max(1.0, np.linalg.norm(actual[0]))
    assert np.linalg.norm(np.tril(actual[1], -1)) <= 1e-10 * max(1.0, np.linalg.norm(actual[1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        actual_omega = actual[2] / actual[3]
        expected_omega = expected[2] / expected[3]
    finite = np.isfinite(actual_omega) & np.isfinite(expected_omega)
    np.testing.assert_allclose(
        np.sort_complex(actual_omega[finite]),
        np.sort_complex(expected_omega[finite]),
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_active_qz_darwin_fixture_matches_lapack_spectrum():
    from qz_triton.active_qz import hessenberg_to_qz_active_eigvals_gpu

    case_dir = "qz_lab/cases/darwin_theta30_permuted"
    h = np.load(f"{case_dir}/lapack_hess_a.npy")
    t = np.load(f"{case_dir}/lapack_hess_b.npy")
    ilo, ihi = np.loadtxt(f"{case_dir}/active_block.txt", dtype=int)
    lapack_alpha = np.load(f"{case_dir}/lapack_zhgeqz_alpha.npy")
    lapack_beta = np.load(f"{case_dir}/lapack_zhgeqz_beta.npy")

    s, u, alpha, beta = hessenberg_to_qz_active_eigvals_gpu(h, t, ilo=int(ilo), ihi=int(ihi))

    assert np.isfinite(s).all()
    assert np.isfinite(u).all()
    assert np.linalg.norm(np.tril(s, -1)) <= 1e-8 * max(1.0, np.linalg.norm(s))
    assert np.linalg.norm(np.tril(u, -1)) <= 1e-10 * max(1.0, np.linalg.norm(u))
    assert np.count_nonzero(np.abs(beta) <= 1e-12) == np.count_nonzero(
        np.abs(lapack_beta) <= 1e-12
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = alpha / beta
        lapack_omega = lapack_alpha / lapack_beta
    finite = np.isfinite(omega) & np.isfinite(lapack_omega)
    np.testing.assert_allclose(
        np.sort_complex(omega[finite]),
        np.sort_complex(lapack_omega[finite]),
        rtol=1e-7,
        atol=1e-4,
    )


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_generalized_eigvals_matches_scipy_random_case():
    from qz_triton.generalized import generalized_eigvals_gpu

    rng = np.random.default_rng(21)
    a = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    b = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))

    actual = generalized_eigvals_gpu(a, b)
    expected = scipy_eig(a, b, left=False, right=False)

    np.testing.assert_allclose(
        np.sort_complex(actual[np.isfinite(actual)]),
        np.sort_complex(expected[np.isfinite(expected)]),
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.skipif(not triton_available(), reason="requires Triton and CUDA")
def test_triton_generalized_eigvals_darwin_fixture_matches_scipy():
    from qz_triton.generalized import generalized_eigvals_homogeneous_gpu

    case_dir = "qz_lab/cases/darwin_theta30_permuted"
    a = np.load(f"{case_dir}/A.npy")
    b = np.load(f"{case_dir}/B.npy")
    ilo, ihi = np.loadtxt(f"{case_dir}/active_block.txt", dtype=int)
    homogeneous = scipy_eig(a, b, left=False, right=False, homogeneous_eigvals=True)
    expected_alpha = homogeneous[0]
    expected_beta = homogeneous[1]

    alpha, beta = generalized_eigvals_homogeneous_gpu(a, b, ilo=int(ilo), ihi=int(ihi))

    assert np.count_nonzero(np.abs(beta) <= 1e-12) == np.count_nonzero(
        np.abs(expected_beta) <= 1e-12
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        actual = alpha / beta
        expected = expected_alpha / expected_beta
    finite = np.isfinite(actual) & np.isfinite(expected)
    np.testing.assert_allclose(
        np.sort_complex(actual[finite]),
        np.sort_complex(expected[finite]),
        rtol=1e-7,
        atol=1e-4,
    )
