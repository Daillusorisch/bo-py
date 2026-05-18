"""qz-triton package smoke and reference tests."""

from __future__ import annotations

import numpy as np
import pytest
from qz_triton.givens import lapack_lartg
from qz_triton.reference import (
    apply_col_rotation,
    apply_row_rotation,
    generalized_hessenberg_active,
)
from qz_triton.runtime import triton_available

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
