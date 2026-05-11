"""Unit tests for extracted ES3D mathematical formula blocks."""

from __future__ import annotations

import numpy as np
from bo.solvers.es3d import _compute_An
from bo.solvers.es3d_math import (
    es3d_magnetized_response,
    es3d_unmagnetized_response,
)


def test_es3d_unmagnetized_response_matches_legacy_formula():
    """The extracted ES3D unmagnetized scalar response preserves legacy math."""
    value = es3d_unmagnetized_response(
        branch_weight=0.7,
        plasma_frequency_squared=1.9,
        pole_weight=-0.23 + 0.41j,
        pole=0.31 - 0.52j,
        projected_thermal_speed=0.83,
    )
    legacy = 2.0 * 0.7 * 1.9 * (-0.23 + 0.41j) * (0.31 - 0.52j) / 0.83

    np.testing.assert_allclose(value, legacy, rtol=0.0, atol=1e-14)


def test_es3d_magnetized_response_matches_legacy_formula():
    """The extracted ES3D magnetized scalar response preserves legacy math."""
    An = _compute_An(n=2, asab_val=0.42, bs_val=0.0, As_val=1.6, ring_beam=False)
    value = es3d_magnetized_response(
        branch_weight=0.4,
        plasma_frequency_squared=2.3,
        pole_weight=0.19 - 0.37j,
        harmonic_coefficient=An,
        kz=0.21,
        vt_parallel=0.74,
        pole=-0.18 + 0.63j,
        n=2,
        gyrofrequency=-0.45,
        vt_perp=1.13,
        k_squared=0.29,
    )
    legacy = (
        0.4
        * 2.3
        * (0.19 - 0.37j)
        * (An * 0.21 / 0.74 * (-0.18 + 0.63j) + An * 2 * -0.45 / (1.13**2))
        / 0.29
    )

    np.testing.assert_allclose(value, legacy, rtol=0.0, atol=1e-14)


def test_es3d_compute_an_uses_shared_harmonic_coefficients():
    """ES3D A_n should match the shared EM3D harmonic coefficient provider."""
    from bo.solvers.em3d_math import bessel_harmonic_coefficients

    legacy = _compute_An(n=1, asab_val=0.33, bs_val=0.0, As_val=1.4, ring_beam=False)
    shared = bessel_harmonic_coefficients(n=1, as_value=0.33, normalization=1.4).An

    np.testing.assert_allclose(legacy, shared, rtol=0.0, atol=1e-14)
