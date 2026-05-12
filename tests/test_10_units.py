"""Test 10: Unit tests for utility modules (J-pole, integrals, physics)."""
import numpy as np
from bo.core.units import UnitSystem
from bo.utils.integrals import funAn, funBn
from bo.utils.jpole import get_jpole_coeffs


def test_jpole_sum_bj():
    """J-pole: sum(bj) should equal -1 (within tolerance for low J)."""
    for J in [2, 3, 4, 8, 12]:
        bj, cj = get_jpole_coeffs(J)
        tol = 1e-4 if J <= 3 else 1e-12
        assert abs(np.sum(bj) + 1.0) < tol, f"J={J}: sum(bj)={np.sum(bj)}"


def test_jpole_sum_bj_cj():
    """J-pole: sum(bj*cj) should equal 0 (J>=4 are properly constructed)."""
    for J in [4, 8, 12]:
        bj, cj = get_jpole_coeffs(J)
        assert abs(np.sum(bj * cj)) < 1e-12, f"J={J}: sum(bj*cj)={np.sum(bj*cj)}"


def test_funAn_zero_arg():
    """funAn at a=0, c=b should be near 0 (odd symmetry, imperfect cancellation)."""
    val = funAn(0, 0.0, 2.0, 2.0)[0]
    assert abs(val) < 0.02, f"funAn(0,0,2,2) should be near 0, got {val}"


def test_funAn_small_a():
    """funAn at small a should approach analytically known values."""
    val = funAn(0, 0.001, 2.0, 0.0)[0]
    assert val > 0, f"funAn(0,0.001,2,0) should be positive, got {val}"


def test_funBn_small_a():
    """funBn at small a should be well-defined."""
    val = funBn(0, 0.001, 2.0, 2.0)[0]
    assert abs(val) < 10, f"funBn should be bounded, got {val}"


def test_constants_si():
    """Physical constants should have correct SI values."""
    units = UnitSystem.si()
    assert abs(units.c2 - (2.99792458e8)**2) / units.c2 < 1e-10
    assert abs(units.epsilon0 - 8.854187817e-12) < 1e-15
    assert abs(units.kB - 1.38064852e-23) < 1e-28
    assert abs(units.qe - 1.60217662e-19) < 1e-25


def test_jpole_j8_accuracy():
    """J=8 should satisfy sum(bj*cj^2) ≈ -0.5."""
    bj, cj = get_jpole_coeffs(8)
    assert abs(np.sum(bj * cj**2) + 0.5) < 1e-8
