"""
Numerical integrals for ring beam distribution functions: funAn, funBn, funCn.

These evaluate v_perp integrals involving Bessel functions, needed when ring beam
drift velocity vdr ≠ 0. Uses scipy.integrate.quad for adaptive quadrature.

Reference: modules/funAn.m, funBn.m, funCn.m
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import jv as besselj


def funAn(n: int, a: float | np.ndarray, b: float, c: float) -> np.ndarray:
    """Compute the A_n integral for ring beam distribution.

    A_n = ∫_0^∞ J_n(a·y)² · exp(-(y-b)²) · (y-c) dy

    Args:
        n: Bessel function order.
        a: Argument scaling array, shape (na,).
        b: Ring beam center offset.
        c: Weighting coefficient for y-c factor.

    Returns:
        Array of integral values, same shape as a.
    """
    a_arr = np.atleast_1d(np.asarray(a, dtype=float))
    result = np.zeros_like(a_arr)
    ym = 5.0
    ymin = max(0.0, b - ym)
    ymax = ym + b
    for ia in range(len(a_arr)):
        ai = a_arr[ia]

        def integrand(y):
            return besselj(n, ai * y) ** 2 * np.exp(-((y - b) ** 2)) * (y - c)

        val, _ = quad(integrand, ymin, ymax)
        result[ia] = val
    return result


def funBn(n: int, a: float | np.ndarray, b: float, c: float) -> np.ndarray:
    """Compute the B_n integral for ring beam distribution.

    B_n = 0.5 ∫ J_n(a·y)·(J_{n-1}(a·y) - J_{n+1}(a·y)) · exp(-(y-b)²) · y · (y-c) dy

    Args:
        n: Bessel function order.
        a: Argument scaling array.
        b: Ring beam center offset.
        c: Weighting coefficient.

    Returns:
        Array of integral values.
    """
    a_arr = np.atleast_1d(np.asarray(a, dtype=float))
    result = np.zeros_like(a_arr)
    ym = 5.0
    ymin = max(0.0, b - ym)
    ymax = ym + b
    for ia in range(len(a_arr)):
        ai = a_arr[ia]

        def integrand(y):
            return (
                0.5
                * besselj(n, ai * y)
                * (besselj(n - 1, ai * y) - besselj(n + 1, ai * y))
                * np.exp(-((y - b) ** 2))
                * y
                * (y - c)
            )

        val, _ = quad(integrand, ymin, ymax)
        result[ia] = val
    return result


def funCn(n: int, a: float | np.ndarray, b: float, c: float) -> np.ndarray:
    """Compute the C_n integral for ring beam distribution.

    C_n = 0.25 ∫ (J_{n-1}(a·y) - J_{n+1}(a·y))² · exp(-(y-b)²) · y² · (y-c) dy

    Args:
        n: Bessel function order.
        a: Argument scaling array.
        b: Ring beam center offset.
        c: Weighting coefficient.

    Returns:
        Array of integral values.
    """
    a_arr = np.atleast_1d(np.asarray(a, dtype=float))
    result = np.zeros_like(a_arr)
    ym = 5.0
    ymin = max(0.0, b - ym)
    ymax = ym + b
    for ia in range(len(a_arr)):
        ai = a_arr[ia]

        def integrand(y):
            return (
                0.25
                * (besselj(n - 1, ai * y) - besselj(n + 1, ai * y)) ** 2
                * np.exp(-((y - b) ** 2))
                * y**2
                * (y - c)
            )

        val, _ = quad(integrand, ymin, ymax)
        result[ia] = val
    return result
