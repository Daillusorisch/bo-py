"""JAX formula adapters for EM3D backend assembly."""

from __future__ import annotations

import jax.numpy as jnp

from bo.backends.jax_special import modified_bessel_i
from bo.solvers.em3d import integral_harmonic_coefficients


def an_bn_cn(n, as2, normalization, as_value):
    """Compute Bessel harmonic coefficients with JAX differentiable arithmetic."""
    x = jnp.maximum(as2, 1e-300)
    gamma_n = modified_bessel_i(n, x) * jnp.exp(-jnp.abs(x))
    gamma_p1 = modified_bessel_i(n + 1, x) * jnp.exp(-jnp.abs(x))
    gamma_m1 = modified_bessel_i(n - 1, x) * jnp.exp(-jnp.abs(x))
    gamma_prime = (gamma_p1 + gamma_m1 - 2.0 * gamma_n) / 2.0

    scale = 4.0 / normalization
    coefficient_a = scale * gamma_n / 2.0
    coefficient_b = scale * gamma_prime * as_value / 4.0
    coefficient_c = scale * (gamma_n * n**2 / x / 4.0 - gamma_prime * x / 2.0)
    return coefficient_a, coefficient_b, coefficient_c


def integral_harmonic_coefficients_as_jax(n, as_value, ring_center, normalization):
    """Return ring-beam integral coefficients as JAX constants."""
    coeffs = integral_harmonic_coefficients(
        n,
        float(as_value),
        float(ring_center),
        float(normalization),
    )
    return tuple(jnp.asarray(value, dtype=jnp.float64) for value in coeffs.as_tuple())
