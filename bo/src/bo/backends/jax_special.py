"""JAX special functions missing from the active jax.scipy surface."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln


def modified_bessel_i(n: int, x: jax.Array) -> jax.Array:
    """Evaluate the modified Bessel function I_n(x) with JAX autodiff support.

    Role:
        Supplies arbitrary integer-order I_n for EM3D harmonic coefficients.
        The active JAX version exposes i0e/i1e but not general iv/ive.

    Formula:
        Uses the power series

            I_n(x) = sum_m (x/2)^(2m+n) / (m! Gamma(m+n+1)).

        The implementation starts from m=0 and uses the recurrence

            term_m = term_(m-1) * (x/2)^2 / (m * (n + m)).

    Units:
        ``x`` is dimensionless.

    Branch assumptions:
        Designed for the small integer harmonic orders used by BO J-pole EM3D
        assembly. The fixed 30-term loop matches the existing accuracy tests.
    """
    n_abs = abs(n)
    x_half = x / 2.0
    x_half_sq = x_half**2

    log_n_fact = gammaln(n_abs + 1.0)
    log_term_0 = n_abs * jnp.log(jnp.maximum(x_half, 1e-300)) - log_n_fact
    term = jnp.exp(log_term_0)
    value = term

    def body(k, state):
        term, value = state
        k_f = k.astype(x.dtype)
        term = term * x_half_sq / (k_f * (n_abs + k_f))
        value = value + term
        return term, value

    _, value = jax.lax.fori_loop(1, 30, body, (term, value))
    return value
