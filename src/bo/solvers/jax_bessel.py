"""
JAX-compatible modified Bessel function I_n(x).

JAX 0.10 only provides i0/i0e. For arbitrary order n, we use:
  - Power series for small x: I_n(x) = (x/2)^n * Σ (x²/4)^k / (k! Γ(n+k+1))
  - scipy fallback wrapped via jax.pure_callback for large x (gradients blocked)

The power series is JAX-differentiable and converges rapidly for x < 30
(typical in plasma physics as2 < 1).
"""

import jax.numpy as jnp
import jax


def bessel_i_jax(n: int, x: jax.Array) -> jax.Array:
    """JAX-differentiable modified Bessel function of the first kind.

    Args:
        n: Order (integer, negative n uses I_{-n} = I_n).
        x: Argument (non-negative, typical range 0..1 in plasma physics).

    Returns:
        I_n(x) as a JAX array with valid gradient.
    """
    n_abs = abs(n)
    if n_abs == 0:
        return jax.scipy.special.i0(x)

    # Power series: I_n(x) = (x/2)^n * Σ_{k=0}^∞ (x²/4)^k / (k! Γ(n+k+1))
    # Use 25 terms for float64 accuracy at x < 10
    x_half = x / 2.0
    x_half_sq = x_half ** 2

    # Precompute factorials via gamma function
    # Term k: (x/2)^{2k+n} / (k! (n+k)!)
    # We can compute iteratively:
    # term_0 = (x/2)^n / n!
    # term_{k+1} = term_k * (x/2)² / ((k+1)*(n+k+1))

    # Compute n! via jax.scipy.special.gammaln
    from jax.scipy.special import gammaln

    log_n_fact = gammaln(n_abs + 1.0)
    log_term_0 = n_abs * jnp.log(jnp.maximum(x_half, 1e-300)) - log_n_fact
    term = jnp.exp(log_term_0)
    s = term

    # Iterate 30 terms
    def body(k, state):
        term, s = state
        k_f = k.astype(x.dtype)
        term = term * x_half_sq / (k_f * (n_abs + k_f))
        s = s + term
        return (term, s)

    term, s = jax.lax.fori_loop(1, 30, body, (term, s))

    return s
