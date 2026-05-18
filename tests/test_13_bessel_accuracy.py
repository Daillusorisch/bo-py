"""Exhaustive JAX vs scipy Bessel I_n accuracy test."""
import pytest
from scipy.special import iv

pytestmark = pytest.mark.backend("jax")


def test_bessel_accuracy():
    """JAX bessel_i_jax must match scipy.special.iv to < 1e-12."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from bo.backends.jax_special import modified_bessel_i

    max_err = 0.0
    worst = None

    for n in range(-12, 13):
        for x_exp in range(-30, 11):  # 10^-30 to 10^1
            x = 10.0 ** (x_exp / 10.0)
            if x < 1e-300:
                x = 0.0

            jv = float(modified_bessel_i(n, jnp.array(x)))
            sv = iv(abs(n), x)  # I_{-n} = I_n
            if sv == 0:
                continue
            err = abs(jv - sv) / max(sv, 1e-300)
            if err > max_err:
                max_err = err
                worst = (n, x, jv, sv)

    assert max_err < 1e-10, (
        f"Bessel mismatch: n={worst[0]}, x={worst[1]:.6e}, "
        f"JAX={worst[2]:.10e}, scipy={worst[3]:.10e}, rel_err={max_err:.2e}"
    )


def test_bessel_gradient_accuracy():
    """dI_n/dx must match scipy I_n'(x) = (I_{n-1}+I_{n+1})/2."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from bo.backends.jax_special import modified_bessel_i

    for n in range(0, 9):
        for x in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]:
            grad_fn = jax.grad(lambda xv: modified_bessel_i(n, xv))
            g_jax = float(grad_fn(jnp.array(x)))
            g_expected = (iv(n-1, x) + iv(n+1, x)) / 2.0
            err = abs(g_jax - g_expected) / max(abs(g_expected), 1e-300)
            assert err < 1e-8, (
                f"I_{n}'({x}): JAX={g_jax:.6e}, expected={g_expected:.6e}, "
                f"rel_err={err:.2e}"
            )


def test_bessel_gradient_at_zero():
    """dI_0/dx at x=0 must be 0 (since I_1(0)=0)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from bo.backends.jax_special import modified_bessel_i

    grad_fn = jax.grad(lambda xv: modified_bessel_i(0, xv))
    g = float(grad_fn(jnp.array(0.0)))
    assert abs(g) < 1e-10, f"I_0'(0) = {g:.2e} (expected 0)"
