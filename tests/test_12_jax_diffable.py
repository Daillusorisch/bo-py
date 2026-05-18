"""Precise eigenvalue gradient test via implicit function theorem."""

import pytest
from conftest import plasma_setup_from_config

pytestmark = pytest.mark.backend("jax")


@pytest.fixture
def setup():
    _config, plasma, _wn, kn = plasma_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return plasma, kn


def test_jvp_matches_fd_identity(setup):
    """JVP for dM=I must give dlambda=1."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    plasma, kn = setup
    from bo.backends.jax import diffable_eigvals_dense, make_dense_em3d_matrix

    matrix = make_dense_em3d_matrix(1e-30, 0.01 * kn, plasma, J=8, N_default=1)
    omega = diffable_eigvals_dense(matrix)
    idx = int(jnp.argmax(omega.imag))

    identity = jnp.eye(matrix.shape[0], dtype=jnp.complex128)
    _primals, tangents = jax.jvp(
        lambda candidate: diffable_eigvals_dense(candidate).real[idx],
        (matrix,),
        (identity,),
    )
    dw_jvp = float(tangents)

    omega_perturbed = diffable_eigvals_dense(matrix + identity)
    dw_fd = float(omega_perturbed.real[idx] - omega.real[idx])

    assert abs(dw_jvp - 1.0) < 1e-8
    assert abs(dw_fd - 1.0) < 1e-8
    assert abs(dw_jvp - dw_fd) < 1e-8


def test_diffable_eigvals_forward_stays_on_jax_device(setup):
    """Forward eigenvalue computation should not force SciPy/NumPy CPU conversion."""
    import jax

    jax.config.update("jax_enable_x64", True)
    plasma, kn = setup
    from bo.backends.jax import diffable_eigvals_dense, make_dense_em3d_matrix

    matrix = make_dense_em3d_matrix(1e-30, 0.01 * kn, plasma, J=8, N_default=1)
    omega = diffable_eigvals_dense(matrix)
    omega.block_until_ready()

    assert omega.devices() == matrix.devices()


def test_bessel_gradient_jax():
    """JAX Bessel I_n gradient must match analytical I_n'."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from bo.backends.jax_special import modified_bessel_i
    from scipy.special import iv

    for n in [0, 1, 2, 3]:
        for x in [0.1, 0.5, 1.0, 2.0]:
            grad_fn = jax.grad(lambda xv: modified_bessel_i(n, xv))
            g_jax = float(grad_fn(jnp.array(x)))
            g_expected = (iv(n - 1, x) + iv(n + 1, x)) / 2.0
            err = abs(g_jax - g_expected) / max(abs(g_expected), 1e-30)
            assert err < 1e-8, f"I_{n}'({x}): JAX={g_jax:.6e}, exp={g_expected:.6e}"
