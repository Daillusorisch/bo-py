"""Gradient tests using eigenvalue tracking."""

from dataclasses import replace

import pytest
from conftest import plasma_setup_from_config

pytestmark = pytest.mark.backend("jax")


@pytest.fixture
def setup_es1d():
    _config, plasma, _wn, kn = plasma_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return plasma, kn


def _replace_solver_species(plasma, index: int, **changes):
    species = list(plasma.solver_species)
    species[index] = replace(species[index], **changes)
    return replace(plasma, solver_species=tuple(species))


def test_gradient_wps_growing_mode(setup_es1d):
    """Gradient of growing mode's growth rate w.r.t. plasma frequency."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    plasma, kn = setup_es1d
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval

    wps0_nom = float(plasma.solver_species[0].plasma_frequency)

    def f(wps_val):
        candidate = _replace_solver_species(
            plasma,
            0,
            plasma_frequency=wps_val,
        )
        matrix = make_dense_em3d_matrix(1e-30, 0.01 * kn, candidate, J=8, N_default=1)
        return tracked_eigval(matrix, "growing").imag

    grad_jvp = float(jax.grad(f)(jnp.array(wps0_nom)))

    eps = wps0_nom * 1e-4
    fp = f(jnp.array(wps0_nom + eps))
    fm = f(jnp.array(wps0_nom - eps))
    fd = float((fp - fm) / (2.0 * eps))

    rel = abs(grad_jvp - fd) / max(abs(grad_jvp), abs(fd), 1e-30)
    assert rel < 0.02, f"Gradient mismatch: rel={rel:.4f}"


def test_gradient_vtz_real_mode(setup_es1d):
    """Gradient of the growing mode's growth rate w.r.t. thermal velocity."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    plasma, kn = setup_es1d
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval

    vtz0_nom = float(plasma.solver_species[0].thermal_parallel)

    def f(vtz_val):
        candidate = _replace_solver_species(
            plasma,
            0,
            thermal_parallel=vtz_val,
        )
        matrix = make_dense_em3d_matrix(1e-30, 0.01 * kn, candidate, J=8, N_default=1)
        return tracked_eigval(matrix, "growing").imag

    grad_jvp = float(jax.grad(f)(jnp.array(vtz0_nom)))

    eps = vtz0_nom * 1e-4
    fp = f(jnp.array(vtz0_nom + eps))
    fm = f(jnp.array(vtz0_nom - eps))
    fd = float((fp - fm) / (2.0 * eps))

    rel = abs(grad_jvp - fd) / max(abs(grad_jvp), abs(fd), 1e-30)
    assert rel < 0.05, f"Gradient mismatch: rel={rel:.4f}"
