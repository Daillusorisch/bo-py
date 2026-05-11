"""Gradient tests using eigenvalue tracking (stop_gradient for index selection)."""
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from bo.config.constants import reset_to_si
from conftest import derived_setup_from_config


@pytest.fixture
def setup_es1d():
    reset_to_si()
    _, sd, lc, _, kn = derived_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return sd, lc, kn


def test_gradient_wps_growing_mode(setup_es1d):
    """Gradient of growing mode's growth rate w.r.t. wps (plasma freq).

    Uses tracked_eigval with mode='growing' which selects by largest Im.
    The growing beam mode is well-separated from damped modes, making
    index-based tracking reliable for small parameter perturbations.
    """
    sd, lc, kn = setup_es1d
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval

    wps0_nom = float(sd[0]["wps"])

    def f(wps_val):
        sd_mod = [dict(s) for s in sd]
        sd_mod[0]["wps"] = wps_val
        sd_mod[1]["wps"] = float(sd[1]["wps"])
        kx = 1e-30
        kz = 0.01 * kn
        M = make_dense_M_jax(kx, kz, sd_mod, lc, J=8, N_default=1)
        return tracked_eigval(M, "growing").imag

    grad_jvp = float(jax.grad(f)(jnp.array(wps0_nom)))

    eps = wps0_nom * 1e-4
    fp = f(jnp.array(wps0_nom + eps))
    fm = f(jnp.array(wps0_nom - eps))
    fd = float((fp - fm) / (2.0 * eps))

    rel = abs(grad_jvp - fd) / max(abs(grad_jvp), abs(fd), 1e-30)
    print(f"d(Im ω_growing)/d(wps0): JVP={grad_jvp:.6e}, FD={fd:.6e}, rel_err={rel:.4f}")
    assert rel < 0.02, f"Gradient mismatch: rel={rel:.4f}"


def test_gradient_vtz_real_mode(setup_es1d):
    """Gradient of the growing mode's growth rate w.r.t. thermal velocity."""
    sd, lc, kn = setup_es1d
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval

    vtz0_nom = float(sd[0]["vtzs"])
    wps0_orig = float(sd[0]["wps"])

    def f(vtz_val):
        sd_mod = [dict(s) for s in sd]
        sd_mod[0]["vtzs"] = vtz_val
        sd_mod[0]["wps"] = wps0_orig
        sd_mod[1]["vtzs"] = float(sd[1]["vtzs"])
        sd_mod[1]["wps"] = float(sd[1]["wps"])
        kx = 1e-30
        kz = 0.01 * kn
        M = make_dense_M_jax(kx, kz, sd_mod, lc, J=8, N_default=1)
        return tracked_eigval(M, "growing").imag

    grad_jvp = float(jax.grad(f)(jnp.array(vtz0_nom)))

    eps = vtz0_nom * 1e-4
    fp = f(jnp.array(vtz0_nom + eps))
    fm = f(jnp.array(vtz0_nom - eps))
    fd = float((fp - fm) / (2.0 * eps))

    rel = abs(grad_jvp - fd) / max(abs(grad_jvp), abs(fd), 1e-30)
    print(f"d(Im ω_growing)/d(vtz0): JVP={grad_jvp:.6e}, FD={fd:.6e}, rel_err={rel:.4f}")
    assert rel < 0.05, f"Gradient mismatch: rel={rel:.4f}"
