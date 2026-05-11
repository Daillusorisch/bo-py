"""Precise eigenvalue gradient test via implicit function theorem.

The custom_jvp returns the directional derivative dλ = ∇λ · dM.
For finite difference comparison: dλ_jvp should equal λ(M+dM) - λ(M),
not [λ(M+dM) - λ(M)] / ε.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from bo.config import constants as consts
from bo.config.constants import reset_to_si
from bo.config.io import load_config
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species


@pytest.fixture
def setup():
    reset_to_si()
    sim = load_config("examples/es1d_beam/parameters.toml")
    sd = compute_species(sim.species, sim.B0, sim.munit)
    a = np.array([sp["alphas"] for sp in sd])
    D = np.array([sp["Deltas"] for sp in sd])
    T = np.array([sp["Tps_SI"] for sp in sd])
    m = np.array([sp["ms_SI"] for sp in sd])
    v = np.array([sp["vdsr_SI"] for sp in sd])
    w = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(a, D, T, m, v, w, consts.KB)
    z = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = z[np.newaxis, :] / lc["Tpsab"]
    lds = np.array([sp["lambdaD"] for sp in sd])
    kn = np.sqrt(np.sum(1.0 / lds**2))
    return sd, lc, kn


def test_jvp_matches_fd_identity(setup):
    """JVP for dM=I must give dλ=1 (identity shifts all eigenvalues by 1).

    This is the canonical test of the implicit function theorem JVP.
    Since dM=I perturbs all eigenvalues by exactly 1, the directional
    derivative ∇λ·dM = 1 for every eigenvalue. This must hold to
    machine precision.
    """
    sd, lc, kn = setup
    from bo.solvers.em3d_jax import diffable_eigvals_dense, make_dense_M_jax

    M = make_dense_M_jax(1e-30, 0.01 * kn, sd, lc, J=8, N_default=1)
    w = diffable_eigvals_dense(M)
    idx = int(jnp.argmax(w.imag))

    dM_I = jnp.eye(M.shape[0], dtype=jnp.complex128)
    primals, tangents = jax.jvp(
        lambda Mm: diffable_eigvals_dense(Mm).real[idx],
        (M,), (dM_I,)
    )
    dw_jvp = float(tangents)

    # FD: eigenvalues sorted consistently, so same-index tracking works
    w_pert = diffable_eigvals_dense(M + dM_I)
    dw_fd = float(w_pert.real[idx] - w.real[idx])

    # Both should equal 1.0 (identity shifts every eigenvalue by 1)
    assert abs(dw_jvp - 1.0) < 1e-8, f"JVP={dw_jvp:.6f}, expected 1.0 (identity perturbation)"
    assert abs(dw_fd - 1.0) < 1e-8, f"FD={dw_fd:.6f}, expected 1.0 (identity perturbation)"

    rel_err = abs(dw_jvp - dw_fd)
    print(f"Identity JVP: JVP={dw_jvp:.6f}, FD={dw_fd:.6f}, |diff|={rel_err:.2e}")
    assert rel_err < 1e-8, f"JVP-FD mismatch: |diff|={rel_err:.4f}"


def test_bessel_gradient_jax():
    """JAX Bessel I_n gradient must match analytical I_n'."""
    from bo.solvers.jax_bessel import bessel_i_jax
    from scipy.special import iv

    for n in [0, 1, 2, 3]:
        for x in [0.1, 0.5, 1.0, 2.0]:
            grad_fn = jax.grad(lambda xv: bessel_i_jax(n, xv))
            g_jax = float(grad_fn(jnp.array(x)))
            g_expected = (iv(n - 1, x) + iv(n + 1, x)) / 2.0
            err = abs(g_jax - g_expected) / max(abs(g_expected), 1e-30)
            assert err < 1e-8, f"I_{n}'({x}): JAX={g_jax:.6e}, exp={g_expected:.6e}"

