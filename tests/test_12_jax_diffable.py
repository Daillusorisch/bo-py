"""Test JAX differentiability: gradients of eigenvalues w.r.t. parameters."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from bo.config.io import load_config
from bo.config.constants import reset_to_si
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.config import constants as consts


@pytest.fixture
def es1d_setup():
    reset_to_si()
    sim = load_config("examples/es1d_beam/parameters.toml")
    sd = compute_species(sim.species, sim.B0, sim.munit)
    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    wps_all = np.array([sp["wps"] for sp in sd])
    wn = np.sqrt(np.sum(wps_all**2))
    lds = np.array([sp["lambdaD"] for sp in sd])
    kn = np.sqrt(np.sum(1.0 / lds**2))
    return sd, lc, kn


def test_jax_bessel_diffable():
    """JAX Bessel I_n must be differentiable with correct gradient."""
    from bo.solvers.jax_bessel import bessel_i_jax

    grad_f = jax.grad(lambda x: bessel_i_jax(0, x**2))
    for xv in [0.1, 0.5, 1.0]:
        g = float(grad_f(jnp.array(xv)))
        from scipy.special import iv
        expected = 2.0 * xv * iv(1, xv**2)
        assert abs(g - expected) < 1e-4, (
            f"I_0(x²)' at x={xv}: grad={g:.6e}, expected={expected:.6e}"
        )


def test_dense_matrix_builds(es1d_setup):
    """Dense JAX matrix builder must produce a valid JAX array."""
    sd, lc, kn = es1d_setup
    from bo.solvers.em3d_jax import make_dense_M_jax

    M = make_dense_M_jax(1e-30, 0.01 * kn, sd, lc, J=8, N_default=1)
    assert isinstance(M, jax.Array)
    assert M.shape[0] > 0

    # Verify it matches the scipy sparse version
    from bo.solvers.em3d import build_em3d_matrix
    M_sp, _ = build_em3d_matrix(1e-30, 0.01 * kn, sd, lc, J=8, N_default=1)
    diff = np.max(np.abs(np.array(M) - M_sp.toarray()))
    assert diff < 5e-4, f"Dense vs sparse matrix diff: {diff:.2e}"


def test_eigval_gradient_custom_jvp(es1d_setup):
    """Custom JVP eigenvalue gradient must match finite differences."""
    sd, lc, kn = es1d_setup
    from bo.solvers.em3d_jax import make_dense_M_jax, diffable_eigvals_dense

    M = make_dense_M_jax(1e-30, 0.01 * kn, sd, lc, J=8, N_default=1)

    # Forward pass
    w = diffable_eigvals_dense(M)

    # Pick a mode (e.g., one with largest real part)
    idx = int(jnp.argmax(jnp.abs(w.real)))

    # Gradient w.r.t. M diagonal element via custom_jvp
    def get_real(M_in):
        return diffable_eigvals_dense(M_in).real[idx]

    grad_jvp = jax.grad(get_real)(M)

    # Finite difference check
    eps = 1e-5
    M_pert = M.at[0, 0].add(eps)
    w_pert = diffable_eigvals_dense(M_pert)
    dw_fd = (w_pert.real[idx] - w.real[idx]) / eps

    dw_jvp = grad_jvp[0, 0]
    rel_diff = abs(float(dw_jvp.real) - float(dw_fd.real))
    denom = max(abs(float(dw_jvp.real)), abs(float(dw_fd.real)), 1e-30)

    print(f"d(Re ω)/dM[0,0]: JVP={float(dw_jvp.real):.6e}, FD={float(dw_fd.real):.6e}")
    assert rel_diff / denom < 0.3, (
        f"Gradient mismatch: JVP={float(dw_jvp.real):.6e}, FD={float(dw_fd.real):.6e}"
    )
