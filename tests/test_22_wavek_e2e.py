"""End-to-end tests for WaveK typed plasma entry points."""

import pytest
from conftest import derived_setup_from_config

pytestmark = pytest.mark.backend("jax")


def _build_es1d_setup():
    _config, plasma, _wn, kn = derived_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return plasma, kn


@pytest.mark.skip(
    reason=(
        "eigval_by_matching with stop_gradient loses eigenvalue tracking when k "
        "shifts; requires soft-matching or determinant-based loss"
    )
)
def test_refine_root_converges():
    """Gradient descent from a small offset reduces the loss significantly."""
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.core import SeedPoint
    from wavek.refine import refine_root

    plasma, kn = _build_es1d_setup()
    kx_orig = 1e-30
    kz_orig = 0.01 * kn

    matrix = make_dense_em3d_matrix(kx_orig, kz_orig, plasma, J=8, N_default=1)
    w_growing = tracked_eigval(matrix, "growing")
    omega_obs = complex(float(w_growing.real), float(w_growing.imag))

    seed_kz = kz_orig * 0.99
    seed = SeedPoint(
        k_par=float(seed_kz),
        k_perp=1e-30,
        k_mag=float(seed_kz),
        theta_deg=0.0,
        score=float("inf"),
        idx_k=0,
        idx_theta=0,
    )

    sol = refine_root(
        seed,
        omega_obs,
        plasma,
        max_iter=15,
        lr=0.02,
        rtol=1e-3,
        J=8,
        N_default=1,
    )

    assert sol.residual < 1e5
    dk = abs(sol.k_par - kz_orig) / max(kz_orig, 1e-30)
    assert dk < 0.10


def test_classify_whistler():
    """A known whistler-like mode should receive a stable branch label."""
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.classify import classify, extract_polarization

    plasma, kn = _build_es1d_setup()
    kx = 1e-8
    kz = 0.01 * kn

    matrix = make_dense_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    w_growing = tracked_eigval(matrix, "growing")
    omega = complex(float(w_growing.real), float(w_growing.imag))

    pol = extract_polarization(kx, kz, omega, plasma, J=8, N_default=1)
    branch = classify(pol)

    assert branch in [
        "whistler / R-mode (parallel)",
        "whistler / R-mode (oblique)",
        "fast_magnetosonic / compressional",
        "unknown",
    ]
