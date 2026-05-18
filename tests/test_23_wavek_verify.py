"""Forward-backward consistency verification for WaveK typed plasma paths."""

import numpy as np
import pytest
from conftest import derived_setup_from_config

pytestmark = pytest.mark.backend("jax")


@pytest.fixture
def es1d_setup():
    _config, plasma, _wn, kn = derived_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return plasma, kn


def test_verify_root_forward(es1d_setup):
    """Forward k -> omega, then verify omega is an eigenvalue at the same k."""
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.verify import verify_root

    plasma, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    matrix = make_dense_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    w_growing = tracked_eigval(matrix, "growing")
    omega = complex(float(w_growing.real), float(w_growing.imag))

    result = verify_root(kz, kx, omega, plasma, J=8, N_default=1)

    assert result["verified"]
    assert result["residual"] < 1e-8


@pytest.mark.slow
def test_verify_grid_covers_root(es1d_setup):
    """Verify the log-polar grid has at least one point near the exact root."""
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.verify import verify_grid_coverage

    plasma, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    matrix = make_dense_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    w_growing = tracked_eigval(matrix, "growing")
    omega = complex(float(w_growing.real), float(w_growing.imag))

    result = verify_grid_coverage(
        omega,
        kz,
        kx,
        plasma,
        n_k=6,
        n_theta=6,
        J=8,
        N_default=1,
        tolerance=500.0,
    )

    assert result["dist_to_nearest_grid_point"] < kz * 10.0
    assert np.isfinite(result["best_residual"])
    assert result["best_residual"] < 5000.0


def test_verify_classifier_consistency(es1d_setup):
    """Classifier returns a non-unknown branch at nearby k values."""
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.classify import classify, extract_polarization

    plasma, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    matrix = make_dense_em3d_matrix(kx, kz, plasma, J=8, N_default=1)
    w_growing = tracked_eigval(matrix, "growing")
    omega = complex(float(w_growing.real), float(w_growing.imag))

    pol = extract_polarization(kx, kz, omega, plasma, J=8, N_default=1)
    branch = classify(pol)

    assert branch != "unknown"

    kz2 = kz * 1.1
    matrix2 = make_dense_em3d_matrix(kx, kz2, plasma, J=8, N_default=1)
    w_growing2 = tracked_eigval(matrix2, "growing")
    omega2 = complex(float(w_growing2.real), float(w_growing2.imag))
    pol2 = extract_polarization(kx, kz2, omega2, plasma, J=8, N_default=1)
    branch2 = classify(pol2)

    assert branch2 != "unknown"
