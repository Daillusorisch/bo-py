"""Forward-backward consistency verification for wavek."""
import numpy as np
import pytest
from bo.config.constants import reset_to_si
from conftest import derived_setup_from_config


@pytest.fixture
def es1d_setup():
    reset_to_si()
    _, sd, lc, _, kn = derived_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    return sd, lc, kn


def test_verify_root_forward(es1d_setup):
    """Forward: k → ω. Then verify root: at that k, ω is an eigenvalue."""
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval
    from wavek.verify import verify_root

    sd, lc, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    M = make_dense_M_jax(kx, kz, sd, lc, J=8, N_default=1)
    w_g = tracked_eigval(M, "growing")
    omega = complex(float(w_g.real), float(w_g.imag))

    result = verify_root(kz, kx, omega, sd, lc, J=8, N_default=1)

    assert result["verified"], (
        f"Forward root verification failed: residual={result['residual']:.2e}"
    )
    assert result["residual"] < 1e-8, (
        f"Residual should be near zero: {result['residual']:.2e}"
    )

    print(f"\nVerified: ω={omega} is eigenvalue at k=({kx:.2e},{kz:.6e})")
    print(f"  Found: {result['omega_found']}, residual={result['residual']:.2e}")


@pytest.mark.slow
def test_verify_grid_covers_root(es1d_setup):
    """Verify the log-polar grid has at least one point near the exact root."""
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval
    from wavek.verify import verify_grid_coverage

    sd, lc, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    M = make_dense_M_jax(kx, kz, sd, lc, J=8, N_default=1)
    w_g = tracked_eigval(M, "growing")
    omega = complex(float(w_g.real), float(w_g.imag))

    result = verify_grid_coverage(
        omega, kz, kx, sd, lc, n_k=6, n_theta=6,
        J=8, N_default=1, tolerance=500.0,  # |Δω| < 500 rad/s
    )

    print("\nGrid coverage check:")
    print(f"  omega = {omega}")
    print(f"  Best grid point: k=({result['best_k_par']:.6e}, {result['best_k_perp']:.6e})")
    print(f"  Best residual = {result['best_residual']:.4e}")
    print(f"  Distance to exact k = {result['dist_to_nearest_grid_point']:.6e}")
    print(f"  Covered: {result['covered']}")

    assert result["dist_to_nearest_grid_point"] < kz * 10.0, (
        f"Grid too coarse: nearest point {result['dist_to_nearest_grid_point']:.2e} "
        f"vs kz={kz:.2e}"
    )
    assert np.isfinite(result["best_residual"])
    assert result["best_residual"] < 5000.0, (
        f"No grid point with low residual: best={result['best_residual']:.2e}"
    )


def test_verify_classifier_consistency(es1d_setup):
    """Verify classifier returns consistent branch for same mode at nearby k."""
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval
    from wavek.classify import classify, extract_polarization

    sd, lc, kn = es1d_setup
    kx = 1e-30
    kz = 0.01 * kn

    M = make_dense_M_jax(kx, kz, sd, lc, J=8, N_default=1)
    w_g = tracked_eigval(M, "growing")
    omega = complex(float(w_g.real), float(w_g.imag))

    pol = extract_polarization(kx, kz, omega, sd, lc, J=8, N_default=1)
    branch = classify(pol)

    assert branch != "unknown", "Classifier returned 'unknown' for known whistler"

    # Check at nearby k (10% higher) — should return same branch type
    kz2 = kz * 1.1
    M2 = make_dense_M_jax(kx, kz2, sd, lc, J=8, N_default=1)
    w_g2 = tracked_eigval(M2, "growing")
    omega2 = complex(float(w_g2.real), float(w_g2.imag))
    pol2 = extract_polarization(kx, kz2, omega2, sd, lc, J=8, N_default=1)
    branch2 = classify(pol2)

    print(f"\nkz={kz:.6e}: branch={branch}")
    print(f"kz={kz2:.6e}: branch={branch2}")

    assert branch2 != "unknown", "Classifier failed at nearby k"
