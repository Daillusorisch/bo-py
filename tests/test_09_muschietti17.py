"""Test 9: Muschietti17 - mixed mag/unmag, normalized units, theta=50."""
from conftest import *


def test_muschietti17_eigenvalue_match():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Muschietti17/parameters.toml",
        "wpi_kn",
        ion_indices=[0, 1],
    )

    assert_mat_eigenvalue_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        "muschietti17_ref.mat",
        k_norm=10.0,
        theta_deg=50,
        max_modes=10,
        matlab_tol=1e-6,
        backend_tol=1e-7,
    )


def test_muschietti17_growing_mode():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Muschietti17/parameters.toml",
        "wpi_kn",
        ion_indices=[0, 1],
    )

    assert_growing_mode_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        k_norm=10.0,
        theta_deg=50,
        target_wr=0.254123,
        target_wi=0.01690243,
        wr_tol=1e-4,
        wi_tol=1e-5,
    )
