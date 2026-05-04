"""Test 9: Muschietti17 — mixed mag/unmag, normalized units, theta=50."""
import numpy as np
from conftest import *


def test_muschietti17_eigenvalue_match():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Muschietti17/parameters.toml", "wpi_kn",
        ion_indices=[0, 1])

    omega = solve_at_point(sim, sd, lc, 10.0, kn, theta_deg=50)
    ml_wr, ml_wi = load_mat_eigenvalues("muschietti17_ref.mat")

    # Compare top 10 eigenvalues (sorting beyond this is unreliable due to degeneracy)
    idx = np.argsort(-omega.imag)
    omega_sorted = omega[idx]
    ml_idx = np.argsort(-ml_wi)
    ml_sorted_wr = ml_wr[ml_idx]

    max_diff = 0.0
    for i in range(min(10, len(omega_sorted))):
        diff_wr = abs(omega_sorted[i].real - ml_sorted_wr[i])
        max_diff = max(max_diff, diff_wr)

    assert max_diff < 1e-6, \
        f"Max eigenvalue diff from MATLAB: {max_diff:.2e}"


def test_muschietti17_growing_mode():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Muschietti17/parameters.toml", "wpi_kn",
        ion_indices=[0, 1])

    omega = solve_at_point(sim, sd, lc, 10.0, kn, theta_deg=50)
    growing = [w for w in omega if w.imag > 1e-4]

    assert len(growing) >= 1, "No growing mode found"
    best = max(growing, key=lambda w: w.imag)
    assert abs(best.real - 0.254123) < 1e-4, \
        f"Growing mode wr={best.real:.6f} vs 0.254123"
    assert abs(best.imag - 0.01690243) < 1e-5, \
        f"Growing mode wi={best.imag:.6e} vs 0.01690243"
