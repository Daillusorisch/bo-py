"""Test 5: Ring beam — EM3D with vdr≠0, theta=40."""
from conftest import *


def test_ringbeam():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/ringbeam/parameters.toml", "lambdaD_total")
    ml_k, ml_wr, ml_wi = load_kwout("ringbeam_kwout.txt")

    for i in range(min(5, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn, theta_deg=40)
        best, diff = find_best_match(omega, ml_wr[i], ml_wi[i], use_imag=True)
        assert diff < 1e-4, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
