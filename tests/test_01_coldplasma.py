"""Test 1: Cold plasma EM3D — R-wave cutoff verification."""
from conftest import *


def test_coldplasma_first_point():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/coldplasma/parameters.toml")
    ml_k, ml_wr, ml_wi = load_kwout("coldplasma_kwout.txt")

    omega = solve_at_point(sim, sd, lc, ml_k[0], kn)
    best, diff = find_best_match(omega, ml_wr[0])

    assert best is not None, "No eigenvalue found"
    assert diff < 0.1, f"wr mismatch: {best.real:.6f} vs {ml_wr[0]:.6f}"


def test_coldplasma_multiple_k():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/coldplasma/parameters.toml")
    ml_k, ml_wr, ml_wi = load_kwout("coldplasma_kwout.txt")

    for i in range(min(3, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 5.0, f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
