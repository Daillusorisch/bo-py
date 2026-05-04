"""Test 8: Fluid model — multi-fluid EM (iem=3)."""
from conftest import *


def test_fluid():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/fluid/parameters.toml")
    ml_k, ml_wr, ml_wi = load_kwout("fluid_kwout.txt")

    for i in range(min(3, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 0.01, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
