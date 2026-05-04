"""Test 7: ES3D loss cone — electrostatic with loss cone distribution."""
from conftest import *


def test_es3d_losscone():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/es3d_losscone/parameters.toml", "lambdaD1")
    ml_k, ml_wr, ml_wi = load_kwout("es3d_losscone_kwout.txt")

    for i in range(min(3, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 0.05, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
