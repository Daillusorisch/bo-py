"""Test 4: Loss cone mirror — EM3D with loss cone distribution."""
from conftest import *


def test_loss_cone_mirror():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/loss_cone_mirror/parameters.toml")
    ml_k, ml_wr, ml_wi = load_kwout("loss_cone_kwout.txt")

    for i in range(min(5, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 0.01, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
