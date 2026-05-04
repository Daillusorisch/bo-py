"""Test 3: Beam mode EM3D — 4-species ion-electron beam."""
from conftest import *


def test_beammode_growing():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/beammode/parameters.toml")
    ml_k, ml_wr, ml_wi = load_kwout("beammode_kwout.txt")

    for i in range(min(5, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i], ml_wi[i], use_imag=True)
        assert diff < 1e-6, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
