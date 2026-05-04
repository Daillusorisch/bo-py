"""Test 6: Darwin model — EM3D (iem=1) and Darwin (iem=2)."""
from conftest import *


def test_darwin_em3d():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Darwin/parameters.toml", "wc_kn", iem_override=1)
    ml_k, ml_wr, ml_wi = load_kwout("darwin_em3d_kwout.txt")

    for i in range(min(3, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 1e-3, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"


def test_darwin_iem2():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Darwin/parameters.toml", "wc_kn", iem_override=2)
    ml_k, ml_wr, ml_wi = load_kwout("darwin_iem2_kwout.txt")

    for i in range(min(3, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn)
        best, diff = find_best_match(omega, ml_wr[i])
        assert diff < 1e-3, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"
