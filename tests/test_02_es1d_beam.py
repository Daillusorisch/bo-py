"""Test 2: ES1D beam — electrostatic beam instability."""
from conftest import *


def test_es1d_beam_growing():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/es1d_beam/parameters.toml", "total_wp")
    ml_k, ml_wr, ml_wi = load_kwout("es1d_beam_kwout.txt")

    for i in range(min(5, len(ml_k))):
        omega = solve_at_point(sim, sd, lc, ml_k[i], kn, wn=wn)
        growing = [w for w in omega if w.imag > 0]
        best, diff = None, float("inf")
        for w in growing:
            d = abs(w.real - ml_wr[i])
            if d < diff:
                diff, best = d, w
        assert best is not None, f"k={ml_k[i]:.4f}: no growing mode"
        assert diff < 1e-4, \
            f"k={ml_k[i]:.4f}: wr={best.real:.6f} vs {ml_wr[i]:.6f}"


def test_es1d_beam_em3d_backends_match_matlab():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/es1d_beam/parameters.toml", "total_wp")
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "es1d_beam_kwout.txt",
        max_points=3,
        matlab_tol=1e-4,
        iem_override=1,
    )
