"""Test 8: Fluid model — multi-fluid EM (iem=3)."""
from conftest import *


def test_fluid():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/fluid/parameters.toml")
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "fluid_kwout.txt",
        max_points=3,
        matlab_tol=0.01,
        backends=("numpy",),
        use_imag=False,
    )
