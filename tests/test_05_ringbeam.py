"""Test 5: Ring beam — EM3D with vdr≠0, theta=40."""
from conftest import *


def test_ringbeam():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/ringbeam/parameters.toml", "lambdaD_total")
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "ringbeam_kwout.txt",
        max_points=5,
        matlab_tol=1e-4,
        theta_deg=40,
        use_imag=True,
    )
