"""Test 4: Loss cone mirror — EM3D with loss cone distribution."""
from conftest import *


def test_loss_cone_mirror():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/loss_cone_mirror/parameters.toml")
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "loss_cone_kwout.txt",
        max_points=5,
        matlab_tol=0.01,
        use_imag=False,
    )
