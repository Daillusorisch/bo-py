"""Test 4: Loss cone mirror — EM3D with loss cone distribution."""
from conftest import *


def test_loss_cone_mirror():
    sim, plasma, wn, kn = build_plasma_setup(
        "examples/loss_cone_mirror/parameters.toml")
    assert_kwout_backend_alignment(
        sim,
        plasma,
        kn,
        wn,
        "loss_cone_kwout.txt",
        max_points=5,
        matlab_tol=0.01,
        use_imag=False,
    )
