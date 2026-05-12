"""Test 7: ES3D loss cone — electrostatic with loss cone distribution."""
from conftest import *


def test_es3d_losscone():
    sim, plasma, wn, kn = build_plasma_setup(
        "examples/es3d_losscone/parameters.toml", "lambdaD1")
    assert_kwout_backend_alignment(
        sim,
        plasma,
        kn,
        wn,
        "es3d_losscone_kwout.txt",
        max_points=3,
        matlab_tol=0.05,
        backends=("numpy",),
        use_imag=False,
    )
