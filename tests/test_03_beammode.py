"""Test 3: Beam mode EM3D — 4-species ion-electron beam."""
from conftest import *


def test_beammode_growing():
    sim, plasma, wn, kn = build_plasma_setup(
        "examples/beammode/parameters.toml")
    assert_kwout_backend_alignment(
        sim,
        plasma,
        kn,
        wn,
        "beammode_kwout.txt",
        max_points=5,
        matlab_tol=1e-6,
    )
