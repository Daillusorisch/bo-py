"""Test 6: Darwin model — EM3D (iem=1) and Darwin (iem=2)."""
from conftest import *


def test_darwin_em3d():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Darwin/parameters.toml", "wc_kn", iem_override=1)
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "darwin_em3d_kwout.txt",
        max_points=3,
        matlab_tol=1e-3,
        use_imag=False,
    )


def test_darwin_iem2():
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/Darwin/parameters.toml", "wc_kn", iem_override=2)
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "darwin_iem2_kwout.txt",
        max_points=3,
        matlab_tol=1e-3,
        iem_override=2,
        use_imag=False,
    )
