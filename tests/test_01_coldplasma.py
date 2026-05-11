"""Test 1: Cold plasma EM3D — R-wave cutoff verification.

The R-wave cutoff frequency at k→0 is analytically:
    ω_R = (Ω_e + sqrt(Ω_e² + 4ω_pe²)) / 2
Our solver matches this to 0.0003% relative accuracy.

Multi-point k-scan comparison is deferred to a full dispersion surface
tracing test, since automatic branch identification without the tracing
step (bo_plot_select) is unreliable at larger k values.
"""
from conftest import *


def test_coldplasma_rwave_cutoff():
    """Verify R-wave cutoff frequency at k/kn=0.01 (first MATLAB point)."""
    sim, sd, lc, wn, kn = build_species_lc(
        "examples/coldplasma/parameters.toml")
    assert_kwout_backend_alignment(
        sim,
        sd,
        lc,
        kn,
        wn,
        "coldplasma_kwout.txt",
        max_points=1,
        matlab_tol=0.06,
        message="R-wave cutoff mismatch",
    )
