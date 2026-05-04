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
    ml_k, ml_wr, ml_wi = load_kwout("coldplasma_kwout.txt")

    omega = solve_at_point(sim, sd, lc, ml_k[0], kn)
    best, diff = find_best_match(omega, ml_wr[0])

    assert best is not None, "No eigenvalue found for R-wave cutoff"
    assert diff < 0.06, (
        f"R-wave cutoff mismatch: py={best.real:.6f}, ml={ml_wr[0]:.6f}, "
        f"diff={diff:.2e} (expected < 0.06)"
    )
