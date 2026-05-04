"""Verify EM3D R-wave branch at multiple k values."""
import numpy as np
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.base import _solve_eigenvalues

sim = load_config("examples/coldplasma/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sim, species_data)
wn = norm["wn"]
kn = norm["kn"]
wp1 = species_data[0]["wps"]
wp2 = species_data[1]["wps"]
print(f"wp_i/w_n={wp1/wn:.4f}, wp_e/w_n={wp2/wn:.4f}")

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

print("\nMATLAB reference (R-wave):")
print("  k/kn=1e-2: wr/wn=18316.6")
print("  k/kn=5.1e-1: wr/wn=18317.3")

for k_norm in [0.01, 0.1, 0.5, 1.0]:
    kz = k_norm * kn
    M, MB = build_em3d_matrix(1e-30, kz, species_data, lc, J=8, N_default=1)
    omega = _solve_eigenvalues(M, MB, sp=0, nw=1, wg=0, iem=1, NN=M.shape[0])
    # Find R-wave: highest positive real frequency with small |imag|
    rwave = None
    for w in omega:
        if w.real > 1000 * wn and abs(w.imag) < 1e-6:
            if rwave is None or w.real > rwave.real:
                rwave = w
    if rwave:
        print(f"k/kn={k_norm:.2f}: Python R-wave wr/wn={rwave.real/wn:.4f}")
    else:
        print(f"k/kn={k_norm:.2f}: No R-wave found")
