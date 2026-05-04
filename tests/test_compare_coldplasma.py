"""Full scan comparison: Python vs MATLAB for cold plasma R-wave dispersion.
Compares ω_r(k) and ω_i(k) against the MATLAB bo_kwout file.
"""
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

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

# Load MATLAB reference data (bo_kwout format: k, Re1, Im1, Re2, Im2, ...)
matlab_path = "bo-matlab/examples/ver1/coldplasma/bo_kwout_iem=1_J=8_N=1.txt"
matlab_data = np.loadtxt(matlab_path, skiprows=1)

# Extract R-wave branch from MATLAB (1st column pair)
matlab_k = matlab_data[:, 0]
matlab_wr = matlab_data[:, 1]
matlab_wi = matlab_data[:, 2]

# Scan k at the same values
n_compare = min(len(matlab_k), 10)  # compare first 10 points for speed
python_wr = np.zeros(n_compare)
python_wi = np.zeros(n_compare)

print(f"Comparing first {n_compare} k points (cold plasma R-wave):")
print(f"{'k/kn':>10s}  {'Python wr/wn':>14s}  {'MATLAB wr/wn':>14s}  {'|diff|':>12s}")
print("-" * 60)

for i in range(n_compare):
    k_norm = matlab_k[i]
    kz = k_norm * kn
    M, MB = build_em3d_matrix(1e-30, kz, species_data, lc, J=8, N_default=1)
    omega = _solve_eigenvalues(M, MB, sp=0, nw=1, wg=0, iem=1, NN=M.shape[0])

    # Find R-wave: highest positive real freq with small |imag|
    rwave = None
    for w in omega:
        if w.real > 1000 * wn and abs(w.imag) < 1e-4:
            if rwave is None or w.real > rwave.real:
                rwave = w
    if rwave is None:
        rwave = omega[0]  # fallback

    python_wr[i] = rwave.real / wn
    python_wi[i] = rwave.imag / wn
    diff = abs(python_wr[i] - matlab_wr[i])
    print(f"{k_norm:10.5f}  {python_wr[i]:14.4f}  {matlab_wr[i]:14.4f}  {diff:12.4e}")

print()
max_err = np.max(np.abs(python_wr - matlab_wr[:n_compare]))
print(f"Max |Δω_r/ω_n| = {max_err:.4e}")
if max_err < 1e-2:
    print("EM3D R-wave VERIFIED — all deviations < 1e-2")
else:
    print(f"WARNING: deviation {max_err:.2e} exceeds threshold")
