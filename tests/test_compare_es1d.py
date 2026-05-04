"""Compare ES3D 1D beam instability results with MATLAB."""
import numpy as np
from scipy.special import iv as besseli

from bo.config.io import load_config
from bo.config.constants import KB, C2, EPSILON0
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.base import _solve_eigenvalues

sim = load_config("examples/es1d_beam/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)

# Custom normalization for es1d_beam (wn = total wp, kn = 1/total_lambdaD)
wps2_all = np.array([sp["wps"] ** 2 for sp in species_data])
wn = np.sqrt(np.sum(wps2_all))
lambdaDs = np.array([sp["lambdaD"] for sp in species_data])
kn = 1.0 / np.sqrt(np.sum(1.0 / lambdaDs**2))
print(f"wn={wn:.4e}, kn={kn:.4e}")

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

# Load MATLAB reference
matlab_path = "bo-matlab/examples/ver1/es1d_beam/bo_kwout_iem=0_J=8_N=1.txt"
matlab_data = np.loadtxt(matlab_path, skiprows=1)
matlab_k = matlab_data[:, 0]
matlab_wr = matlab_data[:, 1]
matlab_wi = matlab_data[:, 2]

print(f"\n{'k/kn':>10s}  {'Python wr/wn':>14s}  {'MATLAB wr/wn':>14s}  {'|diff wr|':>12s}")
print(f"{'':10s}  {'Python wi/wn':>14s}  {'MATLAB wi/wn':>14s}  {'|diff wi|':>12s}")
print("-" * 70)

max_err_wr = 0
max_err_wi = 0

for i in range(min(len(matlab_k), 10)):
    k_norm = matlab_k[i]
    kz = k_norm * kn
    M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8)
    omega = _solve_eigenvalues(M, None, sp=0, nw=1, wg=0, iem=0, NN=M.shape[0])

    # Find beam mode: growing mode (positive imag) with positive real freq
    beam_mode = None
    for w in omega:
        w_norm = w / wn
        if w_norm.imag > 1e-6:  # growing
            if beam_mode is None or w_norm.imag > beam_mode.imag:
                beam_mode = w_norm

    if beam_mode is None:
        print(f"{k_norm:10.5f}  NO GROWING MODE FOUND")
        continue

    err_wr = abs(beam_mode.real - matlab_wr[i])
    err_wi = abs(beam_mode.imag - matlab_wi[i])
    max_err_wr = max(max_err_wr, err_wr)
    max_err_wi = max(max_err_wi, err_wi)

    print(f"{k_norm:10.5f}  {beam_mode.real:14.6f}  {matlab_wr[i]:14.6f}  {err_wr:12.4e}")
    print(f"{'':10s}  {beam_mode.imag:14.6f}  {matlab_wi[i]:14.6f}  {err_wi:12.4e}")

print(f"\nMax |Δω_r| = {max_err_wr:.4e}, Max |Δω_i| = {max_err_wi:.4e}")
if max_err_wr < 1e-2 and max_err_wi < 1e-4:
    print("ES3D Beam VERIFIED")
else:
    print("WARNING: deviations exceed threshold")
