"""Test Darwin model (iem=2) against MATLAB reference."""
import numpy as np
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.config import constants
from bo.config.constants import reset_to_si

reset_to_si()
sim = load_config("examples/Darwin/parameters.toml")
sim.iem = 2  # Darwin model
species_data = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(species_data, "wc_kn")
wn = norm["wn"]
kn = norm["kn"]
print(f"Darwin iem=2: wn={wn:.4e}, kn={kn:.4e}")

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms_arr = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

# MATLAB reference for Darwin iem=2
ml_path = "bo-matlab/examples/ver1/Darwin/bo_kwout_iem=2_J=8_N=1.txt"
try:
    ml_data = np.loadtxt(ml_path, skiprows=1)
    if ml_data.ndim == 1:
        ml_data = ml_data.reshape(1, -1)
    ml_k = ml_data[0, 0]
    ml_wr = ml_data[0, 1]
    ml_wi = ml_data[0, 2]
    print(f"MATLAB Darwin iem=2 at k={ml_k}: wr/wn={ml_wr:.6f}, wi/wn={ml_wi:.6e}")
except Exception as e:
    print(f"Cannot load {ml_path}: {e}")
    ml_k = 0.01
    ml_wr = 0.0
    ml_wi = 0.0

kz = ml_k * kn
M, MB = build_em3d_matrix(1e-30, kz, species_data, lc, J=8, N_default=1, iem=2)
from bo.solvers.base import _solve_eigenvalues
omega_all = _solve_eigenvalues(M, MB, 0, 1, 0, 2, M.shape[0])
print(f"\nSearching for mode near wr/wn={ml_wr}:")
near = [w for w in omega_all if abs(w.real/wn - ml_wr) < 0.01]
for w in near[:5]:
    print(f"  wr/wn={w.real/wn:12.6f}, wi/wn={w.imag/wn:12.6e}")

best = None
best_diff = float("inf")
for w in omega_all:
    diff = abs(w.real/wn - ml_wr)
    if abs(w.imag/wn) < 0.1 and diff < best_diff:
        best_diff = diff
        best = w

if best:
    print(f"\nDarwin iem=2: py wr/wn={best.real/wn:.6f}, wi/wn={best.imag/wn:.6e}, diff={best_diff:.2e}")
else:
    print("\nNo matching mode found")

if len(near) == 0:
    # Print modes with small |wr/wn|
    small = sorted([w for w in all_vals if 0 < w.real/wn < 0.1], key=lambda x: x.real)
    print(f"\nModes with 0 < wr/wn < 0.1: {len(small)}")
    for w in small[:10]:
        print(f"  wr/wn={w.real/wn:12.6e}, wi/wn={w.imag/wn:12.6e}")

# Find best match
best = None
best_diff = float("inf")
for w in all_vals:
    diff = abs(w.real/wn - ml_wr)
    if abs(w.imag) < 1e-2 and diff < best_diff:
        best_diff = diff
        best = w

if best:
    print(f"Darwin iem=2: py wr/wn={best.real/wn:.6f}, wi/wn={best.imag/wn:.6e}, diff={best_diff:.2e}")
else:
    print("No matching mode found")
print("All modes (sorted by |real|):")
for w in sorted(omega_vals, key=lambda x: -abs(x.real))[:10]:
    print(f"  wr/wn={w.real/wn:12.6f}, wi/wn={w.imag/wn:12.6e}")
