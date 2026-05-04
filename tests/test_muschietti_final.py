"""Compare Python vs ORIGINAL MATLAB bo_em3d_matrix for Muschietti17."""
import numpy as np
from scipy.io import loadmat

# Load MATLAB reference from original bo_em3d_matrix
ml = loadmat("bo-matlab/modules/muschietti17_original_M.mat")
ml_omega = ml["omega"].flatten()
ml_wn = ml["wn"][0, 0]

print("=== Muschietti17: Python vs Original MATLAB bo_em3d_matrix ===")
print(f"MATLAB eigenvalues (sorted by Im desc):")
for i in range(min(15, len(ml_omega))):
    print(f"  {i:2d}: wr/wn={ml_omega[i].real/ml_wn:12.6f}, wi/wn={ml_omega[i].imag/ml_wn:12.6e}")

# Now compute with Python
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.config import constants
from bo.config.constants import apply_normalized_units, reset_to_si

reset_to_si()
apply_normalized_units()
sim = load_config("examples/Muschietti17/parameters.toml")
sd = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sd, "wpi_kn", ion_species_indices=[0, 1])
wn = norm["wn"]
kn = norm["kn"]

alphas = np.array([sp["alphas"] for sp in sd])
Deltas = np.array([sp["Deltas"] for sp in sd])
Tps = np.array([sp["Tps_SI"] for sp in sd])
ms_arr = np.array([sp["ms_SI"] for sp in sd])
vdsr = np.array([sp["vdsr_SI"] for sp in sd])
wcs_arr = np.array([sp["wcs"] for sp in sd])
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

theta = 50; k_norm = 10
tr = theta * np.pi / 180
kz = np.cos(tr) * k_norm * kn
kx = np.sin(tr) * k_norm * kn

M, _ = build_em3d_matrix(kx, kz, sd, lc, J=8, N_default=3)
py_omega = np.linalg.eigvals(M.toarray())
idx = np.argsort(-py_omega.imag)
py_omega = py_omega[idx]

print(f"\nPython eigenvalues:")
growing_py = 0
for i in range(min(15, len(py_omega))):
    w = py_omega[i]
    diff = abs(w.real/wn - ml_omega[i].real/ml_wn)
    print(f"  {i:2d}: wr/wn={w.real/wn:12.6f}, wi/wn={w.imag/wn:12.6e}  |diff|={diff:.2e}")
    if w.imag/wn > 1e-4:
        growing_py += 1

print(f"\nPython growing: {growing_py}")

# Direct comparison
print(f"\n=== Top 5 eigenvalues comparison ===")
for i in range(min(5, len(py_omega))):
    ml_wr = ml_omega[i].real / ml_wn
    ml_wi = ml_omega[i].imag / ml_wn
    py_wr = py_omega[i].real / wn
    py_wi = py_omega[i].imag / wn
    diff_wr = abs(py_wr - ml_wr)
    diff_wi = abs(py_wi - ml_wi)
    print(f"  {i}: ML=({ml_wr:.6f},{ml_wi:.6e}) PY=({py_wr:.6f},{py_wi:.6e}) d_wr={diff_wr:.2e}")

max_diff = max([abs(py_omega[i].real/wn - ml_omega[i].real/ml_wn) for i in range(min(10, len(py_omega)))])
if max_diff < 1e-8:
    print(f"\n*** VERIFIED: Python matches original MATLAB bo_em3d_matrix (max diff={max_diff:.2e}) ***")
