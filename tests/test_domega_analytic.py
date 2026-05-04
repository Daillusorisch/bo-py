"""Analytic D(omega) computation for ES3D beam to validate eigenvalue solver."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB
from bo.physics.species import compute_species
from bo.utils.jpole import get_jpole_coeffs

sim = load_config("examples/es1d_beam/parameters.toml")
species_data = compute_species(sim.species, sim.B0, sim.munit)
wps = np.array([sp["wps"] for sp in species_data])
wn = np.sqrt(np.sum(wps**2))
lambdaDs = np.array([sp["lambdaD"] for sp in species_data])
kn = 1.0 / np.sqrt(np.sum(1.0 / lambdaDs**2))

bj, cj = get_jpole_coeffs(8)
J = 8

k_norm = 0.01
kz = k_norm * kn

# Compute D(omega) analytically for a grid of omega values
def D_omega(omega, kz):
    D = 1.0 + 0j
    for s_idx, sp in enumerate(species_data):
        wps2 = sp["wps"] ** 2
        vtz = sp["vtzs"]
        vdz = sp["vdsz_SI"]
        vtz_norm = vtz  # use physical units
        kvtz = kz * vtz
        kvdz = kz * vdz
        for j in range(J):
            zeta = (omega - kvdz - 0*sp["wcs"]) / kvtz  # n=0
            # Z'(zeta) ≈ -2(1+zeta*Z(zeta)) = -2 * sum(bj*czj/(zeta-cj)^2) + ...
            # Actually Z' = -2(1+zeta*Z), and Z approx sum(bj/(zeta-cj))
            # So Z' = -2 - 2*sum(bj*zeta/(zeta-cj))
            # = -2 - 2*sum(bj*(zeta-cj+cj)/(zeta-cj))
            # = -2 - 2*sum(bj*(1+cj/(zeta-cj)))
            # = -2 - 2*sum(bj) - 2*sum(bj*cj/(zeta-cj))
            # = -2 + 2 + 2*sum(bj*cj/(zeta-cj)^2) ... no
            # Actually: Z' = sum(bj/(zeta-cj))' = -sum(bj/(zeta-cj)^2)
            # But the ES3D uses: 1 + (wps2/k²vtz²)*Z' = 0
            # Z' = -2 - 2*zeta*Z = -2 - 2*sum(zeta*bj/(zeta-cj))
            # = -2 - 2*sum(bj*(zeta-cj+cj)/(zeta-cj))
            # = -2 - 2*sum(bj) - 2*sum(bj*cj/(zeta-cj))
            # = -2 + 2 - 2*sum(bj*cj/(zeta-cj))
            # = -2*sum(bj*cj/(zeta-cj))
            
            # So the ES3D formula: bsnj = 2*wps2*bj*cj/kvtz
            # And D(omega) = omega - sum(omega_pj²*bj*cj/(omega/kvtz - cj))
            
            zp = -2.0 * bj[j] * cj[j] / (zeta - cj[j])
            D -= wps2 / (kvtz**2) * zp
        
    return D

# Scan omega plane for sign of Im(D)
n_grid = 200
wr_range = np.linspace(-0.5, 6.0, n_grid) * wn
wi_range = np.linspace(-0.5, 0.5, n_grid) * wn

min_val = float('inf')
min_w = None

for wi in np.linspace(0.001, 0.3, 30) * wn:
    for wr in np.linspace(-2.0, 8.0, 100) * wn:
        w = wr + 1j*wi
        D = D_omega(w, kz)
        if abs(D) < min_val:
            min_val = abs(D)
            min_w = w

print(f"D(w) minimum: |D|={min_val:.6e} at w/wn={min_w/wn}")
print(f"  wr/wn={min_w.real/wn:.6f}, wi/wn={min_w.imag/wn:.6f}")

# Also check eigenvalue directly: D should be 0 at eigenvalue solutions
from bo.physics.losscone import compute_losscone_params
from bo.solvers.es3d import build_es3d_matrix

alphas = np.array([sp["alphas"] for sp in species_data])
Deltas = np.array([sp["Deltas"] for sp in species_data])
Tps = np.array([sp["Tps_SI"] for sp in species_data])
ms = np.array([sp["ms_SI"] for sp in species_data])
vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
wcs_arr = np.array([sp["wcs"] for sp in species_data])
lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

M, _ = build_es3d_matrix(1e-30, kz, species_data, lc, J=8, N_default=1)
omega_ev = np.linalg.eigvals(M.toarray())

# Check D(omega) at eigenvalue positions
print("\nD(w) at eigenvalue positions:")
for i, w in enumerate(omega_ev[:5]):
    D = D_omega(w, kz)
    print(f"  {i}: w/wn=({w.real/wn:.6f},{w.imag/wn:.6f}), |D|={abs(D):.6e}")
