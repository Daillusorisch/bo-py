"""Compare Python vs MATLAB intermediate values for Muschietti17."""
import numpy as np
from scipy.io import loadmat

from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.config import constants
from bo.config.constants import apply_normalized_units, reset_to_si

# Load MATLAB export
ml = loadmat("bo-matlab/muschietti17_export.mat")
ml_csnj = ml["csnj_out"][0]
ml_b11s = ml["b11s_out"][0]
ml_b22s = ml["b22s_out"][0]
ml_b33s = ml["b33s_out"][0]
ml_An = ml["An_out"]
ml_wps2 = ml["wps2"][0]
ml_wcs = ml["wcs"][0]
ml_vtzs = ml["vtzs"][0]

print("MATLAB export loaded:")
print(f"  NN={ml['NN'][0,0]}, SNJ={ml['SNJ'][0,0]}")
print(f"  wn={ml['wn'][0,0]:.6e}, kn={ml['kn'][0,0]:.6e}")
print(f"  csnj[0]={ml_csnj[0]:.6e}, csnj[-1]={ml_csnj[-1]:.6e}")
print(f"  b11s={ml_b11s}")
print(f"  wps2={ml_wps2}")
print(f"  wcs={ml_wcs}")
print(f"  vtzs={ml_vtzs}")

# ---- Python computation ----
reset_to_si()
apply_normalized_units()

sim = load_config("examples/Muschietti17/parameters.toml")
sd = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sd, "wpi_kn", ion_species_indices=[0, 1])
wn_py = norm["wn"]
kn_py = norm["kn"]

print(f"\nPython: wn={wn_py:.6e}, kn={kn_py:.6e}")

# Compare basic physics
py_wps2 = np.array([sp["wps"]**2 for sp in sd])
py_wcs = np.array([sp["wcs"] for sp in sd])
py_vtzs = np.array([sp["vtzs"] for sp in sd])

print(f"\n--- Physics comparison ---")
print(f"  wps2: ML={ml_wps2[:3]}")
print(f"        PY={py_wps2}")
print(f"  wcs:  ML={ml_wcs[:3]}")
print(f"        PY={py_wcs}")
print(f"  vtzs: ML={ml_vtzs[:3]}")
print(f"        PY={py_vtzs}")

# Build csnj using Python logic
alphas = np.array([sp["alphas"] for sp in sd])
Deltas = np.array([sp["Deltas"] for sp in sd])
Tps = np.array([sp["Tps_SI"] for sp in sd])
ms_arr = np.array([sp["ms_SI"] for sp in sd])
vdsr = np.array([sp["vdsr_SI"] for sp in sd])
wcs_arr = np.array([sp["wcs"] for sp in sd])
lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

jds = [s for s in range(len(sd)) if sd[s]["magnetized"] == 0]
S = len(sd)
Ns = np.zeros(S, dtype=int); Nss = np.zeros(S, dtype=int)
for s in range(S):
    if s in jds: Ns[s] = lc["nrsab"][s]
    else: Ns[s] = 2*3+1; Nss[s] = 3

SNJ = int(np.sum(Ns)) * 8

from bo.utils.jpole import get_jpole_coeffs
bj, cj = get_jpole_coeffs(8)

theta = 50; k_norm = 10
tr = theta * np.pi / 180
kz = np.cos(tr) * k_norm * kn_py
kx = np.sin(tr) * k_norm * kn_py
if kz < 0: czjj = -cj
else: czjj = cj.copy()

vtpsab = lc["vtpsab"]
rhocsab = lc["rhocsab"]
kvtsab2 = np.zeros((2, S))
kvtsab_arr = np.zeros((2, S))
for s in range(S):
    kvtsab2[0,s] = (kx*vtpsab[0,s])**2 + (kz*sd[s]["vtzs"])**2
    kvtsab2[1,s] = (kx*vtpsab[1,s])**2 + (kz*sd[s]["vtzs"])**2
    kvtsab_arr[0,s] = np.sqrt(kvtsab2[0,s])
    kvtsab_arr[1,s] = np.sqrt(kvtsab2[1,s])

py_csnj = np.zeros(SNJ, dtype=complex)
py_b11s = np.zeros(S, dtype=complex)
py_b22s = np.zeros(S, dtype=complex)
py_b33s = np.zeros(S, dtype=complex)

snj = 0
imethod = 1
for s in range(S):
    if s in jds:
        n_iter = range(1, Ns[s]+1)
        for n_val in n_iter:
            iab = n_val - 1
            for j in range(8):
                kv_val = kvtsab_arr[iab, s]
                py_csnj[snj] = cj[j]*kv_val + kz*sd[s]["vdsz_SI"] + kx*sd[s]["vdsx_SI"] - 1j*sd[s]["nus"]
                snj += 1
    else:
        n_iter = range(-Nss[s], Nss[s]+1)
        for n_val in n_iter:
            for j in range(8):
                py_csnj[snj] = czjj[j]*kz*sd[s]["vtzs"] + kz*sd[s]["vdsz_SI"] + kx*sd[s]["vdsx_SI"] - 1j*sd[s]["nus"] + n_val*sd[s]["wcs"]
                snj += 1
    
    if imethod == 0:
        py_b11s[s] -= sd[s]["wps"]**2
        py_b22s[s] -= sd[s]["wps"]**2
        py_b33s[s] -= sd[s]["wps"]**2
    elif s in jds:
        py_b11s[s] -= sd[s]["wps"]**2
        py_b22s[s] -= sd[s]["wps"]**2
        py_b33s[s] -= sd[s]["wps"]**2

print(f"\n--- csnj comparison ---")
print(f"  ML csnj[0:5] = {ml_csnj[:5]}")
print(f"  PY csnj[0:5] = {py_csnj[:5]}")
print(f"  Max diff: {np.max(np.abs(ml_csnj - py_csnj)):.4e}")

print(f"\n--- b11s comparison ---")
print(f"  ML b11s = {ml_b11s}")
print(f"  PY b11s = {py_b11s}")
print(f"  Diff = {np.abs(ml_b11s - py_b11s)}")

# Compare An values for electron (species 3)
print(f"\n--- An for electron species ---")
print(f"  ML An shape: {ml_An.shape}")
print(f"  ML An[:]= {ml_An[0, :]}")
# Compute Python An
asab = kx * rhocsab * np.sqrt(2)
from scipy.special import iv as besseli
py_An = np.zeros(7)
for ni in range(7):
    n_val = ni - 3
    as2 = 0.5 * asab[0, 2]**2
    gamn = besseli(n_val, as2) * np.exp(-abs(as2))
    py_An[ni] = 4.0 / lc["Asab"][0, 2] * gamn / 2.0
print(f"  PY An[:]= {py_An}")

print(f"\n--- Key diagnostics ---")
print(f"  wps2(1)={py_wps2[0]:.6f}, wps2(2)={py_wps2[1]:.6f}, wps2(3)={py_wps2[2]:.4f}")
print(f"  kx={kx:.6e}, kz={kz:.6e}")
print(f"  vtpsab[0,2]={vtpsab[0,2]:.6e}, asab[0,2]={asab[0,2]:.6e}")
