"""Quick test: verify a few more EM3D examples."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB, C2
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix

def quick_test(config_path, kwout_path, k_norm, N_val, J_val=8, B0_val=None):
    sim = load_config(config_path)
    if B0_val is not None:
        sim.B0 = B0_val
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    wn = abs(species_data[0]["wcs"])
    kn = species_data[0]["wps"] / np.sqrt(C2)
    
    alphas = np.array([sp["alphas"] for sp in species_data])
    Deltas = np.array([sp["Deltas"] for sp in species_data])
    Tps = np.array([sp["Tps_SI"] for sp in species_data])
    ms = np.array([sp["ms_SI"] for sp in species_data])
    vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
    wcs_arr = np.array([sp["wcs"] for sp in species_data])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms, vdsr, wcs_arr, KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    
    kz = k_norm * kn
    M, MB = build_em3d_matrix(1e-30 if k_norm < 0.1 else 0.1*kn, kz, species_data, lc, J=J_val, N_default=N_val)
    omega = np.linalg.eigvals(M.toarray())
    
    ml_data = np.loadtxt(kwout_path, skiprows=1)
    ml_wr = ml_data[0, 1]
    
    rwave = None
    for w in omega:
        if w.real > 0 and abs(w.imag) < 1e-2:
            if rwave is None or abs(w.real/wn - ml_wr) < abs(rwave.real/wn - ml_wr):
                rwave = w
    
    if rwave:
        print(f"{config_path}: py={rwave.real/wn:.4f}, ml={ml_wr:.4f}, diff={abs(rwave.real/wn-ml_wr):.2e}")
    else:
        print(f"{config_path}: NO MATCH (ml={ml_wr:.4f})")

# Test coldplasma (already verified, just sanity)
print("=== Quick verification ===")
quick_test("examples/coldplasma/parameters.toml",
           "bo-matlab/examples/ver1/coldplasma/bo_kwout_iem=1_J=8_N=1.txt",
           0.01, 1)

# Test beammode
quick_test("examples/coldplasma/parameters.toml",  # use same, just different B0
           "bo-matlab/examples/ver1/beammode/bo_kwout_iem=1_J=8_N=1.txt",
           0.01, 1, B0_val=6e-8)
