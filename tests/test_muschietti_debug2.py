"""Debug Muschietti17: test B0=0 vs B0=1, check physics."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import reset_to_si, apply_normalized_units
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.solvers.em3d import build_em3d_matrix
from bo.config import constants

def test_case(B0_val, label):
    reset_to_si()
    sim = load_config("examples/Muschietti17/parameters.toml")
    sim.B0 = B0_val
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(species_data, "wpi_kn", ion_species_indices=[0, 1])
    wn = norm["wn"]
    kn = norm["kn"]
    
    alphas = np.array([sp["alphas"] for sp in species_data])
    Deltas = np.array([sp["Deltas"] for sp in species_data])
    Tps = np.array([sp["Tps_SI"] for sp in species_data])
    ms_arr = np.array([sp["ms_SI"] for sp in species_data])
    vdsr = np.array([sp["vdsr_SI"] for sp in species_data])
    wcs_arr = np.array([sp["wcs"] for sp in species_data])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, constants.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    
    theta = 50
    k_norm = 10.0
    tr = theta * np.pi / 180.0
    kz = np.cos(tr) * k_norm * kn
    kx = np.sin(tr) * k_norm * kn
    
    M, _ = build_em3d_matrix(kx, kz, species_data, lc, J=8, N_default=3)
    omega = np.linalg.eigvals(M.toarray())
    
    # Find growing modes
    growing = [w for w in omega if w.imag > 1e-4]
    if growing:
        best = max(growing, key=lambda w: w.imag)
        print(f"{label}: B0={B0_val}, wn={wn:.4f}, NN={M.shape[0]}, best wr/wn={best.real/wn:.4f}, wi/wn={best.imag/wn:.4e}")
    else:
        # EM branch
        em = [w for w in omega if w.real > 0 and abs(w.imag) < 1]
        if em:
            em_sorted = sorted(em, key=lambda w: -w.real)[:3]
            print(f"{label}: B0={B0_val}, wn={wn:.4f}, NN={M.shape[0]}, top EM branches:")
            for w in em_sorted[:3]:
                print(f"       wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")
        else:
            best = sorted(omega, key=lambda w: -w.real)[:3]
            print(f"{label}: B0={B0_val}, wn={wn:.4f}, NN={M.shape[0]}")
            for w in best:
                print(f"       wr/wn={w.real/wn:.4f}, wi/wn={w.imag/wn:.4e}")

test_case(1.0, "B0=1.0 (MATLAB)")
test_case(0.0, "B0=0.0 (all unmagnetized)")

# Compare with cold EM theory
print(f"\nCold EM theory at k/kn=10, theta=50:")
# kc/w_n
reset_to_si()
sim = load_config("examples/Muschietti17/parameters.toml")
sd = compute_species(sim.species, sim.B0, sim.munit)
norm = compute_normalization(sd, "wpi_kn", ion_species_indices=[0, 1])
kn_val = norm["kn"]
k_val = 10.0 * kn_val
kc = k_val * 300.0  # c=300 in norm units
wpe = sd[2]["wps"]  # electron plasma freq
print(f"  kc = {kc:.4f}, wpe = {wpe:.4f}, wpe/wn = {wpe/norm['wn']:.4f}")
print(f"  EM branch: wr/wn ≈ sqrt((kc/wn)^2 + (wpe/wn)^2) = {np.sqrt(kc**2/norm['wn']**2 + wpe**2/norm['wn']**2):.4f}")
