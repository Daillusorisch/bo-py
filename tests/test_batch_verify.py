"""Batch verification: spot-check all example configs against MATLAB reference."""
import numpy as np
from bo.config.io import load_config
from bo.config.constants import KB, C2
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.physics.fluid import compute_fluid_params
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix

def verify_case(name, config, matlab_file, k_idx=0, mode="em3d"):
    sim = load_config(config)
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    S = len(species_data)

    if sim.iem in (0, 1, 2):
        if sim.iem == 0:
            wps_all = np.array([sp["wps"] for sp in species_data])
            lds = np.array([sp["lambdaD"] for sp in species_data])
            wn = np.sqrt(np.sum(wps_all**2))
            kn = np.sqrt(np.sum(1.0 / lds**2))
        else:
            wn = abs(species_data[0]["wcs"])
            kn = species_data[0]["wps"] / np.sqrt(C2)
    else:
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

    ml_data = np.loadtxt(matlab_file, skiprows=1)
    ml_k = ml_data[k_idx, 0]
    ml_wr1 = ml_data[k_idx, 1]

    kz = ml_k * kn
    kx = 1e-30  # theta=0

    if sim.iem in (1, 2):
        M, MB = build_em3d_matrix(kx, kz, species_data, lc, J=sim.J, N_default=sim.N, iem=sim.iem)
    elif sim.iem == 0:
        M, _ = build_es3d_matrix(kx, kz, species_data, lc, J=sim.J, N_default=sim.N)
    elif sim.iem == 3:
        fluid_data = compute_fluid_params(species_data, sim.gamma0_para, sim.gamma0_perp)
        M, _ = build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)

    omega = np.linalg.eigvals(M.toarray())

    best = None
    best_diff = float('inf')
    # For growing beam modes, also check imag
    use_imag = abs(ml_data[k_idx, 2]) > 1e-6
    ml_wi1 = ml_data[k_idx, 2]
    
    for w in omega:
        w_norm = w.real/wn
        diff_real = abs(w_norm - ml_wr1)
        if use_imag:
            diff_imag = abs(w.imag/wn - ml_wi1)
            # Match on both real and imag
            if diff_real < 1e-2 and diff_imag < 5e-3 and diff_real < best_diff:
                best_diff = diff_real
                best = w
        else:
            # Match on real, prefer small imag
            if abs(w.imag) < 1e-2 and diff_real < best_diff:
                best_diff = diff_real
                best = w

    status = "OK" if best is not None and best_diff < 0.1 else "MISMATCH"
    status += " [growing]" if best is not None and best.imag > 1e-10 else ""
    print(f"{status:20s} {name:25s} k={ml_k:.4f}  py={best.real/wn if best else 0:.6f}  ml={ml_wr1:.6f}  diff={best_diff:.2e}")

# Verify all cases
print("=" * 75)
print("Batch verification against MATLAB reference:")
print("=" * 75)

# ES3D beam (already verified)
verify_case("es1d_beam", "examples/es1d_beam/parameters.toml",
    "bo-matlab/examples/ver1/es1d_beam/bo_kwout_iem=0_J=8_N=1.txt", 0, "es3d")

# EM3D coldplasma (already verified)
verify_case("coldplasma", "examples/coldplasma/parameters.toml",
    "bo-matlab/examples/ver1/coldplasma/bo_kwout_iem=1_J=8_N=1.txt", 0, "em3d")

# EM3D beammode
verify_case("beammode", "examples/beammode/parameters.toml",
    "bo-matlab/examples/ver1/beammode/bo_kwout_iem=1_J=8_N=1.txt", 0, "em3d")

# EM3D loss_cone_mirror
verify_case("loss_cone_mirror", "examples/loss_cone_mirror/parameters.toml",
    "bo-matlab/examples/ver1/loss_cone_mirror/bo_kwout_iem=1_J=8_N=3.txt", 0, "em3d")

# EM3D perpbeam
verify_case("perpbeam", "examples/perpbeam/parameters.toml",
    "bo-matlab/examples/ver1/perpbeam/bo_kwout_iem=1_J=8_N=1.txt", 0, "em3d")

# EM3D ringbeam
verify_case("ringbeam", "examples/ringbeam/parameters.toml",
    "bo-matlab/examples/ver1/ringbeam_Umeda12/bo_kwout_iem=1_J=8_N=8.txt", 0, "em3d")

# Darwin
verify_case("Darwin EM", "examples/Darwin/parameters.toml",
    "bo-matlab/examples/ver1/Darwin/bo_kwout_iem=1_J=8_N=1.txt", 0, "em3d")

# Fluid
verify_case("fluid", "examples/fluid/parameters.toml",
    "bo-matlab/output/fhmm/bo_kwout_iem=3_S=2_fluid.txt", 0, "fluid")

print("=" * 75)
