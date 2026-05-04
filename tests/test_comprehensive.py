"""Comprehensive verification: all BO examples against MATLAB reference."""
import numpy as np
from bo.config.io import load_config
from bo.config import constants
from bo.config.constants import reset_to_si
from bo.config.normalize import compute_normalization
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.physics.fluid import compute_fluid_params
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def verify_case(name, config_path, matlab_kwout, norm_mode, k_idx=0, theta_deg=0, ion_indices=None, iem_override=None):
    """Verify a single case against MATLAB reference."""
    reset_to_si()
    sim = load_config(config_path)
    if iem_override is not None:
        sim.iem = iem_override
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    S = len(species_data)

    norm = compute_normalization(species_data, norm_mode, ion_species_indices=ion_indices)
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

    try:
        raw = np.loadtxt(matlab_kwout, skiprows=1)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        ml_data = raw
        ncols = ml_data.shape[1]
        if ncols < 2:
            print(f"  {name}: SKIP (empty MATLAB file)")
            return False
    except Exception as e:
        print(f"  {name}: SKIP ({e})")
        return False

    if k_idx >= len(ml_data):
        print(f"  {name}: SKIP (k_idx={k_idx} out of range, {len(ml_data)} points)")
        return False

    ml_k = ml_data[k_idx, 0]
    ml_wr = ml_data[k_idx, 1]
    ml_wi = ml_data[k_idx, 2] if ncols > 2 else 0.0
    ml_growing = ml_wi > 1e-6

    theta_rad = theta_deg * np.pi / 180.0
    kz = np.cos(theta_rad) * ml_k * kn
    kx = np.sin(theta_rad) * ml_k * kn
    if kx < 1e-30:
        kx = 1e-30

    if sim.iem in (1, 2):
        M, MB = build_em3d_matrix(kx, kz, species_data, lc, J=sim.J, N_default=sim.N, iem=sim.iem, imethod=sim.imethod)
        NN = M.shape[0]
    elif sim.iem == 0:
        M, _ = build_es3d_matrix(kx, kz, species_data, lc, J=sim.J, N_default=sim.N)
        MB = None
        NN = M.shape[0]
    elif sim.iem == 3:
        fluid_data = compute_fluid_params(species_data, sim.gamma0_para, sim.gamma0_perp)
        M, _ = build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
        MB = None
        NN = M.shape[0]
    else:
        return False

    omega = _solve_eigenvalues(M, MB, sim.sp, nw=min(NN, 100), wg=0.0, iem=sim.iem, NN=NN)
    w_norm = omega / wn

    best = None
    best_diff = float("inf")

    for w in w_norm:
        diff = abs(w.real - ml_wr) + (abs(w.imag - ml_wi) if ml_growing else 0)
        if diff < best_diff:
            best_diff = diff
            best = w

    if best is None:
        print(f"  {name}: FAIL (no eigenvalues)")
        return False

    max_allowed = 0.1 if not ml_growing else 0.01
    passed = best_diff < max_allowed

    status = "OK" if passed else "FAIL"
    marker = " [growing]" if best.imag > 1e-6 else ""
    print(f"  {status:6s} {name:25s} k={ml_k:.4f}  py=({best.real:.6f},{best.imag:.6e})  ml=({ml_wr:.6f},{ml_wi:.6e})  diff={best_diff:.2e}{marker}")

    return passed


print("=" * 80)
print("COMPREHENSIVE BO VERIFICATION (all examples against MATLAB)")
print("=" * 80)

results = {}

# 1. coldplasma (EM3D) — already verified
results["coldplasma (EM3D)"] = verify_case(
    "coldplasma", "examples/coldplasma/parameters.toml",
    "bo-matlab/examples/ver1/coldplasma/bo_kwout_iem=1_J=8_N=1.txt",
    "default", 0)

# 2. es1d_beam (ES3D) — already verified
results["es1d_beam (ES3D)"] = verify_case(
    "es1d_beam", "examples/es1d_beam/parameters.toml",
    "bo-matlab/examples/ver1/es1d_beam/bo_kwout_iem=0_J=8_N=1.txt",
    "total_wp", 0)

# 3. beammode (EM3D, 4 species)
results["beammode (EM3D)"] = verify_case(
    "beammode", "examples/beammode/parameters.toml",
    "bo-matlab/examples/ver1/beammode/bo_kwout_iem=1_J=8_N=1.txt",
    "default", 0)

# 4. loss_cone_mirror (EM3D, with loss cone)
results["loss_cone (EM3D)"] = verify_case(
    "loss_cone_mirror", "examples/loss_cone_mirror/parameters.toml",
    "bo-matlab/examples/ver1/loss_cone_mirror/bo_kwout_iem=1_J=8_N=3.txt",
    "default", 0)

# 5. perpbeam (SKIP - empty MATLAB file)
print("  perpbeam: SKIP (empty MATLAB output file)")

# 6. ringbeam (EM3D, vdr!=0, theta=40)
results["ringbeam (EM3D)"] = verify_case(
    "ringbeam", "examples/ringbeam/parameters.toml",
    "bo-matlab/examples/ver1/ringbeam_Umeda12/bo_kwout_iem=1_J=8_N=8.txt",
    "lambdaD_total", 0, theta_deg=40)

# 7. Darwin EM3D (iem=1, for reference)
results["Darwin EM3D"] = verify_case(
    "Darwin EM3D", "examples/Darwin/parameters.toml",
    "bo-matlab/examples/ver1/Darwin/bo_kwout_iem=1_J=8_N=1.txt",
    "wc_kn", 0, iem_override=1)

# 8. Darwin iem=2 (magnetoinductive Darwin model)
results["Darwin iem=2"] = verify_case(
    "Darwin iem=2", "examples/Darwin/parameters.toml",
    "bo-matlab/examples/ver1/Darwin/bo_kwout_iem=2_J=8_N=1.txt",
    "wc_kn", 0, iem_override=2)

# 9. es3d_losscone (ES3D)
results["es3d_losscone (ES3D)"] = verify_case(
    "es3d_losscone", "examples/es3d_losscone/parameters.toml",
    "bo-matlab/examples/ver1/es3d_losscone/bo_kwout_iem=0_J=8_N=4.txt",
    "lambdaD1", 0)

# 9. Muschietti17 (EM3D, mixed mag/unmag, normalized units, theta=50)
results["Muschietti17"] = verify_case(
    "Muschietti17", "examples/Muschietti17/parameters.toml",
    "bo-matlab/examples/ver1/Muschietti17/bo_kwout_iem=1_J=8_N=3.txt",
    "wpi_kn", 0, theta_deg=50, ion_indices=[0, 1])

# 10. fluid (iem=3, multi-fluid EM)
results["fluid (FLUID)"] = verify_case(
    "fluid", "examples/fluid/parameters.toml",
    "bo-matlab/output/fhmm/bo_kwout_iem=3_S=2_fluid.txt",
    "default", 0)

print("=" * 80)
passed = sum(1 for v in results.values() if v)
total = len(results)
print(f"RESULTS: {passed}/{total} cases passed")

if passed == total:
    print("ALL CASES VERIFIED SUCCESSFULLY!")
