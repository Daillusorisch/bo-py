"""
Top-level simulation orchestrator.

Assembles all modules: config → physics → solver → post-processing.
Provides a single `run_simulation()` entry point that mirrors the MATLAB bo_main.m workflow.
"""

import time

import numpy as np

from bo.config.constants import KB
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.config.params import SimulationParams
from bo.core.public_models import SimulationConfig
from bo.physics.fluid import compute_fluid_params
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species
from bo.post.plot import plot_all
from bo.solvers.base import build_scan_grid, sweep_parameters
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def run_simulation(config: str | SimulationParams | SimulationConfig) -> dict:
    """Run a complete BO simulation from a TOML configuration file.

    Args:
        config: Path to a TOML configuration file, a legacy ``SimulationParams``
            object, or a public ``SimulationConfig`` object.

    Returns:
        dict with all simulation results (omega, k, theta, polarization, etc.).
    """
    t_start = time.time()
    print("BO Python — Plasma Dispersion Relation Solver")
    print(f"Config: {config}")

    # --- Load configuration ---
    if isinstance(config, SimulationConfig):
        sim = config.to_legacy()
    elif isinstance(config, SimulationParams):
        sim = config
    else:
        sim = load_config(config)

    # --- Compute species physics ---
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    S = len(species_data)

    # --- Normalization ---
    norm = compute_normalization(
        species_data,
        sim.norm_mode,
        ion_species_indices=sim.ion_species_indices,
    )
    wn = norm["wn"]
    kn = norm["kn"]
    print(f"wn = {wn:.4e} rad/s, kn = {kn:.4e} 1/m")

    # --- Loss cone parameters ---
    alphas_arr = np.array([sp["alphas"] for sp in species_data])
    Deltas_arr = np.array([sp["Deltas"] for sp in species_data])
    Tps_arr = np.array([sp["Tps_SI"] for sp in species_data])
    ms_arr = np.array([sp["ms_SI"] for sp in species_data])
    vdsr_arr = np.array([sp["vdsr_SI"] for sp in species_data])
    wcs_arr = np.array([sp["wcs"] for sp in species_data])

    lcone_data = compute_losscone_params(
        alphas_arr, Deltas_arr, Tps_arr, ms_arr, vdsr_arr, wcs_arr, KB
    )

    # Fix lmdTab: Tzs/Tpsab for each sub-distribution
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in species_data])
    Tpsab = lcone_data["Tpsab"]
    lcone_data["lmdTab"] = Tzs_arr[np.newaxis, :] / Tpsab

    # --- Mode selection ---
    iem = sim.iem
    print(f"iem = {iem}", end="")
    if iem == 1:
        print(", electromagnetic KINETIC run")
    elif iem == 2:
        print(", Darwin (magnetoinductive) run")
    elif iem == 0:
        print(", electrostatic KINETIC run")
    elif iem == 3:
        print(", electromagnetic FLUID run")
    else:
        raise ValueError(f"Unknown iem={iem}")

    if iem != 3:
        print(f"N = {sim.N}, J = {sim.J}")

    print(f"S = {S}, B0 = {sim.B0:.3g} T")
    for s in range(S):
        sp = species_data[s]
        print(
            f"  sp{s+1}: q={sp['qs']:.0f}, m={sp['ms']:.4g}, n={sp['ns']:.3g}, "
            f"Tz={sp['Tzs']:.1f}eV, Tp={sp['Tps']:.1f}eV, "
            f"wp={sp['wps']:.3e}, wc={sp['wcs']:.3e}"
        )

    # --- Build scan grid ---
    grid = build_scan_grid(sim)
    npa = grid["npa"]
    npb = grid["npb"]
    print(f"Scan: npa={npa}, npb={npb}")

    # --- Determine matrix dimensions ---
    if iem != 3:
        jds = [s for s in range(S) if species_data[s]["magnetized"] == 0]
        Ns = np.zeros(S, dtype=int)
        Nss = np.zeros(S, dtype=int)
        for s in range(S):
            if s in jds:
                Ns[s] = lcone_data["nrsab"][s]
            else:
                Ns[s] = 2 * sim.N + 1
                Nss[s] = sim.N
        SNJ = int(np.sum(Ns)) * sim.J
        SNJ1 = SNJ + S
    else:
        SNJ = 0
        SNJ1 = 0

    if iem in (1, 2):
        SNJ3 = 3 * SNJ1
        NN = SNJ3 + 6
    elif iem == 0:
        NN = SNJ + 1
    elif iem == 3:
        NN = 4 * S + 6
    else:
        NN = 1

    nw = NN if sim.sp == 0 else 10  # default nw for sparse mode
    wg = sim.wg0 * wn

    # --- Define matrix builder ---
    def matrix_builder(kx, kz):
        if iem in (1, 2):
            return build_em3d_matrix(
                kx, kz, species_data, lcone_data,
                J=sim.J, N_default=sim.N, iem=iem, imethod=sim.imethod,
            )
        elif iem == 0:
            return build_es3d_matrix(
                kx, kz, species_data, lcone_data, J=sim.J, N_default=sim.N,
            )
        elif iem == 3:
            fluid_data = compute_fluid_params(
                species_data, sim.gamma0_para, sim.gamma0_perp
            )
            return build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
        else:
            raise ValueError(f"Unknown iem={iem}")

    # --- Parameter sweep ---
    print("Running parameter sweep...")
    t_sweep = time.time()
    results = sweep_parameters(
        sim, kn, wn, matrix_builder, NN, nw, wg,
    )
    t_sweep_elapsed = time.time() - t_sweep
    print(f"  Sweep completed in {t_sweep_elapsed:.1f}s")

    # Normalize results
    wwn = results["omega"] / wn
    # --- Plot all solutions ---
    sim_info = {
        "S": S,
        "N": sim.N,
        "J": sim.J,
        "iem": iem,
        "betasz": species_data[0]["betasz"] if S > 0 else 0,
        "betasp": species_data[0]["betasp"] if S > 0 else 0,
        "runtime": time.time() - t_start,
    }
    grid_info = {"npa": npa, "npb": npb, "iloga": sim.iloga, "ilogb": sim.ilogb,
                 "ppa": grid["ppa"], "ppb": grid["ppb"]}

    # Build figstr
    theta_val = results["theta"][0, 0]
    iem_str = ""
    if sim.B0 != 0:
        iem_str = f"_iem={iem}"
    figstr = f"S={S}_theta={theta_val:.4g}_{iem_str}_npa={npa}_npb={npb}_B0={sim.B0:.3g}_vdsz01={sim.species[0].vdz if S>0 else 0}"

    plot_all(wwn, grid["pa"], grid["pb"], sim.savepath, figstr, sim_info, grid_info)

    t_total = time.time() - t_start
    print(f"\nDone. Total time: {t_total:.1f}s")
    print(f"Results saved to {sim.savepath}")

    return results
