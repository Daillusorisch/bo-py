"""
Top-level simulation orchestrator.

Assembles all modules: config → physics → solver → post-processing.
Provides a single `run_simulation()` entry point that mirrors the MATLAB bo_main.m workflow.
"""

import time

import numpy as np

from bo.config.io import load_simulation_config
from bo.core.public_models import SimulationConfig
from bo.core.runtime import runtime_config
from bo.physics.fluid import compute_fluid_params
from bo.post.plot import plot_all
from bo.solvers.base import build_scan_grid, sweep_parameters
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix


def run_simulation(config: str | SimulationConfig) -> dict:
    """Run a complete BO simulation from a TOML configuration file.

    Args:
        config: Path to a TOML configuration file or a public
            ``SimulationConfig`` object.

    Returns:
        dict with all simulation results (omega, k, theta, polarization, etc.).
    """
    t_start = time.time()
    print("BO Python — Plasma Dispersion Relation Solver")
    print(f"Config: {config}")

    # --- Load configuration ---
    if not isinstance(config, SimulationConfig):
        config = load_simulation_config(config)

    sim = runtime_config(config)
    derived = config.to_plasma_state().derive()
    species_data = list(derived.legacy_species)
    norm = {
        "wn": derived.normalization.frequency,
        "kn": derived.normalization.wavenumber,
    }
    lcone_data = derived.losscone_state.legacy

    S = len(species_data)
    wn = norm["wn"]
    kn = norm["kn"]
    print(f"wn = {wn:.4e} rad/s, kn = {kn:.4e} 1/m")

    # --- Mode selection ---
    iem = sim.model_id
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
        print(f"N = {sim.harmonics}, J = {sim.j_poles}")

    print(f"S = {S}, B0 = {sim.B0:.3g} T")
    for s in range(S):
        sp = species_data[s]
        print(
            f"  sp{s + 1}: q={sp['qs']:.0f}, m={sp['ms']:.4g}, n={sp['ns']:.3g}, "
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
                Ns[s] = 2 * sim.harmonics + 1
                Nss[s] = sim.harmonics
        SNJ = int(np.sum(Ns)) * sim.j_poles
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

    nw = NN if sim.sparse_mode == 0 else 10  # default nw for sparse mode
    wg = sim.initial_guess * wn

    # --- Define matrix builder ---
    def matrix_builder(kx, kz):
        if iem in (1, 2):
            return build_em3d_matrix(
                kx, kz, species_data, lcone_data,
                J=sim.j_poles, N_default=sim.harmonics, iem=iem, imethod=sim.method,
            )
        elif iem == 0:
            return build_es3d_matrix(
                kx, kz, species_data, lcone_data, J=sim.j_poles, N_default=sim.harmonics,
            )
        elif iem == 3:
            fluid_data = compute_fluid_params(
                species_data, sim.gamma_parallel, sim.gamma_perp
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
        "N": sim.harmonics,
        "J": sim.j_poles,
        "iem": iem,
        "betasz": species_data[0]["betasz"] if S > 0 else 0,
        "betasp": species_data[0]["betasp"] if S > 0 else 0,
        "runtime": time.time() - t_start,
    }
    grid_info = {"npa": npa, "npb": npb, "iloga": sim.log_a, "ilogb": sim.log_b,
                 "ppa": grid["ppa"], "ppb": grid["ppb"]}

    # Build figstr
    theta_val = results["theta"][0, 0]
    iem_str = ""
    if sim.B0 != 0:
        iem_str = f"_iem={iem}"
    drift0 = config.species[0].drift_parallel if S > 0 else 0
    figstr = (
        f"S={S}_theta={theta_val:.4g}_{iem_str}_npa={npa}_npb={npb}_"
        f"B0={sim.B0:.3g}_vdsz01={drift0}"
    )

    plot_all(wwn, grid["pa"], grid["pb"], sim.savepath, figstr, sim_info, grid_info)

    t_total = time.time() - t_start
    print(f"\nDone. Total time: {t_total:.1f}s")
    print(f"Results saved to {sim.savepath}")

    return results
