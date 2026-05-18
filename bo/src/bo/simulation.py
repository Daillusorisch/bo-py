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
from bo.core.semantics import legacy_model_id
from bo.core.solve import build_solver_matrix
from bo.post.plot import plot_all
from bo.solvers.base import build_scan_grid, sweep_parameters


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
    norm = {
        "wn": derived.normalization.frequency,
        "kn": derived.normalization.wavenumber,
    }

    species = derived.solver_species
    distribution = derived.distribution_state
    S = len(species)
    wn = norm["wn"]
    kn = norm["kn"]
    print(f"wn = {wn:.4e} rad/s, kn = {kn:.4e} 1/m")

    # --- Mode selection ---
    model = sim.model
    legacy_iem = legacy_model_id(model)
    print(f"model = {model}", end="")
    if model == "em3d":
        print(", electromagnetic KINETIC run")
    elif model == "darwin":
        print(", Darwin (magnetoinductive) run")
    elif model == "es3d":
        print(", electrostatic KINETIC run")
    elif model == "fluid":
        print(", electromagnetic FLUID run")
    else:
        raise ValueError(f"Unknown solver model={model}")

    if model != "fluid":
        print(f"N = {sim.harmonics}, J = {sim.j_poles}")

    print(f"S = {S}, B0 = {sim.B0:.3g} T")
    for s, sp in enumerate(species):
        print(
            f"  sp{s + 1}: q={sp.charge_number:.0f}, "
            f"m={sp.mass_number:.4g}, n={sp.density:.3g}, "
            f"Tz={sp.temperature_parallel:.1f}eV, "
            f"Tp={sp.temperature_perp:.1f}eV, "
            f"wp={sp.plasma_frequency:.3e}, wc={sp.gyrofrequency:.3e}"
        )

    # --- Build scan grid ---
    grid = build_scan_grid(sim)
    npa = grid["npa"]
    npb = grid["npb"]
    print(f"Scan: npa={npa}, npb={npb}")

    # --- Determine matrix dimensions ---
    if model != "fluid":
        unmagnetized = [s for s in range(S) if not species[s].magnetized]
        Ns = np.zeros(S, dtype=int)
        Nss = np.zeros(S, dtype=int)
        for s in range(S):
            if s in unmagnetized:
                Ns[s] = distribution.nrsab[s]
            else:
                Ns[s] = 2 * sim.harmonics + 1
                Nss[s] = sim.harmonics
        SNJ = int(np.sum(Ns)) * sim.j_poles
        SNJ1 = SNJ + S
    else:
        SNJ = 0
        SNJ1 = 0

    if model in ("em3d", "darwin"):
        SNJ3 = 3 * SNJ1
        NN = SNJ3 + 6
    elif model == "es3d":
        NN = SNJ + 1
    elif model == "fluid":
        NN = 4 * S + 6
    else:
        NN = 1

    nw = NN if sim.sparse_mode == 0 else 10  # default nw for sparse mode
    wg = sim.initial_guess * wn

    # --- Define matrix builder ---
    def matrix_builder(kx, kz):
        return build_solver_matrix(sim, derived, kx, kz)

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
        "model": model,
        "betasz": species[0].beta_parallel if S > 0 else 0,
        "betasp": species[0].beta_perp if S > 0 else 0,
        "runtime": time.time() - t_start,
    }
    grid_info = {"npa": npa, "npb": npb, "iloga": sim.log_a, "ilogb": sim.log_b,
                 "ppa": grid["ppa"], "ppb": grid["ppb"]}

    # Build figstr
    theta_val = results["theta"][0, 0]
    iem_str = ""
    if sim.B0 != 0:
        iem_str = f"_iem={legacy_iem}"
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
