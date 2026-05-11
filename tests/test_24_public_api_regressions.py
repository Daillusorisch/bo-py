"""Regression tests for public API breakages found during review."""

from __future__ import annotations

import numpy as np
from bo.config import constants as consts
from bo.config.constants import reset_to_si
from bo.config.io import load_config
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species


def _build_es1d_setup():
    reset_to_si()
    sim = load_config("examples/es1d_beam/parameters.toml")
    species_data = compute_species(sim.species, sim.B0, sim.munit)
    losscone_data = compute_losscone_params(
        np.array([sp["alphas"] for sp in species_data]),
        np.array([sp["Deltas"] for sp in species_data]),
        np.array([sp["Tps_SI"] for sp in species_data]),
        np.array([sp["ms_SI"] for sp in species_data]),
        np.array([sp["vdsr_SI"] for sp in species_data]),
        np.array([sp["wcs"] for sp in species_data]),
        consts.KB,
    )
    losscone_data["lmdTab"] = (
        np.array([sp["Tzs_SI"] for sp in species_data])[np.newaxis, :]
        / losscone_data["Tpsab"]
    )
    kn = np.sqrt(np.sum(1.0 / np.array([sp["lambdaD"] for sp in species_data]) ** 2))
    return species_data, losscone_data, kn


def test_run_simulation_public_entry_returns_results():
    from bo.simulation import run_simulation

    results = run_simulation("examples/coldplasma/parameters.toml")

    assert "omega" in results
    assert results["omega"].size > 0
    assert np.isfinite(results["omega"]).all()


def test_run_simulation_accepts_loaded_config_object():
    from bo.simulation import run_simulation

    sim = load_config("examples/coldplasma/parameters.toml")
    results = run_simulation(sim)

    assert "omega" in results
    assert results["omega"].size > 0


def test_public_module_exposes_needed_functions():
    from bo.public import load_config as public_load_config
    from bo.public import run_simulation

    sim = public_load_config("examples/coldplasma/parameters.toml")
    results = run_simulation(sim)

    assert sim.S > 0
    assert results["omega"].size > 0


def test_wavek_parallel_coordinates_match_bo_parallel_root():
    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval
    from wavek.verify import verify_root

    species_data, losscone_data, kn = _build_es1d_setup()
    k_par = 0.01 * kn
    k_perp = 1e-30

    bo_matrix = make_dense_M_jax(k_perp, k_par, species_data, losscone_data, J=8, N_default=1)
    omega_jax = tracked_eigval(bo_matrix, "growing")
    omega = complex(float(omega_jax.real), float(omega_jax.imag))

    result = verify_root(k_par, k_perp, omega, species_data, losscone_data, J=8, N_default=1)

    assert result["residual"] < 1e-6


def test_compute_polarization_kinetic_does_not_raise():
    from bo.post.polarization import compute_polarization

    species_data, _, _ = _build_es1d_setup()
    snj1 = 2
    snj3 = 3 * snj1
    vector = np.ones(snj3 + 6, dtype=complex)

    pol = compute_polarization(
        vector,
        kx=1e-30,
        kz=1e-3,
        species_data=[species_data[0]],
        Ns_list=np.array([1]),
        J=1,
        S=1,
        iem=1,
        SNJ1=snj1,
        SNJ3=snj3,
        ids0=np.array([1]),
        ids1=np.array([1]),
        omega=1.0 + 0.1j,
    )

    assert "dEx" in pol
    assert np.isfinite(pol["dns"][0])


def test_find_k_from_bins_reports_experimental_status():
    from wavek import find_k_from_bins

    result = find_k_from_bins(
        1.0,
        vdf_bins=np.ones((2, 2)),
        energy_edges=np.array([1.0, 2.0, 3.0]),
        pitch_edges=np.array([0.0, 90.0, 180.0]),
        B0=1e-9,
    )

    assert result["status"] in {"experimental", "not_implemented"}
