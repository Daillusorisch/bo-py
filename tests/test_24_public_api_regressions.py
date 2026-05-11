"""Regression tests for public API breakages found during review."""

from __future__ import annotations

import numpy as np
from bo.config.constants import reset_to_si
from conftest import derived_setup_from_config


def _build_es1d_setup():
    reset_to_si()
    _, species_data, losscone_data, _, _ = derived_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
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
    from bo.public import load_simulation_config
    from bo.simulation import run_simulation

    sim = load_simulation_config("examples/coldplasma/parameters.toml")
    results = run_simulation(sim)

    assert "omega" in results
    assert results["omega"].size > 0


def test_public_module_exposes_needed_functions():
    import bo.public as public
    from bo.public import load_simulation_config, run_simulation

    sim = load_simulation_config("examples/coldplasma/parameters.toml")
    results = run_simulation(sim)

    assert len(sim.species) > 0
    assert results["omega"].size > 0
    assert not hasattr(public, "load_config")
    assert not hasattr(public, "SimulationParams")
    assert not hasattr(public, "SpeciesParams")


def test_load_simulation_config_does_not_use_legacy_config_conversion(monkeypatch):
    from bo.core.public_models import SimulationConfig
    from bo.public import load_simulation_config

    def fail_from_legacy(_params):
        raise AssertionError("load_simulation_config should build SimulationConfig directly")

    monkeypatch.setattr(SimulationConfig, "from_legacy", fail_from_legacy)

    sim = load_simulation_config("examples/coldplasma/parameters.toml")

    assert isinstance(sim, SimulationConfig)
    assert len(sim.species) == 2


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
