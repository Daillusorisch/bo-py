"""Regression tests for public API breakages found during review."""

from __future__ import annotations

import importlib.util

import numpy as np
from conftest import plasma_setup_from_config


def _build_es1d_setup():
    _, plasma, _, _ = plasma_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    kn = np.sqrt(np.sum(1.0 / np.array([sp.debye_length for sp in plasma.solver_species]) ** 2))
    return plasma, kn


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
    from bo.public import load_config, load_simulation_config, run_simulation

    sim = load_config("examples/coldplasma/parameters.toml")
    results = run_simulation(sim)

    assert len(sim.species) > 0
    assert results["omega"].size > 0
    assert public.load_config is load_simulation_config
    assert not hasattr(public, "SimulationParams")
    assert not hasattr(public, "SpeciesParams")


def test_load_simulation_config_does_not_use_legacy_config_conversion():
    from bo.core.public_models import SimulationConfig
    from bo.public import load_simulation_config

    sim = load_simulation_config("examples/coldplasma/parameters.toml")

    assert isinstance(sim, SimulationConfig)
    assert len(sim.species) == 2


def test_legacy_config_params_module_removed():
    assert importlib.util.find_spec("bo.config.params") is None


def test_wavek_parallel_coordinates_match_bo_parallel_root():
    from bo.backends.jax import make_dense_em3d_matrix, tracked_eigval
    from wavek.verify import verify_root

    _config, plasma, _wn, kn = plasma_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )
    k_par = 0.01 * kn
    k_perp = 1e-30

    bo_matrix = make_dense_em3d_matrix(k_perp, k_par, plasma, J=8, N_default=1)
    omega_jax = tracked_eigval(bo_matrix, "growing")
    omega = complex(float(omega_jax.real), float(omega_jax.imag))

    result = verify_root(k_par, k_perp, omega, plasma, J=8, N_default=1)

    assert result["residual"] < 1e-6


def test_jax_dense_em3d_eigvals_function_runs_single_point():
    from bo.backends.jax import make_dense_em3d_eigvals_function

    _config, plasma, _wn, kn = plasma_setup_from_config(
        "examples/es1d_beam/parameters.toml",
        "total_wp",
    )

    solve = make_dense_em3d_eigvals_function(plasma, J=8, N_default=1)
    omega = np.asarray(solve(1e-30, 0.01 * kn))

    assert omega.size > 0
    assert np.isfinite(omega).all()


def test_compute_polarization_kinetic_does_not_raise():
    from bo.post.polarization import compute_polarization

    plasma, _ = _build_es1d_setup()
    snj1 = 2
    snj3 = 3 * snj1
    vector = np.ones(snj3 + 6, dtype=complex)

    pol = compute_polarization(
        vector,
        kx=1e-30,
        kz=1e-3,
        solver_species=[plasma.solver_species[0]],
        Ns_list=np.array([1]),
        J=1,
        S=1,
        model="em3d",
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
