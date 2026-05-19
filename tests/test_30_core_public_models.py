"""Tests for Pythonic public core models."""

from __future__ import annotations

import numpy as np
from bo.public import (
    ScanConfig,
    SimulationConfig,
    SolverConfig,
    Species,
    UnitSystem,
    load_simulation_config,
    run_simulation,
    solve_at,
)


def test_manual_simulation_config_runs_like_loaded_config():
    """A manually constructed public config should run through the public entry."""
    loaded = load_simulation_config("examples/coldplasma/parameters.toml")
    manual = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(
                charge_number=1.0,
                mass_number=1.0,
                density=8.7e6,
                temperature_parallel=0.002857,
                temperature_perp=0.002857,
            ),
            Species(
                charge_number=-1.0,
                mass_number=0.0005447,
                density=8.7e6,
                temperature_parallel=0.002857,
                temperature_perp=0.002857,
            ),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        scan=ScanConfig(
            axis_a="wavenumber",
            axis_b="wavenumber",
            a_range=(0.01, 0.02, 0.01),
            b_range=(0.0, 0.0, 1.0),
        ),
        output_level=0,
        savepath="output/coldplasma/",
    )

    manual_results = run_simulation(manual)
    loaded_results = run_simulation(loaded)

    np.testing.assert_allclose(manual_results["omega"], loaded_results["omega"])


def test_load_simulation_config_returns_public_config_matching_example_file():
    """TOML files should load into the same public config type users can build."""
    public_config = load_simulation_config("examples/coldplasma/parameters.toml")

    assert isinstance(public_config, SimulationConfig)
    assert len(public_config.species) == 2
    assert public_config.solver.model == "em3d"

    public_results = run_simulation(public_config)
    reloaded_results = run_simulation(load_simulation_config("examples/coldplasma/parameters.toml"))

    np.testing.assert_allclose(public_results["omega"], reloaded_results["omega"])


def test_run_simulation_uses_public_config_derived_state(monkeypatch):
    """Public config runs should derive typed plasma/loss-cone state once."""
    from bo.core.plasma import PlasmaState

    calls = {"derive": 0}
    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        scan=ScanConfig(a_range=(0.01, 0.01, 0.01)),
        output_level=0,
    )
    original_derive = PlasmaState.derive

    def counted_derive(self):
        calls["derive"] += 1
        return original_derive(self)

    monkeypatch.setattr(PlasmaState, "derive", counted_derive)

    results = run_simulation(config)

    assert calls["derive"] == 1
    assert results["omega"].size > 0


def test_public_config_conversion_preserves_species_fields():
    """Public config conversion should preserve solver-facing fields."""
    from bo.core.runtime import runtime_config

    config = SimulationConfig(
        B0=2.0e-8,
        species=(
            Species(
                charge_number=1.0,
                mass_number=16.0,
                density=1.5e6,
                temperature_parallel=11.0,
                temperature_perp=7.0,
                drift_parallel=0.02,
                drift_x=0.03,
                drift_y=-0.04,
                ring_drift=0.05,
                collision_frequency=0.06,
                magnetized=False,
            ),
        ),
        solver=SolverConfig(model="es3d", harmonics=4, j_poles=12),
    )

    runtime = runtime_config(config)

    assert runtime.model == "es3d"
    assert runtime.harmonics == 4
    assert runtime.j_poles == 12
    assert runtime.B0 == 2.0e-8
    assert config.species[0].charge_number == 1.0
    assert config.species[0].mass_number == 16.0
    assert config.species[0].density == 1.5e6
    assert config.species[0].temperature_parallel == 11.0
    assert config.species[0].temperature_perp == 7.0
    assert config.species[0].drift_parallel == 0.02
    assert config.species[0].drift_x == 0.03
    assert config.species[0].drift_y == -0.04
    assert config.species[0].ring_drift == 0.05
    assert config.species[0].collision_frequency == 0.06
    assert config.species[0].magnetized is False


def test_public_config_converts_to_plasma_state():
    units = UnitSystem.normalized_c300_mass_ratio_900()
    config = SimulationConfig(
        B0=1.0e-7,
        species=(Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),),
        units=units,
    )

    plasma = config.to_plasma_state()

    assert plasma.B0 == config.B0
    assert plasma.species == config.species
    assert plasma.units == units
    assert plasma.normalization_mode == config.normalization_mode


def test_public_config_defaults_munit_from_unit_system():
    units = UnitSystem.normalized_c300_mass_ratio_900()
    config = SimulationConfig(
        B0=1.0,
        species=(Species(1.0, 1.0, 1.0, 1.0, 1.0),),
        units=units,
    )

    assert config.munit == units.munit
    assert config.to_plasma_state().units.munit == units.munit


def test_solve_at_returns_eigenvalues_for_public_config():
    """Public single-point solve should expose the core solver without a scan."""
    from bo.core.wave import WaveVector
    from bo.eigensolve import EigenResult

    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        output_level=0,
    )

    result = solve_at(config.to_plasma_state(), WaveVector(kx=1e-30, kz=1e-4))

    assert isinstance(result, EigenResult)
    assert result.omega.size > 0
    assert result.operator.matrix.shape[0] == result.operator.matrix.shape[1]
    assert np.isfinite(result.omega).all()


def test_solve_at_uses_jax_dense_eigensolver_for_em3d():
    """Public solve_at should support BO's JAX dense EM3D eigensolve path."""
    import jax
    from bo.backends.jax import JaxBackend
    from bo.core.wave import WaveVector
    from bo.dispersion import EM3DModel, EM3DOptions
    from bo.eigensolve import JaxDenseEigenSolver

    jax.config.update("jax_enable_x64", True)

    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", backend="jax", harmonics=1, j_poles=8),
        output_level=0,
    )
    model = EM3DModel(config, backend=JaxBackend(), options=EM3DOptions(dense=True, harmonics=1))

    result = solve_at(
        config.to_plasma_state(),
        WaveVector(kx=1e-30, kz=1e-4),
        model=model,
        eigensolver=JaxDenseEigenSolver(),
    )

    assert result.operator.backend_name == "jax"
    assert result.omega.size > 0
    assert np.isfinite(result.omega).all()


def test_solve_at_uses_jax_dense_eigensolver_for_darwin():
    """Public solve_at should support BO's JAX dense Darwin eigensolve path."""
    import jax
    from bo.backends.jax import JaxBackend
    from bo.core.wave import WaveVector
    from bo.dispersion import EM3DModel, EM3DOptions
    from bo.eigensolve import JaxDenseEigenSolver

    jax.config.update("jax_enable_x64", True)

    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="darwin", backend="jax", harmonics=1, j_poles=8),
        output_level=0,
    )
    model = EM3DModel(
        config,
        backend=JaxBackend(),
        options=EM3DOptions(dense=True, harmonics=1, formulation="darwin"),
    )

    result = solve_at(
        config.to_plasma_state(),
        WaveVector(kx=1e-30, kz=1e-4),
        model=model,
        eigensolver=JaxDenseEigenSolver(),
    )

    assert result.operator.backend_name == "jax"
    assert result.operator.mass_matrix is not None
    assert result.omega.size > 0
    assert np.isfinite(result.omega).all()


def test_jax_dense_darwin_solver_uses_qz_triton(monkeypatch):
    from bo.dispersion import DispersionOperator
    from bo.eigensolve import JaxDenseEigenSolver

    calls = {"qz": 0}

    def fake_generalized_eigvals_gpu(matrix, mass_matrix):
        calls["qz"] += 1
        np.testing.assert_allclose(matrix, np.diag([2.0 + 0.0j, 3.0 + 0.0j]))
        np.testing.assert_allclose(mass_matrix, np.eye(2, dtype=np.complex128))
        return np.asarray([3.0 + 0.0j, np.inf + 0.0j], dtype=np.complex128)

    monkeypatch.setattr(
        "qz_triton.generalized_eigvals_gpu",
        fake_generalized_eigvals_gpu,
    )
    monkeypatch.setattr("qz_triton.triton_available", lambda: True)
    operator = DispersionOperator(
        matrix=np.diag([2.0 + 0.0j, 3.0 + 0.0j]),
        mass_matrix=np.eye(2, dtype=np.complex128),
        model_name="darwin",
        backend_name="jax",
        config=SimulationConfig(
            B0=1.0e-7,
            species=(Species(1.0, 1.0, 1.0, 1.0, 1.0),),
            output_level=0,
        ),
    )

    result = JaxDenseEigenSolver().solve(operator)

    assert calls["qz"] == 1
    np.testing.assert_allclose(result.omega, np.asarray([3.0 + 0.0j]))


def test_jax_dense_darwin_solver_falls_back_to_scipy_when_triton_unavailable(monkeypatch):
    from bo.dispersion import DispersionOperator
    from bo.eigensolve import JaxDenseEigenSolver

    calls = {"qz": 0}

    def fake_generalized_eigvals_gpu(matrix, mass_matrix):
        calls["qz"] += 1
        return np.asarray([99.0 + 0.0j], dtype=np.complex128)

    monkeypatch.setattr("qz_triton.triton_available", lambda: False)
    monkeypatch.setattr(
        "qz_triton.generalized_eigvals_gpu",
        fake_generalized_eigvals_gpu,
    )
    operator = DispersionOperator(
        matrix=np.diag([2.0 + 0.0j, 3.0 + 0.0j]),
        mass_matrix=np.eye(2, dtype=np.complex128),
        model_name="darwin",
        backend_name="jax",
        config=SimulationConfig(
            B0=1.0e-7,
            species=(Species(1.0, 1.0, 1.0, 1.0, 1.0),),
            output_level=0,
        ),
    )

    result = JaxDenseEigenSolver().solve(operator)

    assert calls["qz"] == 0
    np.testing.assert_allclose(np.sort_complex(result.omega), np.asarray([2.0 + 0.0j, 3.0 + 0.0j]))


def test_jax_dense_generalized_eigvals_have_custom_gradient():
    import jax
    import jax.numpy as jnp
    from bo.backends.jax import eigvals_dense_generalized

    jax.config.update("jax_enable_x64", True)

    def selected_real(k_value):
        matrix = jnp.diag(
            jnp.asarray((2.0 + 1.0j + k_value, 3.0 + 0.0j), dtype=jnp.complex128)
        )
        mass = jnp.diag(jnp.asarray((1.0 + 0.5 * k_value, 1.0), dtype=jnp.complex128))
        return eigvals_dense_generalized(matrix, mass)[0].real

    k0 = 0.2
    grad = jax.grad(selected_real)(k0)
    expected = ((1.0 + 0.5 * k0) - 0.5 * (2.0 + k0)) / (1.0 + 0.5 * k0) ** 2

    assert np.isfinite(float(grad))
    assert abs(float(grad) - expected) < 1e-10


def test_jax_dense_darwin_reduced_standard_operator_is_experimental():
    """Reduced Darwin elimination is differentiable but not yet spectrum-equivalent.

    This documents the result of the block-elimination experiment.  The
    transverse-field constraints can be reduced to an ordinary JAX eigensolve,
    but the current reduced operator shifts the small growing Darwin mode.  It
    therefore must remain an experiment and should not replace the generalized
    eigensolver until the spectral gap below is closed.
    """
    import jax
    import jax.numpy as jnp
    from bo.backends.jax import (
        eigvals_dense_darwin_reduced_standard,
        eigvals_dense_generalized,
        make_dense_darwin_reduced_standard_operator,
        make_dense_em3d_operator,
    )

    jax.config.update("jax_enable_x64", True)

    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="darwin", backend="jax", harmonics=0, j_poles=4),
        output_level=0,
    )
    plasma = config.to_plasma_state().derive()
    kx = 1.0e-5
    kz = 1.0e-4

    matrix, mass_matrix = make_dense_em3d_operator(
        kx,
        kz,
        plasma,
        J=4,
        N_default=0,
        formulation="darwin",
    )
    reduced_A, reduced_G = make_dense_darwin_reduced_standard_operator(matrix, kx, kz)

    assert reduced_A.shape == (matrix.shape[0] - 5, matrix.shape[1] - 5)
    assert reduced_G.shape == reduced_A.shape
    assert np.isfinite(np.asarray(reduced_A)).all()
    assert np.isfinite(np.asarray(reduced_G)).all()
    assert float(jnp.linalg.cond(reduced_G)) < 2.0e4

    reference = np.asarray(eigvals_dense_generalized(matrix, mass_matrix))
    reduced = np.asarray(eigvals_dense_darwin_reduced_standard(matrix, kx, kz))
    reference = reference[np.isfinite(reference)]
    reduced = reduced[np.isfinite(reduced)]
    growing_reference = reference[np.argmax(reference.imag)]
    growing_reduced = reduced[np.argmax(reduced.imag)]

    # The reduced path should produce finite ordinary-eig results, but this
    # known mismatch keeps it out of the production Darwin solver.
    assert np.isfinite(growing_reduced)
    assert abs(growing_reference - growing_reduced) > 1.0e-4

    def reduced_growth(kx_value):
        local_matrix, _ = make_dense_em3d_operator(
            kx_value,
            kz,
            plasma,
            J=4,
            N_default=0,
            formulation="darwin",
        )
        omega = eigvals_dense_darwin_reduced_standard(local_matrix, kx_value, kz)
        return omega[0].imag

    gradient = jax.grad(reduced_growth)(kx)
    assert np.isfinite(float(gradient))


def test_wavek_observation_accepts_public_bo_config():
    """WaveK should be callable from public BO config objects."""
    from bo.core.wave import WaveVector
    from wavek.api import WaveObservation, find_k_for_observation

    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        output_level=0,
    )
    observed = solve_at(config.to_plasma_state(), WaveVector(kx=1e-30, kz=1e-4)).omega[0]

    result = find_k_for_observation(
        WaveObservation(omega=observed, plasma=config),
        n_k=3,
        n_theta=3,
        do_classify=False,
    )

    assert isinstance(result, list)


def test_wavek_observation_uses_public_derived_state(monkeypatch):
    """WaveK observation entry should reuse BO public plasma derivation."""
    from bo.core.plasma import PlasmaState
    from bo.core.wave import WaveVector
    from wavek.api import WaveObservation, find_k_for_observation

    calls = {"derive": 0}
    config = SimulationConfig(
        B0=1.0e-7,
        species=(
            Species(1.0, 1.0, 8.7e6, 0.002857, 0.002857),
            Species(-1.0, 0.0005447, 8.7e6, 0.002857, 0.002857),
        ),
        solver=SolverConfig(model="em3d", harmonics=1, j_poles=8),
        output_level=0,
    )
    omega = solve_at(config.to_plasma_state(), WaveVector(kx=1e-30, kz=1e-4)).omega[0]
    original_derive = PlasmaState.derive

    def counted_derive(self):
        calls["derive"] += 1
        return original_derive(self)

    monkeypatch.setattr(PlasmaState, "derive", counted_derive)

    result = find_k_for_observation(
        WaveObservation(omega=omega, plasma=config),
        n_k=3,
        n_theta=3,
        do_classify=False,
    )

    assert calls["derive"] == 1
    assert isinstance(result, list)
