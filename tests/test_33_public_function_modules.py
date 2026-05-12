"""Public module aliases promised by the architecture document."""

from __future__ import annotations


def test_bo_public_exposes_load_config_alias():
    from bo.public import SimulationConfig, load_config

    config = load_config("examples/coldplasma/parameters.toml")

    assert isinstance(config, SimulationConfig)
    assert len(config.species) == 2


def test_wavek_public_exposes_find_k_functions():
    import wavek.public as public

    assert public.find_k is not None
    assert public.find_k_for_observation is not None
    assert public.WaveObservation is not None


def test_architecture_document_public_import_paths_exist():
    """Examples in NEW_ARCHITECTURE_PUBLIC_FUNCTIONS should import directly."""
    import importlib

    for module_name in (
        "bo.core.config",
        "bo.core.species",
        "bo.distributions.ringbeam",
        "bo.dispersion.em3d",
        "bo.dispersion.es3d",
        "bo.dispersion.fluid",
        "bo.eigensolve.scipy",
        "bo.eigensolve.matching",
        "bo.io.config",
        "wavek.models.observation",
    ):
        assert importlib.import_module(module_name) is not None


def test_new_public_solve_at_signature_returns_eigen_result():
    from bo.core.config import SimulationConfig, SolverConfig
    from bo.core.species import Species
    from bo.core.wave import WaveVector
    from bo.eigensolve import EigenResult
    from bo.public import solve_at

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


def test_wavek_public_find_k_accepts_observation_object():
    from bo.core.config import SimulationConfig, SolverConfig
    from bo.core.species import Species
    from bo.core.wave import WaveVector
    from bo.public import solve_at
    from wavek.public import WaveObservation, find_k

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

    candidates = find_k(
        WaveObservation(omega=omega, plasma=config),
        grid_shape=(3, 3),
        refine=False,
        do_classify=False,
    )

    assert isinstance(candidates, list)
