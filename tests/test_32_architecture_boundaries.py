"""Architecture-boundary tests for the public-functions refactor."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_dispersion_layer_does_not_import_em3d_jax_modules_directly():
    """EM3D backend choice should be hidden behind backend-owned functions."""
    source = Path("bo/src/bo/dispersion.py").read_text(encoding="utf-8")

    assert "em3d_jax" not in source
    assert "em3d_dense_jax" not in source


def test_wavek_runtime_does_not_import_em3d_jax_modules_directly():
    """WaveK should use BO public/backend functions, not solver internals."""
    wavek_sources = [
        path.read_text(encoding="utf-8")
        for path in Path("wavek/src/wavek").glob("*.py")
    ]

    for source in wavek_sources:
        assert "bo.solvers.em3d_jax" not in source
        assert "bo.solvers.em3d_dense_jax" not in source


@pytest.mark.backend("jax")
def test_jax_sparse_backend_uses_shared_em3d_builder():
    """JAX sparse should not duplicate EM3D species/harmonic assembly loops."""
    source = Path("bo/src/bo/backends/jax_em3d_sparse.py").read_text(encoding="utf-8")

    assert "build_em3d_matrix_with_backend" in source
    assert "for s in range(S)" not in source
    assert "for n in n_iter" not in source


def test_solver_math_modules_are_merged_into_solver_modules():
    """Solver formula blocks should live in the corresponding solver module."""
    solver_dir = Path("bo/src/bo/solvers")

    assert not list(solver_dir.glob("*_math.py"))


def test_fluid_species_field_couplings_use_block_assignment():
    """Fluid dv~E and dv~B couplings should be assigned as matrix blocks."""
    source = Path("bo/src/bo/solvers/fluid.py").read_text(encoding="utf-8")

    assert "M[ind + 1, SJ + 3] = block.dvx_bx" not in source
    assert "_set_species_field_blocks(" in source


@pytest.mark.backend("jax")
def test_jax_backend_does_not_keep_pure_pole_formula_wrappers():
    """JAX backend math should keep JAX-specific formulas, not generic forwarding."""
    source = Path("bo/src/bo/backends/jax_em3d_math.py").read_text(encoding="utf-8")

    assert "def magnetized_pole_terms(" not in source
    assert "def unmagnetized_pole_terms(" not in source


def test_solver_and_backend_layers_do_not_import_mutable_constants_system():
    """Core solver math should receive units explicitly instead of reading globals."""
    checked_paths = [
        *Path("bo/src/bo/solvers").glob("*.py"),
        *Path("bo/src/bo/backends").glob("*.py"),
        Path("bo/src/bo/config/normalize.py"),
    ]

    for path in checked_paths:
        source = path.read_text(encoding="utf-8")
        assert "from bo.config import constants" not in source, path
        assert "from bo.config.constants" not in source, path
        assert "import bo.config.constants" not in source, path


def test_mutable_constants_module_is_removed():
    """The old global-mutation constants system should not exist."""
    assert not Path("bo/src/bo/config/constants.py").exists()


def test_runtime_code_uses_typed_solver_state_not_removed_aliases():
    """Runtime paths should not reach into removed DerivedPlasma aliases."""
    checked_paths = [
        Path("bo/src/bo/core/solve.py"),
        Path("bo/src/bo/dispersion.py"),
        Path("bo/src/bo/simulation.py"),
        Path("wavek/src/wavek/api.py"),
    ]

    for path in checked_paths:
        source = path.read_text(encoding="utf-8")
        assert ".legacy_species" not in source, path
        assert ".losscone_state" not in source, path


def test_public_core_layer_has_no_old_alias_names():
    """Public core modules should not expose removed transitional aliases."""
    checked_paths = [
        Path("bo/src/bo/core/plasma.py"),
        Path("bo/src/bo/core/public_models.py"),
        Path("bo/src/bo/core/runtime.py"),
        Path("bo/src/bo/dispersion.py"),
        Path("bo/src/bo/eigensolve.py"),
        Path("bo/src/bo/public.py"),
    ]

    forbidden = ("LossConeState", "legacy_iem", "_LegacyModel", 'name = "legacy"')
    for path in checked_paths:
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, path


def test_wavek_runtime_uses_typed_plasma_not_solver_dict_arguments():
    """WaveK runtime should receive typed BO plasma state instead of solver dicts."""
    checked_paths = [
        Path("wavek/src/wavek/api.py"),
        Path("wavek/src/wavek/core.py"),
        Path("wavek/src/wavek/refine.py"),
        Path("wavek/src/wavek/verify.py"),
        Path("wavek/src/wavek/classify.py"),
    ]

    for path in checked_paths:
        source = path.read_text(encoding="utf-8")
        assert "species_data" not in source, path
        assert "lcone_data" not in source, path


def test_bo_public_runtime_uses_typed_plasma_not_solver_dict_arguments():
    """BO public runtime wrappers should pass typed plasma to solver adapters."""
    checked_paths = [
        Path("bo/src/bo/core/solve.py"),
        Path("bo/src/bo/dispersion.py"),
        Path("bo/src/bo/simulation.py"),
    ]

    for path in checked_paths:
        source = path.read_text(encoding="utf-8")
        assert "species_data" not in source, path
        assert "lcone_data" not in source, path
