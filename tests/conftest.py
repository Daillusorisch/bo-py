"""Shared pytest fixtures and utilities for BO verification tests."""
import os

import numpy as np
import pytest
from bo.core.runtime import runtime_config
from bo.core.semantics import em3d_formulation_for_model, solver_model_from_legacy_id
from bo.eigensolve import EigenSolveOptions, ScipyEigenSolver
from bo.public import EM3DModel, ES3DModel, FluidModel, SolverConfig, load_simulation_config

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
ALL_BACKENDS = ("numpy", "jax")
_SELECTED_BACKENDS = ALL_BACKENDS
BACKEND_TEST_NODEIDS = {
    "tests/test_24_public_api_regressions.py::test_wavek_parallel_coordinates_match_bo_parallel_root": "jax",
}


def pytest_addoption(parser):
    parser.addoption(
        "--backend",
        action="append",
        choices=ALL_BACKENDS,
        default=None,
        help=(
            "Limit backend-aware tests to one backend. Can be repeated; default runs both "
            "NumPy and JAX portions."
        ),
    )


def pytest_configure(config):
    global _SELECTED_BACKENDS
    selected = config.getoption("--backend") or list(ALL_BACKENDS)
    _SELECTED_BACKENDS = tuple(dict.fromkeys(selected))


def pytest_collection_modifyitems(config, items):
    selected = set(config.getoption("--backend") or ALL_BACKENDS)
    for item in items:
        if item.nodeid in BACKEND_TEST_NODEIDS:
            item.add_marker(pytest.mark.backend(BACKEND_TEST_NODEIDS[item.nodeid]))

        allowed = {
            marker.args[0]
            for marker in item.iter_markers(name="backend")
            if marker.args
        }
        if allowed and not (allowed & selected):
            item.add_marker(
                pytest.mark.skip(
                    reason=f"requires backend {sorted(allowed)}, selected {sorted(selected)}"
                )
            )


def selected_backends(backends=ALL_BACKENDS):
    return tuple(backend for backend in backends if backend in _SELECTED_BACKENDS)


def skip_if_no_selected_backend(backends):
    if not backends:
        pytest.skip(f"no selected backend for --backend={','.join(_SELECTED_BACKENDS)}")


@pytest.fixture(autouse=True)
def reset_constants():
    """Compatibility fixture kept for tests that relied on SI defaults."""
    yield


def load_kwout(filename):
    """Load MATLAB kwout file: (k_norm, wr_norm, wi_norm) for first traced branch."""
    path = os.path.join(FIXTURES_DIR, filename)
    raw = np.loadtxt(path, skiprows=1)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    return raw[:, 0], raw[:, 1], raw[:, 2]


def load_mat_eigenvalues(filename):
    """Load MATLAB .mat file with eigenvalues. Returns (wr_norm, wi_norm) arrays."""
    from scipy.io import loadmat
    path = os.path.join(FIXTURES_DIR, filename)
    ml = loadmat(path)
    omega = ml["omega"].flatten()
    wn = ml["wn"][0, 0]
    return omega.real / wn, omega.imag / wn


def solve_at_point(
    sim,
    plasma,
    k_norm,
    kn,
    theta_deg=0,
    wn=None,
    backend="numpy",
    iem_override=None,
):
    """Build matrix and solve eigenvalues at a single (k, theta) point.
    Returns complex eigenvalues normalized by wn.
    """
    if wn is None:
        wn = plasma.normalization.frequency
    theta_rad = theta_deg * np.pi / 180.0
    kz = np.cos(theta_rad) * k_norm * kn
    kx = np.sin(theta_rad) * k_norm * kn
    if kx < 1e-30:
        kx = 1e-30

    selected_model = runtime_config(sim).model if iem_override is None else solver_model_from_legacy_id(iem_override)

    config = sim
    if selected_model != runtime_config(config).model or backend != config.solver.backend:
        config = _with_solver(config, model=selected_model, backend=backend)

    if backend == "jax" and selected_model in ("em3d", "darwin"):
        from bo.backends.jax import build_sparse_em3d_matrix

        M, MB = build_sparse_em3d_matrix(
            kx,
            kz,
            plasma,
            J=config.solver.j_poles,
            N_default=config.solver.harmonics,
            formulation=em3d_formulation_for_model(config.solver.model),
            assembly_method=config.solver.assembly_method,
        )
        from bo.solvers.base import _solve_eigenvalues

        omega = _solve_eigenvalues(M, MB, runtime_config(config).sparse_mode, nw=min(M.shape[0], 100),
                                   wg=0.0, model=config.solver.model, NN=M.shape[0])
    else:
        model = _model_for(config)
        result = ScipyEigenSolver(EigenSolveOptions(use_sparse=False)).solve(
            model.build_operator(_wave_vector(kx, kz))
        )
        omega = result.omega
    return omega / wn


def _with_solver(config, *, model: str, backend: str):
    return type(config)(
        B0=config.B0,
        species=config.species,
        solver=SolverConfig(
            model=model,
            backend=backend,
            harmonics=config.solver.harmonics,
            j_poles=config.solver.j_poles,
            assembly_method=config.solver.assembly_method,
        ),
        scan=config.scan,
        output_level=config.output_level,
        savepath=config.savepath,
        munit=config.munit,
        units=config.units,
        normalization_mode=config.normalization_mode,
        ion_species_indices=config.ion_species_indices,
    )


def _model_for(config):
    if config.solver.model in ("em3d", "darwin"):
        return EM3DModel(config)
    if config.solver.model == "es3d":
        return ES3DModel(config)
    if config.solver.model == "fluid":
        return FluidModel(config)
    raise ValueError(f"Unknown model={config.solver.model}")


def _wave_vector(kx, kz):
    from bo.public import WaveVector

    return WaveVector(kx=float(kx), kz=float(kz))


def find_best_match(omega_norm, target_wr, target_wi=0.0, use_imag=False):
    """Find eigenvalue closest to target."""
    best, best_diff = None, float("inf")
    for w in omega_norm:
        diff = abs(w.real - target_wr)
        if use_imag and abs(target_wi) > 1e-8:
            diff += abs(w.imag - target_wi)
        if diff < best_diff:
            best_diff, best = diff, w
    return best, best_diff


def assert_kwout_backend_alignment(
    sim,
    plasma,
    kn,
    wn,
    fixture_name,
    max_points,
    matlab_tol,
    theta_deg=0.0,
    iem_override=None,
    backends=("numpy", "jax"),
    backend_tol=None,
    use_imag=None,
    message="MATLAB fixture mismatch",
):
    """Assert MATLAB kwout alignment for all requested Python EM3D backends."""
    matlab_k, matlab_wr, matlab_wi = load_kwout(fixture_name)
    backend_tol = matlab_tol if backend_tol is None else backend_tol
    backends = selected_backends(backends)
    skip_if_no_selected_backend(backends)

    for idx in range(min(max_points, len(matlab_k))):
        matches = {}
        compare_imag = abs(matlab_wi[idx]) > 1e-8 if use_imag is None else use_imag
        for backend in backends:
            omega = solve_at_point(
                sim,
                plasma,
                matlab_k[idx],
                kn,
                theta_deg=theta_deg,
                wn=wn,
                backend=backend,
                iem_override=iem_override,
            )
            best, diff = find_best_match(
                omega,
                matlab_wr[idx],
                matlab_wi[idx],
                use_imag=compare_imag,
            )
            assert best is not None, (
                f"{backend} {fixture_name} k={matlab_k[idx]:.4g}: no matching eigenvalue"
            )
            assert diff < matlab_tol, (
                f"{message}: {backend} {fixture_name} k={matlab_k[idx]:.4g}: "
                f"python={best.real:.6g}+{best.imag:.6g}j, "
                f"matlab={matlab_wr[idx]:.6g}+{matlab_wi[idx]:.6g}j, diff={diff:.2e}"
            )
            matches[backend] = best

        if "numpy" in matches and "jax" in matches:
            backend_diff = abs(matches["numpy"].real - matches["jax"].real)
            if compare_imag:
                backend_diff += abs(matches["numpy"].imag - matches["jax"].imag)
            assert backend_diff < backend_tol, (
                f"NumPy/JAX mismatch for {fixture_name} k={matlab_k[idx]:.4g}: "
                f"numpy={matches['numpy'].real:.6g}+{matches['numpy'].imag:.6g}j, "
                f"jax={matches['jax'].real:.6g}+{matches['jax'].imag:.6g}j, "
                f"diff={backend_diff:.2e}"
            )


def assert_mat_eigenvalue_backend_alignment(
    sim,
    plasma,
    kn,
    fixture_name,
    k_norm,
    theta_deg,
    max_modes,
    matlab_tol,
    backends=("numpy", "jax"),
    backend_tol=None,
):
    """Assert sorted eigenvalue alignment against a MATLAB .mat eigenvalue fixture."""
    matlab_wr, matlab_wi = load_mat_eigenvalues(fixture_name)
    backend_tol = matlab_tol if backend_tol is None else backend_tol
    backends = selected_backends(backends)
    skip_if_no_selected_backend(backends)
    ml_idx = np.argsort(-matlab_wi)
    ml_sorted = matlab_wr[ml_idx] + 1j * matlab_wi[ml_idx]
    backend_sorted = {}

    for backend in backends:
        omega = solve_at_point(
            sim,
            plasma,
            k_norm,
            kn,
            theta_deg=theta_deg,
            backend=backend,
        )
        py_sorted = omega[np.argsort(-omega.imag)]
        backend_sorted[backend] = py_sorted
        max_diff = 0.0
        for idx in range(min(max_modes, len(py_sorted), len(ml_sorted))):
            max_diff = max(max_diff, abs(py_sorted[idx].real - ml_sorted[idx].real))
        assert max_diff < matlab_tol, (
            f"{backend} max eigenvalue diff from MATLAB in {fixture_name}: {max_diff:.2e}"
        )

    if "numpy" in backend_sorted and "jax" in backend_sorted:
        max_backend_diff = 0.0
        for idx in range(
            min(max_modes, len(backend_sorted["numpy"]), len(backend_sorted["jax"]))
        ):
            max_backend_diff = max(
                max_backend_diff,
                abs(backend_sorted["numpy"][idx].real - backend_sorted["jax"][idx].real),
            )
        assert max_backend_diff < backend_tol, (
            f"NumPy/JAX max eigenvalue diff for {fixture_name}: {max_backend_diff:.2e}"
        )


def assert_growing_mode_backend_alignment(
    sim,
    plasma,
    kn,
    k_norm,
    theta_deg,
    target_wr,
    target_wi,
    wr_tol,
    wi_tol,
    backends=("numpy", "jax"),
    backend_tol=None,
):
    """Assert the most unstable mode matches a reference for all requested backends."""
    backend_tol = max(wr_tol, wi_tol) if backend_tol is None else backend_tol
    backends = selected_backends(backends)
    skip_if_no_selected_backend(backends)
    matches = {}
    for backend in backends:
        omega = solve_at_point(
            sim,
            plasma,
            k_norm,
            kn,
            theta_deg=theta_deg,
            backend=backend,
        )
        growing = [w for w in omega if w.imag > 1e-4]
        assert len(growing) >= 1, f"{backend}: no growing mode found"
        best = max(growing, key=lambda w: w.imag)
        assert abs(best.real - target_wr) < wr_tol, (
            f"{backend} growing mode wr={best.real:.6f} vs {target_wr:.6f}"
        )
        assert abs(best.imag - target_wi) < wi_tol, (
            f"{backend} growing mode wi={best.imag:.6e} vs {target_wi:.6e}"
        )
        matches[backend] = best

    if "numpy" in matches and "jax" in matches:
        backend_diff = abs(matches["numpy"] - matches["jax"])
        assert backend_diff < backend_tol, (
            f"NumPy/JAX growing-mode mismatch: "
            f"numpy={matches['numpy']:.6g}, jax={matches['jax']:.6g}, "
            f"diff={backend_diff:.2e}"
        )


def build_plasma_setup(config_path, norm_mode="default", ion_indices=None,
                       iem_override=None):
    """Load config and return typed plasma setup for verification tests."""
    config = load_simulation_config(config_path)
    if iem_override is not None:
        config = _with_solver(
            config,
            model=solver_model_from_legacy_id(iem_override),
            backend=config.solver.backend,
        )
    if norm_mode != config.normalization_mode or ion_indices is not None:
        config = type(config)(
            B0=config.B0,
            species=config.species,
            solver=config.solver,
            scan=config.scan,
            output_level=config.output_level,
            savepath=config.savepath,
            munit=config.munit,
            units=config.units,
            normalization_mode=norm_mode,
            ion_species_indices=tuple(ion_indices) if ion_indices is not None else None,
        )
    plasma = config.to_plasma_state().derive()
    wn, kn = plasma.normalization.frequency, plasma.normalization.wavenumber

    return config, plasma, wn, kn


def derived_setup_from_config(config_path, norm_mode="default", ion_indices=None):
    """Load a public config and return typed derived plasma for tests."""
    config, plasma, wn, kn = build_plasma_setup(
        config_path,
        norm_mode=norm_mode,
        ion_indices=ion_indices,
    )
    return config, plasma, wn, kn


def plasma_setup_from_config(config_path, norm_mode="default", ion_indices=None):
    """Load a public config and return typed derived plasma plus normalization."""
    config, plasma, wn, kn = build_plasma_setup(
        config_path,
        norm_mode=norm_mode,
        ion_indices=ion_indices,
    )
    return config, plasma, wn, kn
