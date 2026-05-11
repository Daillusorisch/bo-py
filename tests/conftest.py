"""Shared pytest fixtures and utilities for BO verification tests."""
import os

import numpy as np
import pytest
from bo.config import constants as consts
from bo.config.constants import reset_to_si
from bo.config.io import load_config
from bo.config.normalize import compute_normalization
from bo.physics.fluid import compute_fluid_params
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.em3d_jax import build_em3d_matrix_jax
from bo.solvers.es3d import build_es3d_matrix
from bo.solvers.fluid import build_fluid_matrix

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(autouse=True)
def reset_constants():
    """Reset physical constants to SI before each test."""
    reset_to_si()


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
    species_data,
    lc,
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
        wn = compute_normalization(species_data, "default")["wn"]
    theta_rad = theta_deg * np.pi / 180.0
    kz = np.cos(theta_rad) * k_norm * kn
    kx = np.sin(theta_rad) * k_norm * kn
    if kx < 1e-30:
        kx = 1e-30

    iem = sim.iem if iem_override is None else iem_override

    if iem in (1, 2):
        builder = build_em3d_matrix_jax if backend == "jax" else build_em3d_matrix
        M, MB = builder(kx, kz, species_data, lc, J=sim.J,
                        N_default=sim.N, iem=iem,
                        imethod=sim.imethod)
    elif iem == 0:
        if backend != "numpy":
            raise ValueError("JAX backend is only available for EM3D/Darwin solvers")
        M, _ = build_es3d_matrix(kx, kz, species_data, lc, J=sim.J,
                                 N_default=sim.N)
        MB = None
    elif iem == 3:
        if backend != "numpy":
            raise ValueError("JAX backend is only available for EM3D/Darwin solvers")
        fluid_data = compute_fluid_params(species_data, sim.gamma0_para,
                                          sim.gamma0_perp)
        M, _ = build_fluid_matrix(kx, kz, species_data, fluid_data, sim.B0)
        MB = None
    else:
        raise ValueError(f"Unknown iem={iem}")

    NN = M.shape[0]
    omega = _solve_eigenvalues(M, MB, sim.sp, nw=min(NN, 100),
                               wg=0.0, iem=iem, NN=NN)
    return omega / wn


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
    species_data,
    lc,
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

    for idx in range(min(max_points, len(matlab_k))):
        matches = {}
        compare_imag = abs(matlab_wi[idx]) > 1e-8 if use_imag is None else use_imag
        for backend in backends:
            omega = solve_at_point(
                sim,
                species_data,
                lc,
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
    species_data,
    lc,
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
    ml_idx = np.argsort(-matlab_wi)
    ml_sorted = matlab_wr[ml_idx] + 1j * matlab_wi[ml_idx]
    backend_sorted = {}

    for backend in backends:
        omega = solve_at_point(
            sim,
            species_data,
            lc,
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
    species_data,
    lc,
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
    matches = {}
    for backend in backends:
        omega = solve_at_point(
            sim,
            species_data,
            lc,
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


def build_species_lc(config_path, norm_mode="default", ion_indices=None,
                     iem_override=None):
    """Load config, compute species, loss cone. Returns (sim, sd, lc, wn, kn)."""
    sim = load_config(config_path)
    if iem_override is not None:
        sim.iem = iem_override
    sd = compute_species(sim.species, sim.B0, sim.munit)
    norm = compute_normalization(sd, norm_mode, ion_species_indices=ion_indices)
    wn, kn = norm["wn"], norm["kn"]

    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]

    return sim, sd, lc, wn, kn
