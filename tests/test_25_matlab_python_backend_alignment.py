"""Jin 2024 MATLAB/Python backend alignment."""

from __future__ import annotations

import numpy as np
from bo.solvers.base import _solve_eigenvalues
from bo.solvers.em3d import build_em3d_matrix
from bo.solvers.em3d_jax import build_em3d_matrix_jax


def test_jin2024_numpy_backend_matches_matlab_export():
    import importlib.util
    from pathlib import Path

    import scipy.io

    path = Path("examples/reproduce_jin2024.py").resolve()
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    jin = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(jin)

    matlab = scipy.io.loadmat("output/jin2024_matlab_results.mat")
    ml_k = np.ravel(matlab["k_norm"])
    idx = int(np.argmin(np.abs(ml_k - 0.19)))

    species_data, losscone_data, wn, kn = jin.build_table1_species(6.5e-9)
    theta = np.radians(30.0)
    k = float(ml_k[idx] * kn)
    matrix, mass_matrix = build_em3d_matrix(
        k * np.sin(theta),
        k * np.cos(theta),
        species_data,
        losscone_data,
        J=8,
        N_default=3,
        iem=1,
        imethod=1,
    )
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        0,
        nw=min(matrix.shape[0], 100),
        wg=0.0,
        iem=1,
        NN=matrix.shape[0],
    )
    mask = (np.abs(omega.real) < 3.0) & (omega.imag > 1e-10)
    mode = omega[mask][np.argmax(omega[mask].imag)] / wn

    assert abs(mode.real - float(np.ravel(matlab["wr_n"])[idx])) < 5e-5
    assert abs(mode.imag - float(np.ravel(matlab["wi_n"])[idx])) < 5e-5


def test_jin2024_jax_backend_matches_matlab_export():
    import importlib.util
    from pathlib import Path

    import scipy.io

    path = Path("examples/reproduce_jin2024.py").resolve()
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    jin = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(jin)

    matlab = scipy.io.loadmat("output/jin2024_matlab_results.mat")
    ml_k = np.ravel(matlab["k_norm"])
    idx = int(np.argmin(np.abs(ml_k - 0.19)))

    species_data, losscone_data, wn, kn = jin.build_table1_species(6.5e-9)
    theta = np.radians(30.0)
    k = float(ml_k[idx] * kn)
    matrix, mass_matrix = build_em3d_matrix_jax(
        k * np.sin(theta),
        k * np.cos(theta),
        species_data,
        losscone_data,
        J=8,
        N_default=3,
        iem=1,
        imethod=1,
    )
    omega = _solve_eigenvalues(
        matrix,
        mass_matrix,
        0,
        nw=min(matrix.shape[0], 100),
        wg=0.0,
        iem=1,
        NN=matrix.shape[0],
    )
    mask = (np.abs(omega.real) < 3.0) & (omega.imag > 1e-10)
    mode = omega[mask][np.argmax(omega[mask].imag)] / wn

    assert abs(mode.real - float(np.ravel(matlab["wr_n"])[idx])) < 5e-5
    assert abs(mode.imag - float(np.ravel(matlab["wi_n"])[idx])) < 5e-5
