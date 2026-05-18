"""
Base solver: parameter scanning loop, eigenvalue solving, and result sorting.

Orchestrates the k/θ scanning, passes initial guess values between scan points,
calls the appropriate matrix builder, runs eig/eigs, and sorts results.

Reference: bo_kernel.m
"""

import numpy as np
from scipy.linalg import eig as dense_eig
from scipy.sparse.linalg import eigs as sparse_eigs

from bo.core.runtime import RuntimeConfig
from bo.core.semantics import ScanAxis, SolverModel


def build_scan_grid(sim: RuntimeConfig) -> dict:
    """Build the parameter scan grid from simulation parameters.

    Returns:
        dict with keys: pa, pb, npa, npb, ppa, ppb (meshgrid arrays).
    """
    pa1, pa2, dpa = sim.a_range
    pb1, pb2, dpb = sim.b_range

    npa = round((pa2 - pa1) / dpa) + 1
    pa = pa1 + np.arange(npa) * dpa

    if sim.axis_a == sim.axis_b:
        # 1D scan of pa
        npb = 1
        pb = np.array([pa[0]])
    else:
        # 2D scan
        npb = round((pb2 - pb1) / dpb) + 1
        pb = pb1 + np.arange(npb) * dpb

    ppa, ppb = np.meshgrid(pa, pb, indexing="ij")

    return {
        "pa": pa,
        "pb": pb,
        "npa": npa,
        "npb": npb,
        "ppa": ppa if npa > 1 else ppa.reshape(1, -1),
        "ppb": ppb if npa > 1 else ppb.reshape(1, -1),
    }


def param_to_kxz(par: np.ndarray, sim: RuntimeConfig, kn: float) -> tuple:
    """Convert scan parameters to kx, kz, k, theta.

    Args:
        par: length-6 array; par[0]=k/kn, par[1]=θ°, par[2]=kz/kn, par[3]=kx/kn.
        sim: Runtime parameters containing scan axis codes.
        kn: Normalized wavenumber.

    Returns:
        (kx, kz, k, theta) all in SI units.
    """
    k_norm = abs(par[0]) * kn
    axis_values = _scan_axis_values(par, sim)
    if sim.axis_a in ("kz", "kx") and sim.axis_b in ("kz", "kx"):
        kz = axis_values["kz"] * kn
        kx = axis_values["kx"] * kn
    else:
        theta_rad = axis_values["theta"] * np.pi / 180.0
        kz = np.cos(theta_rad) * k_norm
        kx = np.sin(theta_rad) * k_norm

    k = np.sqrt(kx**2 + kz**2)
    theta = np.angle(kz + 1j * kx) * 180.0 / np.pi

    return kx, kz, k, theta


def _scan_axis_values(par: np.ndarray, sim: RuntimeConfig) -> dict[ScanAxis, float]:
    del sim
    return {
        "wavenumber": par[0],
        "theta": par[1],
        "kz": par[2],
        "kx": par[3],
    }


def sweep_parameters(
    sim: RuntimeConfig,
    kn: float,
    wn: float,
    build_matrix_fn,
    NN: int,
    nw: int,
    wg: complex,
) -> dict:
    """Main parameter sweep loop.

    Scans over (pa, pb) grid, builds the eigenvalue matrix, solves for ω,
    sorts by growth rate, and passes initial guesses between adjacent scan points.

    Args:
        sim: Simulation parameters.
        kn: Normalized wavenumber (1/m).
        wn: Normalized frequency (rad/s).
        build_matrix_fn: Callable (kx, kz, species_data, J, N, ...) -> (M, MB_or_None).
        NN: Matrix dimension.
        nw: Number of eigenvalues to find per point.
        wg: Initial guess for ω (rad/s).

    Returns:
        dict with keys: omega (shape npa,npb,nw), kx, kz, k, theta (shape npa,npb).
    """
    grid = build_scan_grid(sim)
    pa = grid["pa"]
    pb = grid["pb"]
    npa = grid["npa"]
    npb = grid["npb"]

    # Storage
    omega_all = np.zeros((npa, npb, nw), dtype=complex)
    kx_all = np.zeros((npa, npb))
    kz_all = np.zeros((npa, npb))
    k_all = np.zeros((npa, npb))
    theta_all = np.zeros((npa, npb))

    par = np.zeros(6)

    for jpa in range(npa):
        for jpb in range(npb):
            # Determine parameter values
            if sim.log_a:
                _set_scan_axis_value(par, sim.axis_a, 10.0 ** pa[jpa])
            else:
                _set_scan_axis_value(par, sim.axis_a, pa[jpa])

            if sim.axis_a != sim.axis_b:
                if sim.log_b:
                    _set_scan_axis_value(par, sim.axis_b, 10.0 ** pb[jpb])
                else:
                    _set_scan_axis_value(par, sim.axis_b, pb[jpb])

            # Convert to physical coordinates
            kx, kz, k, theta = param_to_kxz(par, sim, kn)
            kx_all[jpa, jpb] = kx
            kz_all[jpa, jpb] = kz
            k_all[jpa, jpb] = k
            theta_all[jpa, jpb] = theta

            # Build the eigenvalue matrix
            M, MB = build_matrix_fn(kx, kz)

            # Solve eigenvalues
            omega = _solve_eigenvalues(M, MB, sim.sparse_mode, nw, wg, sim.model, NN)

            # Sort by growth rate (descending imaginary part)
            idx = np.argsort(-omega.imag)
            omega = omega[idx]
            omega_all[jpa, jpb, :] = omega[:nw]

            # Update initial guess for next point
            if sim.sparse_mode == 2:
                wg = omega[0]
            else:
                wg = omega[0]

            if jpb == 0:
                wg_save = wg

        wg = wg_save  # reset for next jpa row

    return {
        "omega": omega_all,
        "kx": kx_all,
        "kz": kz_all,
        "k": k_all,
        "theta": theta_all,
    }


def _set_scan_axis_value(par: np.ndarray, axis: ScanAxis, value: float) -> None:
    index = {"wavenumber": 0, "theta": 1, "kz": 2, "kx": 3}[axis]
    par[index] = value


def _solve_eigenvalues(
    M,
    MB,
    sp: int,
    nw: int,
    wg: complex,
    model: SolverModel,
    NN: int,
):
    """Solve the eigenvalue problem λX = MX or λ MB X = MX.

    Args:
        M: Main matrix (sparse or dense).
        MB: Mass matrix for Darwin model (None for others).
        sp: 0=all(dense), 1=sparse(nw around wg), 2=sparse(one per wg).
        nw: Number of eigenvalues.
        wg: Initial guess frequency (rad/s).
        model: Solver model name.
        NN: Matrix dimension.

    Returns:
        1D array of complex eigenvalues (length min(nw, NN)).
    """
    if sp == 0:
        # All eigenvalues (dense)
        M_dense = M.toarray() if hasattr(M, "toarray") else M
        if model == "darwin" and MB is not None:
            MB_dense = MB.toarray() if hasattr(MB, "toarray") else MB
            # Use eig(MB, M) → 1/eigenvalue to handle singular MB
            mu = dense_eig(MB_dense, M_dense)[0]
            omega = 1.0 / mu
            omega = omega[np.isfinite(omega)]  # filter inf from singular MB
        else:
            omega = np.linalg.eigvals(M_dense)
        return omega

    elif sp == 1:
        # Sparse: nw eigenvalues around wg
        k = min(nw, NN - 2)
        if k < 1:
            k = 1
        if model == "darwin":
            omega, _ = sparse_eigs(M, M=MB, k=k, sigma=wg * 0.999)
        else:
            omega, _ = sparse_eigs(M, k=k, sigma=wg * 0.999)
        return omega

    else:  # sp == 2
        # Sparse: 1 eigenvalue per wg in list
        if hasattr(wg, "__len__"):
            results = []
            for w in wg:
                k = 1
                if model == "darwin":
                    om, _ = sparse_eigs(M, M=MB, k=k, sigma=w * 0.999)
                else:
                    om, _ = sparse_eigs(M, k=k, sigma=w * 0.999)
                results.append(om[0])
            return np.array(results)
        else:
            if model == "darwin":
                om, _ = sparse_eigs(M, M=MB, k=1, sigma=wg * 0.999)
            else:
                om, _ = sparse_eigs(M, k=1, sigma=wg * 0.999)
            return np.array([om[0]])
