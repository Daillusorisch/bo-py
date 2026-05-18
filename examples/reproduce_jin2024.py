"""Reproduce the Jin et al. 2024 ApJ 975, 159 dispersion example.

The example is intentionally built on the typed BO configuration/plasma models
instead of the old MATLAB-shaped solver dictionaries.  The paper's Table 1
multi-component plasma is converted to a ``SimulationConfig``, then to a
``DerivedPlasma`` consumed directly by the EM3D NumPy or JAX backend.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse.linalg
from bo.core.public_models import ScanConfig, SimulationConfig, SolverConfig, Species
from bo.core.units import UnitSystem
from numpy import sqrt

UNITS = UnitSystem.si()
QE = UNITS.qe
ME = UNITS.me
MP = UNITS.mp
C = sqrt(UNITS.c2)
EPS0 = UNITS.epsilon0


def _vt_to_T(vt_ms: float, mass_kg: float) -> float:
    """Convert thermal speed to eV using vt = sqrt(2 e T / m)."""
    return mass_kg * vt_ms**2 / (2.0 * QE)


def _n_si(n_cm3: float) -> float:
    """Convert number density from cm^-3 to m^-3."""
    return n_cm3 * 1e6


def _vdc(v_kms: float) -> float:
    """Convert km/s to the BO drift convention v/c."""
    return v_kms * 1e3 / C


def build_table1_config(
    B0_T: float,
    enforce_neutrality: bool = False,
    backend: str = "numpy",
) -> SimulationConfig:
    """Build a public BO config from Jin 2024 Table 1.

    Role:
        Represents the fitted proton/electron populations as the public typed
        configuration consumed by BO.

    Formula:
        Table values are converted as

            n[m^-3] = N0[cm^-3] * 1e6
            T[eV] = m vt^2 / (2 e)
            v_d/c = vd[km/s] * 1e3 / c.

    Units:
        ``B0_T`` is Tesla. Density, temperature, and drift values in the
        returned config follow the active SI ``UnitSystem``.

    Branch assumptions:
        All Table 1 components are magnetized bi-Maxwellian distributions with
        alpha=1 and Delta=1. Optional neutrality rescales electron density only.

    Reference:
        Jin et al. 2024 ApJ 975, 159, Table 1.
    """
    return SimulationConfig(
        B0=B0_T,
        species=_build_table1_species(enforce_neutrality),
        solver=SolverConfig(
            model="em3d",
            backend=backend,
            harmonics=3,
            j_poles=8,
            assembly_method="magnetized_correction",
        ),
        scan=ScanConfig(
            axis_a="wavenumber",
            axis_b="wavenumber",
            a_range=(0.03, 0.50, 0.024736842105263157),
            b_range=(0.0, 0.0, 1.0),
        ),
        output_level=0,
        munit=MP,
    )


def _build_table1_species(enforce_neutrality: bool = False) -> tuple[Species, ...]:
    """Build typed public species rows from Jin 2024 Table 1."""
    species_list: list[Species] = []

    proton_rows = [
        (0.60, 20.0, 20.0, 458.0, 93.0),
        (1.50, 10.1, 10.0, 0.0175, -2.38),
        (0.90, 77.7, 87.4, 0.0412, -4.22),
        (0.346, 999.0, 895.0, 0.376, -55.7),
    ]
    for n_cm3, vtp, vt, vdp, vd in proton_rows:
        species_list.append(
            Species(
                charge_number=1.0,
                mass_number=1.0,
                density=_n_si(n_cm3),
                temperature_parallel=_vt_to_T(vt * 1e3, MP),
                temperature_perp=_vt_to_T(vtp * 1e3, MP),
                drift_parallel=_vdc(vd),
                ring_drift=_vdc(vdp),
            )
        )

    electron_mass_ratio = ME / MP
    electron_rows = [
        (3.59, 2.16, 2.21, 0.0367, 92.1),
        (0.535, 9.81, 12.7, 576.0, -125.0),
        (0.0315, 49.6, 72.1, 1143.0, -1014.0),
        (0.0099, 631.0, 7384.0, 13922.0, 19998.0),
        (0.0043, 9970.0, 4857.0, 18953.0, 16026.0),
    ]
    for n_cm3, vtp, vt, vdp, vd in electron_rows:
        species_list.append(
            Species(
                charge_number=-1.0,
                mass_number=electron_mass_ratio,
                density=_n_si(n_cm3),
                temperature_parallel=_vt_to_T(vt * 1e3, ME),
                temperature_perp=_vt_to_T(vtp * 1e3, ME),
                drift_parallel=_vdc(vd),
                ring_drift=_vdc(vdp),
            )
        )

    if enforce_neutrality:
        n_proton = sum(sp.density for sp in species_list if sp.charge_number > 0.0)
        n_electron = sum(sp.density for sp in species_list if sp.charge_number < 0.0)
        if n_electron > 0.0 and abs(n_proton - n_electron) > 1e-10 * n_proton:
            scale = n_proton / n_electron
            species_list = [
                replace(sp, density=sp.density * scale)
                if sp.charge_number < 0.0
                else sp
                for sp in species_list
            ]

    return tuple(species_list)


def build_table1_plasma(
    B0_T: float,
    enforce_neutrality: bool = False,
    backend: str = "numpy",
):
    """Return ``(DerivedPlasma, omega_cp, k_n)`` for the Jin 2024 setup.

    Role:
        Provides the typed plasma and paper-axis normalizations used by tests,
        plotting scripts, and the example's main calculation.

    Formula:
        The frequency axis uses the first proton component gyrofrequency,

            omega_cp = |q_p B0 / m_p|,

        and the wavenumber axis uses the first proton component inertial scale,

            k_n = omega_pi / c,
            omega_pi = sqrt(n_p e^2 / (epsilon0 m_p)).

    Units:
        ``omega_cp`` is rad/s and ``k_n`` is rad/m.

    Branch assumptions:
        The first proton row is the incident solar-wind proton component used by
        the paper's axis normalization.
    """
    config = build_table1_config(B0_T, enforce_neutrality=enforce_neutrality, backend=backend)
    plasma = config.to_plasma_state().derive()
    protons = [sp for sp in plasma.solver_species if sp.charge_number > 0.0]
    reference = protons[0] if protons else plasma.solver_species[0]
    omega_cp = abs(reference.gyrofrequency)
    omega_pi = sqrt(reference.density * QE**2 / (EPS0 * MP))
    return plasma, omega_cp, omega_pi / C


def _find_growing_mode(
    kpar: float,
    kperp: float,
    plasma,
    J: int,
    N: int,
    assembly_method: str,
    backend: str = "numpy",
) -> tuple[float, float]:
    """Return the real frequency and growth rate of the growing low-frequency mode.

    Role:
        Selects the fast-magnetosonic-like growing mode used for Figure 3(c).

    Formula:
        Builds the EM3D operator M(k_perp,k_parallel) and solves

            omega x = M x.

        Candidate modes are filtered by |Re(omega)| < 3 rad/s and Im(omega)>0;
        the returned mode maximizes Im(omega) in that filtered set.

    Units:
        ``kpar`` and ``kperp`` are rad/m. Returned frequencies are rad/s.

    Branch assumptions:
        The sparse shift ``sigma=1j`` targets proton-scale modes while avoiding
        high-frequency electron branches.
    """
    if backend == "jax":
        from bo.backends.jax import build_sparse_em3d_matrix as build_matrix
    elif backend == "numpy":
        from bo.solvers.em3d import build_em3d_matrix as build_matrix
    else:
        raise ValueError(f"Unknown backend: {backend}")

    matrix, mass_matrix = build_matrix(
        kperp,
        kpar,
        plasma,
        J=J,
        N_default=N,
        formulation="full_em",
        assembly_method=assembly_method,
    )

    try:
        omega, _ = scipy.sparse.linalg.eigs(
            matrix,
            M=mass_matrix,
            k=20,
            sigma=1.0j,
            maxiter=300,
            tol=1e-4,
        )
    except Exception:
        omega = np.linalg.eigvals(matrix.toarray())

    low_frequency = np.abs(omega.real) < 3.0
    growing = omega.imag > 1e-10
    if np.any(low_frequency & growing):
        candidates = omega[low_frequency & growing]
    elif np.any(low_frequency):
        candidates = omega[low_frequency]
    else:
        candidates = omega

    mode = candidates[np.argmax(candidates.imag)]
    return float(mode.real), float(mode.imag)


def compute_dispersion(
    plasma,
    k_values,
    theta_deg,
    J=8,
    N=3,
    assembly_method="magnetized_correction",
    backend: str = "numpy",
):
    """Compute the growing mode dispersion at a fixed wave normal angle.

    Role:
        Produces omega_r(k) and omega_i(k) arrays for Figure 3(c)-style plots.

    Formula:
        For each |k|,

            k_parallel = |k| cos(theta)
            k_perp     = |k| sin(theta),

        then ``_find_growing_mode`` selects the most unstable proton-scale mode.

    Units:
        ``k_values`` are rad/m. Outputs are rad/s.

    Branch assumptions:
        Mode selection is local at each k point; it does not trace a branch by
        eigenvector continuity.
    """
    theta_rad = np.radians(theta_deg)
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)

    omega_r = np.empty(len(k_values))
    omega_i = np.empty(len(k_values))
    for i, k_value in enumerate(k_values):
        kpar = float(k_value * cos_t)
        kperp = float(k_value * sin_t)
        omega_r[i], omega_i[i] = _find_growing_mode(
            kpar,
            kperp,
            plasma,
            J,
            N,
            assembly_method,
            backend=backend,
        )
    return omega_r, omega_i


def main() -> None:
    """Run the Jin 2024 Figure 3(c) reproduction and save a PNG."""
    title = "Jin et al. 2024 dispersion relation reproduction"
    print("=" * 60)
    print(title)
    print("=" * 60)

    B0 = 6.5e-9
    theta_deg = 30.0
    harmonics = 3
    assembly_method = "magnetized_correction"
    plasma, omega_cp, k_n = build_table1_plasma(B0)

    print("\nConfiguration:")
    print(f"  B0 = {B0 * 1e9:.1f} nT")
    print(f"  proton gyrofrequency f_cp = {omega_cp / (2 * np.pi):.4f} Hz")
    print(f"  omega_cp = {omega_cp:.4f} rad/s")
    print(f"  proton inertial length 1/k_n = {1 / k_n / 1e3:.1f} km")
    print(f"  k_n = {k_n:.6e} rad/m")
    for i, sp in enumerate(plasma.solver_species):
        species_name = "H+" if sp.charge_number > 0.0 else "e-"
        print(
            f"  Species {i} ({species_name}): "
            f"n={sp.density * 1e-6:.4f}/cm3, "
            f"Tpar={sp.temperature_parallel:.3f} eV, "
            f"Tperp={sp.temperature_perp:.3f} eV, "
            f"vpar={sp.drift_parallel:.4f} c, "
            f"vring={sp.ring_drift:.4f} c"
        )

    k_norm = np.linspace(0.03, 0.50, 20)
    k_si = k_norm * k_n

    print(f"\nComputing dispersion at theta={theta_deg:.0f} deg")
    omega_r, omega_i = compute_dispersion(
        plasma,
        k_si,
        theta_deg,
        J=8,
        N=harmonics,
        assembly_method=assembly_method,
    )
    wr_n = omega_r / omega_cp
    wi_n = omega_i / omega_cp

    idx = int(np.argmin(np.abs(k_norm - 0.19)))
    idx_max = int(np.argmax(wi_n))
    print("\nResults normalized by omega_cp and k_n:")
    print(f"  omega_r/omega_cp: [{wr_n.min():.4f}, {wr_n.max():.4f}]")
    print(f"  omega_i/omega_cp: [{wi_n.min():.4e}, {wi_n.max():.4e}]")
    print(f"  near k/k_n={k_norm[idx]:.2f}: wr={wr_n[idx]:.4f}, wi={wi_n[idx]:.4e}")
    print(f"  peak growth at k/k_n={k_norm[idx_max]:.3f}: wi={wi_n[idx_max]:.4e}")

    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(k_norm, wr_n, "b-", lw=1.5)
    ax1.axvline(x=0.19, color="gray", ls=":", alpha=0.5)
    ax1.scatter([0.19], [wr_n[idx]], color="red", s=60, zorder=5)
    ax1.set_xlabel(r"$k / k_n$  $(k_n = \omega_{pi} / c_0)$")
    ax1.set_ylabel(r"$\omega_r / \omega_{cp}$")
    ax1.set_title(fr"Real frequency ($\theta = {theta_deg:.0f}^\circ$)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(k_norm, wi_n, "m-", lw=1.5)
    ax2.axhline(y=0.0, color="gray", ls="--", alpha=0.5)
    ax2.scatter([0.19], [wi_n[idx]], color="red", s=60, zorder=5)
    ax2.set_xlabel(r"$k / k_n$  $(k_n = \omega_{pi} / c_0)$")
    ax2.set_ylabel(r"$\omega_i / \omega_{cp}$")
    ax2.set_title(fr"Growth rate ($\theta = {theta_deg:.0f}^\circ$)")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    outdir = "output"
    os.makedirs(outdir, exist_ok=True)
    fpath = os.path.join(outdir, "jin2024_fig3c_reproduction.png")
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {fpath}")


if __name__ == "__main__":
    main()
