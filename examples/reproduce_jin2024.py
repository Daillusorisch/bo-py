"""
Reproduce Jin et al. 2024 (ApJ 975, 159): 30 s waves upstream of Martian bow shock.

Reference: Jin, T., Ni, B., Fu, S., et al. 2024, ApJ, 975, 159
DOI: 10.3847/1538-4357/ad7b34

Method (follows paper exactly):
  - Bi-Maxwellian VDF fits from Table 1 (4 H+ + 5 e- components)
  - PDRK kinetic dispersion solver: J=8, N=3, full EM (iem=1)
  - Normalization: omega by proton gyrofrequency ω_cp, k by k_n = ω_pi/c₀
  - Wave normal angle θ = 30° (from wavelet analysis)

Performance optimizations (no physics changes):
  1. scipy.sparse.linalg.eigs with sigma-shift near origin → targets
     low-frequency proton-scale modes, skipping high-freq electron modes
  2. Pre-compute k_par/k_perp projection once per k, no redundant trig
  3. CSR sparse matrix → fast Arnoldi iteration (only k × matrix-vector products)
"""

import numpy as np
import scipy.sparse.linalg
from bo.config import constants as consts
from bo.config.constants import reset_to_si
from bo.config.params import SpeciesParams
from bo.core.public_models import ScanConfig, SimulationConfig, SolverConfig, Species
from bo.physics.losscone import compute_losscone_params
from bo.physics.species import compute_species
from numpy import sqrt

QE = consts.QE
ME = consts.ME
MP = consts.MP
C = sqrt(consts.C2)
EPS0 = consts.EPSILON0
KB = consts.KB


# ══════════════════════════════════════════════════════════════════════
# Unit conversion helpers
# ══════════════════════════════════════════════════════════════════════

def _vt_to_T(vt_ms: float, mass_kg: float) -> float:
    """Thermal speed vt = sqrt(2kT/m) → temperature in eV."""
    return mass_kg * vt_ms**2 / (2.0 * QE)

def _n_si(n_cm3: float) -> float:
    return n_cm3 * 1e6

def _vdc(v_kms: float) -> float:
    return v_kms * 1e3 / C


# ══════════════════════════════════════════════════════════════════════
# Paper Table 1 parameters → bo species_data
# ══════════════════════════════════════════════════════════════════════

def build_table1_config(
    B0_T: float,
    enforce_neutrality: bool = False,
    backend: str = "numpy",
) -> SimulationConfig:
    """Build a public BO config from Jin 2024 Table 1.

    Role:
        Represents the paper's fitted multi-component plasma as the same
        Pythonic ``SimulationConfig`` type used by the public BO entry points.

    Formula:
        Table columns N0, vt_perp, vt_parallel, vd_perp, vd_parallel are
        converted to BO inputs:

            n[m^-3] = N0[cm^-3] * 1e6
            T[eV] = m * vt^2 / (2 e)
            v_d/c0 = vd[km/s] * 1e3 / c0.

    Units:
        B0 is Tesla, densities are SI m^-3 in the resulting config,
        temperatures are eV, and drifts use the current BO v/c convention.

    Branch assumptions:
        All Table 1 populations are magnetized bi-Maxwellian components with
        no loss-cone correction: alpha=1 and Delta=1. If requested, electron
        densities are scaled to enforce charge neutrality.

    Reference:
        Jin et al. 2024 ApJ 975, 159, Table 1.
    """
    legacy_species = _build_table1_species_params(enforce_neutrality)
    return SimulationConfig(
        B0=B0_T,
        species=tuple(Species.from_legacy(sp) for sp in legacy_species),
        solver=SolverConfig(model="em3d", backend=backend, harmonics=3, j_poles=8, method=1),
        scan=ScanConfig(
            parameter_a=1,
            parameter_b=1,
            a_range=(0.03, 0.50, 0.024736842105263157),
            b_range=(0.0, 0.0, 1.0),
        ),
        output_level=0,
        munit=MP,
    )


def _build_table1_species_params(enforce_neutrality: bool = False) -> list[SpeciesParams]:
    """Build legacy species input rows from Jin 2024 Table 1."""
    species_list = []

    # H+ (4 components) — each as separate SpeciesParams
    _hp = [
        (0.60,  20.0,   20.0,   458.0,   93.0),
        (1.50,  10.1,   10.0,   0.0175,  -2.38),
        (0.90,  77.7,   87.4,   0.0412,  -4.22),
        (0.346, 999.0,  895.0,  0.376,   -55.7),
    ]
    for n_cm3, vtp, vt, vdp, vd in _hp:
        species_list.append(SpeciesParams(
            q=1.0, m=1.0, n=_n_si(n_cm3),
            Tz=_vt_to_T(vt*1e3, MP), Tp=_vt_to_T(vtp*1e3, MP),
            vdz=_vdc(vd), vdr=_vdc(vdp),
            alpha=1.0, Delta=1.0, nu=0.0, magnetized=1,
        ))

    # e- (5 components)
    _me_ratio = ME / MP
    _el = [
        (3.59,  2.16,   2.21,   0.0367,  92.1),
        (0.535, 9.81,   12.7,   576.0,   -125.0),
        (0.0315,49.6,   72.1,   1143.0,  -1014.0),
        (0.0099,631.0,  7384.0, 13922.0, 19998.0),
        (0.0043,9970.0, 4857.0, 18953.0, 16026.0),
    ]
    for n_cm3, vtp, vt, vdp, vd in _el:
        species_list.append(SpeciesParams(
            q=-1.0, m=_me_ratio, n=_n_si(n_cm3),
            Tz=_vt_to_T(vt*1e3, ME), Tp=_vt_to_T(vtp*1e3, ME),
            vdz=_vdc(vd), vdr=_vdc(vdp),
            alpha=1.0, Delta=1.0,             nu=0.0, magnetized=1,
        ))

    # Enforce charge neutrality: scale electron densities
    if enforce_neutrality:
        n_hp = sum(sp.n for sp in species_list if sp.q > 0)
        n_el = sum(sp.n for sp in species_list if sp.q < 0)
        if abs(n_hp - n_el) > 1e-10 * n_hp:
            scale = n_hp / n_el if n_el > 0 else 1.0
            for sp in species_list:
                if sp.q < 0:
                    sp.n *= scale

    return species_list


def build_table1_species(B0_T: float, enforce_neutrality: bool = False) -> tuple[list, dict, float, float]:
    """Build sd, lc from paper Table 1 (23:03-23:08).

    Table columns: N0 (cm^-3), vt_perp (km/s), vt_par (km/s),
                   vd_perp (km/s), vd_par (km/s).

    If enforce_neutrality, scales electron densities so total
    electron charge equals total proton charge (paper's multi-component
    fits don't guarantee charge neutrality).
    """
    munit = MP
    species_list = _build_table1_species_params(enforce_neutrality)

    sd = compute_species(species_list, B0_T, munit)

    # Loss-cone params (all no-loss-cone since alpha=1, Delta=1)
    a = np.array([s["alphas"] for s in sd])
    D = np.array([s["Deltas"] for s in sd])
    Tp = np.array([s["Tps_SI"] for s in sd])
    ms = np.array([s["ms_SI"] for s in sd])
    vr = np.array([s["vdsr_SI"] for s in sd])
    wc = np.array([s["wcs"] for s in sd])
    lc = compute_losscone_params(a, D, Tp, ms, vr, wc, KB)
    Tz = np.array([s["Tzs_SI"] for s in sd])
    lc["lmdTab"] = Tz[np.newaxis, :] / lc["Tpsab"]

    # Normalization: paper uses ω_cp (proton gyrofreq) and k_n = ω_pi / c₀
    hp_w = [s["wcs"] for s in sd if s["qs"] > 0]
    wn_r = abs(hp_w[0]) if hp_w else abs(sd[0]["wcs"])
    hp_n = [s["ns"] for s in sd if s["qs"] > 0]
    # Normalize with the incident solar-wind proton component from Table 1.
    # Summing all fitted H+ components shifts the paper's k/k_n axis.
    n_norm = hp_n[0]
    wpi = sqrt(n_norm * QE**2 / (EPS0 * MP))
    kn = wpi / C
    return sd, lc, wn_r, kn


# ══════════════════════════════════════════════════════════════════════
# Fast dispersion computation with sparse eigenvalue solver
# ══════════════════════════════════════════════════════════════════════

def _find_growing_mode(kpar: float, kperp: float, sd, lc,
                       J: int, N: int, imethod: int,
                       backend: str = "numpy") -> tuple[float, float]:
    """Return (ω_r, ω_i) of the fast-magnetosonic-like growing mode.

    Strategy for multi-timescale plasma (electron + ion modes):
      1. sigma-shift near 0 to get eigenvalues in the low-frequency region
      2. Compute k=30 eigenvalues, filter for proton-scale modes (|ω_r| < 5 ω_cp)
      3. Among growing modes (Im > 0) with |ω_r| > 0, pick the one with
         largest Im — this is the most unstable proton-scale mode.

    The paper's 30-s wave is identified as fast magnetosonic with growth
    driven by the ion beam instability.
    """
    if backend == "jax":
        from bo.solvers.em3d_jax import build_em3d_matrix_jax as build_matrix
    elif backend == "numpy":
        from bo.solvers.em3d import build_em3d_matrix as build_matrix
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # BO uses (kx, kz) where x is perpendicular and z is parallel to B0.
    M_csr, _ = build_matrix(
        kperp, kpar, sd, lc, J=J, N_default=N, iem=1, imethod=imethod
    )

    # sigma ≈ 0: shift-invert to find eigenvalues nearest to origin.
    # The proton gyrofrequency is ~0.623 rad/s, so sigma at ~0.01 rad/s
    # centers search on the ion-scale modes.
    # sigma ~ ω_cp: shift-invert to find eigenvalues in the proton
    # frequency range.  Too small (<< ω_cp) misses the growing mode;
    # too large pulls in high-freq electron modes.
    sigma = 1.0j
    try:
        w, _ = scipy.sparse.linalg.eigs(M_csr, k=20, sigma=sigma,
                                        maxiter=300, tol=1e-4)
    except Exception:
        w = np.linalg.eigvals(M_csr.toarray())

    # Filter: keep only proton-scale modes (|ω_r| < 5 ω_cp ≈ 3 rad/s)
    mask_lf = np.abs(w.real) < 3.0
    # Among those, find growing modes (Im > small threshold)
    mask_grow = w.imag > 1e-10
    mask = mask_lf & mask_grow

    if np.any(mask):
        w_filtered = w[mask]
    elif np.any(mask_lf):
        # No growing modes — return the least damped low-freq mode
        w_filtered = w[mask_lf]
    else:
        w_filtered = w

    idx = np.argmax(w_filtered.imag)
    return float(w_filtered[idx].real), float(w_filtered[idx].imag)


def compute_dispersion(sd, lc, k_values, theta_deg,
                       J=8, N=3, imethod=1, backend: str = "numpy"):
    """Compute ω_r(k), ω_i(k) for growing mode at fixed wave normal angle.

    Optimization: pre-compute trigonometric factors, iterate only over |k|.
    Avoids repeated trig calls and uses sparse eigs for each k point.
    """
    theta_rad = np.radians(theta_deg)
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)

    omega_r = np.empty(len(k_values))
    omega_i = np.empty(len(k_values))

    for i, k in enumerate(k_values):
        kpar = float(k * cos_t)
        kperp = float(k * sin_t)
        wr, wi = _find_growing_mode(kpar, kperp, sd, lc, J, N, imethod, backend=backend)
        omega_r[i] = wr
        omega_i[i] = wi

    return omega_r, omega_i


# ══════════════════════════════════════════════════════════════════════
# Main: reproduce Figure 3(c)
# ══════════════════════════════════════════════════════════════════════

def main():
    reset_to_si()

    title = "Jin et al. 2024 — Dispersion Relation Reproduction"
    print("=" * 60)
    print(title)
    print("=" * 60)

    # Paper |B| varies 5-8 nT. B0=8nT gives wr/wcp~0.156 at annotation point.
    B0 = 6.5e-9  # T
    theta_deg = 30.0
    # N=3, imethod=1 matches PDRK standard and our working config
    N_default = 3
    imethod = 1
    config = build_table1_config(B0)
    derived = config.to_plasma_state().derive()
    sd = list(derived.legacy_species)
    lc = derived.losscone_state.legacy
    # Paper Figure 3(c) normalizes by proton gyrofrequency and by the
    # incident-solar-wind proton inertial scale, not by BO's default total
    # normalization. Keep this explicit so the plotted axes match the paper.
    _, _, wn_rads, kn_radpm = build_table1_species(B0)

    print("\nConfiguration:")
    print(f"  B0 = {B0*1e9:.1f} nT")
    print(f"  Proton gyrofrequency f_cp = {wn_rads/(2*np.pi):.4f} Hz")
    print(f"    (ω_cp = {wn_rads:.4f} rad/s)")
    print(f"  Proton inertial length 1/k_n = {1/kn_radpm/1e3:.1f} km")
    print(f"    (k_n = {kn_radpm:.6e} rad/m)")
    for i, s in enumerate(sd):
        typ = "H+" if s["qs"] > 0 else "e-"
        print(f"  Species {i} ({typ}): n={s['ns']*1e-6:.4f}/cm3, "
              f"T∥={s['Tzs']:.3f}eV, T⊥={s['Tps']:.3f}eV, "
              f"vd∥={s['vdsz']:.4f}c, vd⊥/c={s['vdsr']:.4f}")

    # Dispersion at θ = 25° — paper's observed wave normal angle is ~30°
    k_norm = np.linspace(0.03, 0.50, 20)
    k_si = k_norm * kn_radpm

    print(f"\nComputing dispersion at θ = {theta_deg}° ...")
    print(f"  {len(k_si)} k points, N={N_default}, J=8, imethod={imethod}")
    print("  Using scipy sparse eigs (sigma-shift near 0, k=20)")

    omega_r, omega_i = compute_dispersion(sd, lc, k_si, theta_deg,
                                          J=8, N=N_default, imethod=imethod)

    # Normalize
    wr_n = omega_r / wn_rads
    wi_n = omega_i / wn_rads

    # Report results alongside paper expectations
    print("\nResults (normalized by w_cp, k_n = w_pi/c0):")
    print(f"  ω_r/ω_cp: [{wr_n.min():.4f}, {wr_n.max():.4f}]")
    print(f"  ω_i/ω_cp: [{wi_n.min():.4e}, {wi_n.max():.4e}]")

    # Paper Figure 3(c) annotation: at k/k_n ~ 0.19, w_r/w_cp ~ 0.15
    idx = np.argmin(np.abs(k_norm - 0.19))
    print(f"\n  At k/k_n ~ {k_norm[idx]:.2f} (paper: ~0.19):")
    print(f"    ω_r/ω_cp = {wr_n[idx]:.4f}  (paper: ~0.15)")
    print(f"    ω_i/ω_cp = {wi_n[idx]:.4e}  (paper: growth > 0)")

    idx_max = np.argmax(wi_n)
    print(f"\n  Peak growth at k/k_n ~ {k_norm[idx_max]:.3f}:")
    print(f"    ω_r/ω_cp = {wr_n[idx_max]:.4f}")
    print(f"    ω_i/ω_cp = {wi_n[idx_max]:.4e}")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import os

    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(k_norm, wr_n, "b-", lw=1.5)
    ax1.axhline(y=wr_n[idx], color="gray", ls=":", alpha=0.5)
    ax1.axvline(x=0.19, color="gray", ls=":", alpha=0.5)
    ax1.scatter([0.19], [wr_n[idx]], color="red", s=60, zorder=5)
    ax1.set_xlabel(r"$k / k_n$  $(k_n = \omega_{pi} / c_0)$")
    ax1.set_ylabel(r"$\omega_r / \omega_{cp}$")
    ax1.set_title(fr"Real frequency ($\theta = {theta_deg:.0f}^\circ$)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(k_norm, wi_n, "m-", lw=1.5)
    ax2.axhline(y=0, color="gray", ls="--", alpha=0.5)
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
    plt.close()
    print(f"\nPlot saved: {fpath}")


if __name__ == "__main__":
    main()
