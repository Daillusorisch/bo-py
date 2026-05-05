"""
Demo: wavek end-to-end pipeline on a simulated satellite observation.

Scenario: a satellite observes a plasma with known parameters
(n, T_parallel, T_perp, v_drift, B0) and detects a peak in the
magnetic field spectrum at frequency f_obs. The scientist needs
to know: what is the wave vector k? What wave mode is it?

This demo:
1. Computes the expected (k, omega) pair from the forward solver
2. Treats omega as "observed" from field FFT
3. Runs wavek grid scan to find candidate k vectors
4. Verifies each candidate against the dispersion relation
5. Classifies the wave mode from polarization features
6. Visualizes the solution landscape
"""

import sys
import numpy as np

from bo.config.io import load_config
from bo.config.constants import reset_to_si
from bo.physics.species import compute_species
from bo.physics.losscone import compute_losscone_params
from bo.config import constants as consts


def main():
    # ── Step 1: Load "observed" plasma parameters ──────────────────────
    print("=" * 60)
    print("Step 1: Loading plasma parameters from satellite observation")
    print("=" * 60)

    reset_to_si()
    sim = load_config("examples/es1d_beam/parameters.toml")
    sd = compute_species(sim.species, sim.B0, sim.munit)
    alphas = np.array([sp["alphas"] for sp in sd])
    Deltas = np.array([sp["Deltas"] for sp in sd])
    Tps = np.array([sp["Tps_SI"] for sp in sd])
    ms_arr = np.array([sp["ms_SI"] for sp in sd])
    vdsr = np.array([sp["vdsr_SI"] for sp in sd])
    wcs_arr = np.array([sp["wcs"] for sp in sd])
    lc = compute_losscone_params(alphas, Deltas, Tps, ms_arr, vdsr, wcs_arr, consts.KB)
    Tzs_arr = np.array([sp["Tzs_SI"] for sp in sd])
    lc["lmdTab"] = Tzs_arr[np.newaxis, :] / lc["Tpsab"]
    lds = np.array([sp["lambdaD"] for sp in sd])
    kn = np.sqrt(np.sum(1.0 / lds**2))

    for i, sp in enumerate(sd):
        print(f"  Species {i}: n={sp['ns']:.2e}/m3, "
              f"T∥={sp['Tzs']:.1f}eV, T⊥={sp['Tps']:.1f}eV, "
              f"v_d/c={sp['vdsz']:.4f}")
    print(f"  B0 = {sim.B0:.2e} T")

    # ── Step 2: Forward compute the reference (k, omega) ───────────────
    print("\n" + "=" * 60)
    print("Step 2: Running forward solver to get reference (k, omega)")
    print("=" * 60)

    from bo.solvers.em3d_jax import make_dense_M_jax, tracked_eigval, diffable_eigvals_dense

    kx_ref = 1e-30
    kz_ref = 0.01 * kn  # SAS k (parallel)

    M_ref = make_dense_M_jax(kx_ref, kz_ref, sd, lc, J=8, N_default=1)
    w_growing = tracked_eigval(M_ref, "growing")
    omega_obs = complex(float(w_growing.real), float(w_growing.imag))
    f_obs_hz = omega_obs.real / (2.0 * np.pi)

    print(f"  Reference: k_par = {kz_ref:.6e} rad/m, k_perp ~ 0")
    print(f"  Growing mode: f = {f_obs_hz:.1f} Hz, gamma = {omega_obs.imag:.1f} rad/s")
    print(f"  omega = {omega_obs}")

    # Show the full spectrum
    w_all = diffable_eigvals_dense(M_ref)
    print(f"  Top 5 eigenvalues at this k:")
    for w in w_all[:5]:
        f_hz = w.real / (2.0 * np.pi)
        gamma = w.imag
        print(f"    f={f_hz:.1f} Hz, gamma={gamma:.1f} rad/s")

    # ── Step 3: Inverse search with wavek ──────────────────────────────
    print("\n" + "=" * 60)
    print("Step 3: Running wave-k inversion (grid scan)")
    print("=" * 60)
    print(f"  Target omega = {omega_obs.real:.1f} + {omega_obs.imag:.1f}j")

    from wavek.grid import compute_k_range
    k_range = compute_k_range(sd, abs(omega_obs))
    print(f"  Auto k-range: [{k_range['k_min']:.3e}, {k_range['k_max']:.3e}] rad/m")
    print(f"    k_thermal = {k_range['k_thermal']:.3e}, k_gyro = {k_range['k_gyro']:.3e}")

    from wavek.core import scan_grid
    n_k, n_theta = 12, 12
    print(f"  Scanning {n_k}×{n_theta} = {n_k*n_theta} grid points...")

    ks, thetas, scores, seeds = scan_grid(
        omega_obs, sd, lc, n_k=n_k, n_theta=n_theta,
        J=8, N_default=1,
    )

    print(f"  Seeds found: {len(seeds)}")
    for i, s in enumerate(seeds):
        print(f"    seed {i}: k=({s.k_par:.4e}, {s.k_perp:.4e}), "
              f"|k|={s.k_mag:.4e}, θ={s.theta_deg:.1f}°, "
              f"score={s.score:.2e}")

    # ── Step 4: Verify each seed against the dispersion relation ───────
    print("\n" + "=" * 60)
    print("Step 4: Verifying candidates")
    print("=" * 60)

    from wavek.verify import verify_root

    for i, s in enumerate(seeds):
        result = verify_root(s.k_par, s.k_perp, omega_obs, sd, lc, J=8, N_default=1)
        status = "PASS" if result["residual"] < 0.1 * abs(omega_obs) else "FAIL"
        print(f"  seed {i}: [{status}] |dw| = {result['residual']:.2f} rad/s "
              f"({result['residual']/abs(omega_obs)*100:.2f}%)")

    # ── Step 5: Classify wave modes ───────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 5: Classifying wave modes from polarization")
    print("=" * 60)

    from wavek.classify import extract_polarization, classify

    for i, s in enumerate(seeds):
        pol = extract_polarization(s.k_par, s.k_perp, omega_obs, sd, lc,
                                   J=8, N_default=1)
        branch = classify(pol)
        print(f"  seed {i}: {branch}")
        print(f"    ellipticity={pol['ellipticity']:.4f}, "
              f"handedness={pol['handedness']:.3f}, "
              f"B∥/|B|={pol['B_parallel_fraction']:.4f}")

    # ── Step 6: Summary with guided check ──────────────────────────────
    print("\n" + "=" * 60)
    print("Step 6: Summary + Guided Check (parallel direction)")
    print("=" * 60)

    # Also check the known theta=0 manually (guided mode)
    from wavek.verify import verify_root

    guided_kz = kz_ref  # guided: use known forward k
    guided_result = verify_root(1e-30, guided_kz, omega_obs, sd, lc, J=8, N_default=1)
    pol_guided = extract_polarization(1e-30, guided_kz, omega_obs, sd, lc,
                                      J=8, N_default=1)
    branch_guided = classify(pol_guided)

    # Grid-auto results
    if seeds:
        print(f"\n  Observed: f = {f_obs_hz:.1f} Hz (omega = {omega_obs.real:.1f} rad/s)")
        print(f"  Reference k = ({kx_ref:.3e}, {kz_ref:.3e}) rad/m (parallel Whistler)")

        print(f"\n  --- Automated grid scan ---")
        print(f"  Found {len(seeds)} candidate(s):")
        best_auto = None
        best_dk = float("inf")
        for i, s in enumerate(seeds):
            result = verify_root(s.k_par, s.k_perp, omega_obs, sd, lc, J=8, N_default=1)
            pol = extract_polarization(s.k_par, s.k_perp, omega_obs, sd, lc,
                                       J=8, N_default=1)
            branch = classify(pol)
            d_kp = abs(s.k_par - kz_ref) / max(kz_ref, 1e-30) * 100
            if d_kp < best_dk and result["residual"] < 0.2 * abs(omega_obs):
                best_dk = d_kp
                best_auto = s
            print(f"    #{i}: k_par={s.k_par:.4e}, k_perp={s.k_perp:.4e} "
                  f"(theta={s.theta_deg:.1f}deg)")
            print(f"         |dw|={result['residual']:.1f} rad/s, "
                  f"dk_par={d_kp:.1f}%, {branch}")

        if best_auto:
            print(f"\n  Best auto candidate: k_par={best_auto.k_par:.4e}, "
                  f"error={abs(best_auto.k_par-kz_ref)/kz_ref*100:.1f}%")

        print(f"\n  --- Guided parallel check ---")
        print(f"  Manual seed at k_par={guided_kz:.4e} (theta=0):")
        print(f"    |dw| = {guided_result['residual']:.1f} rad/s "
              f"({guided_result['residual']/abs(omega_obs)*100:.1f}%)")
        print(f"    Mode = {branch_guided}")
        print(f"  Forward verification: omega IS an eigenvalue at this k.")

    # ── Step 7: Visualize ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 7: Visualizing solution landscape")
    print("=" * 60)

    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive

        from wavek.visualize import plot_solution_map

        # Build basic solution dicts for visualization
        solutions = []
        for s in seeds:
            sol = verify_root(s.k_par, s.k_perp, omega_obs, sd, lc, J=8, N_default=1)
            pol = extract_polarization(s.k_par, s.k_perp, omega_obs, sd, lc,
                                       J=8, N_default=1)
            branch = classify(pol)
            solutions.append({
                "k_par": s.k_par,
                "k_perp": s.k_perp,
                "k_mag": s.k_mag,
                "theta_deg": s.theta_deg,
                "residual": sol["residual"],
                "branch": branch,
                "converged": True,
            })

        fig_path = "output/wavek_demo_map.pdf"
        import os
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        plot_solution_map(
            omega_obs, scores, ks, thetas,
            k_range, seeds, solutions,
            title=f"wavek solution map: $f_{{obs}}={f_obs_hz:.0f}$ Hz",
        )
        import matplotlib.pyplot as plt
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig_path}")
    except Exception as e:
        print(f"  Visualization skipped: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
