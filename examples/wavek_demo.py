"""WaveK typed-plasma demo on the es1d_beam example."""

from __future__ import annotations

import numpy as np
from bo.backends.jax import (
    diffable_eigvals_dense,
    make_dense_em3d_matrix,
    tracked_eigval,
)
from bo.public import load_simulation_config
from wavek.classify import classify, extract_polarization
from wavek.core import scan_grid
from wavek.grid import compute_k_range
from wavek.verify import verify_root


def main() -> None:
    config = load_simulation_config("examples/es1d_beam/parameters.toml")
    plasma = config.to_plasma_state().derive()
    kn = np.sqrt(np.sum(1.0 / np.array([sp.debye_length for sp in plasma.solver_species]) ** 2))

    k_perp_ref = 1e-30
    k_par_ref = 0.01 * kn
    matrix = make_dense_em3d_matrix(
        k_perp_ref,
        k_par_ref,
        plasma,
        J=config.solver.j_poles,
        N_default=1,
    )
    omega_jax = tracked_eigval(matrix, "growing")
    omega_obs = complex(float(omega_jax.real), float(omega_jax.imag))

    print("WaveK typed demo")
    print(f"  B0 = {config.B0:.3e} T")
    print(f"  reference k_parallel = {k_par_ref:.6e}, k_perp = {k_perp_ref:.2e}")
    print(f"  observed omega = {omega_obs.real:.6e} + {omega_obs.imag:.6e}j")

    spectrum = diffable_eigvals_dense(matrix)
    print("  top eigenvalues:")
    for omega in spectrum[:5]:
        print(f"    {float(omega.real): .6e} + {float(omega.imag): .6e}j")

    k_range = compute_k_range(plasma, abs(omega_obs))
    ks, thetas, scores, seeds = scan_grid(
        omega_obs,
        plasma,
        n_k=12,
        n_theta=12,
        k_range=k_range,
        J=config.solver.j_poles,
        N_default=1,
    )
    print(f"  grid: {len(ks)} x {len(thetas)}, seeds = {len(seeds)}")

    solutions = []
    for seed in seeds:
        check = verify_root(
            seed.k_par,
            seed.k_perp,
            omega_obs,
            plasma,
            J=config.solver.j_poles,
            N_default=1,
        )
        pol = extract_polarization(
            seed.k_par,
            seed.k_perp,
            omega_obs,
            plasma,
            J=config.solver.j_poles,
            N_default=1,
        )
        branch = classify(pol)
        solutions.append((check["residual"], seed, branch))

    for residual, seed, branch in sorted(solutions, key=lambda item: item[0])[:5]:
        print(
            "  candidate: "
            f"k_parallel={seed.k_par:.6e}, k_perp={seed.k_perp:.6e}, "
            f"theta={seed.theta_deg:.2f}, residual={residual:.3e}, branch={branch}"
        )

    _ = scores


if __name__ == "__main__":
    main()
