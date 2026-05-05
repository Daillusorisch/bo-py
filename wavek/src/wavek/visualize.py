"""Solution map visualization: |lambda - omega|^2 heatmap in polar coords."""

from typing import Any

import numpy as np

from wavek.core import SeedPoint
from wavek.refine import RootSolution


def plot_solution_map(
    omega_obs: complex,
    scores: np.ndarray,
    ks: np.ndarray,
    thetas: np.ndarray,
    k_range_given: dict[str, float],
    seeds: list[SeedPoint] | None = None,
    solutions: list[RootSolution] | list[dict[str, Any]] | None = None,
    *,
    ax: Any = None,
    title: str = "",
) -> Any:
    """Plot log-score heatmap with seeds and solutions overlaid.

    Uses pcolormesh in polar coordinates:
      - Radial axis: |k| (log scale)
      - Angular axis: theta (degrees, 0 to 180)

    Args:
        omega_obs: The target frequency.
        scores: (n_k, n_theta) score array.
        ks: (n_k,) |k| values.
        thetas: (n_theta,) theta values (degrees).
        k_range_given: Dict with k_min, k_max from compute_k_range.
        seeds: Optional list of SeedPoint to mark with white crosses.
        solutions: Optional list of RootSolution or solution dicts to mark with red circles.
        ax: Optional matplotlib Axes. Creates new figure if None.
        title: Optional plot title.

    Returns:
        matplotlib Axes object.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 7))

    Theta, R = np.meshgrid(thetas, ks)

    log_scores = np.log10(scores + 1e-300)
    log_scores = np.clip(log_scores, -30, 10)

    pcm = ax.pcolormesh(Theta, R, log_scores, shading="auto", cmap="magma_r")
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label(r"$\log_{10} |\lambda(k) - \omega_{\rm obs}|^2$")

    ax.set_yscale("log")
    ax.set_xlabel(r"$\theta$ (deg)")
    ax.set_ylabel(r"$|k|$ (rad/m)")

    k_min = k_range_given.get("k_min", ks[0])
    k_max = k_range_given.get("k_max", ks[-1])
    ax.set_ylim(k_min, k_max)

    if seeds:
        seed_thetas = [s.theta_deg for s in seeds]
        seed_ks = [s.k_mag for s in seeds]
        ax.scatter(seed_thetas, seed_ks, marker="x", color="white",
                   s=80, linewidths=2, zorder=5, label=f"{len(seeds)} seeds")

    if solutions:
        sol_thetas = []
        sol_ks = []
        labels = []
        for sol in solutions:
            if isinstance(sol, dict):
                sol_thetas.append(sol["theta_deg"])
                sol_ks.append(sol["k_mag"])
                labels.append(sol.get("branch", ""))
            else:
                sol_thetas.append(sol.theta_deg)
                sol_ks.append(sol.k_mag)
                labels.append(sol.branch or "")

        ax.scatter(sol_thetas, sol_ks, marker="o", color="red",
                   s=100, edgecolors="white", linewidths=1.5,
                   zorder=6, label=f"{len(solutions)} roots")

        for i, label in enumerate(labels):
            if label:
                ax.annotate(label, (sol_thetas[i], sol_ks[i]),
                            textcoords="offset points", xytext=(8, 5),
                            fontsize=7, color="white",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="black", alpha=0.6))

    ax.legend(loc="upper right")
    omega_str = f"{omega_obs.real:.2f} + {omega_obs.imag:.2f}j"
    base_title = title or f"Solution map for $\\omega_{{obs}} = {omega_str}$"
    ax.set_title(base_title)

    return ax
