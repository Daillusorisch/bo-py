"""
Plotting functions for BO dispersion relation results.

Mirrors bo_plot_all.m and bo_plot_select.m output.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from bo.core.semantics import legacy_model_id

PLOT_COLORS = np.array([
    [0.0, 1.0, 0.0],   # green
    [1.0, 0.0, 0.0],   # red
    [0.2, 0.2, 1.0],   # blue
    [0.8, 0.8, 0.0],   # yellow
    [1.0, 0.6, 0.0],   # orange
    [0.9, 0.0, 0.9],   # magenta
    [0.0, 0.8, 0.8],   # cyan
    [0.0, 0.0, 0.0],   # black
    [0.6, 0.0, 0.0],   # dark red
    [0.4, 0.7, 0.4],   # muted green
    [0.0, 0.0, 0.5],   # navy
    [0.6, 0.0, 0.6],   # purple
    [0.0, 0.5, 1.0],   # sky
])


def plot_all(
    wwn: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    savepath: str,
    figstr: str,
    sim_info: dict,
    grid_info: dict,
):
    """Plot all solutions (1D or 2D).

    Args:
        wwn: Complex ω/ω_n array, shape (npa, npb, nw).
        pa, pb: Scan parameter arrays.
        savepath: Output directory for the figure.
        figstr: Filename identifier string.
        sim_info: Dict with keys strpa, strpb, runtime, betasz, betasp, S, N, J, iem, etc.
        grid_info: Dict with npa, npb, iloga, ilogb.
    """
    nw = wwn.shape[2]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if grid_info["npa"] == grid_info["npb"] or grid_info["npb"] == 1:
        # 1D plot
        # Actually: each pa point has nw solutions
        pa_repeated = np.repeat(pa, nw)
        wwn_flat = wwn[:, 0, :].flatten()

        if grid_info["iloga"]:
            ax1.semilogx(10.0 ** pa_repeated, wwn_flat.real, ".", markersize=2)
            ax1.set_xlim(10.0 ** pa[0], 10.0 ** pa[-1])
        else:
            ax1.plot(pa_repeated, wwn_flat.real, ".", markersize=2)
            ax1.set_xlim(pa[0], pa[-1])

        ax1.set_ylabel(r"$\omega_r/\omega_n$")
        ax1.set_title(f"(a) β_∥={sim_info.get('betasz','?'):.3g}, β_⟂={sim_info.get('betasp','?'):.3g}")
        ax1.grid(True, alpha=0.3)

        if grid_info["iloga"]:
            ax2.semilogx(10.0 ** pa_repeated, wwn_flat.imag, ".", markersize=2)
            ax2.set_xlim(10.0 ** pa[0], 10.0 ** pa[-1])
        else:
            ax2.plot(pa_repeated, wwn_flat.imag, ".", markersize=2)
            ax2.set_xlim(pa[0], pa[-1])

        ax2.set_ylabel(r"$\omega_i/\omega_n$")
        ax2.set_title(f"(b) {sim_info.get('strpb','')}={sim_info.get('pb_val','?')}")
        ax2.grid(True, alpha=0.3)

    else:
        # 2D surface plot
        ppa, ppb = np.meshgrid(pa, pb, indexing="ij")
        for jp in range(min(nw, 25)):
            ww_slice = wwn[:, :, jp]
            ax1.plot_surface(ppa, ppb, ww_slice.real, alpha=0.5)
            ax2.plot_surface(ppa, ppb, ww_slice.imag, alpha=0.5)

        ax1.set_ylabel(r"$\omega_r/\omega_n$")
        ax2.set_ylabel(r"$\omega_i/\omega_n$")

    ax1.set_xlabel(sim_info.get("strpa", "pa"))
    ax2.set_xlabel(sim_info.get("strpa", "pa"))

    fig.tight_layout()
    os.makedirs(savepath, exist_ok=True)
    fname = os.path.join(savepath, f"fig_bo_{figstr}_all.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)

    # Also save data to text file
    _save_kw_all(wwn, pa, pb, savepath, sim_info, grid_info)


def plot_select(
    wws: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    savepath: str,
    figstr: str,
    sim_info: dict,
    grid_info: dict,
):
    """Plot selected (traced) dispersion surfaces.

    Args:
        wws: Traced ω/ω_n array, shape (npa, npb, npl).
        pa, pb: Scan parameter arrays.
        savepath: Output directory.
        figstr: Filename identifier.
        sim_info, grid_info: Metadata dicts.
    """
    npl = wws.shape[2]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for jpl in range(npl):
        color = PLOT_COLORS[jpl % len(PLOT_COLORS)]

        if grid_info["npb"] == 1:
            # 1D
            pas = pa
            if grid_info["iloga"]:
                ax1.semilogx(10.0 ** pas, wws[:, 0, jpl].real, "--", color=color, lw=2)
            else:
                ax1.plot(pas, wws[:, 0, jpl].real, "--", color=color, lw=2)

            if grid_info["iloga"]:
                ax2.semilogx(10.0 ** pas, wws[:, 0, jpl].imag, "--", color=color, lw=2)
            else:
                ax2.plot(pas, wws[:, 0, jpl].imag, "--", color=color, lw=2)
        else:
            # 2D
            ppa, ppb = np.meshgrid(pa, pb, indexing="ij")
            ax1.plot_surface(ppa, ppb, wws[:, :, jpl].real, color=color, alpha=0.7)
            ax2.plot_surface(ppa, ppb, wws[:, :, jpl].imag, color=color, alpha=0.7)

    ax1.set_ylabel(r"$\omega_r/\omega_n$")
    ax1.set_title(f"(a) β_∥={sim_info.get('betasz','?'):.3g}, β_⟂={sim_info.get('betasp','?'):.3g}")
    ax1.grid(True, alpha=0.3)

    ax2.set_ylabel(r"$\omega_i/\omega_n$")
    ax2.set_title(f"(b) {sim_info.get('strpb','')}={sim_info.get('pb_val','?')}")
    ax2.grid(True, alpha=0.3)

    ax1.set_xlabel(sim_info.get("strpa", "pa"))
    ax2.set_xlabel(sim_info.get("strpa", "pa"))

    fig.tight_layout()
    os.makedirs(savepath, exist_ok=True)
    fname = os.path.join(savepath, f"fig_bo_{figstr}_select.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)

    _save_kwout(wws, pa, pb, savepath, sim_info)


def _save_kw_all(wwn, pa, pb, savepath, sim_info, grid_info):
    """Save all solutions to a text file."""
    npa, npb, nw = wwn.shape
    S = sim_info.get("S", 1)
    J = sim_info.get("J", 8)
    model = sim_info.get("model", "em3d")
    legacy_iem = legacy_model_id(model)
    nkwall = min(nw, 4 * S + 6)

    if model != "fluid":
        fname = f"bo_kw_all_iem={legacy_iem}_S={S}_J={J}_N={sim_info.get('N','?')}.txt"
    else:
        fname = f"bo_kw_all_iem={legacy_iem}_S={S}_fluid.txt"

    filepath = os.path.join(savepath, fname)
    with open(filepath, "w") as f:
        f.write(f"First nkwall={nkwall} solutions from BO\n")
        header = "kz[kn] kx[kn] k[kn] theta[deg]"
        for jw in range(nkwall):
            header += f" Re(w{jw+1}[wn]) Im(w{jw+1}[wn])"
        f.write(header + "\n")
        for jpa in range(npa):
            for jpb in range(npb):
                line = f"{0.0:17.6e} {0.0:17.6e} {pa[jpa]:17.6e} {pb[jpb]:17.6e}"
                for jw in range(nkwall):
                    line += f" {wwn[jpa,jpb,jw].real:17.6e} {wwn[jpa,jpb,jw].imag:17.6e}"
                f.write(line + "\n")


def _save_kwout(wws, pa, pb, savepath, sim_info):
    """Save traced solutions to a text file."""
    npl = wws.shape[2]
    S = sim_info.get("S", 1)
    J = sim_info.get("J", 8)
    model = sim_info.get("model", "em3d")
    legacy_iem = legacy_model_id(model)

    if model != "fluid":
        fname = f"bo_kwout_iem={legacy_iem}_S={S}_J={J}_N={sim_info.get('N','?')}.txt"
    else:
        fname = f"bo_kwout_iem={legacy_iem}_S={S}_fluid.txt"

    filepath = os.path.join(savepath, fname)
    with open(filepath, "w") as f:
        f.write("k, Re(omega1), Im(omega1), Re(omega2), Im(omega2), ...\n")
        for jpa in range(len(pa)):
            line = f"{pa[jpa]:+9.5e}"
            for jpl in range(npl):
                line += f"\t{wws[jpa,0,jpl].real:+9.5e}"
                line += f"\t{wws[jpa,0,jpl].imag:+9.5e}"
            f.write(line + "\n")
