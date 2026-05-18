"""
Data output module: saves results in .npz and .csv formats.
"""

import os

import numpy as np

from bo.core.semantics import legacy_model_id


def save_results(
    savepath: str,
    omega_all: np.ndarray,
    wws: np.ndarray,
    kx_all: np.ndarray,
    kz_all: np.ndarray,
    k_all: np.ndarray,
    theta_all: np.ndarray,
    params: dict,
    filename: str | None = None,
):
    """Save simulation results to .npz file.

    Args:
        savepath: Output directory.
        omega_all: All solutions, shape (npa, npb, nw).
        wws: Traced solutions, shape (npa, npb, npl).
        kx_all, kz_all, k_all, theta_all: Grid coordinate arrays.
        params: Simulation metadata dict.
        filename: Optional custom filename.
    """
    os.makedirs(savepath, exist_ok=True)

    if filename is None:
        S = params.get("S", 1)
        J = params.get("J", 8)
        B0 = params.get("B0", 0.0)
        model = params.get("model", "em3d")
        if model != "fluid":
            filename = f"out_bo_S={S}_J={J}_N={params.get('N','?')}_B0={B0:.3g}.npz"
        else:
            filename = f"out_bo_S={S}_B0={B0:.3g}_fluid.npz"

    filepath = os.path.join(savepath, filename)
    np.savez_compressed(
        filepath,
        omega_all=omega_all,
        wws=wws,
        kx=kx_all,
        kz=kz_all,
        k=k_all,
        theta=theta_all,
        **{f"param_{k}": v for k, v in params.items() if isinstance(v, (int, float, str, bool))},
    )
    print(f"Results saved to {filepath}")


def save_kwout_csv(
    savepath: str,
    wws: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    sim_info: dict,
):
    """Save traced dispersion relation to CSV."""
    npa, npb, npl = wws.shape
    S = sim_info.get("S", 1)
    J = sim_info.get("J", 8)
    model = sim_info.get("model", "em3d")
    legacy_iem = legacy_model_id(model)

    if model != "fluid":
        fname = f"bo_kwout_iem={legacy_iem}_S={S}_J={J}_N={sim_info.get('N','?')}.csv"
    else:
        fname = f"bo_kwout_iem={legacy_iem}_S={S}_fluid.csv"

    filepath = os.path.join(savepath, fname)
    with open(filepath, "w") as f:
        header = "k"
        for jpl in range(npl):
            header += f",Re_omega{jpl+1},Im_omega{jpl+1}"
        f.write(header + "\n")
        for jpa in range(npa):
            line = f"{pa[jpa]:.6e}"
            for jpl in range(npl):
                line += f",{wws[jpa,0,jpl].real:.6e},{wws[jpa,0,jpl].imag:.6e}"
            f.write(line + "\n")
