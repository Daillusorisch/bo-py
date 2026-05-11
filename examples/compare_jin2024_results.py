"""Compare Jin 2024 reproduction from Python BO, MATLAB BO, and paper marker."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import scipy.io
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_python_example():
    path = Path(__file__).resolve().parent / "reproduce_jin2024.py"
    spec = importlib.util.spec_from_file_location("reproduce_jin2024", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _extract_paper_fig3c(repo: Path) -> Path | None:
    pdf_path = repo / "examples" / "Jin_2024_ApJ_975_159.pdf"
    if not pdf_path.exists():
        return None

    import fitz

    out_dir = repo / "output" / "pdf"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "jin2024_fig3c_paper_crop.png"

    doc = fitz.open(pdf_path)
    page = doc[2]
    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False)
    page_png = out_dir / "jin2024_page_03.png"
    pix.save(page_png)

    image = Image.open(page_png)
    width, height = image.size
    crop = image.crop(
        (
            int(width * 0.675),
            int(height * 0.450),
            int(width * 0.930),
            int(height * 0.630),
        )
    )
    crop.save(out_path)
    return out_path


def main():
    repo = Path(__file__).resolve().parents[1]
    output = repo / "output"
    output.mkdir(exist_ok=True)

    jin = _load_python_example()
    species_data, losscone_data, wn, kn = jin.build_table1_species(6.5e-9)
    k_norm = np.linspace(0.03, 0.50, 20)
    omega_r, omega_i = jin.compute_dispersion(
        species_data,
        losscone_data,
        k_norm * kn,
        theta_deg=30.0,
        J=8,
        N=3,
        imethod=1,
        backend="numpy",
    )
    py_wr = omega_r / wn
    py_wi = omega_i / wn
    jax_omega_r, jax_omega_i = jin.compute_dispersion(
        species_data,
        losscone_data,
        k_norm * kn,
        theta_deg=30.0,
        J=8,
        N=3,
        imethod=1,
        backend="jax",
    )
    jax_wr = jax_omega_r / wn
    jax_wi = jax_omega_i / wn
    np.savez(
        output / "jin2024_python_results.npz",
        k_norm=k_norm,
        wr_n=py_wr,
        wi_n=py_wi,
        jax_wr_n=jax_wr,
        jax_wi_n=jax_wi,
        wn=wn,
        kn=kn,
    )

    ml = scipy.io.loadmat(output / "jin2024_matlab_results.mat")
    ml_k = np.ravel(ml["k_norm"])
    ml_wr = np.ravel(ml["wr_n"])
    ml_wi = np.ravel(ml["wi_n"])

    paper_crop = _extract_paper_fig3c(repo)

    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax3 = fig.add_subplot(gs[0, 1])

    ax1_i = ax1.twinx()
    line_wr_np, = ax1.plot(k_norm, py_wr, "b-", lw=1.9, label=r"NumPy $\omega_r$")
    line_wr_jx, = ax1.plot(k_norm, jax_wr, "g:", lw=2.2, label=r"JAX $\omega_r$")
    line_wr_ml, = ax1.plot(ml_k, ml_wr, "c--", lw=1.8, label=r"MATLAB $\omega_r$")
    line_wi_np, = ax1_i.plot(k_norm, py_wi, "m-", lw=1.9, label=r"NumPy $\omega_i$")
    line_wi_jx, = ax1_i.plot(k_norm, jax_wi, color="black", ls=":", lw=2.2, label=r"JAX $\omega_i$")
    line_wi_ml, = ax1_i.plot(ml_k, ml_wi, color="orange", ls="--", lw=1.8, label=r"MATLAB $\omega_i$")
    ax1.scatter([0.19], [0.15], color="red", s=45, zorder=5, label="paper text")
    ax1.set_xlabel(r"$k/k_n$")
    ax1.set_ylabel(r"$\omega_r/\omega_{cp}$")
    ax1_i.set_ylabel(r"$\omega_i/\omega_{cp}$")
    ax1.set_title("Reproduction in Paper Figure 3(c) Axes")
    ax1.set_xlim(0, 0.40)
    ax1.set_ylim(0, 0.30)
    ax1_i.set_ylim(0, 0.50)
    ax1.grid(True, alpha=0.3)
    lines = [line_wr_np, line_wr_jx, line_wr_ml, line_wi_np, line_wi_jx, line_wi_ml]
    ax1.legend(lines, [line.get_label() for line in lines], loc="lower right", ncol=2)

    if paper_crop is not None:
        ax3.imshow(Image.open(paper_crop))
        ax3.set_title("Paper Figure 3(c)")
    else:
        ax3.text(0.5, 0.5, "Paper PDF not found", ha="center", va="center")
    ax3.axis("off")

    idx = int(np.argmin(np.abs(k_norm - 0.19)))
    ml_idx = int(np.argmin(np.abs(ml_k - 0.19)))
    fig.suptitle(
        "Jin et al. 2024 reproduction: Python vs MATLAB vs paper marker\n"
        f"near k/k_n={k_norm[idx]:.3f}: NumPy wr={py_wr[idx]:.3f}, "
        f"JAX wr={jax_wr[idx]:.3f}, MATLAB wr={ml_wr[ml_idx]:.3f}, paper wr~0.15",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output / "jin2024_python_matlab_paper_comparison.png", dpi=200)
    plt.close(fig)

    print(
        f"Python near k/k_n={k_norm[idx]:.3f}: "
        f"wr/wcp={py_wr[idx]:.6f}, wi/wcp={py_wi[idx]:.6f}"
    )
    print(
        f"JAX near k/k_n={k_norm[idx]:.3f}: "
        f"wr/wcp={jax_wr[idx]:.6f}, wi/wcp={jax_wi[idx]:.6f}"
    )
    print(
        f"MATLAB near k/k_n={ml_k[ml_idx]:.3f}: "
        f"wr/wcp={ml_wr[ml_idx]:.6f}, wi/wcp={ml_wi[ml_idx]:.6f}"
    )
    print("Paper marker: k/k_n~0.19, wr/wcp~0.15, growth positive")
    print(f"Saved: {output / 'jin2024_python_matlab_paper_comparison.png'}")


if __name__ == "__main__":
    main()
