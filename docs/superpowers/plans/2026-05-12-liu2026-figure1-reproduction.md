# Liu 2026 Figure 1 Reproduction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Single script `examples/reproduce_liu2026.py` that reproduces Figure 1 from Liu et al. 2026.

**Architecture:** Python/NumPy script using `bo.solvers.em3d.build_em3d_matrix` + `scipy.sparse.linalg.eigs` with dual-σ mode identification. Electron-proton bi-Maxwellian plasma scanned over anisotropy A and plasma beta. Reuses patterns from `examples/reproduce_jin2024.py`.

**Tech Stack:** Python 3.11+, NumPy, SciPy sparse, Matplotlib, `bo` solver (NumPy backend).

---

### Task 1: Verify worktree baseline

**Files:**
- Run: `tests/`

- [ ] **Step 1: Confirm worktree is clean**

```bash
cd .\.worktrees\liu2026-fig1
git status
```

Expected: clean working tree on branch `liu2026-fig1`.

- [ ] **Step 2: Run fast tests to confirm baseline passes**

```bash
uv run pytest -q --no-header -m "not slow" -x --timeout=60
```

Expected: all fast tests pass. If timeout issues, skip timeout flag.

---

### Task 2: Write plasma setup and parameter calculation

**Files:**
- Create: `examples/reproduce_liu2026.py` (lines 1-70)

- [ ] **Step 1: Write imports, constants, and `plasma_from_beta_anisotropy()`**

Append to `examples/reproduce_liu2026.py`:

```python
"""Reproduce Figure 1 from Liu et al. 2026 ApJ 998, 103.

Theoretical parameter scan: EMIC and mirror mode growth rates
for a bi-Maxwellian proton-electron plasma at theta=30 deg.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg
from bo.core.public_models import SimulationConfig, SolverConfig, Species
from bo.core.units import UnitSystem
from numpy import sqrt

UNITS = UnitSystem.si()
QE = UNITS.qe
ME = UNITS.me
MP = UNITS.mp
C = sqrt(UNITS.c2)
EPS0 = UNITS.epsilon0
MU0 = UNITS.mu0
KB = UNITS.kb


def plasma_from_beta_anisotropy(
    beta_par: float,
    anisotropy: float,
    B0: float = 10e-9,
    backend: str = "numpy",
):
    """Build a DerivedPlasma from parallel beta and ion temperature anisotropy.
    
    Density is set by c/v_A = 1000 (v_A = c/1000).
    T_∥ is derived from beta_par, T_⊥ = anisotropy * T_∥.
    Electrons are isotropic with T_e = T_∥.
    """
    v_A = C / 1000.0
    n_i = B0**2 / (MU0 * MP * v_A**2)
    T_par_eV = beta_par * B0**2 / (2.0 * MU0 * n_i * KB) / QE

    config = SimulationConfig(
        B0=B0,
        species=(
            Species(
                charge_number=1.0,
                mass_number=1.0,
                density=n_i,
                temperature_parallel=T_par_eV,
                temperature_perp=T_par_eV * anisotropy,
            ),
            Species(
                charge_number=-1.0,
                mass_number=ME / MP,
                density=n_i,
                temperature_parallel=T_par_eV,
                temperature_perp=T_par_eV,
            ),
        ),
        solver=SolverConfig(model="em3d", backend=backend, harmonics=3, j_poles=8, method=1),
        output_level=0,
        munit=MP,
    )
    plasma = config.to_plasma_state().derive()
    protons = [sp for sp in plasma.solver_species if sp.charge_number > 0.0]
    reference = protons[0]
    omega_cp = abs(reference.gyrofrequency)
    omega_pi = sqrt(reference.density * QE**2 / (EPS0 * MP))
    k_n = omega_pi / C
    return plasma, omega_cp, k_n, n_i, T_par_eV
```

- [ ] **Step 2: Verify the function runs**

```bash
uv run python -c "
from examples.reproduce_liu2026 import plasma_from_beta_anisotropy
p, ocp, kn, ni, tpar = plasma_from_beta_anisotropy(2.0, 4.0)
print(f'omega_cp={ocp:.4f}, k_n={kn:.4e}, n_i={ni:.4e}, T_par={tpar:.4f}')
"
```

Expected: prints valid numbers, no import errors.

---

### Task 3: Write mode-finding functions

**Files:**
- Modify: `examples/reproduce_liu2026.py` (append lines 70-150)

- [ ] **Step 1: Write `_solve_modes()` — generalized eigenvalue solver**

```python
def _solve_modes(
    kpar: float,
    kperp: float,
    plasma,
    sigma: complex,
    J: int = 8,
    N: int = 3,
    imethod: int = 1,
    k_eigs: int = 20,
    maxiter: int = 300,
) -> np.ndarray:
    """Solve dispersion at (kpar, kperp), return eigenvalues near sigma."""
    from bo.solvers.em3d import build_em3d_matrix

    matrix, mass_matrix = build_em3d_matrix(kperp, kpar, plasma, J=J, N_default=N, iem=1, imethod=imethod)
    try:
        omega, _ = scipy.sparse.linalg.eigs(matrix, M=mass_matrix, k=k_eigs, sigma=sigma, maxiter=maxiter, tol=1e-4)
    except Exception:
        omega = np.linalg.eigvals(matrix.toarray())
    return omega
```

- [ ] **Step 2: Write `find_emic_mode()` and `find_mm_mode()`**

```python
def find_emic_mode(kpar: float, kperp: float, plasma, omega_cp: float) -> tuple[float, float]:
    """Find EMIC mode: sigma=1j, select Re(omega) > 0.02*omega_cp."""
    omega = _solve_modes(kpar, kperp, plasma, sigma=1.0j)
    mask = omega.real > 0.02 * omega_cp
    if not np.any(mask):
        return 0.0, 0.0
    candidates = omega[mask]
    idx = int(np.argmax(candidates.imag))
    return float(candidates[idx].real), float(candidates[idx].imag)


def find_mm_mode(kpar: float, kperp: float, plasma, omega_cp: float) -> tuple[float, float]:
    """Find mirror mode: sigma=0, select |Re(omega)| < 0.02*omega_cp with Im>0."""
    omega = _solve_modes(kpar, kperp, plasma, sigma=0.0j)
    mask = (np.abs(omega.real) < 0.02 * omega_cp) & (omega.imag > 0)
    if not np.any(mask):
        return 0.0, 0.0
    candidates = omega[mask]
    idx = int(np.argmax(candidates.imag))
    return float(candidates[idx].real), float(candidates[idx].imag)
```

- [ ] **Step 3: Test on a single (k, beta, A) point**

```bash
uv run python -c "
from examples.reproduce_liu2026 import plasma_from_beta_anisotropy, find_emic_mode, find_mm_mode
import numpy as np
p, ocp, kn, _, _ = plasma_from_beta_anisotropy(2.0, 4.0)
k = 0.3 * kn
kpar = k * np.cos(np.radians(30))
kperp = k * np.sin(np.radians(30))
wr_e, wi_e = find_emic_mode(kpar, kperp, p, ocp)
wr_m, wi_m = find_mm_mode(kpar, kperp, p, ocp)
print(f'EMIC: wr={wr_e/ocp:.4f}, wi={wi_e/ocp:.4f}')
print(f'MM:   wr={wr_m/ocp:.4f}, wi={wi_m/ocp:.4f}')
"
```

Expected: prints two modes with different Re(omega) characteristics.

---

### Task 4: Write parameter scan and main computation

**Files:**
- Modify: `examples/reproduce_liu2026.py` (append lines 150-220)

- [ ] **Step 1: Write `compute_dispersion_panel()`**

```python
def compute_dispersion_panel(
    beta_par: float,
    anisotropy: float,
    B0: float = 10e-9,
    theta_deg: float = 30.0,
    num_k: int = 40,
    k_min_norm: float = 0.01,
    k_max_norm: float = 1.0,
    backend: str = "numpy",
):
    """Compute EMIC and MM dispersion for one (beta, A) panel.
    
    Returns dict with keys: k_norm, emic_wr, emic_wi, mm_wr, mm_wi (all normalized by omega_cp).
    """
    plasma, omega_cp, k_n, _, _ = plasma_from_beta_anisotropy(beta_par, anisotropy, B0, backend=backend)
    k_norm = np.geomspace(k_min_norm, k_max_norm, num_k)
    k_si = k_norm * k_n
    theta_rad = np.radians(theta_deg)
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)

    emic_wr = np.empty(num_k)
    emic_wi = np.empty(num_k)
    mm_wr = np.empty(num_k)
    mm_wi = np.empty(num_k)

    for i, k_val in enumerate(k_si):
        kpar = float(k_val * cos_t)
        kperp = float(k_val * sin_t)
        emic_wr[i], emic_wi[i] = find_emic_mode(kpar, kperp, plasma, omega_cp)
        mm_wr[i], mm_wi[i] = find_mm_mode(kpar, kperp, plasma, omega_cp)

    return {
        "k_norm": k_norm,
        "emic_wr": emic_wr / omega_cp,
        "emic_wi": emic_wi / omega_cp,
        "mm_wr": mm_wr / omega_cp,
        "mm_wi": mm_wi / omega_cp,
    }
```

- [ ] **Step 2: Test on a single (A, beta) pair**

```bash
uv run python -c "
from examples.reproduce_liu2026 import compute_dispersion_panel
d = compute_dispersion_panel(0.5, 2.0, num_k=10)
print('k:', d['k_norm'][:3])
print('emic_wi:', d['emic_wi'][:3])
print('mm_wi:', d['mm_wi'][:3])
"
```

Expected: arrays of length 10, EMIC dominates at beta=0.5.

---

### Task 5: Write plotting code

**Files:**
- Modify: `examples/reproduce_liu2026.py` (append lines 220-330)

- [ ] **Step 1: Write `plot_figure_1()` function**

```python
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_figure_1(panel_data: dict, scan_data: dict, savepath: str = "output"):
    """Build 3x4 layout matching Liu 2026 Figure 1."""
    betas = [0.5, 2.0, 8.0]
    anisotropies = [2, 4, 8]

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    fig.subplots_adjust(hspace=0.35, wspace=0.30)

    for row, beta in enumerate(betas):
        for col, A in enumerate(anisotropies):
            ax = axes[row, col]
            key = f"b{beta}_A{A}"
            d = panel_data[key]
            k = d["k_norm"]

            ax.plot(k, d["emic_wi"], "b-", lw=1.5, label=r"$\gamma_{\mathrm{EMIC}}$" if row == 0 and col == 0 else "")
            ax.plot(k, d["mm_wi"], "r-", lw=1.5, label=r"$\gamma_{\mathrm{MM}}$" if row == 0 and col == 0 else "")
            ax.plot(k, d["emic_wr"], "b--", lw=1.0, alpha=0.5)
            ax.plot(k, d["mm_wr"], "r--", lw=1.0, alpha=0.5)
            ax.axhline(y=0, color="gray", ls=":", lw=0.5)
            ax.set_xlabel(r"$k_\parallel / k_n$")
            ax.set_ylabel(r"$\omega / \omega_{cp}$")
            ax.set_title(fr"$\beta={beta},\ A={A}$")
            ax.set_xlim(0, k[-1])
            ax.grid(True, alpha=0.3)

    # Panels (j)-(l): max growth rate vs beta (right column, one per A)
    for row, A in enumerate(anisotropies):
        ax = axes[row, 3]
        s = scan_data[A]
        ax.semilogx(s["beta"], s["emic_max"], "b-", lw=1.5, label="EMIC" if row == 0 else "")
        ax.semilogx(s["beta"], s["mm_max"], "r-", lw=1.5, label="MM" if row == 0 else "")
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel(r"$\gamma_{\max} / \omega_{cp}$")
        ax.set_title(fr"$A = {A}$")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Liu et al. 2026 Figure 1 Reproduction", fontsize=14, fontweight="bold")
    os.makedirs(savepath, exist_ok=True)
    fpath = os.path.join(savepath, "Liu2026_fig1_reproduction.png")
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fpath}")
```

- [ ] **Step 2: Write `compute_max_growth_scan()`**

```python
def compute_max_growth_scan(
    anisotropy: int,
    beta_range=(0.1, 32.0),
    num_beta: int = 20,
    B0: float = 10e-9,
    theta_deg: float = 30.0,
    num_k: int = 30,
    backend: str = "numpy",
):
    """For a fixed A, scan beta and record max EMIC/MM growth rates."""
    betas = np.geomspace(beta_range[0], beta_range[1], num_beta)
    emic_max = np.empty(num_beta)
    mm_max = np.empty(num_beta)
    k_min_n = 0.01
    k_max_n = 1.0

    for i, beta in enumerate(betas):
        d = compute_dispersion_panel(beta, anisotropy, B0, theta_deg, num_k, k_min_n, k_max_n, backend=backend)
        emic_max[i] = np.max(d["emic_wi"]) if np.any(d["emic_wi"] > 0) else 0.0
        mm_max[i] = np.max(d["mm_wi"]) if np.any(d["mm_wi"] > 0) else 0.0

    return {"beta": betas, "emic_max": emic_max, "mm_max": mm_max}
```

- [ ] **Step 3: Write `main()` entry point**

```python
def main():
    B0 = 10e-9
    theta_deg = 30.0
    betas = [0.5, 2.0, 8.0]
    anisotropies = [2, 4, 8]

    print("Computing 3x3 dispersion panels...")
    panel_data = {}
    for beta in betas:
        for A in anisotropies:
            print(f"  beta={beta}, A={A} ...")
            panel_data[f"b{beta}_A{A}"] = compute_dispersion_panel(beta, A, B0, theta_deg)

    print("Computing max-growth beta scans (j-l)...")
    scan_data = {}
    for A in anisotropies:
        print(f"  scanning A={A} ...")
        scan_data[A] = compute_max_growth_scan(A, B0=B0, theta_deg=theta_deg)

    plot_figure_1(panel_data, scan_data)
    print("Done.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run a minimal smoke test (1 panel only)**

```bash
uv run python -c "
from examples.reproduce_liu2026 import compute_dispersion_panel, compute_max_growth_scan
d = compute_dispersion_panel(0.5, 2.0, num_k=5)
print('Panel ok, k range:', d['k_norm'][0], d['k_norm'][-1])
"
```

Expected: runs without error, prints k range.

---

### Task 6: Run full reproduction and verify output

**Files:**
- Run: `examples/reproduce_liu2026.py`

- [ ] **Step 1: Create a run script in worktree and execute**

This is a long computation (9 panels + 3 scans). Use a smaller grid for initial verification.

```bash
uv run python examples/reproduce_liu2026.py
```

Expected: script runs to completion, saves `output/Liu2026_fig1_reproduction.png`.

- [ ] **Step 2: Verify output file exists**

```bash
Test-Path -LiteralPath "output\Liu2026_fig1_reproduction.png"
```

Expected: True, file size > 10 KB.

---

### Task 7: Commit the script

**Files:**
- Add: `examples/reproduce_liu2026.py`

- [ ] **Step 1: Stage and commit**

```bash
git add examples/reproduce_liu2026.py
git commit -m "feat: reproduce Liu 2026 Figure 1 EMIC/MM dispersion"
```
