"""Table-driven branch classification from polarization eigenvectors.

Uses scipy.linalg.null_space on the dispersion matrix to extract
field components, then applies a priority-ordered rule table.
Adding new branch types requires only adding a row to BRANCH_RULES.
"""

from typing import Any

import numpy as np
from bo.backends.jax import make_dense_em3d_matrix

from wavek.coordinates import bo_kx_kz_from_par_perp

_OPS: dict[str, Any] = {
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: abs(a - b) < 1e-12,
}


BRANCH_RULES: list[dict[str, Any]] = [
    {
        "name": "electrostatic / Langmuir-like",
        "conditions": [("B_parallel_fraction", ">", 0.8)],
        "priority": 10,
    },
    {
        "name": "whistler / R-mode (parallel)",
        "conditions": [
            ("handedness", ">", 0.0),
            ("ellipticity", "<", 0.3),
            ("theta_deg", "<", 20.0),
        ],
        "priority": 20,
    },
    {
        "name": "whistler / R-mode (oblique)",
        "conditions": [
            ("handedness", ">", 0.0),
            ("ellipticity", "<", 0.3),
        ],
        "priority": 25,
    },
    {
        "name": "ion-cyclotron / L-mode (parallel)",
        "conditions": [
            ("handedness", "<", 0.0),
            ("ellipticity", "<", 0.3),
            ("theta_deg", "<", 20.0),
        ],
        "priority": 30,
    },
    {
        "name": "ion-cyclotron / L-mode (oblique)",
        "conditions": [
            ("handedness", "<", 0.0),
            ("ellipticity", "<", 0.3),
        ],
        "priority": 35,
    },
    {
        "name": "fast_magnetosonic / compressional",
        "conditions": [("ellipticity", "<", 0.2)],
        "priority": 40,
    },
    {
        "name": "circular polarized (unknown branch)",
        "conditions": [("ellipticity", ">", 0.6)],
        "priority": 90,
    },
    {
        "name": "unknown",
        "conditions": [],
        "priority": 100,
    },
]


def classify(polarization: dict[str, float]) -> str:
    """Match polarization features against BRANCH_RULES (first hit wins).

    Args:
        polarization: dict with keys matching BRANCH_RULES condition fields
                      (ellipticity, handedness, theta_deg, B_parallel_fraction)

    Returns:
        Branch name string.
    """
    sorted_rules = sorted(BRANCH_RULES, key=lambda r: r["priority"])
    for rule in sorted_rules:
        match = True
        for field, op_str, threshold in rule["conditions"]:
            if field not in polarization:
                match = False
                break
            value = polarization[field]
            if not _OPS[op_str](value, threshold):
                match = False
                break
        if match:
            return rule["name"]
    return "unknown"


def extract_polarization(
    k_par: float,
    k_perp: float,
    omega_obs: complex,
    plasma,
    *,
    J: int = 8,
    N_default: int = 1,
    iem: int = 1,
) -> dict[str, float]:
    """Extract polarization features from the null space of M(omega_obs, k).

    Builds the dispersion matrix M at the given (k, omega) and uses
    scipy.linalg.null_space to find the eigenvector. From the field
    components, computes ellipticity, handedness, etc.

    Returns:
        dict with: ellipticity, handedness, theta_deg, B_parallel_fraction,
                   E_x: complex, E_y: complex, E_z: complex,
                   B_x: complex, B_y: complex, B_z: complex
    """
    from scipy.linalg import eig

    kx, kz = bo_kx_kz_from_par_perp(k_par, k_perp)
    M = make_dense_em3d_matrix(
        kx,
        kz,
        plasma,
        J=J,
        N_default=N_default,
        iem=iem,
    )
    M_np = np.asarray(M)

    omega_scalar = omega_obs
    NN = M_np.shape[0]
    M_shifted = M_np - omega_scalar * np.eye(NN, dtype=M_np.dtype)
    w, vr = eig(M_shifted)
    idx_closest = np.argmin(np.abs(w))
    ns_vec = vr[:, idx_closest : idx_closest + 1]
    if ns_vec.shape[1] == 0:
        return _empty_polarization(k_par, k_perp)

    v = ns_vec[:, 0].flatten()
    NN = len(v)
    dEB = v[NN - 6 : NN]

    E_x = complex(float(dEB[0].real), float(dEB[0].imag))
    E_y = complex(float(dEB[1].real), float(dEB[1].imag))
    E_z = complex(float(dEB[2].real), float(dEB[2].imag))
    B_x = complex(float(dEB[3].real), float(dEB[3].imag))
    B_y = complex(float(dEB[4].real), float(dEB[4].imag))
    B_z = complex(float(dEB[5].real), float(dEB[5].imag))

    E_norm = np.sqrt(abs(E_x)**2 + abs(E_y)**2 + abs(E_z)**2)
    if E_norm > 1e-30:
        E_x /= E_norm
        E_y /= E_norm
        E_z /= E_norm

    eps = 1e-100
    cross = E_x.real * E_y.imag - E_x.imag * E_y.real
    ellipticity = (abs(E_x + 1j * E_y) - abs(E_x - 1j * E_y)) / (
        abs(E_x + 1j * E_y) + abs(E_x - 1j * E_y) + eps
    )
    handedness = float(cross)

    B_norm = np.sqrt(abs(B_x)**2 + abs(B_y)**2 + abs(B_z)**2)
    B_par_fraction = abs(B_z) / (B_norm + eps) if k_perp < 1e-30 else (
        abs(k_par * B_x + k_perp * B_z) / (np.sqrt(k_par**2 + k_perp**2) * B_norm + eps)
    )
    B_par_fraction = float(B_par_fraction)

    theta_deg = float(np.degrees(np.arctan2(k_perp, k_par)))
    if theta_deg < 0:
        theta_deg += 180.0

    return {
        "ellipticity": float(ellipticity),
        "handedness": handedness,
        "theta_deg": theta_deg,
        "B_parallel_fraction": B_par_fraction,
        "E_x": E_x,
        "E_y": E_y,
        "E_z": E_z,
        "B_x": B_x,
        "B_y": B_y,
        "B_z": B_z,
    }


def _empty_polarization(k_par: float, k_perp: float) -> dict:
    theta_deg = float(np.degrees(np.arctan2(k_perp, k_par)))
    if theta_deg < 0:
        theta_deg += 180.0
    return {
        "ellipticity": 0.0,
        "handedness": 0.0,
        "theta_deg": theta_deg,
        "B_parallel_fraction": 0.0,
        "E_x": 0j,
        "E_y": 0j,
        "E_z": 0j,
        "B_x": 0j,
        "B_y": 0j,
        "B_z": 0j,
    }


def classify_all(
    solutions: list[Any],
    omega_obs: complex,
    plasma,
    **kwargs: Any,
) -> list[Any]:
    """Add branch and polarization fields to each RootSolution."""
    for sol in solutions:
        pol = extract_polarization(
            sol.k_par, sol.k_perp, omega_obs, plasma, **kwargs
        )
        sol.polarization = pol
        sol.branch = classify(pol)
    return solutions
