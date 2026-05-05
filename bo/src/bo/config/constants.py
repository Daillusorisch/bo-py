"""
Physical constants in SI units.
Mirrors the constants defined in MATLAB bo_setup.m.

Can be dynamically reconfigured for normalized unit systems
by assigning new values (e.g., constants.C2 = 300**2).
All modules access these via `from bo.config import constants`
to pick up runtime changes.
"""

# -- SI unit values (default) --
C2 = (2.99792458e8) ** 2   # speed of light squared, m^2/s^2
EPSILON0 = 8.854187817e-12  # vacuum permittivity, F/m
MU0 = 1.0 / (C2 * EPSILON0)  # vacuum permeability, H/m
KB = 1.38064852e-23          # Boltzmann constant, J/K
QE = 1.60217662e-19          # electron charge, C
MP = 1.6726219e-27           # proton mass, kg
ME = 9.1094e-31              # electron mass, kg

# Default unit mass
MUNIT_DEFAULT = MP


def apply_normalized_units():
    """Apply normalized unit system (Muschietti17 convention):
    c2 = 300^2, epsilon0 = 1, kB = 1, qe = 1, mp = 1, me = 1/900.
    """
    global C2, EPSILON0, MU0, KB, QE, MP, ME, MUNIT_DEFAULT
    C2 = 300.0**2
    EPSILON0 = 1.0
    MU0 = 1.0 / (C2 * EPSILON0)
    KB = 1.0
    QE = 1.0
    MP = 1.0
    ME = 1.0 / 900.0
    MUNIT_DEFAULT = MP


def reset_to_si():
    """Reset constants to SI values."""
    global C2, EPSILON0, MU0, KB, QE, MP, ME, MUNIT_DEFAULT
    C2 = (2.99792458e8) ** 2
    EPSILON0 = 8.854187817e-12
    MU0 = 1.0 / (C2 * EPSILON0)
    KB = 1.38064852e-23
    QE = 1.60217662e-19
    MP = 1.6726219e-27
    ME = 9.1094e-31
    MUNIT_DEFAULT = MP
