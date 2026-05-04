"""
Physical constants in SI units.
Mirrors the constants defined in MATLAB bo_setup.m.
"""

C2 = (2.99792458e8) ** 2  # speed of light squared, m^2/s^2
EPSILON0 = 8.854187817e-12  # vacuum permittivity, F/m
MU0 = 1.0 / (C2 * EPSILON0)  # vacuum permeability, H/m
KB = 1.38064852e-23  # Boltzmann constant, J/K
QE = 1.60217662e-19  # electron charge, C
MP = 1.6726219e-27  # proton mass, kg
ME = 9.1094e-31  # electron mass, kg

# Default unit mass (can be overridden by simulation params)
MUNIT_DEFAULT = MP  # proton mass as default unit mass
