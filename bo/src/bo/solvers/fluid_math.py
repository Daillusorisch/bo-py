"""Mathematical coefficient blocks for the multi-fluid EM solver."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FluidSpeciesBlockInputs:
    """Inputs for one species block in the multi-fluid EM matrix.

    Role:
        Collects the scalar quantities needed to fill the continuity and
        momentum rows for one fluid species.

    Formula:
        The block uses kvd = kx*u_x + kz*u_z. Continuity gives
            dn <- kvd*dn + kx*n0*dvx + kz*n0*dvz.
        Momentum gives pressure terms c_perp^2*kx*dn/n0 and
        c_parallel^2*kz*dn/n0, cyclotron coupling +/- i*Omega, electric force
        i*q/m, and magnetic-pressure/drift terms listed in
        ``fluid_species_block``.

    Units:
        Inputs are in SI/active BO units. ``charge_to_mass`` is q_s/m_s.

    Branch assumptions:
        Applies to iem=3 fluid runs only. ``fluid_model == 2`` enables the
        extra polytropic magnetic-pressure terms.

    Reference:
        MATLAB ``bo_fluid_matrix.m`` species-row assignments.
    """

    kx: float
    kz: float
    vdsx: float
    vdsy: float
    vdsz: float
    gyrofrequency: float
    charge_to_mass: float
    density: float
    csp: float
    csz: float
    psp_over_b0: float
    psz_over_b0: float
    mass_density: float
    gamma_perp: float
    gamma_parallel: float
    fluid_model: int


@dataclass(frozen=True)
class FluidSpeciesBlock:
    """Matrix coefficients for one species in the multi-fluid solver.

    Role:
        Names the coefficients that were previously assigned directly into the
        sparse matrix, keeping formulas separate from row/column indices.

    Formula:
        Field names encode ``row_column`` coupling, for example ``dvx_bz`` is
        the coefficient from Bz into the dvx row.

    Units:
        Same units as the matrix coefficients in ``bo_fluid_matrix.m``.

    Branch assumptions:
        Contains only species-local rows. Global Faraday/Ampere field rows are
        still assembled separately.

    Reference:
        Current ``bo.solvers.fluid.build_fluid_matrix`` species block.
    """

    dn_dn: complex
    dn_dvx: complex
    dn_dvz: complex
    dvx_dn: complex
    dvz_dn: complex
    dvx_dvx: complex
    dvy_dvy: complex
    dvz_dvz: complex
    dvy_dvx: complex
    dvx_dvy: complex
    dvx_ex: complex
    dvy_ey: complex
    dvz_ez: complex
    dvx_bx: complex
    dvx_by: complex
    dvx_bz: complex
    dvy_bx: complex
    dvy_by: complex
    dvy_bz: complex
    dvz_bx: complex
    dvz_by: complex
    dvz_bz: complex


def fluid_species_block(inputs: FluidSpeciesBlockInputs) -> FluidSpeciesBlock:
    """Compute one species block for the multi-fluid EM matrix.

    Role:
        Evaluates all continuity and momentum coefficients for one species
        without knowing the global sparse-matrix row offsets.

    Formula:
        Let kvd = kx*u_x + kz*u_z, Q = q_s/m_s, rho = mass_density,
        PpB = P_perp/B0, PzB = P_parallel/B0, and model2 = fluid_model == 2.
        The magnetic-field couplings are:
            dvx_bx = kz*(PzB-PpB)/rho
            dvx_by = -i*Q*u_z
            dvx_bz = i*Q*u_y + model2*kx*PpB*(gamma_perp-1)/rho
            dvy_bx = i*Q*u_z
            dvy_by = kz*(PzB-PpB)/rho
            dvy_bz = -i*Q*u_x
            dvz_bx = -i*Q*u_y + kx*(PzB-PpB)/rho
            dvz_by = i*Q*u_x
            dvz_bz = -model2*kz*PzB*(gamma_parallel-1)/rho.

    Units:
        Values are returned in the same units expected by the eigenmatrix.

    Branch assumptions:
        ``psp_over_b0`` and ``psz_over_b0`` should be zero when B0 is zero.

    Reference:
        MATLAB ``bo_fluid_matrix.m`` and Python ``bo.solvers.fluid``.
    """
    kvds = inputs.kx * inputs.vdsx + inputs.kz * inputs.vdsz
    model2 = inputs.fluid_model == 2
    pressure_delta = inputs.psz_over_b0 - inputs.psp_over_b0

    return FluidSpeciesBlock(
        dn_dn=kvds,
        dn_dvx=inputs.kx * inputs.density,
        dn_dvz=inputs.kz * inputs.density,
        dvx_dn=inputs.kx * inputs.csp**2 / inputs.density,
        dvz_dn=inputs.kz * inputs.csz**2 / inputs.density,
        dvx_dvx=kvds,
        dvy_dvy=kvds,
        dvz_dvz=kvds,
        dvy_dvx=-1j * inputs.gyrofrequency,
        dvx_dvy=1j * inputs.gyrofrequency,
        dvx_ex=1j * inputs.charge_to_mass,
        dvy_ey=1j * inputs.charge_to_mass,
        dvz_ez=1j * inputs.charge_to_mass,
        dvx_bx=inputs.kz * pressure_delta / inputs.mass_density,
        dvx_by=-1j * inputs.charge_to_mass * inputs.vdsz,
        dvx_bz=(
            1j * inputs.charge_to_mass * inputs.vdsy
            + model2
            * inputs.kx
            * inputs.psp_over_b0
            * (inputs.gamma_perp - 1.0)
            / inputs.mass_density
        ),
        dvy_bx=1j * inputs.charge_to_mass * inputs.vdsz,
        dvy_by=inputs.kz * pressure_delta / inputs.mass_density,
        dvy_bz=-1j * inputs.charge_to_mass * inputs.vdsx,
        dvz_bx=(
            -1j * inputs.charge_to_mass * inputs.vdsy
            + inputs.kx * pressure_delta / inputs.mass_density
        ),
        dvz_by=1j * inputs.charge_to_mass * inputs.vdsx,
        dvz_bz=(
            -model2
            * inputs.kz
            * inputs.psz_over_b0
            * (inputs.gamma_parallel - 1.0)
            / inputs.mass_density
        ),
    )
