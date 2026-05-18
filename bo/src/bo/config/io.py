"""
Input/output: parsing TOML configuration files and legacy bo.in text format.

The public loader returns ``SimulationConfig`` directly.
The legacy bo.in format is a space-delimited table with 13 columns per species row,
preceded by a single header line.
"""

import tomllib
from pathlib import Path

from bo.core.public_models import ScanConfig, SimulationConfig, SolverConfig, Species
from bo.core.semantics import (
    normalize_em3d_assembly_method,
    scan_axis_from_legacy_id,
    solver_model_from_legacy_id,
)


def parse_bo_in(text: str) -> list[Species]:
    """Parse the legacy bo.in text format (13-column space-delimited table).

    The first line is a header and is skipped.
    Each subsequent line corresponds to one species.

    Column order:
    q(e) ms(m_unit) ns(m^-3) Tzs(eV) Tps(eV) alphas Deltas
        vdsz/c vdsx/c vdsy/c vdsr/c nu_s m_or_u(1/0)
    """
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if not lines:
        return []

    # Skip header line
    data_lines = lines[1:] if len(lines) > 1 else []

    species_list = []
    for line in data_lines:
        parts = line.split()
        if len(parts) < 13:
            continue
        sp = Species(
            charge_number=float(parts[0]),
            mass_number=float(parts[1]),
            density=float(parts[2]),
            temperature_parallel=float(parts[3]),
            temperature_perp=float(parts[4]),
            losscone_alpha=float(parts[5]),
            losscone_delta=float(parts[6]),
            drift_parallel=float(parts[7]),
            drift_x=float(parts[8]),
            drift_y=float(parts[9]),
            ring_drift=float(parts[10]),
            collision_frequency=float(parts[11]),
            magnetized=bool(int(float(parts[12]))),
        )
        species_list.append(sp)

    return species_list


def load_species_from_file(filepath: str) -> list[Species]:
    """Load species from a bo.in file."""
    path = Path(filepath)
    text = path.read_text()
    return parse_bo_in(text)


def load_simulation_config(toml_path: str) -> SimulationConfig:
    """Load a TOML/bo.in configuration into the public simulation structure.

    Role:
        Gives file-based configuration the same object type as a manually
        constructed BO run.

    Formula:
        This is a boundary conversion:
            TOML or bo.in -> SimulationConfig
        and does not compute derived plasma quantities or dispersion matrices.

    Units:
        Numeric values are copied exactly from the source file after BO munit
        parsing.

    Branch assumptions:
        The legacy bo.in species-table format is still accepted at the file
        boundary, but converted immediately to public ``Species`` objects.

    Reference:
        Public architecture requirement that a config object can come from file
        loading or manual construction.
    """
    data, path = _load_toml(toml_path)
    sim_data = data.get("simulation", {})
    normalization_data = data.get("normalization", {})
    species = _load_species(data, path)
    from bo.core.units import UnitSystem

    units = (
        UnitSystem.normalized_c300_mass_ratio_900()
        if data.get("units", {}).get("normalized", False)
        else UnitSystem.si()
    )
    munit_val = _parse_munit(sim_data.get("munit", units.munit), units)
    pa_range = tuple(sim_data.get("pa_range", (0.01, 1.0, 0.01)))
    pb_range = tuple(sim_data.get("pb_range", (0.0, 0.0, 1.0)))
    initial_guess = _parse_complex(sim_data.get("wg0", "0+0j"))

    return SimulationConfig(
        B0=sim_data.get("B0", 0.0),
        species=tuple(species),
        solver=SolverConfig(
            model=solver_model_from_legacy_id(sim_data.get("iem", 1)),
            backend="numpy",
            harmonics=sim_data.get("N", 3),
            j_poles=sim_data.get("J", 8),
            assembly_method=normalize_em3d_assembly_method(sim_data.get("imethod", 1)),
        ),
        scan=ScanConfig(
            axis_a=scan_axis_from_legacy_id(sim_data.get("ipa", 1)),
            axis_b=scan_axis_from_legacy_id(sim_data.get("ipb", 1)),
            a_range=pa_range,
            b_range=pb_range,
            log_a=sim_data.get("iloga", False),
            log_b=sim_data.get("ilogb", False),
        ),
        output_level=sim_data.get("iout", 2),
        savepath=sim_data.get("savepath", "./output/"),
        munit=munit_val,
        units=units,
        normalization_mode=normalization_data.get("mode", sim_data.get("norm_mode", "default")),
        ion_species_indices=tuple(
            normalization_data.get("ion_species_indices", sim_data.get("ion_species_indices")) or ()
        ),
        sparse_mode=sim_data.get("sp", 0),
        initial_guess=initial_guess,
        gamma_parallel=sim_data.get("gamma0_para", 1.0),
        gamma_perp=sim_data.get("gamma0_perp", 1.0),
    )


def _load_toml(toml_path: str) -> tuple[dict, Path]:
    path = Path(toml_path)
    with open(path, "rb") as f:
        data = tomllib.load(f)

    return data, path


def _load_species(data: dict, path: Path) -> list[Species]:
    sim_data = data.get("simulation", {})
    if "bo_in" in sim_data:
        bo_in_path = path.parent / sim_data["bo_in"]
        return load_species_from_file(str(bo_in_path))
    return [
        Species(
            charge_number=sp_dict.get("q", 0.0),
            mass_number=sp_dict.get("m", 0.0),
            density=sp_dict.get("n", 0.0),
            temperature_parallel=sp_dict.get("Tz", 0.0),
            temperature_perp=sp_dict.get("Tp", 0.0),
            losscone_alpha=sp_dict.get("alpha", 1.0),
            losscone_delta=sp_dict.get("Delta", 1.0),
            drift_parallel=sp_dict.get("vdz", 0.0),
            drift_x=sp_dict.get("vdx", 0.0),
            drift_y=sp_dict.get("vdy", 0.0),
            ring_drift=sp_dict.get("vdr", 0.0),
            collision_frequency=sp_dict.get("nu", 0.0),
            magnetized=bool(sp_dict.get("magnetized", 1)),
        )
        for sp_dict in data.get("species", [])
    ]


def _parse_munit(raw: str | float, units) -> float:
    if isinstance(raw, str):
        return {"mp": units.mp, "me": units.me}.get(raw.lower(), units.mp)
    return raw


def _parse_complex(s: str) -> complex:
    """Parse a complex number from string like '1.914+4.455i' or '1.914-4.455i'."""
    s = s.strip().replace(" ", "").replace("*", "")
    if "i" in s or "j" in s:
        s = s.replace("i", "j")
        return complex(s)
    return complex(float(s), 0.0)
