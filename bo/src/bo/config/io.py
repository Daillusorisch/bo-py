"""
Input/output: parsing TOML configuration files and legacy bo.in text format.

The TOML format maps 1:1 with SpeciesParams/SimulationParams fields.
The legacy bo.in format is a space-delimited table with 13 columns per species row,
preceded by a single header line.
"""

import tomllib
from pathlib import Path

from bo.config.params import SimulationParams, SpeciesParams


def parse_bo_in(text: str) -> list[SpeciesParams]:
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
        sp = SpeciesParams(
            q=float(parts[0]),
            m=float(parts[1]),
            n=float(parts[2]),
            Tz=float(parts[3]),
            Tp=float(parts[4]),
            alpha=float(parts[5]),
            Delta=float(parts[6]),
            vdz=float(parts[7]),
            vdx=float(parts[8]),
            vdy=float(parts[9]),
            vdr=float(parts[10]),
            nu=float(parts[11]),
            magnetized=int(float(parts[12])),
        )
        species_list.append(sp)

    return species_list


def load_species_from_file(filepath: str) -> list[SpeciesParams]:
    """Load species from a bo.in file."""
    path = Path(filepath)
    text = path.read_text()
    return parse_bo_in(text)


def load_config(toml_path: str) -> SimulationParams:
    """Load a full simulation configuration from a TOML file.

    Args:
        toml_path: Path to a .toml configuration file.

    Returns:
        SimulationParams populated with all settings and species.

    The TOML file has the following structure:

        [simulation]
        iem = 1
        B0 = 1.0e-7
        N = 3
        J = 8
        ...

        [normalization]
        munit = "mp"  # or float value

        [[species]]
        q = 1.0
        m = 1.0
        ...

    Also supports an optional `bo_in` key pointing to a legacy bo.in file,
    which will be used to populate the species list (ignoring any [[species]] table).
    """
    path = Path(toml_path)
    with open(path, "rb") as f:
        data = tomllib.load(f)

    # Handle normalized units
    units_data = data.get("units", {})
    if units_data.get("normalized", False):
        from bo.config.constants import apply_normalized_units
        apply_normalized_units()

    sim_data = data.get("simulation", {})

    # Handle species: either from legacy bo.in or from TOML [[species]]
    species_list: list[SpeciesParams] = []
    if "bo_in" in sim_data:
        bo_in_path = path.parent / sim_data["bo_in"]
        species_list = load_species_from_file(str(bo_in_path))
    elif "species" in data:
        for sp_dict in data["species"]:
            species_list.append(
                SpeciesParams(
                    q=sp_dict.get("q", 0.0),
                    m=sp_dict.get("m", 0.0),
                    n=sp_dict.get("n", 0.0),
                    Tz=sp_dict.get("Tz", 0.0),
                    Tp=sp_dict.get("Tp", 0.0),
                    alpha=sp_dict.get("alpha", 1.0),
                    Delta=sp_dict.get("Delta", 1.0),
                    vdz=sp_dict.get("vdz", 0.0),
                    vdx=sp_dict.get("vdx", 0.0),
                    vdy=sp_dict.get("vdy", 0.0),
                    vdr=sp_dict.get("vdr", 0.0),
                    nu=sp_dict.get("nu", 0.0),
                    magnetized=sp_dict.get("magnetized", 1),
                )
            )

    normalization_data = data.get("normalization", {})

    # Determine munit
    munit_val = sim_data.get("munit", 1.6726219e-27)
    if isinstance(munit_val, str):
        from bo.config import constants as _c
        munit_val = {"mp": _c.MP, "me": _c.ME}.get(munit_val.lower(), _c.MP)

    # Determine pa/pb ranges
    pa1, pa2, dpa = sim_data.get("pa_range", (0.01, 1.0, 0.01))
    pb1, pb2, dpb = sim_data.get("pb_range", (0.0, 0.0, 1.0))

    # Parse wg0 (complex)
    wg0_str = sim_data.get("wg0", "0+0j")
    wg0 = _parse_complex(wg0_str)

    params = SimulationParams(
        iem=sim_data.get("iem", 1),
        sp=sim_data.get("sp", 0),
        B0=sim_data.get("B0", 0.0),
        savepath=sim_data.get("savepath", "./output/"),
        N=sim_data.get("N", 3),
        J=sim_data.get("J", 8),
        imethod=sim_data.get("imethod", 1),
        wg0=wg0,
        ipa=sim_data.get("ipa", 1),
        ipb=sim_data.get("ipb", 1),
        iloga=sim_data.get("iloga", False),
        ilogb=sim_data.get("ilogb", False),
        pa_range=(pa1, pa2, dpa),
        pb_range=(pb1, pb2, dpb),
        iout=sim_data.get("iout", 2),
        munit=munit_val,
        norm_mode=normalization_data.get("mode", sim_data.get("norm_mode", "default")),
        ion_species_indices=normalization_data.get(
            "ion_species_indices", sim_data.get("ion_species_indices")
        ),
        species=species_list,
    )

    return params


def load_simulation_config(toml_path: str):
    """Load a TOML/bo.in configuration into the public simulation structure.

    Role:
        Gives file-based configuration the same object type as a manually
        constructed BO run.

    Formula:
        This is a boundary conversion:
            TOML or bo.in -> SimulationParams -> SimulationConfig
        and does not compute derived plasma quantities or dispersion matrices.

    Units:
        Numeric values are copied exactly from the source file after the same
        munit parsing used by ``load_config``.

    Branch assumptions:
        Compatibility parsing remains centralized in ``load_config`` until the
        old parameter object is fully retired.

    Reference:
        Public architecture requirement that a config object can come from file
        loading or manual construction.
    """
    from bo.core.public_models import SimulationConfig

    return SimulationConfig.from_legacy(load_config(toml_path))


def _parse_complex(s: str) -> complex:
    """Parse a complex number from string like '1.914+4.455i' or '1.914-4.455i'."""
    s = s.strip().replace(" ", "").replace("*", "")
    if "i" in s or "j" in s:
        s = s.replace("i", "j")
        return complex(s)
    return complex(float(s), 0.0)
