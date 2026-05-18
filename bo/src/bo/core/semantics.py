"""Semantic runtime names shared across BO solvers."""

from __future__ import annotations

from typing import Literal, TypeAlias, cast

SolverModel: TypeAlias = Literal["es3d", "em3d", "darwin", "fluid"]
BackendName: TypeAlias = Literal["numpy", "jax"]
EM3DFormulation: TypeAlias = Literal["full_em", "darwin"]
EM3DAssemblyMethod: TypeAlias = Literal["full_diagonal", "magnetized_correction"]
ScanAxis: TypeAlias = Literal["wavenumber", "theta", "kz", "kx"]

LEGACY_MODEL_BY_ID: dict[int, SolverModel] = {
    0: "es3d",
    1: "em3d",
    2: "darwin",
    3: "fluid",
}
LEGACY_MODEL_ID_BY_NAME: dict[SolverModel, int] = {
    "es3d": 0,
    "em3d": 1,
    "darwin": 2,
    "fluid": 3,
}
LEGACY_ASSEMBLY_BY_ID: dict[int, EM3DAssemblyMethod] = {
    0: "full_diagonal",
    1: "magnetized_correction",
}
LEGACY_ASSEMBLY_ID_BY_NAME: dict[EM3DAssemblyMethod, Literal[0, 1]] = {
    "full_diagonal": 0,
    "magnetized_correction": 1,
}
LEGACY_SCAN_AXIS_BY_ID: dict[int, ScanAxis] = {
    1: "wavenumber",
    2: "theta",
    3: "kz",
    4: "kx",
}
LEGACY_SCAN_AXIS_ID_BY_NAME: dict[ScanAxis, Literal[1, 2, 3, 4]] = {
    "wavenumber": 1,
    "theta": 2,
    "kz": 3,
    "kx": 4,
}


def solver_model_from_legacy_id(value: int) -> SolverModel:
    """Convert legacy MATLAB ``iem`` code to a semantic solver model."""
    try:
        return LEGACY_MODEL_BY_ID[int(value)]
    except KeyError as exc:
        raise ValueError(f"Unknown legacy solver model id: {value}") from exc


def legacy_model_id(model: SolverModel) -> int:
    """Return the legacy ``iem`` code for filenames and MATLAB fixtures."""
    return LEGACY_MODEL_ID_BY_NAME[model]


def normalize_em3d_assembly_method(
    value: EM3DAssemblyMethod | Literal[0, 1] | int,
) -> EM3DAssemblyMethod:
    """Normalize legacy ``imethod`` or semantic EM3D assembly names."""
    if isinstance(value, str):
        if value not in LEGACY_ASSEMBLY_ID_BY_NAME:
            raise ValueError(f"Unknown EM3D assembly method: {value}")
        return cast(EM3DAssemblyMethod, value)
    try:
        return LEGACY_ASSEMBLY_BY_ID[int(value)]
    except KeyError as exc:
        raise ValueError(f"Unknown legacy EM3D assembly method: {value}") from exc


def legacy_em3d_assembly_id(method: EM3DAssemblyMethod) -> Literal[0, 1]:
    """Return the legacy ``imethod`` code for fixture compatibility."""
    return LEGACY_ASSEMBLY_ID_BY_NAME[method]


def em3d_formulation_for_model(model: SolverModel) -> EM3DFormulation:
    """Map an electromagnetic solver model to its EM3D formulation."""
    if model == "em3d":
        return "full_em"
    if model == "darwin":
        return "darwin"
    raise ValueError(f"{model!r} is not an EM3D/Darwin solver model")


def scan_axis_from_legacy_id(value: int) -> ScanAxis:
    """Convert legacy scan parameter code to a semantic scan axis."""
    try:
        return LEGACY_SCAN_AXIS_BY_ID[int(value)]
    except KeyError as exc:
        raise ValueError(f"Unknown legacy scan axis id: {value}") from exc


def legacy_scan_axis_id(axis: ScanAxis) -> Literal[1, 2, 3, 4]:
    """Return the legacy scan axis code for MATLAB-shaped indexing."""
    return LEGACY_SCAN_AXIS_ID_BY_NAME[axis]
