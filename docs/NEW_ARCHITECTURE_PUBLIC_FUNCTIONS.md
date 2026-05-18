# BO/WaveK Next Architecture and Public Functions

This document specifies the proposed Pythonic architecture for the next BO and
WaveK implementation. It is a target design, not a description of the current
MATLAB-port internals. The goals are:

- keep numerical behavior aligned with MATLAB fixtures;
- make physical state, units, distributions, backends, solvers, and inversion
  separate concepts;
- expose a small stable set of public functions for simulation and wave-vector inversion;
- keep legacy entry points as compatibility wrappers during migration.

## Package Boundaries

```text
bo
  core             typed domain models: units, species, wave vectors, results
  distributions    velocity distribution models and kinetic coefficients
  backends         NumPy/JAX array and special-function adapters
  dispersion       EM3D, ES3D, Darwin, and fluid dispersion models
  eigensolve       eigenvalue solvers and mode matchers
  scan             k-grid scans and branch tracing
  io               TOML/MATLAB compatibility adapters
  post             plotting, polarization, output

wavek
  inverse          objective, search, refinement
  models           observations and candidate solutions
  public           high-level find_k entry point
```

Dependency direction:

```text
wavek -> bo public functions
bo.post -> bo.scan/eigensolve/dispersion/core
bo.dispersion -> bo.core/distributions/backends
bo.core -> no BO dependency
```

No lower-level module should import `bo.io`, `bo.post`, or `wavek`.

## Core Data Models

### UnitSystem

```python
@dataclass(frozen=True)
class UnitSystem:
    c2: float
    epsilon0: float
    mu0: float
    kB: float
    qe: float
    mp: float
    me: float
    munit: float

    @classmethod
    def si(cls) -> "UnitSystem": ...

    @classmethod
    def normalized_c300_mass_ratio_900(cls) -> "UnitSystem": ...
```

Rules:

- solvers receive `UnitSystem` explicitly through `PlasmaState`;
- no solver imports mutable global constants;
- normalized units are represented by a value object, not module mutation;
- `normalized_c300_mass_ratio_900()` means `c=300`, `epsilon0=1`,
  `kB=1`, `qe=1`, `mp=1`, and `me=1/900`.

Example:

```python
from bo.core.units import UnitSystem

units = UnitSystem.si()
normalized = UnitSystem.normalized_c300_mass_ratio_900()
```

### Species

```python
@dataclass(frozen=True)
class Species:
    name: str
    charge_number: float
    mass_number: float
    density: float
    temperature_parallel: float
    temperature_perp: float
    drift_parallel: float = 0.0
    drift_x: float = 0.0
    drift_y: float = 0.0
    ring_drift: float = 0.0
    collision_frequency: float = 0.0
    magnetized: bool = True
    losscone_alpha: float = 1.0
    losscone_delta: float = 1.0
```

Inputs use physical units from the selected `UnitSystem`. A normalized input
file can still use normalized values, but the chosen `UnitSystem` makes that
explicit.

### DerivedSpecies

```python
@dataclass(frozen=True)
class DerivedSpecies:
    base: Species
    charge: float
    mass: float
    plasma_frequency: float
    gyrofrequency: float
    thermal_parallel: float
    thermal_perp: float
    lmdT: float
```

`DerivedSpecies` is computed, not user-authored.

### PlasmaState

```python
@dataclass(frozen=True)
class PlasmaState:
    species: tuple[Species, ...]
    B0: float
    units: UnitSystem = field(default_factory=UnitSystem.si)

    def derive(self) -> "DerivedPlasma": ...
```

```python
@dataclass(frozen=True)
class DerivedPlasma:
    species: tuple[DerivedSpecies, ...]
    B0: float
    units: UnitSystem
    normalization: "Normalization"
    distribution_state: "DistributionState"
```

Example:

```python
from bo.core.plasma import PlasmaState
from bo.core.species import Species
from bo.core.units import UnitSystem

plasma = PlasmaState(
    B0=6.5e-9,
    units=UnitSystem.si(),
    species=(
        Species(
            name="H+ beam",
            charge_number=1.0,
            mass_number=1.0,
            density=0.60e6,
            temperature_parallel=2.088,
            temperature_perp=2.088,
            drift_parallel=93e3,
            ring_drift=458e3,
        ),
    ),
)
derived = plasma.derive()
```

### Normalization

```python
@dataclass(frozen=True)
class Normalization:
    frequency: float
    wavenumber: float
    mode: Literal["default", "total_wp", "lambdaD_total", "lambdaD1", "wc_kn", "wpi_kn"]
    ion_species_indices: tuple[int, ...] = ()
```

```python
def compute_normalization(
    plasma: DerivedPlasma,
    mode: str = "default",
    ion_species_indices: Sequence[int] | None = None,
) -> Normalization: ...
```

### WaveVector

BO internal coordinates use `(kx, kz)`, where `kx` is perpendicular to `B0` and
`kz` is parallel to `B0`.

```python
@dataclass(frozen=True)
class WaveVector:
    kx: float
    kz: float

    @classmethod
    def from_parallel_perp(cls, k_parallel: float, k_perp: float) -> "WaveVector": ...

    @classmethod
    def from_magnitude_angle(cls, k: float, theta_deg: float) -> "WaveVector": ...

    @property
    def magnitude(self) -> float: ...

    @property
    def theta_deg(self) -> float: ...
```

Example:

```python
from bo.core.plasma import WaveVector

k = WaveVector.from_magnitude_angle(k=0.19 * derived.normalization.wavenumber, theta_deg=30)
```

## Distribution Functions and Interfaces

Distributions are responsible for kinetic coefficients, not matrix assembly.

```python
class Distribution(Protocol):
    def components_for(self, species: DerivedSpecies) -> "DistributionComponents": ...
```

```python
@dataclass(frozen=True)
class HarmonicCoefficients:
    An: float
    Bn: float
    Cn: float
    An0: float
    Bn0: float
    Cn0: float
```

```python
class HarmonicCoefficientProvider(Protocol):
    def coefficients(
        self,
        n: int,
        kx: float,
        species: DerivedSpecies,
        component: "DistributionComponent",
        backend: "ArrayBackend",
    ) -> HarmonicCoefficients: ...
```

Concrete providers:

```python
class MaxwellianCoefficients: ...
class RingBeamIntegralCoefficients: ...
class LossConeDistribution: ...
```

Example:

```python
from bo.distributions.ringbeam import RingBeamIntegralCoefficients

provider = RingBeamIntegralCoefficients()
coeffs = provider.coefficients(
    n=1,
    kx=k.kx,
    species=derived.species[0],
    component=derived.distribution_state.components[0][0],
    backend=NumpyBackend(),
)
```

## Backend Functions and Interfaces

The backend abstracts array operations and special functions. It does not own
the eigenvalue solver.

```python
class ArrayBackend(Protocol):
    name: Literal["numpy", "jax"]

    def asarray(self, value, dtype=None): ...
    def sqrt(self, value): ...
    def exp(self, value): ...
    def abs(self, value): ...
    def bessel_i_scaled(self, n: int, x): ...
    def bessel_j(self, n: int, x): ...
```

```python
class NumpyBackend: ...
class JaxBackend: ...
```

Example:

```python
from bo.backends.numpy import NumpyBackend
from bo.backends.jax import JaxBackend

model_np = EM3DModel(backend=NumpyBackend())
model_jax = EM3DModel(backend=JaxBackend())
```

## Dispersion Model Functions

### Common Interface

```python
class DispersionModel(Protocol):
    name: str

    def build_operator(
        self,
        plasma: DerivedPlasma,
        k: WaveVector,
    ) -> "DispersionOperator": ...
```

```python
@dataclass(frozen=True)
class DispersionOperator:
    matrix: Any
    mass_matrix: Any | None
    layout: "MatrixLayout"
    model_name: str
```

### EM3DModel

```python
@dataclass(frozen=True)
class EM3DOptions:
    j_poles: int = 8
    harmonics: int = 3
    method: Literal[0, 1] = 1
    formulation: Literal["full_em", "darwin"] = "full_em"
    dense: bool = False
```

```python
class EM3DModel:
    def __init__(
        self,
        backend: ArrayBackend | None = None,
        options: EM3DOptions | None = None,
    ) -> None: ...

    def build_operator(
        self,
        plasma: DerivedPlasma,
        k: WaveVector,
    ) -> DispersionOperator: ...
```

Example:

```python
from bo.backends.numpy import NumpyBackend
from bo.core.plasma import WaveVector
from bo.dispersion.em3d import EM3DModel, EM3DOptions

model = EM3DModel(
    backend=NumpyBackend(),
    options=EM3DOptions(j_poles=8, harmonics=3, method=1),
)
operator = model.build_operator(derived, WaveVector.from_magnitude_angle(k=1e-6, theta_deg=30))
```

### ES3DModel

```python
@dataclass(frozen=True)
class ES3DOptions:
    j_poles: int = 8
    harmonics: int = 3
```

```python
class ES3DModel:
    def __init__(self, backend: ArrayBackend | None = None, options: ES3DOptions | None = None): ...
    def build_operator(self, plasma: DerivedPlasma, k: WaveVector) -> DispersionOperator: ...
```

### FluidModel

```python
@dataclass(frozen=True)
class FluidOptions:
    gamma_parallel: float = 3.0
    gamma_perp: float = 2.0
```

```python
class FluidModel:
    def __init__(self, options: FluidOptions | None = None): ...
    def build_operator(self, plasma: DerivedPlasma, k: WaveVector) -> DispersionOperator: ...
```

### Core Solver Construction Example

The core solver is assembled from explicit parts: configuration, backend,
dispersion model, eigenvalue solver, and mode matcher. The high-level
`run_simulation()` function performs this wiring automatically, but the same
pieces can be composed manually for tests, WaveK, and research scripts.

```python
import numpy as np

from bo.backends.numpy import NumpyBackend
from bo.backends.jax import JaxBackend
from bo.core.config import SimulationConfig, SolverConfig
from bo.core.plasma import WaveVector
from bo.dispersion.em3d import EM3DModel, EM3DOptions
from bo.eigensolve.matching import ModeMatcher
from bo.eigensolve.scipy import EigenSolveOptions, ScipyEigenSolver


def build_core_solver(config: SimulationConfig):
    backend = NumpyBackend() if config.solver.backend == "numpy" else JaxBackend()

    model = EM3DModel(
        backend=backend,
        options=EM3DOptions(
            j_poles=config.solver.j_poles,
            harmonics=config.solver.harmonics,
            method=config.solver.method,
            formulation=config.solver.formulation,
        ),
    )

    eigensolver = ScipyEigenSolver(
        EigenSolveOptions(
            max_modes=config.solver.max_modes,
            sigma=config.solver.sigma,
            use_sparse=True,
        )
    )

    matcher = ModeMatcher()
    return model, eigensolver, matcher


derived = config.plasma.derive()
model, eigensolver, matcher = build_core_solver(config)

k = WaveVector.from_magnitude_angle(
    k=0.19 * derived.normalization.wavenumber,
    theta_deg=30.0,
)
operator = model.build_operator(derived, k)
eigs = eigensolver.solve(operator)
mode = matcher.select_growing(eigs, real_abs_max=3.0, imag_min=1e-10)

omega_n = mode.omega / derived.normalization.frequency
print(np.real(omega_n), np.imag(omega_n))
```

### Mathematical Code Refactoring Example

The EM3D implementation should avoid one giant function containing species
loops, branch conditions, coefficient formulas, and sparse-matrix writes. The
target style is to make every mathematical concept explicit and testable:

- `MatrixLayout` owns indices only;
- `HarmonicCoefficientProvider` owns `An/Bn/Cn` only;
- `PoleBlockBuilder` owns `p11...p33` formulas only;
- `MatrixAssembler` owns sparse/dense writes only.

The branch selection happens once when the model is built, not repeatedly
inside every formula.

```python
@dataclass(frozen=True)
class PoleBlock:
    p11: complex
    p12: complex
    p13: complex
    p21: complex
    p22: complex
    p23: complex
    p31: complex
    p32: complex
    p33: complex

    def as_tuple(self) -> tuple[complex, ...]:
        return (
            self.p11, self.p12, self.p13,
            self.p21, self.p22, self.p23,
            self.p31, self.p32, self.p33,
        )
```

```python
class HarmonicCoefficientProvider(Protocol):
    def coefficients(
        self,
        n: int,
        kx: float,
        species: DerivedSpecies,
        component: DistributionComponent,
        backend: ArrayBackend,
    ) -> HarmonicCoefficients:
        ...
```

Two coefficient implementations replace the current repeated `if vdsr == 0`
branches:

```python
class BesselHarmonicCoefficients:
    def coefficients(self, n, kx, species, component, backend):
        a = kx * component.rho_c * backend.sqrt(2.0)
        x = 0.5 * a**2

        gamma_n = backend.bessel_i_scaled(n, x)
        gamma_p = 0.5 * (
            backend.bessel_i_scaled(n + 1, x)
            + backend.bessel_i_scaled(n - 1, x)
            - 2.0 * gamma_n
        )

        scale = 4.0 / component.normalization
        An = scale * gamma_n / 2.0
        Bn = scale * gamma_p * a / 4.0
        Cn = scale * (gamma_n * n**2 / x / 4.0 - gamma_p * x / 2.0)

        return HarmonicCoefficients(An=An, Bn=Bn, Cn=Cn, An0=An, Bn0=Bn, Cn0=Cn)
```

```python
class RingBeamIntegralCoefficients:
    def coefficients(self, n, kx, species, component, backend):
        a = kx * component.rho_c * backend.sqrt(2.0)
        b = component.ring_speed_over_thermal
        scale = 4.0 / component.normalization

        An = scale * backend.integrals.funAn(n, a, b, b)
        Bn = scale * backend.integrals.funBn(n, a, b, b)
        Cn = scale * backend.integrals.funCn(n, a, b, b)
        An0 = scale * backend.integrals.funAn(n, a, b, 0.0)
        Bn0 = scale * backend.integrals.funBn(n, a, b, 0.0)
        Cn0 = scale * backend.integrals.funCn(n, a, b, 0.0)

        return HarmonicCoefficients(An=An, Bn=Bn, Cn=Cn, An0=An0, Bn0=Bn0, Cn0=Cn0)
```

Provider selection is centralized:

```python
def coefficient_provider_for(species: DerivedSpecies) -> HarmonicCoefficientProvider:
    if species.base.ring_drift == 0.0:
        return BesselHarmonicCoefficients()
    return RingBeamIntegralCoefficients()
```

The magnetized pole formula then contains no distribution branch. It receives
the coefficients it needs and only expresses the mathematics:

```python
def magnetized_pole_block(
    *,
    n: int,
    k: WaveVector,
    species: DerivedSpecies,
    component: DistributionComponent,
    pole: JPole,
    coeffs: HarmonicCoefficients,
) -> PoleBlock:
    """Return the magnetized susceptibility pole block for one species term.

    The block maps electric-field components (Ex, Ey, Ez) to velocity/current
    response components (vx, vy, vz) for a fixed harmonic n and J-pole.

    Notation used below:
    - A/B/C are the finite-ring harmonic moments for the current drift.
    - A0/B0/C0 are the same moments evaluated with zero perpendicular drift.
    - `nwc = n * wc` is the cyclotron harmonic shift.
    - `nk = nwc / kx` appears after converting gyrophase response to x-motion.
    - `cz` is the current J-pole abscissa in the parallel plasma dispersion
      approximation.
    - `kz_cz` is the parallel pole phase k_parallel * c_j.
    """
    wc = species.gyrofrequency
    vt_perp = component.thermal_perp
    vt_para = species.thermal_parallel
    vdx = species.base.drift_x
    vdy = species.base.drift_y
    vdz = species.base.drift_parallel
    nu = species.base.collision_frequency

    nwc = n * wc
    nk = nwc / k.kx
    cz = pole.c
    cyclotron_shift = nwc + k.kx * vdx - 1j * nu
    pole_shift = nwc - 1j * nu
    kz_cz = k.kz * cz
    kz_drift = k.kz * vdz - 1j * nu
    vz_phase = cz * vt_para + vdz
    vz_ratio = cz + vdz / vt_para

    A = coeffs.An
    B = coeffs.Bn
    C = coeffs.Cn
    A0 = coeffs.An0
    B0 = coeffs.Bn0
    C0 = coeffs.Cn0

    # p11: Ex -> vx.
    # Formula:
    #   p11 = (nk + vdx) * [
    #       nk*cyclotron_shift*A/vt_perp^2
    #       + A0*(nk + vdx)*kz_cz/vt_para
    #   ]
    # Meaning:
    #   direct x cyclotron-harmonic response plus zero-ring-drift parallel-pole
    #   correction from A0.
    p11 = (nk + vdx) * (
        nk * cyclotron_shift * A / vt_perp**2
        + A0 * (nk + vdx) * kz_cz / vt_para
    )

    # p12: Ey -> vx.
    # Formula:
    #   p12 = (nk + vdx) * {
    #       vdy * [nwc*A/vt_perp^2 + A0*kz_cz/vt_para]
    #       + i * [pole_shift*B/vt_perp + B0*vt_perp*kz_cz/vt_para]
    #   }
    # Meaning:
    #   y-drift coupling into x response plus gyrophase derivative term. B is
    #   the finite-ring derivative moment; B0 is the zero-drift pole correction.
    p12 = (nk + vdx) * (
        vdy * (nwc * A / vt_perp**2 + A0 * kz_cz / vt_para)
        + 1j * (
            pole_shift * B / vt_perp
            + B0 * vt_perp * kz_cz / vt_para
        )
    )

    # p13: Ez -> vx.
    # Formula:
    #   p13 = (nk + vdx) * {
    #       nwc*vz_phase*A/vt_perp^2
    #       + A0 * [kz*cz^2 + kz_drift*cz/vt_para]
    #   }
    # Meaning:
    #   Ez drives x response through the parallel phase vz_phase. The A0 term is
    #   the Landau/J-pole correction for parallel electric forcing.
    p13 = (nk + vdx) * (
        nwc * vz_phase * A / vt_perp**2
        + A0 * (k.kz * cz**2 + kz_drift * cz / vt_para)
    )

    # p21: Ex -> vy.
    # Formula:
    #   p21 = nk*cyclotron_shift*(-i*vt_perp*B + vdy*A)/vt_perp^2
    #       + (nk + vdx)*(-i*vt_perp*B0 + vdy*A0)*kz_cz/vt_para
    # Meaning:
    #   transverse gyrophase partner of p11. The -i*B term is gyrophase
    #   rotation; the vdy*A term is y-drift response.
    p21 = (
        nk * cyclotron_shift * (-1j * vt_perp * B + vdy * A) / vt_perp**2
        + (nk + vdx) * (-1j * vt_perp * B0 + vdy * A0) * kz_cz / vt_para
    )

    # p22: Ey -> vy.
    # Formula:
    #   p22 =
    #       vdy*nwc*(-i*vt_perp*B + vdy*A)/vt_perp^2
    #       + vdy*(-i*vt_perp*B0 + vdy*A0)*kz_cz/vt_para
    #       + pole_shift*(C + i*vdy*B/vt_perp)
    #       + vt_perp*(vt_perp*C0 + i*vdy*B0)*kz_cz/vt_para
    # Meaning:
    #   full transverse yy susceptibility: drift coupling, gyrophase derivative,
    #   pure C moment, and zero-drift parallel-pole correction.
    p22 = (
        vdy * nwc * (-1j * vt_perp * B + vdy * A) / vt_perp**2
        + vdy * (-1j * vt_perp * B0 + vdy * A0) * kz_cz / vt_para
        + pole_shift * (C + 1j * vdy * B / vt_perp)
        + vt_perp * (vt_perp * C0 + 1j * vdy * B0) * kz_cz / vt_para
    )

    # p23: Ez -> vy.
    # Formula:
    #   p23 =
    #       (vdy*A - i*vt_perp*B)*vz_phase*nwc/vt_perp^2
    #       + (vdy*A0 - i*vt_perp*B0)*(kz_cz + kz_drift/vt_para)*cz
    # Meaning:
    #   Ez drives y response through parallel phase and gyrophase derivative.
    #   The second term is the zero-drift J-pole correction.
    p23 = (
        (vdy * A - 1j * vt_perp * B) * vz_phase * nwc / vt_perp**2
        + (vdy * A0 - 1j * vt_perp * B0) * (kz_cz + kz_drift / vt_para) * cz
    )

    # p31: Ex -> vz.
    # Formula:
    #   p31 =
    #       nk*cyclotron_shift*vz_phase*A/vt_perp^2
    #       + A0*(nk + vdx)*vz_ratio*kz_cz
    # Meaning:
    #   Ex drives parallel response through cyclotron-shifted finite-drift A,
    #   plus A0 parallel-pole correction scaled by vz_ratio.
    p31 = (
        nk * cyclotron_shift * vz_phase * A / vt_perp**2
        + A0 * (nk + vdx) * vz_ratio * kz_cz
    )

    # p32: Ey -> vz.
    # Formula:
    #   p32 =
    #       vdy * [nwc*A*cz*vt_para/vt_perp^2 + A0*kz*cz^2]
    #       + vdy*vdz * [nwc*A/vt_perp^2 + A0*kz_cz/vt_para]
    #       + i * [pole_shift*B*vt_para/vt_perp + B0*kz*vt_perp*cz] * vz_ratio
    # Meaning:
    #   Ey drives parallel response through y-drift, parallel drift, and
    #   gyrophase B/B0 correction.
    p32 = (
        vdy * (nwc * A * cz * vt_para / vt_perp**2 + A0 * k.kz * cz**2)
        + vdy * vdz * (nwc * A / vt_perp**2 + A0 * kz_cz / vt_para)
        + 1j
        * (pole_shift * B * vt_para / vt_perp + B0 * k.kz * vt_perp * cz)
        * vz_ratio
    )

    # p33: Ez -> vz.
    # Formula:
    #   p33 = {
    #       nwc*(vt_para^2*cz + vt_para*vdz)*A/vt_perp^2
    #       + A0*cz*(cz*kz*vt_para + kz_drift)
    #   } * vz_ratio
    # Meaning:
    #   pure parallel Ez -> vz susceptibility. A gives finite-drift parallel
    #   phase response; A0 gives the J-pole correction.
    p33 = (
        (
            nwc * (vt_para**2 * cz + vt_para * vdz) * A / vt_perp**2
            + A0 * cz * (cz * k.kz * vt_para + kz_drift)
        )
        * vz_ratio
    )

    return PoleBlock(
        p11=p11,
        p12=p12,
        p13=p13,
        p21=p21,
        p22=p22,
        p23=p23,
        p31=p31,
        p32=p32,
        p33=p33,
    )
```

The species loop becomes orchestration instead of formula storage:

```python
def build_species_blocks(
    plasma: DerivedPlasma,
    layout: MatrixLayout,
    k: WaveVector,
    poles: Sequence[JPole],
    backend: ArrayBackend,
) -> Iterator[MatrixContribution]:
    for species_index, species in enumerate(plasma.species):
        provider = coefficient_provider_for(species)
        harmonics = layout.harmonics_for(species_index)

        for component_index, component in enumerate(plasma.distribution_state[species_index]):
            for n in harmonics:
                coeffs = provider.coefficients(n, k.kx, species, component, backend)

                for pole_index, pole in enumerate(poles):
                    block = magnetized_pole_block(
                        n=n,
                        k=k,
                        species=species,
                        component=component,
                        pole=pole,
                        coeffs=coeffs,
                    )
                    yield MatrixContribution(
                        species_index=species_index,
                        component_index=component_index,
                        harmonic=n,
                        pole_index=pole_index,
                        block=block,
                    )
```

Matrix assembly is the only layer that knows about row and column numbers:

```python
class MatrixAssembler:
    def add_contribution(self, contribution: MatrixContribution) -> None:
        rows = self.layout.velocity_rows(contribution)
        cols = self.layout.field_columns()
        weight = self.weight_for(contribution)

        for row, value in zip(rows.x, contribution.block.as_tuple()[0:3]):
            self.matrix[row, cols.electric] += weight * value

        for row, value in zip(rows.y, contribution.block.as_tuple()[3:6]):
            self.matrix[row, cols.electric] += weight * value

        for row, value in zip(rows.z, contribution.block.as_tuple()[6:9]):
            self.matrix[row, cols.electric] += weight * value
```

This structure removes the main sources of current complexity:

- no formatter-damaged 200-line formula block inside assembly code;
- no repeated `if vdsr`, `if magnetized`, `if imethod`, `if iem` mixed into
  the same loop;
- every mathematical function has a small input object and a direct fixture test;
- NumPy and JAX reuse the same formula functions through `ArrayBackend`.

### Mathematical Comment Standard

Every function in `bo.dispersion`, `bo.distributions`, and `bo.eigensolve`
must document the mathematics at the same level as the code. This is required
for both small helper functions and large formula blocks.

Required docstring fields:

- `Role`: what physical/mathematical object the function computes.
- `Formula`: the mathematical expression, using the same variable names as the
  code where possible.
- `Units`: expected units or normalized units for every dimensional input.
- `Branch assumptions`: which distribution/model branch selected this function.
- `Reference`: MATLAB function/line range, paper equation, or fixture used for
  validation.

For large `pij`-style formula blocks, each assignment must have an adjacent
comment containing:

- the component mapping, for example `p13: Ez -> vx`;
- the physical interpretation of the term groups;
- the explicit mathematical expression for that `pij`;
- any zero-drift or pole-correction terms such as `A0/B0/C0`.

Example comment shape:

```python
# p12: Ey -> vx.
# Formula:
#   p12 = (nk + vdx) * {
#       vdy * [nwc*A/vt_perp^2 + A0*kz*cz/vt_para]
#       + i * [(nwc - i*nu)*B/vt_perp + B0*vt_perp*kz*cz/vt_para]
#   }
# Meaning:
#   drift coupling from y-drift into x response plus gyrophase derivative
#   contribution. A0/B0 terms are zero-ring-drift parallel-pole corrections.
```

## Eigenvalue Solving Functions

```python
@dataclass(frozen=True)
class EigenSolveOptions:
    max_modes: int = 100
    sigma: complex | None = None
    use_sparse: bool = True
    tolerance: float = 1e-8
```

```python
@dataclass(frozen=True)
class EigenResult:
    omega: np.ndarray
    eigenvectors: np.ndarray | None
    operator: DispersionOperator
```

```python
class EigenSolver:
    def solve(
        self,
        operator: DispersionOperator,
        options: EigenSolveOptions | None = None,
    ) -> EigenResult: ...
```

Concrete solvers:

```python
class ScipyEigenSolver: ...
class JaxDenseEigenSolver: ...
```

Example:

```python
from bo.eigensolve.scipy import ScipyEigenSolver, EigenSolveOptions

solver = ScipyEigenSolver()
result = solver.solve(operator, EigenSolveOptions(max_modes=40, sigma=1j))
print(result.omega[:5])
```

## Mode Selection Functions

```python
@dataclass(frozen=True)
class Mode:
    omega: complex
    index: int
    residual: float | None = None
    label: str | None = None
```

```python
class ModeMatcher:
    def select_growing(
        self,
        result: EigenResult,
        real_abs_max: float | None = None,
        imag_min: float = 0.0,
    ) -> Mode: ...

    def select_nearest(
        self,
        result: EigenResult,
        target: complex,
        use_imag: bool = True,
    ) -> Mode: ...
```

Example:

```python
from bo.eigensolve.matching import ModeMatcher

matcher = ModeMatcher()
mode = matcher.select_growing(result, real_abs_max=3.0, imag_min=1e-10)
print(mode.omega)
```

## Scan Functions

```python
@dataclass(frozen=True)
class ScanPoint:
    k: WaveVector
    mode: Mode
```

```python
@dataclass(frozen=True)
class ScanResult:
    points: tuple[ScanPoint, ...]
    normalization: Normalization

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
```

```python
class DispersionScanner:
    def __init__(
        self,
        model: DispersionModel,
        eigensolver: EigenSolver,
        matcher: ModeMatcher,
    ) -> None: ...

    def scan_magnitude(
        self,
        plasma: DerivedPlasma,
        k_values: Sequence[float],
        theta_deg: float,
        selector: Callable[[EigenResult], Mode],
    ) -> ScanResult: ...
```

Example:

```python
scanner = DispersionScanner(model, solver, matcher)
scan = scanner.scan_magnitude(
    plasma=derived,
    k_values=np.linspace(0.03, 0.50, 20) * derived.normalization.wavenumber,
    theta_deg=30.0,
    selector=lambda eig: matcher.select_growing(eig, real_abs_max=3.0, imag_min=1e-10),
)
k_norm, wr_norm, wi_norm = scan.arrays()
```

## High-Level BO Public Functions

### SimulationConfig

The main public functions receive a `SimulationConfig` object. That object can
be loaded from TOML or constructed directly in Python. File loading is an IO
adapter, not the only way to configure a simulation.

```python
@dataclass(frozen=True)
class ScanConfig:
    k_min: float
    k_max: float
    num_k: int
    theta_deg: float = 0.0
    spacing: Literal["linear", "log"] = "linear"
```

```python
@dataclass(frozen=True)
class SolverConfig:
    model: Literal["em3d", "es3d", "fluid"] = "em3d"
    backend: Literal["numpy", "jax"] = "numpy"
    j_poles: int = 8
    harmonics: int = 3
    method: Literal[0, 1] = 1
    formulation: Literal["full_em", "darwin"] = "full_em"
    eigensolver: Literal["scipy", "jax_dense"] = "scipy"
    max_modes: int = 100
    sigma: complex | None = None
```

```python
@dataclass(frozen=True)
class SimulationConfig:
    plasma: PlasmaState
    normalization_mode: str = "default"
    ion_species_indices: tuple[int, ...] = ()
    solver: SolverConfig = field(default_factory=SolverConfig)
    scan: ScanConfig | None = None
```

### load_config

```python
def load_config(path: str | Path) -> SimulationConfig: ...
```

Example from file:

```python
from bo.io.config import load_config

config = load_config("examples/ringbeam/parameters.toml")
derived = config.plasma.derive()
```

Example by hand:

```python
from bo.core.config import ScanConfig, SimulationConfig, SolverConfig

config = SimulationConfig(
    plasma=plasma,
    normalization_mode="default",
    solver=SolverConfig(
        model="em3d",
        backend="jax",
        j_poles=8,
        harmonics=3,
        method=1,
    ),
    scan=ScanConfig(k_min=0.03, k_max=0.50, num_k=20, theta_deg=30.0),
)
```

### solve_at

```python
def solve_at(
    plasma: PlasmaState | DerivedPlasma,
    k: WaveVector,
    model: DispersionModel | None = None,
    eigensolver: EigenSolver | None = None,
    options: EigenSolveOptions | None = None,
) -> EigenResult: ...
```

Example:

```python
from bo.public import solve_at

result = solve_at(derived, k, model=model)
mode = ModeMatcher().select_growing(result)
```

### run_simulation

```python
def run_simulation(
    config: SimulationConfig | str | Path,
    *,
    backend: Literal["numpy", "jax"] | None = None,
) -> ScanResult: ...
```

Example:

```python
from bo.public import run_simulation

scan_from_file = run_simulation("examples/coldplasma/parameters.toml")
scan_from_object = run_simulation(config, backend="numpy")
```

## WaveK Public Functions

WaveK should operate on an observation and a BO dispersion service.

### Observation

```python
@dataclass(frozen=True)
class WaveObservation:
    omega: complex
    B0: float
    plasma: PlasmaState
    polarization: dict[str, float] | None = None
```

### Candidate

```python
@dataclass(frozen=True)
class KCandidate:
    k_parallel: float
    k_perp: float
    omega_model: complex
    residual: float
    branch: str | None
    verified: bool
```

### find_k

```python
def find_k(
    observation: WaveObservation,
    *,
    model: DispersionModel | None = None,
    backend: Literal["numpy", "jax"] = "jax",
    k_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    grid_shape: tuple[int, int] = (80, 80),
    refine: bool = False,
    max_candidates: int = 8,
) -> list[KCandidate]: ...
```

Example:

```python
from wavek.public import find_k
from wavek.models.observation import WaveObservation

obs = WaveObservation(
    omega=0.154486 * derived.normalization.frequency + 0.215570j * derived.normalization.frequency,
    B0=derived.B0,
    plasma=plasma,
)

candidates = find_k(
    obs,
    model=EM3DModel(backend=JaxBackend()),
    backend="jax",
    grid_shape=(96, 96),
    refine=True,
)

best = candidates[0]
print(best.k_parallel, best.k_perp, best.residual)
```

## Jin 2024 Example With the Public Functions

```python
import numpy as np

from bo.backends.jax import JaxBackend
from bo.backends.numpy import NumpyBackend
from bo.core.plasma import PlasmaState, WaveVector
from bo.core.species import Species
from bo.core.units import UnitSystem
from bo.dispersion.em3d import EM3DModel, EM3DOptions
from bo.eigensolve.matching import ModeMatcher
from bo.eigensolve.scipy import EigenSolveOptions, ScipyEigenSolver
from bo.scan import DispersionScanner


def build_jin2024_plasma() -> PlasmaState:
    return PlasmaState(
        B0=6.5e-9,
        units=UnitSystem.si(),
        species=(
            Species("H+ 1", 1, 1, 0.60e6, 2.088, 2.088, drift_parallel=93e3, ring_drift=458e3),
            Species("H+ 2", 1, 1, 1.50e6, 0.532, 0.522, drift_parallel=-2.38e3, ring_drift=17.5),
            Species("H+ 3", 1, 1, 0.90e6, 31.514, 39.873, drift_parallel=-4.22e3, ring_drift=41.2),
            Species("H+ 4", 1, 1, 0.346e6, 5209.408, 4181.224, drift_parallel=-55.7e3, ring_drift=376.0),
            Species("e- 1", -1, 1 / 1836.152, 3.59e6, 0.0, 0.0, drift_parallel=92.1e3, ring_drift=36.7),
            Species("e- 2", -1, 1 / 1836.152, 0.535e6, 0.0, 0.0, drift_parallel=-125e3, ring_drift=576e3),
            Species("e- 3", -1, 1 / 1836.152, 0.0315e6, 0.007, 0.015, drift_parallel=-1014e3, ring_drift=1143e3),
            Species("e- 4", -1, 1 / 1836.152, 0.0099e6, 1.132, 155.0, drift_parallel=19998e3, ring_drift=13922e3),
            Species("e- 5", -1, 1 / 1836.152, 0.0043e6, 282.579, 67.063, drift_parallel=16026e3, ring_drift=18953e3),
        ),
    )


plasma = build_jin2024_plasma()
derived = plasma.derive()
model = EM3DModel(backend=NumpyBackend(), options=EM3DOptions(j_poles=8, harmonics=3))
solver = ScipyEigenSolver(EigenSolveOptions(max_modes=20, sigma=1j))
matcher = ModeMatcher()
scanner = DispersionScanner(model, solver, matcher)

k_norm = np.linspace(0.03, 0.50, 20)
scan = scanner.scan_magnitude(
    derived,
    k_values=k_norm * derived.normalization.wavenumber,
    theta_deg=30.0,
    selector=lambda eig: matcher.select_growing(eig, real_abs_max=3.0, imag_min=1e-10),
)

k, wr, wi = scan.arrays()
wr_n = wr / derived.normalization.frequency
wi_n = wi / derived.normalization.frequency
```

## Legacy Compatibility Functions

These functions remain during migration and call into the new architecture
internally:

```python
def build_em3d_matrix(
    kx: float,
    kz: float,
    species_data: list[dict],
    lcone_data: dict,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    imethod: int = 1,
) -> tuple[Any, Any | None]: ...
```

```python
def build_em3d_matrix_jax(
    kx: float,
    kz: float,
    species_data: list[dict],
    lcone_data: dict,
    J: int = 8,
    N_default: int = 3,
    iem: int = 1,
    imethod: int = 1,
) -> tuple[Any, Any | None]: ...
```

```python
def run_simulation(config: SimulationConfig | str | Path) -> ScanResult: ...
```

Compatibility rules:

- old functions keep current signatures until examples and WaveK are migrated;
- old dict field names are adapted at module boundaries only;
- new internals never create new MATLAB-style dicts;
- deprecation warnings are added only after all tests and examples use the new public functions.

## Refactor Acceptance Criteria

Every migration phase must pass:

```powershell
uv run pytest -q
uv run ruff check .
```

Required numerical checks:

- MATLAB kwout fixtures remain within existing tolerances;
- EM3D/Darwin fixtures compare NumPy, JAX, and MATLAB;
- ES3D/fluid fixtures compare NumPy and MATLAB until JAX implementations exist;
- Jin 2024 NumPy/JAX/MATLAB curves remain aligned with Figure 3(c);
- normalized-units cases do not depend on import-time global constants.
