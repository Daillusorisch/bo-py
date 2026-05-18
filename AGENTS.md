# MVA Demo — Agent Guide

## Quick start

```powershell
uv sync                        # install all deps including dev
uv run pytest -q               # run all fast tests
uv run pytest -m slow          # run slow tests (wavek verification)
uv run pytest -x --no-header   # fast-fail, minimal output
uv run ruff check .            # lint
uv run pytest tests/test_01_coldplasma.py -v           # single test file
uv run pytest tests/test_11_jax_align.py -x -v         # JAX-vs-NumPy alignment
uv run bo examples/coldplasma/parameters.toml          # CLI entry
```

## Project structure

- **`bo/`** — plasma dispersion solver (NumPy + JAX backends). Package dir: `bo/src/bo/`.
- **`wavek/`** — wave-vector inversion, depends on `bo` at workspace level. Package dir: `wavek/src/wavek/`.
- **`bo-matlab/`** — original MATLAB reference. **Do not edit** — used only for fixture alignment tests.
- **`tests/`** — all tests at repo root. Test fixtures in `tests/fixtures/` (MATLAB kwout text files + `.mat`).
- **`docs/NEW_ARCHITECTURE_PUBLIC_FUNCTIONS.md`** — authoritative architecture reference. Read before significant refactoring.
- **`examples/`** — per-scenario TOML configs + reproduction scripts (e.g. `Jin_2024`).

## Architecture rules

- **Public API is `bo.public`** (typed models: `PlasmaState`, `Species`, `WaveVector`, `SimulationConfig`). Legacy dict-based signature wrappers exist for migration but should not be extended.
- **Never import mutable constants globals.** Modules receive `UnitSystem` explicitly through `PlasmaState`. No `from bo.config import constants`.
- **`bo.dispersion`** hides backend selection — EM3DModel/ES3DModel/FluidModel dispatch internally. WaveK uses BO public functions, never solver internals.
- **No `species_data` / `lcone_data` dicts** in new code. All solver layers receive typed `DerivedPlasma`.

## Testing conventions

- Markers: `slow` (defined in root `pyproject.toml`) for heavy numerical scans (`tests/test_23_wavek_verify.py`).
- Integration tests (`test_3*`) enforce architecture boundaries (import assertions, forbidden dict patterns, module existence checks).
- JAX tests require `jax.config.update("jax_enable_x64", True)` at module import time.
- Backend alignment tests use helpers from `tests/conftest.py`:
  - `assert_kwout_backend_alignment()` — MATLAB kwout vs NumPy/JAX.
  - `assert_mat_eigenvalue_backend_alignment()` — MATLAB `.mat` eigenvalue fixture.
  - `assert_growing_mode_backend_alignment()` — most-unstable-mode comparison.
- TOML configs live in `examples/*/parameters.toml` — loaded via `load_simulation_config()`.

## Ruff

Config in `ruff.toml` at root (not `pyproject.toml`). Line length: 100, target: py311.
Ignored globally: `E501`, `N802`, `N803`, `N806`, `N815`. Per-file: `tests/*.py` allows `F403`/`F405`; JAX test files and certain wavek files allow `E402`.

## Toolchain

- **uv** workspace — `[tool.uv.workspace]` in root `pyproject.toml` with members `["bo", "wavek"]`.
- `wavek/pyproject.toml` references `bo` via `[tool.uv.sources] bo = { workspace = true }`.
- Build: `uv_build` (not setuptools directly). Package discovery: `[tool.setuptools.packages.find] where = ["src"]`.
- No type checker config (no mypy, pyright, etc.).
- No CI config in repo.
