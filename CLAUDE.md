# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`fenicsx-pulse` (import name `pulse`) is a cardiac mechanics solver built on FEniCSx/dolfinx. It is the successor to the legacy FEniCS-based [`pulse`](https://github.com/finsberg/pulse) package. The distribution name is `fenicsx-pulse`, but Python code imports it as `pulse`.

There is also a `src/fenicsx_pulse/__init__.py` shim that just re-exports `pulse.*` with a `DeprecationWarning` — kept for backwards compatibility with the old import path. Don't add real logic there.

This package requires FEniCSx/dolfinx, which is not pip-installable on its own — it must come from the `ghcr.io/fenics/dolfinx/dolfinx` container image (see Dockerfile / .devcontainer). Assume dolfinx, mpi4py, petsc4py, ufl, and basix are already present in the environment rather than trying to pip install them.

## Common commands

Run from the repository root.

```bash
# Run the full test suite (matches CI)
python3 -m pytest -m "not benchmark"

# Run a single test file / test
python3 -m pytest tests/test_material_models.py
python3 -m pytest tests/test_material_models.py::test_some_case -v

# Lint / format (ruff is the source of truth; line length 100)
ruff check .
ruff format .

# Type check
mypy

# Run all pre-commit hooks (ruff, mypy, cspell, formatting checks) on the whole repo
pre-commit run --all

# Editable install with dev extras
python3 -m pip install -e .[dev]
```

pytest is configured (in `pyproject.toml`) to always compute coverage (`--cov=pulse`) and run everything under `tests/`. Benchmark tests (`pytest-codspeed`, under the `benchmark` extra) are excluded from the normal CI run via `-m "not benchmark"`.

Demos under `demo/` are Jupytext `.py` percent-format notebooks built into the Sphinx docs (`_toc.yml`); they are not part of the pytest suite and require the `demo`/`docs` extras (cardiac-geometriesx, fenicsx-ldrb, circulation, gotranx, etc.).

## Check that the demos still give realistic results

The test suite checks that the implementation is right, not that a demo's heart still deforms like a heart. Two changes kept every test green while demos went visibly wrong:
- a reference-normal `RobinBC` default nearly doubled the inflation in free-base demos and made the fixed-point unloader's unloaded base flare outward;
- benchmark problem 2 silently stopped converging when `solve()` began returning `False` instead of raising.

So after any change to physics, boundary conditions, solvers or defaults:

- Run the demos it can affect, in a scratch directory with `PYVISTA_OFF_SCREEN=true`. At least run the quick ones in `benchmark/`, `boundary_conditions/`, `geometries/`, `howto/` and `prestress/`. The `time_dependent/` ones take long: say so if you skip them.
- Grep each demo's output for `Newton did not converge`. `solve()` returns `False` rather than raising, so a demo that ignores the return value carries on past a failed solve.
- Check the results are still realistic and physiological. Look at:
  - displacement magnitudes;
  - which way the base moves (an unloaded base contracts);
  - apex position;
  - volumes and ejection fraction, which should be in physiological ranges;
  - inverted elements.
- Compare with the behaviour before your change, e.g. by running the demo at the previous commit in a `git worktree`.
- If a demo now looks unrealistic, report it to the user rather than tuning the demo until it looks right. The demo may have been badly formulated in the first place (for example, a normal spring on a base whose normal displacement is already fixed). Say which you think it is, and let the user decide.
- **The three benchmark problems (Land et al. 2015) must not change.** Their printed results are:

  | demo | printed result |
  |---|---|
  | `demo/benchmark/problem1.py` | `Final Z Position: 4.1735 mm` (`Vertical Deflection (Uz): 3.1735 mm`) |
  | `demo/benchmark/problem2.py` | endocardial / epicardial apex `-26.521002` / `-28.164017` mm |
  | `demo/benchmark/problem3.py` | endocardial / epicardial apex `-11.998072` / `-15.234878` mm |

  Any difference means the change altered results it should not have. Find out why before going on.

## Architecture

A simulation is assembled by composing small, mostly-independent pieces, then handing them to a `Problem` that builds and solves the nonlinear variational form.

**Composition graph:**

```
CardiacModel(material, active, compressibility, viscoelasticity)
        │
        ▼
StaticProblem / DynamicProblem(model, geometry, bcs, parameters)
```

- **`material_model.py`** — `Material` / `HyperElasticMaterial` ABCs. A hyperelastic material only needs to implement `strain_energy(C)`; `P`, `S`, `sigma` are derived automatically via `ufl.diff`. Concrete models live in `material_models/` (Holzapfel-Ogden, Guccione, NeoHookean, SaintVenantKirchhoff, Usyk).
- **`active_model.py` / `active_stress.py`** — active contraction models (`Passive`, `ActiveStress`, `FrankStarlingActiveStress`, `StabilizedActiveStress`), same `strain_energy`/`S`/`P` interface as materials, driven by a `Variable` activation parameter you update over time (`Ta.assign(...)`).
  - `ActiveStress` takes a `formulation` (`ActiveStressFormulation`): `invariant` (the default and historical behaviour, `Ψ = ½Ta(I4f−1)` ⟹ `P = Ta·F f0⊗f0`) or `stretch` (`Ψ = Ta(λ−1)` ⟹ `P = Ta·F f0⊗f0/|F f0|`). The two differ by a factor of λ, so switching is a modelling change, not a refactor — pick `stretch` when `Ta` comes from a model whose stiffness is defined against λ. `stretch` requires `eta == 0`.
  - `StabilizedActiveStress` adds the consistent stabilization term of Regazzoni & Quarteroni (2021), `Ψ = Ta·Δλ + ½Ka·Δλ²` with `Δλ = λ − λ_prev`. Use it whenever `Ta` comes from an *external* force-generation solver: the plain staggered scheme is not merely inaccurate but non-convergent once active stiffness exceeds passive stiffness, and refining `dt` makes it worse. Callers must call `update_prev(u)` after each solve, with the same λ that drove the force-generation model.
  - Both are covered by `tests/test_stabilized_active_stress.py`. Its two load-bearing tests check that the stabilization vanishes at its own fixed point (so it biases nothing) and that the assembled Jacobian both matches finite differences *and* changes when `Ka` does (so Newton actually sees it) — a stabilization term Newton cannot see is inert. Keep both properties if you touch this code.
- **`compressibility.py`** — `Incompressible`, `Compressible`, `Compressible2`, `Compressible3`: pluggable volumetric penalty/incompressibility handling, again exposing `strain_energy`/`S`/`P`/`is_compressible`.
- **`viscoelasticity.py`** — optional rate-dependent term (`Viscous`, `NoneViscoElasticity`) added on top of the elastic response; contributes to `strain_energy`/`S`/`P` when `C_dot`/`F_dot` are supplied.
- **`cardiac_model.py`** — `CardiacModel` is a frozen dataclass that just sums the contributions of the four components above into total `strain_energy`, `S`, `P`, `sigma`. All four components conform to the `Protocol`s defined at the top of this module — new material/active/compressibility/viscoelasticity implementations only need to satisfy that shape, not inherit from anything.
- **`geometry.py`** — `Geometry` wraps a dolfinx mesh plus facet markers/measures (`dx`, `ds`) built from `Marker` locators (or directly from a `cardiac_geometriesx` object via `Geometry.from_cardiac_geometries`). `HeartGeometry` adds cavity-specific helpers (`volume`, `volume_form`, `base_center`) used for LV/BiV/cavity problems. `volume()` and `base_center()` already sum over the processes and return the whole value on every one, so they are collective: call them on every process, and don't wrap them in `comm.allreduce` (that gives N times the value on N processes). `volume_form()`/`base_center_form()` give each process's share, as any form does. `test_volume_and_base_center_are_the_whole_on_every_process` checks this on 2 ranks in CI. `volume_form(u, marker=...)` measures the cavity closed by a flat lid over its opening, `-1/2 (I - a⊗a)(x - b) . n` with `a` and `b` the normal and centre of the opening, both taken from the cavity's own surface when the form is built. So the volume does not depend on where the cavity is, and the cavity pressure exerts no net force on the wall. It used to be `-1/3 x . n` from the origin: on an LV ellipsoid whose base is at x = 2.5 cm that left out 14 of 150 mL, and it pushed a ventricle held only by soft springs along its axis until the equilibrium path folded (monolithic_3d0d.py at 112 mmHg). `tests/test_geometry.py` checks the lid, rigid translations and rotations, and that the derivative of the volume along a rigid motion is zero. Keep those. `dx`/`ds` default to `quadrature_degree` 4 (`DEFAULT_QUADRATURE_DEGREE`, as the CLI); without a degree UFL's estimate is huge for these models and assembly crawls.
  - The geometry owns the kinematics: `deformation_gradient(u)`, `displacement_variation(u, v)` (what a traction does virtual work against), `facet_normal`, `displacement_shape` and `symmetry_dirichlet(V)`. `StaticProblem` builds `F`, the Neumann load and the base BC through these, never `Identity(3) + grad(u)` inline, so a geometry with other kinematics works unchanged. `DynamicProblem`, the unloaders and the active models that compute the fiber stretch from `u` (`FrankStarlingActiveStress.register`, `StabilizedActiveStress.update_prev`) still build `Identity + grad(u)` inline. The Robin, pericardium and body-force forms treat `u` as a Cartesian vector. That is why all of these refuse an axisymmetric geometry.
  - `AxisymmetricHeartGeometry` is one: the 2D meridian `(Z, R)` of a solid of revolution (`cardiac_geometries.mesh.lv_ellipsoid_2D`), with displacement `(u_Z, u_R, φ)`, where `φ` is the twist *angle*, so its virtual displacement is `r δφ`. Its `dx`/`ds` are `WeightedMeasure`s that multiply every integrand by `2πR`, so `surface_area`, `volume` and every form integrate over the revolved solid with no change to the code that uses them. `StaticProblem` supports material, Neumann, cavities and Dirichlet BCs on it; Robin, pericardium, body force, the rigid-body constraint, `FrankStarlingActiveStress`, `StabilizedActiveStress`, `DynamicProblem` and the unloaders raise `NotImplementedError`, as they still treat `u` as a Cartesian vector. `deform` moves the mesh by `(u_Z, u_R)` only, since the twist leaves the meridian as it is. `tests/test_axisymmetric.py` checks the revolved measures, `F` against analytic motions, that the pressure load is the derivative of the cavity volume (with twist), and an incompressible tube against the analytic inflation; `demo/benchmark/problem3_axisymmetric.py` reproduces Pezzuto's mechbench entry.
- **`boundary_conditions.py`** — `BoundaryConditions` is a `NamedTuple` bundling `neumann`/`dirichlet`/`robin`/`body_force` sequences. `NeumannBC`/`RobinBC` wrap a `Variable` traction/stiffness value; Dirichlet BCs are plain callables `(V) -> [dolfinx.fem.dirichletbc, ...]` so callers keep full control over DOF location logic.
  - `RobinBC.normal` (`RobinNormal`): `current`, `k(u·n)n da`, or `reference`, `k(u·N)N dA` (Pfaller et al. 2019; small rotations only). Left unset (`None`), it is what pulse did before the option existed: `current` for springs, `reference` for dashpots. Every demo is tuned with that. A `reference` default was tried and reverted: in large-deformation demos with a free base it let the base flare, e.g. the fixed-point unloader's unloaded base came out wider than the loaded one. All three Robin forms (`StaticProblem` springs, `DynamicProblem` dashpots, `PrestressProblem` springs) go through `RobinBC.projection`, so `normal` and `perpendicular` mean the same everywhere. Don't build a Robin projector inline. The prestress mesh is the *loaded* configuration, so there `reference` means pulling the normal back with Nanson's formula. `tests/test_robin_bc.py` checks this with a forward-then-unload round trip.
  - `PericardiumBC(stiffness, marker, surface, damping=None, unilateral=False)` (in `BoundaryConditions.pericardium`) is the sliding alternative: springs on the true gap `g = d(X+u) − d(X)` to a fixed `surface` (from `surface.py`, below), energy `½∫k g² dA`, traction `k g ∇d(x)`. Sliding along the surface is free, so it does not hold back twist as a stiff `RobinBC` does. `PericardiumBC.traction` is shared by `StaticProblem`, `DynamicProblem` (dashpot `c ġ ∇d`) and `PrestressProblem` (springs at rest in the unloaded configuration, as Robin's). `unilateral=True` springs act only on an outward gap, `max(g, 0)`; that kink stalled Newton in a BiV 3D-0D run where the epicardium crosses its reference distance in early systole, so `smoothing` (a length ε) replaces it by `r(g)` = 0, `g²/2ε`, `g − ε/2`, which keeps the reference force-free. `tests/test_pericardium_bc.py` checks a rigid rotation costs nothing, the energy derivative (all three switches), a symmetric Jacobian and the unload round trip.
- **`surface.py`** — the surfaces a `PericardiumBC` holds a boundary against. Two kinds:
  - `PericardialSurface`: `signed_distance(x)` as a UFL expression (`EllipsoidSurface`). The forms use it directly, with the geometry's `ds`.
  - `SampledSurface`: `evaluate(points)` gives distance, gradient and Hessian as numpy arrays. `MeshSurface.from_geometry(geometry, "EPI")` is one: a smooth (C2) surface through the marked facets, a weighted mean of the distances to the facets' planes within `radius`, continued past its open edge (the base) by `extension`. It needs no scipy, and every rank holds all the facets.
  - UFL cannot evaluate a sampled surface at `X + u`. So `boundary_conditions.pericardial_surface` wraps it in a `TrackedSurface`: degree 2 Lagrange functions holding `d`, `∇d`, `∇∇d` at where each boundary node is, a quadratic expansion about that point as the UFL distance, and a `ds` whose quadrature points are those nodes (so the expansion is exact where it is integrated). The problems must call `update()` before every assembly: `problem._update_before_assembly` wraps the SNES residual and Jacobian callbacks (a line search evaluates residuals at trial points), and `PrestressProblem` uses scifem's pre-solve callback. Forms assembled outside a solve need an `update()` first.
  - The edge of the surface is found by which triangle edges belong to one facet only, with corners matched by the mesh's `input_global_indices`, not by coordinates. `Geometry.deform` evaluates the displacement at each node on each process, so shared nodes used to differ by round-off between processes; matched by coordinates, the process boundaries then looked like edges and strips ran across a BiV epicardium (pulse warned the surface did not match its boundary). `deform` now also makes every copy of a node identical: `geometry.nodal_values` interpolates the displacement into the coordinate element's space, and `geometry.move_nodes` scatters the new coordinates there, so copies that were apart before come together too. The `FixedPointUnloader` moves the mesh through the same two functions; its own per-node evaluation used to hang on 2 ranks. Don't move a mesh's nodes any other way. Both are tested on 2 ranks in `test_package_mpi.yml`.
  - `tests/test_mesh_surface.py` feeds the ellipsoid's distance through the tracking as numbers and requires the EllipsoidSurface's forms and solutions back to round-off (static, dynamic, prestress). Keep that: it is what shows every evaluation is updated.
  - Tried and dropped: blending in coarser copies of the surface beyond `radius`. The blend zones made Newton fail (UKB, 3 mm mesh, soft springs) where the plain fallback, the plane of the nearest facet, converged.
- **`units.py`** — `Variable` pairs a raw value (`float`/`dolfinx.fem.Constant`/`dolfinx.fem.Function`) with a `pint` unit and normalizes it to base SI units (`to_base_units()`); `Variable.assign(value)` mutates the underlying dolfinx object in place. Nearly all physical parameters passed into the model (pressures, activations, stiffnesses) are `Variable`s, not raw floats.
- **`problem.py`** — the biggest module. `StaticProblem` builds the UFL residual from a `CardiacModel` + `Geometry` + `BoundaryConditions`, sets up the (possibly mixed, for incompressible) function space, applies BCs, and drives a Newton solve via `dolfinx.nls.petsc`. `DynamicProblem` extends it with time-dependent/inertial terms. `BaseBC` (`fixed`/`free`) selects how the base is constrained by default. Both classes take a `parameters` dict overriding `default_parameters()`.
- **`unloading.py`** — `PrestressProblem`/`FixedPointUnloader`/`TargetPressure`: iterative schemes to back out an unloaded reference geometry from a loaded one.
- **`coupling.py`** — `Coupling`/`StepHook` protocols and the three styles (`CycleCoupling`, `SplitCoupling`, `MonolithicCoupling`, plus `NoCoupling`). The coupling owns the solve of each step; on failure `advance` returns `False` after restoring itself and the problem (except per-step inputs and solver hints). `StepHook` is the same for non-0D state (e.g. a crossbridge model). Neither knows about the CLI; `pulse.cli.coupling` builds them from `[circulation]`.
- **`kinematics.py` / `invariants.py`** — pure UFL helper functions (deformation gradient, `Cdev`, Piola transforms, invariant computations) used throughout the material/active models; no state, safe to unit-test without a mesh.
- **`exceptions.py`** — package-specific exceptions (e.g. `MarkerNotFoundError`, `MeshTagNotFoundError`) raised by `Geometry`/`HeartGeometry` lookups.
- **`telemetry.py`** — `BaseMonitor`/`NullMonitor`/`PerformanceMonitor`, the same interface as fenicsx-beat's `beat.telemetry` plus `record_snes`/`count`. `StaticProblem`/`DynamicProblem` take `monitor=` (default `NullMonitor`) and time every `solve()` (`"newton_solve"`) and record Newton/KSP iterations; the CLI adds its own phases.
- **`cli/`** — `pulse` console script (`pulse.cli:main`), a TOML-config-driven CLI mirroring `beat`'s:
  `config.py` (pydantic models, no dolfinx import), `overrides.py` (TOML < `PULSE_*` env < `--set` <
  flags, `physics_hash`), `geometry.py` (box/folder/generated meshes, hash-keyed cache), `model.py`/
  `bcs.py`/`loads.py` (builders), `coupling.py` (builds `pulse.coupling` from `[circulation]`),
  `prestress.py` (`[prestress]` pre-phase: hash-keyed cache, re-inflation), `runner.py`
  (`MechanicsSimulation` step API: `step` with adaptive halving, `save`, `checkpoint`,
  `restore`; `run()` loops over it), `postprocess.py`, `templates/` (one config per demo,
  shipped as package data; `pulse init --template`). Needs the `cli` extra.
  `build_mechanics` (exported from `pulse.cli`) builds geometry, model, BCs, loads and problem into
  a `MechanicsParts` and writes nothing; `build_simulation` is it plus `MechanicsSimulation`.
  `[geometry] type = "file"` reads a cardiac-geometriesx file (optionally built from its recipe,
  `run --no-prepare` refuses a stale one) and takes the file's unit. The recipe does not fix the order of the
  file's cells (it depends on the number of ranks and on gmsh), so anything stored in that order
  must be tied to `CLIGeometry.file_id`, not only to `physics_hash`: the prestress cache key, and
  `runner.check_geometry_file` for restart and post. `pulse.units.ureg` is pint's
  application registry, shared with beat.
  `overrides.py`, `log.py`, `_on_rank0`, the output-folder handling, the geometry cache and the
  io4dolfinx mesh-group helpers (`mesh_name`/`mesh_names`/`result_steps`/`merge_meshes`: each
  build of the mesh writes its own group, merged when a run finishes) are
  **copied from fenicsx-beat's `beat.cli`** with identical names — keep them in sync until they are
  extracted into a shared package (to be decided when simcardemsx gets its CLI). After changing
  `cli/config.py`, run `python scripts/gen_cli_reference.py` (a test fails when
  `docs/cli_reference.md` is stale).

When adding a new material, active, compressibility, or viscoelasticity model: match the existing protocol shape in `cardiac_model.py` — `strain_energy(C)` / `S(C, dev)` / `P(F, dev)` for materials, and `strain_energy(C)` / `S(C)` / `P(F)` for active models, which see the full `C` rather than its isochoric part rather than inheriting a base class, and export it from `material_models/__init__.py` (or the relevant module) plus `pulse/__init__.py`'s `__all__` so it's reachable as `pulse.X`.

## Style notes specific to this repo

- ruff handles both linting and formatting (Black-compatible), line length 100, isort groups `mpi4py`/`petsc4py` into their own `mpi` section before third-party imports — follow that ordering in new files.
- mypy and cspell run as pre-commit hooks; cspell checks `src/`, `docs/`, `tests/`, `README.md` against `.cspell_dict.txt` — add domain-specific terms there rather than rewording code/docs to dodge the spellchecker.
- Prefer `dataclass(slots=True)` for small value objects (see `Variable`, `NeumannBC`, `RobinBC`, `Marker`) consistent with the rest of the codebase.
