"""Wire the builders together, run the (quasi-)static or dynamic time loop, write results and
restarts.

Output folder layout (``conf.output.folder``)::

    config.resolved.toml   the fully resolved configuration of the (latest) run
    run.json               run metadata (versions, ranks, status: running/finished/failed)
    results.h5             io4dolfinx: ``u`` (+ ``p`` if incompressible) every output.save_every
    loads.csv              t [s], every load [Pa], volume_<marker> [m^3] for cavity markers
    restart.h5             io4dolfinx: the ``mechanics_*`` state functions
    restart.json           {"mechanics": {t, step, mesh, physics_hash, functions, problem}} of
                           the latest checkpoint (``mesh``: the mesh group of restart.h5 holding
                           it; ``problem``: the problem's restart_metadata())
    output.log             log file (``output_all_cpus.log`` too when running on >1 rank)

The ``.h5`` files are HDF5, written and read with io4dolfinx's h5py backend
(:data:`IO_BACKEND`), named in every call: io4dolfinx 2.0 changed its default from adios2 to
h5py, and neither reads the other's files.

Each build of the mesh writes under a mesh group of its own (see :func:`mesh_name`): a fresh run
under io4dolfinx's default, :data:`MESH`, the k-th restart under ``mesh-<k>``. io4dolfinx stores
a function's dofmap (and the mesh's cell permutations) once per mesh group, with its first write,
and the values of every write in the writer's own dof numbering. A restart builds the mesh
again, and that build can be partitioned and numbered differently (on another number of ranks
always, on the same number often), so its values appended under the first build's group would
be read back through the old dofmap: scrambled, without an error. Readers go through
:func:`result_steps`, and a restore reads the mesh group ``restart.json`` names. A run that
finishes gathers every group of both files into one, :data:`MESH` (:func:`merge_meshes`), so a
finished run's files look like those of a run that was never restarted.

The h5py backend refuses a function written at a timestamp it already holds. So a restarted run
never writes a result at a time ``<=`` the last one already saved, and a checkpoint skips the
functions its mesh group already holds at its time.
"""

import csv
import datetime
import json
import logging
import os
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

from mpi4py import MPI

import dolfinx
import h5py
import io4dolfinx
import numpy as np

import pulse

from ..coupling import NoCoupling
from ..telemetry import NullMonitor, PerformanceMonitor
from ..units import mesh_factor
from .bcs import build_bcs
from .config import CAVITY_MARKERS, Config, ConfigError, coupled_markers, si
from .coupling import build_coupling
from .geometry import CLIGeometry, build_geometry, check_markers, mesh_unit
from .loads import LoadSet, build_loads, make_load_variables, require_optional_packages
from .log import add_logfile_handler, remove_logfile_handlers
from .model import build_model
from .overrides import dump_config, physics_hash
from .prestress import (
    InflationState,
    PrestressResult,
    apply_prestress,
    build_prestress,
    inflate,
)

logger = logging.getLogger(__name__)

#: The io4dolfinx backend of results.h5, restart.h5 and the prestress cache.
IO_BACKEND = "h5py"
RESULTS = "results.h5"
RESTART = "restart.h5"
RESTART_META = "restart.json"
RUN_META = "run.json"
LOADS = "loads.csv"
PERFORMANCE = "performance.json"
NAMESPACE = "mechanics"
#: io4dolfinx's name for a mesh written without one: the mesh group a fresh run writes.
MESH = "mesh"

# Everything pulse writes into an output folder. --overwrite deletes exactly these and nothing
# else, since the output folder may be the config's own directory.
_ARTIFACT_NAMES = (
    RESULTS,
    RESTART,
    RESTART_META,
    RUN_META,
    f"{Path(RESULTS).stem}.merging.h5",  # merge_meshes' temporary files, if one was killed
    f"{Path(RESTART).stem}.merging.h5",
    LOADS,
    PERFORMANCE,
    "config.resolved.toml",
    "output.log",
    "output_all_cpus.log",
    "post",
)


class SolverFailure(RuntimeError):
    """The simulation failed at runtime (exit code 2)."""


def _on_rank0(comm, error_type: type[Exception], fn: Callable[[], Any]) -> None:
    """Run ``fn`` on rank 0 only, and make any failure raise on *every* rank.

    Rank-0-only filesystem work followed by a barrier/collective otherwise deadlocks when rank 0
    raises. A :class:`ConfigError` stays a ConfigError; anything else is raised as
    ``error_type`` with the same message (chained to the original on rank 0).
    """
    original: Exception | None = None
    error: tuple[bool, str] | None = None
    if comm.rank == 0:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - re-raised on every rank below
            original = e
            error = (isinstance(e, ConfigError), str(e) or repr(e))
    error = comm.bcast(error, root=0)
    if error is None:
        return
    is_config, message = error
    exc: Exception = ConfigError(message) if is_config else error_type(message)
    try:
        raise exc from original
    finally:
        # Both tracebacks hold this frame, so these locals would make reference cycles that
        # keep the caller's locals (a simulation's PETSc objects) alive until the cyclic garbage
        # collector runs. It runs at a different point on each rank, and their collective
        # destroy deadlocks.
        del exc, original


def _write_json(path: Path, data: dict, comm) -> None:
    def write() -> None:
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)

    _on_rank0(comm, OSError, write)


def check_geometry_file(folder: Path, geo: CLIGeometry, comm) -> None:
    """Refuse to read ``folder``'s results or checkpoints onto another mesh than they were
    written on: a geometry file that was rebuilt (its cells may be ordered differently, even from
    the same recipe) or read with another unit. Collective.

    Nothing is recorded for geometries that are not files, nor by older versions.
    """

    def check() -> None:
        for name in (RESTART_META, RUN_META):
            path = folder / name
            if not path.is_file():
                continue
            recorded = json.loads(path.read_text()).get(NAMESPACE, {}).get("geometry_file")
            if recorded is None or geo.file_id is None:
                continue
            if recorded != geo.file_id:
                raise ConfigError(
                    f"The mesh of the geometry file differs from the one {folder} was written "
                    "with: the file was rebuilt or replaced since (which can order its cells "
                    "differently, also from the same recipe), or geometry.unit changed for a "
                    "file that records no unit. Put the original file back, or run again with "
                    "--overwrite",
                )
            return

    _on_rank0(comm, ConfigError, check)


def _remove_artifacts(folder: Path) -> None:
    paths = [folder / name for name in _ARTIFACT_NAMES]
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.exists() or p.is_symlink():
            p.unlink()


_MESH_GROUP = re.compile(rf"^{MESH}(-[1-9][0-9]*)?$")


def mesh_name(index: int) -> str:
    """The mesh group the ``index``-th restart writes; 0, a fresh run, writes :data:`MESH`.

    See the module docstring for why a restart never appends to an earlier build's group.
    """
    return MESH if index == 0 else f"{MESH}-{index}"


def _mesh_index(name: str) -> int:
    return 0 if name == MESH else int(name.removeprefix(f"{MESH}-"))


def mesh_names(path: Path, comm) -> list[str]:
    """The mesh groups (:func:`mesh_name`) of the io4dolfinx file ``path``, in the order they
    were written, as rank 0 sees them; none if there is no such file.

    io4dolfinx has no call that lists them, so they are read from the file's top-level groups,
    which its h5py backend names after the meshes.
    """

    def local() -> list[str]:
        if not path.exists():
            return []
        with h5py.File(path, "r") as f:
            names = [name for name in f.keys() if _MESH_GROUP.match(name)]
        return sorted(names, key=_mesh_index)

    result: tuple[list[str], str | None] = ([], None)
    if comm.rank == 0:
        try:
            result = (local(), None)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            result = ([], f"Cannot read the meshes in {path}: {e!r}")
    names, error = comm.bcast(result, root=0)
    if error is not None:
        raise OSError(error)
    return names


def _next_mesh_index(folder: Path, comm) -> int:
    """The index (:func:`mesh_name`) a restart in ``folder`` writes under: one past every mesh
    group already in results.h5 and restart.h5. A restart killed before writing anything leaves
    no group, and the next one reuses its index."""
    used = [_mesh_index(m) for f in (RESULTS, RESTART) for m in mesh_names(folder / f, comm)]
    return max(used, default=-1) + 1


def result_steps(folder: Path, comm, name: str = "u") -> list[tuple[float, str]]:
    """Every saved time of ``name`` in the output ``folder``'s results.h5, sorted, each with the
    mesh group holding it (a later group wins, should two hold the same time)."""
    path = folder / RESULTS
    steps: dict[float, str] = {}
    for mesh in mesh_names(path, comm):
        for t in np.unique(stored_times(path, comm, name, mesh)):
            steps[float(t)] = mesh
    return sorted(steps.items())


def read_result_times(folder: Path, comm, name: str = "u") -> np.ndarray:
    """Sorted, unique saved times of ``name`` in the output ``folder``, over every mesh group."""
    return np.array([t for t, _ in result_steps(folder, comm, name)], dtype=float)


def stored_times(path: Path, comm, name: str, mesh: str = MESH) -> np.ndarray:
    """Every timestamp of ``name`` under the mesh group ``mesh`` of the io4dolfinx file
    ``path``, as stored.

    Empty if that group does not hold ``name``: the h5py backend raises ``KeyError`` for a name
    (or mesh) it never wrote, where adios2 returned no timestamps. Any other failure propagates.
    """
    try:
        times = io4dolfinx.read_timestamps(
            filename=path,
            comm=comm,
            function_name=name,
            backend=IO_BACKEND,
            mesh_name=mesh,
        )
    except KeyError:
        return np.zeros(0)
    return np.asarray(times, dtype=float)


def merging_path(path: Path) -> Path:
    """The temporary file :func:`merge_meshes` writes before it replaces ``path``."""
    return path.with_name(f"{path.stem}.merging.h5")


def merge_meshes(
    path: Path,
    comm,
    function: Callable[[str], dolfinx.fem.Function],
) -> bool:
    """Gather every mesh group of the io4dolfinx file ``path`` into one, :data:`MESH`.

    ``function(name)`` gives a Function on the current build of the mesh to read ``name`` into.
    Every stored time of every function is read through the group that wrote it (a later group
    wins a time two hold) and written, in this build's numbering, to :func:`merging_path`,
    which then replaces ``path``. The values are only renumbered, so they stay bit for bit the
    same. A merge killed partway leaves ``path`` as it was. Returns whether ``path`` had more
    than one group to merge.
    """
    meshes = mesh_names(path, comm)
    if len(meshes) <= 1:
        return False
    tmp = merging_path(path)
    _on_rank0(comm, OSError, lambda: tmp.unlink(missing_ok=True))
    names = sorted(
        {
            name
            for mesh in meshes
            for name in io4dolfinx.read_function_names(
                path,
                comm,
                backend=IO_BACKEND,
                mesh_name=mesh,
            )
        },
    )
    for name in names:
        steps: dict[float, str] = {}
        for mesh in meshes:
            for t in np.unique(stored_times(path, comm, name, mesh)):
                steps[float(t)] = mesh
        f = function(name)
        for t, mesh in sorted(steps.items()):
            io4dolfinx.read_function(
                path,
                f,
                time=t,
                name=name,
                backend=IO_BACKEND,
                mesh_name=mesh,
            )
            io4dolfinx.write_function(
                tmp,
                f,
                time=t,
                name=name,
                backend=IO_BACKEND,
                on_input_mesh=True,
            )
    _on_rank0(comm, OSError, lambda: os.replace(tmp, path))
    return True


def _output_decision(conf: Config, restart: bool, overwrite: bool) -> tuple[str, str]:
    """Decide (on one rank, from the filesystem) what :func:`prepare_output` must do.

    Returns ``("error", message)``, ``("restart", "")``, ``("wipe", "")`` or ``("create", "")``.
    """
    folder = conf.output.folder
    no_checkpoint = (
        f"no restart checkpoint exists yet in {folder} (no {RESTART_META}; the run stopped "
        "before its first checkpoint); use --overwrite to start over"
    )
    if restart:
        if not (folder / RESTART_META).is_file():
            return "error", f"Cannot restart: {no_checkpoint}"
        meta = json.loads((folder / RESTART_META).read_text()).get(NAMESPACE, {})
        try:
            current = physics_hash(conf)
        except ConfigError as e:
            return "error", str(e)
        if meta.get("physics_hash") != current:
            return "error", (
                "Cannot restart: the physics settings differ from the original run "
                "(only time.end_time/num_steps, [output], [postprocess] and [solver] may change). "
                f"Compare with {folder / 'config.resolved.toml'}"
            )
        return "restart", ""
    if (folder / RESULTS).exists() or (folder / RESTART_META).exists():
        if not overwrite:
            if not (folder / RESTART_META).exists():
                return (
                    "error",
                    f"Output folder {folder} already contains results, but {no_checkpoint}",
                )
            return "error", (
                f"Output folder {folder} already contains results. Use --overwrite to replace "
                "them or --restart to continue the run."
            )
        return "wipe", ""
    return "create", ""


def decide_output(conf: Config, restart: bool, overwrite: bool, comm) -> str:
    """Decide what to do with ``conf.output.folder`` without touching it.

    The decision is made on rank 0 only and broadcast, so that every rank raises the same
    :class:`ConfigError` together (never one rank raising while the others wait in a barrier).
    Returns ``"restart"``, ``"wipe"`` or ``"create"`` for :func:`apply_output`.
    """
    decision = None
    if comm.rank == 0:
        try:
            decision = _output_decision(conf, restart, overwrite)
        except Exception as e:  # e.g. a corrupt restart.json: must not raise on rank 0 alone
            decision = ("error", f"Cannot prepare output folder {conf.output.folder}: {e!r}")
    action, message = comm.bcast(decision, root=0)
    if action == "error":
        raise ConfigError(message)
    return action


def apply_output(conf: Config, action: str, comm) -> None:
    """Carry out :func:`decide_output`'s ``action``: create the folder, and for ``"wipe"``
    delete only pulse's own artifacts (see ``_ARTIFACT_NAMES``), never other files."""
    if action == "restart":
        return
    folder = conf.output.folder

    def prepare() -> None:
        if action == "wipe":
            _remove_artifacts(folder)
        folder.mkdir(parents=True, exist_ok=True)

    try:
        _on_rank0(comm, ConfigError, prepare)
    except ConfigError as e:
        raise ConfigError(f"Cannot prepare output folder {folder}: {e}") from e


def prepare_output(conf: Config, restart: bool, overwrite: bool, comm) -> None:
    """Validate/prepare ``conf.output.folder`` for a fresh run, an overwrite or a restart."""
    apply_output(conf, decide_output(conf, restart, overwrite, comm), comm)


def _write_csv_header(path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(fields)


def _append_row(path: Path, fields: list[str], row: dict[str, float]) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([repr(float(row[k])) for k in fields])


def _truncate_csv(path: Path, t_max: float, fields: list[str]) -> float:
    """Keep loads.csv rows with t <= t_max (rows written after the restart checkpoint go).

    A missing, empty or header-less file is rewritten with just the header. Returns the largest
    ``t`` kept (``-inf`` if no data row is left).
    """
    rows: list[list[str]] = []
    if path.is_file():
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
    if not rows or rows[0] != fields:
        _write_csv_header(path, fields)
        return -np.inf
    kept = [r for r in rows[1:] if r and float(r[0]) <= t_max]
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows([rows[0], *kept])
    os.replace(tmp, path)
    return max((float(r[0]) for r in kept), default=-np.inf)


def required_markers(conf: Config) -> dict[str, list[str]]:
    """Facet markers each config section needs, for a check against the mesh at build time."""
    out = {
        "load": [load.marker for load in conf.load if load.marker is not None],
        "bcs.robin": [r.marker for r in conf.bcs.robin],
        "bcs.dirichlet": [d.marker for d in conf.bcs.dirichlet],
    }
    if conf.bcs.base_bc == "fixed":
        out["bcs.base_marker"] = [conf.bcs.base_marker]
    coupled = coupled_markers(conf.circulation)
    if coupled:
        out["circulation"] = coupled
    if conf.prestress is not None:
        out["prestress.target"] = [t.marker for t in conf.prestress.target]
    return out


def check_config_markers(conf: Config, geo: CLIGeometry) -> None:
    """Check every marker the config names against the mesh (ConfigError on a mismatch).

    Load and boundary-condition markers must exist and be facet markers (dim = tdim - 1);
    ``postprocess.vertex_tags`` must name vertex markers (dim 0). Run before anything is wiped.
    """
    unit = mesh_unit(conf, geo)
    if coupled_markers(conf.circulation) and unit != "m":
        raise ConfigError(
            f"circulation.type = {conf.circulation.type!r} needs a mesh in metres (cavity "
            f"volumes and pressures are SI), but the geometry's unit is {unit!r}",
        )
    facet_dim = geo.mesh.topology.dim - 1
    for what, names in required_markers(conf).items():
        check_markers(geo, names, what)
        for name in names:
            dim = geo.markers[name][1]
            if dim != facet_dim:
                raise ConfigError(
                    f"{what}: marker {name!r} has dimension {dim}, but must be a facet marker "
                    f"(dimension {facet_dim})",
                )
    for tag, name in conf.postprocess.vertex_tags.items():
        what = f"postprocess.vertex_tags.{tag}"
        check_markers(geo, [name], what)
        dim = geo.markers[name][1]
        if dim != 0 or geo.vfun is None:
            raise ConfigError(
                f"{what}: marker {name!r} is not a vertex marker (dimension {dim}, needs 0 and "
                "vertex tags in the geometry)",
            )


def problem_parameters(conf: Config, geo: CLIGeometry) -> dict[str, Any]:
    """The StaticProblem parameters that the config sections ``[problem]`` etc. set."""
    defaults = pulse.StaticProblem.default_parameters()
    return {
        "u_space": conf.problem.u_space,
        "p_space": conf.problem.p_space,
        "rigid_body_constraint": conf.problem.rigid_body_constraint,
        "mesh_unit": mesh_unit(conf, geo),
        "base_bc": pulse.BaseBC(conf.bcs.base_bc),
        "base_marker": conf.bcs.base_marker,
        "petsc_options": {**defaults["petsc_options"], **conf.solver.petsc_options},
    }


def build_problem(
    conf: Config,
    geo: CLIGeometry,
    model: Any,
    bcs: Any,
    monitor: Any = None,
    coupling: Any = None,
) -> tuple[Any, Any]:
    """Return ``(problem, dt_constant)``; ``dt_constant`` is None for a static problem.

    The coupling supplies the cavities and any extra keyword arguments (a ``"parameters"``
    entry is merged into the problem's parameters).
    """
    coupling = coupling if coupling is not None else NoCoupling()
    cavities = coupling.cavities(geo.mesh)  # first: problem_kwargs may use what it creates
    extra = dict(coupling.problem_kwargs())
    parameters = problem_parameters(conf, geo)
    parameters.update(extra.pop("parameters", {}))
    kwargs = dict(
        model=model,
        geometry=geo.geometry,
        bcs=bcs,
        cavities=cavities,
        monitor=monitor if monitor is not None else NullMonitor(),
        **extra,
    )
    if conf.problem.type == "static":
        return pulse.StaticProblem(parameters=parameters, **kwargs), None
    dt_constant = dolfinx.fem.Constant(geo.mesh, dolfinx.default_scalar_type(conf.time.dt_s()))
    parameters.update(
        {
            "dt": pulse.Variable(dt_constant, "s"),
            "rho": pulse.Variable(si(conf.problem.rho), "kg/m**3"),
            "alpha_m": conf.problem.alpha_m,
            "alpha_f": conf.problem.alpha_f,
        },
    )
    return pulse.DynamicProblem(parameters=parameters, **kwargs), dt_constant


@dataclass
class MechanicsSimulation:
    """The step API: build once, then ``step(dt)`` / ``save()`` / ``checkpoint()`` / ``restore()``.

    ``run()`` is only a loop around this; a coupled driver (simcardemsx) calls it directly.
    """

    conf: Config
    geo: CLIGeometry
    problem: Any
    loads: LoadSet
    t: float
    step_index: int = 0
    dt_constant: Any = None
    monitor: Any = field(default_factory=NullMonitor)
    coupling: Any = field(default_factory=NoCoupling)
    hooks: list[Any] = field(default_factory=list)
    prestress: Any = None
    inflation: Any = None
    #: Of the config as this was built. Not taken again later: it reads the files the config names
    #: (a recipe, CSVs), which may be edited, for the next run, while this one runs.
    physics_hash: str | None = None
    _last_saved: float = field(default=-np.inf, repr=False)
    _last_row: float = field(default=-np.inf, repr=False)
    _checkpoints: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    #: The mesh group of results.h5 and restart.h5 this build writes (see :func:`mesh_name`);
    #: restore() starts a new one.
    mesh: str = MESH

    def __post_init__(self) -> None:
        if isinstance(self.coupling, NoCoupling) and self.coupling.problem is None:
            self.coupling.attach(self.problem)
        if self.physics_hash is None:
            self.physics_hash = physics_hash(self.conf)

    @property
    def folder(self) -> Path:
        return self.conf.output.folder

    @property
    def comm(self):
        return self.geo.mesh.comm

    @property
    def mesh_unit(self) -> str:
        """The mesh's length unit (a file geometry's own, else ``[geometry] unit``)."""
        return mesh_unit(self.conf, self.geo)

    def _tol(self) -> float:
        return 1e-9 * self.conf.time.dt_s()

    def cavity_markers(self) -> list[str]:
        return [m for m in self.loads.pressure_markers if m in CAVITY_MARKERS]

    def csv_fields(self) -> list[str]:
        return [
            "t",
            *self.loads.names,
            *(f"volume_{m}" for m in self.cavity_markers()),
            *self.coupling.record(),
        ]

    def volumes(self) -> dict[str, float]:
        """Cavity volumes in m^3 (summed over ranks: HeartGeometry.volume is rank-local)."""
        factor = mesh_factor(self.mesh_unit) ** 3
        out = {}
        for marker in self.cavity_markers():
            volume = self.geo.geometry.volume(marker, u=self.problem.u)
            out[f"volume_{marker}"] = volume * factor
        return out

    def record(self, t: float) -> dict[str, float]:
        with self.monitor.track_time("volumes"):
            volumes = self.volumes()
        return {"t": t, **self.loads.values(t), **volumes, **self.coupling.record()}

    def start(self) -> None:
        """Fresh run: set the loads to the start time, initialise the coupling, create the
        output folder and write loads.csv's header."""
        prestress = self.conf.prestress
        if prestress is not None and prestress.inflate_steps > 0 and self.inflation is None:
            raise ConfigError(
                "[prestress] inflate_steps > 0, but this simulation was not re-inflated: it was "
                "built as for a restart or post-processing. Call build_simulation(..., "
                "fresh=True) for a new run (or restore() to continue one)",
            )
        self.loads.update(self.t)
        if self.inflation is not None:
            self.inflation.apply(self.problem)
        try:
            self.coupling.initialize(self.t)
        except RuntimeError as e:
            raise SolverFailure(f"Initializing the coupling at t={self.t} s failed: {e}") from e
        fields = self.csv_fields()
        folder = self.folder

        def write() -> None:
            folder.mkdir(parents=True, exist_ok=True)
            _write_csv_header(folder / LOADS, fields)

        _on_rank0(self.comm, OSError, write)

    def step(self, dt: float) -> None:
        """Advance ``t -> t + dt``, halving the step on Newton failure (``solver.max_halvings``).

        Raises :class:`SolverFailure` when the deepest halving fails; the problem (states, old
        states, restart metadata), the coupling, every hook, the loads and the ``dt`` Constant
        are then back at ``t``, as they were before this call, even when some halves had
        already converged, and ``t``/``step_index`` are unchanged. Any other exception raised
        mid-step (e.g. a PETSc error) rolls back the same way and propagates unchanged.
        """
        t0 = self.t
        with self.monitor.track_time("step"):
            snapshot = self._snapshot()
            try:
                self._advance(t0, dt, 0)
            except Exception as e:
                self._restore_snapshot(snapshot)
                self.loads.update(t0)
                if isinstance(e, SolverFailure):
                    raise SolverFailure(f"Step to t={t0 + dt:.6g} s failed: {e}") from e
                raise
            finally:
                if self.dt_constant is not None:
                    self.dt_constant.value = dt
        self.t = t0 + dt
        self.step_index += 1
        self.monitor.advance_step(t0, self.t)

    def _state_functions(self) -> list[Any]:
        """Every Function a (partly) converged step may change: the restart functions (states,
        old states, circulation history, velocity/acceleration, hook functions) and the
        problem's current states (e.g. the rigid-body multiplier)."""
        functions = [f for _, f in self.restart_functions()] + list(self.problem.states)
        unique = {id(f): f for f in functions if f is not None}
        return list(unique.values())

    def _snapshot(self) -> dict[str, Any]:
        return {
            "arrays": [(f, f.x.array.copy()) for f in self._state_functions()],
            "problem": deepcopy(self.problem.restart_metadata()),
            "coupling": deepcopy(self.coupling.state_dict()),
            "hooks": [deepcopy(hook.state_dict()) for hook in self.hooks],
        }

    def _restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        for f, values in snapshot["arrays"]:
            f.x.array[:] = values
        self.problem.load_restart_metadata(snapshot["problem"])
        self.coupling.load_state_dict(deepcopy(snapshot["coupling"]))
        for hook, state in zip(self.hooks, snapshot["hooks"]):
            hook.load_state_dict(deepcopy(state))

    def _hook_snapshot(self) -> list[tuple[list[tuple[Any, np.ndarray]], dict[str, Any]]]:
        return [
            (
                [(f, f.x.array.copy()) for _, f in hook.restart_functions()],
                deepcopy(hook.state_dict()),
            )
            for hook in self.hooks
        ]

    def _restore_hooks(self, snapshot) -> None:
        for hook, (arrays, state) in zip(self.hooks, snapshot):
            for f, values in arrays:
                f.x.array[:] = values
            hook.load_state_dict(state)

    def _advance(self, t: float, dt: float, level: int) -> None:
        if self.dt_constant is not None:
            self.dt_constant.value = dt
        with self.monitor.track_time("loads"):
            self.loads.update(t + dt)
        hooks_before = self._hook_snapshot()
        for hook in self.hooks:
            hook.before_solve(t, dt)
        with self.monitor.track_time("coupling"):
            ok = self.coupling.advance(t, dt)
        if ok:
            for hook in self.hooks:
                hook.after_solve(t, dt)
            return
        # The coupling has already put itself and the problem back (its contract).
        self._restore_hooks(hooks_before)
        self.loads.update(t)
        max_level = self.conf.solver.max_halvings
        if level >= max_level:
            raise SolverFailure(
                f"Newton did not converge at t={t + dt:.6g} s (step {dt:.3g} s after {level} "
                f"halving(s); solver.max_halvings = {max_level})",
            )
        self.monitor.count("halvings")
        logger.warning(
            f"Newton did not converge at t={t + dt:.6g} s; halving the step to {dt / 2:.3g} s "
            f"({level + 1}/{max_level})",
        )
        self._advance(t, dt / 2, level + 1)
        self._advance(t + dt / 2, dt / 2, level + 1)

    def save(self) -> None:
        """Write ``u`` (+ ``p``) to results.h5 and a loads.csv row, each only if new."""
        with self.monitor.track_time("save"):
            self._save()

    def _save(self) -> None:
        t = self.t
        tol = self._tol()
        if t > self._last_saved + tol:
            path = self.folder / RESULTS
            self._write(path, self.problem.u, t, "u")
            if self.problem.is_incompressible:
                self._write(path, self.problem.p, t, "p")
            self._last_saved = t
        if t > self._last_row + tol:
            row = self.record(t)
            fields = self.csv_fields()
            _on_rank0(self.comm, OSError, lambda: _append_row(self.folder / LOADS, fields, row))
            self._last_row = t

    def _write(self, path: Path, f: dolfinx.fem.Function, t: float, name: str) -> None:
        """Write ``f`` at ``t`` to ``path``, under this build's mesh group (:func:`mesh_name`)."""
        io4dolfinx.write_function(
            path,
            f,
            time=t,
            name=name,
            backend=IO_BACKEND,
            mesh_name=self.mesh,
            on_input_mesh=True,
        )

    def restart_functions(self) -> list[tuple[str, dolfinx.fem.Function]]:
        """The state a restart needs: the problem's ``mechanics_*`` functions, then each hook's."""
        out = list(self.problem.restart_functions())
        for hook in self.hooks:
            out += list(hook.restart_functions())
        return out

    def checkpoint(self) -> None:
        """Write the state at ``t`` under this build's mesh group of restart.h5 and point
        restart.json at it.

        A complete checkpoint at ``t`` already in that group only updates restart.json, and the
        functions it already holds at ``t`` are skipped, since io4dolfinx's h5py backend refuses
        a second write at a stored timestamp. Either way the stored data is the same state.
        """
        with self.monitor.track_time("checkpoint"):
            self._checkpoint()

    def _checkpoint(self) -> None:
        t = self.t
        functions = self.restart_functions()
        tol = self._tol()
        exists = bool(np.any(np.abs(self._checkpoints - t) < tol))
        path = self.folder / RESTART
        if not exists:
            for name, f in functions:
                stored = self._stored_times(name) if path.exists() else np.zeros(0)
                if np.any(np.abs(stored - t) < tol):
                    continue
                self._write(path, f, t, name)
        meta = {
            NAMESPACE: {
                "t": t,
                "step": self.step_index,
                "mesh": self.mesh,
                "physics_hash": self.physics_hash,
                "geometry_file": self.geo.file_id,
                "functions": [name for name, _ in functions],
                "problem": self.problem.restart_metadata(),
                "coupling": {
                    "type": type(self.coupling).__name__,
                    "state": self.coupling.state_dict(),
                },
                "hooks": [hook.state_dict() for hook in self.hooks],
                "prestress": self.prestress.hash if self.prestress is not None else None,
            },
        }
        # Written last (and atomically): restart.json only ever names a complete checkpoint.
        _write_json(self.folder / RESTART_META, meta, self.comm)
        self._checkpoints = np.append(self._checkpoints, t)

    def _stored_times(self, name: str) -> np.ndarray:
        """The times of ``name`` in the mesh group of restart.h5 this simulation writes."""
        return stored_times(self.folder / RESTART, self.comm, name, self.mesh)

    def _restore_coupling(self, meta: dict[str, Any]) -> None:
        """Load the coupling's and the hooks' state of a checkpoint, after its Functions."""
        kind = type(self.coupling).__name__
        stored = meta.get("coupling")
        if stored is None:
            # pulse <= 0.11 checkpoints carry no coupling: they are plain mechanics runs.
            if type(self.coupling) is not NoCoupling:
                raise ConfigError(
                    f"Cannot restart: the checkpoint has no coupling state, but this run "
                    f"needs {kind}",
                )
        else:
            if stored["type"] != kind:
                raise ConfigError(
                    f"Cannot restart: the checkpoint holds a {stored['type']} coupling, this "
                    f"run has {kind}",
                )
            self.coupling.load_state_dict(stored["state"])
        hooks = meta.get("hooks", [])
        if len(hooks) != len(self.hooks):
            raise ConfigError(
                f"Cannot restart: the checkpoint holds {len(hooks)} step hook(s), this run "
                f"has {len(self.hooks)}",
            )
        for hook, state in zip(self.hooks, hooks):
            hook.load_state_dict(state)

    def restore(self) -> None:
        """Load the latest checkpoint (restart.json) into the problem and set ``t``/``step``.

        From here on this simulation writes a new mesh group (see :func:`mesh_name`): its mesh
        may be numbered differently from the one that wrote the files already there.
        """
        folder = self.folder
        check_geometry_file(folder, self.geo, self.comm)
        meta = json.loads((folder / RESTART_META).read_text())[NAMESPACE]
        functions = self.restart_functions()
        names = [name for name, _ in functions]
        if meta["functions"] != names:
            raise ConfigError(
                f"Cannot restart: the checkpoint holds {meta['functions']}, this problem "
                f"needs {names}",
            )
        t = float(meta["t"])
        tol = self._tol()
        path = folder / RESTART
        # pulse <= 0.13 did not name the mesh group: it wrote only MESH.
        mesh = meta.get("mesh", MESH)
        stored = stored_times(path, self.comm, names[0], mesh)
        if stored.size == 0 and mesh != MESH:
            # A run killed between merging restart.h5 (merge_meshes) and rewriting
            # restart.json: the checkpoint is in MESH now.
            mesh, stored = MESH, stored_times(path, self.comm, names[0], MESH)
        if stored.size == 0 or np.min(np.abs(stored - t)) >= tol:
            raise ConfigError(
                f"Cannot restart: {path} has no checkpoint at t={t} s named by "
                f"{folder / RESTART_META} (stored: {sorted(set(stored.tolist()))})",
            )
        t_file = float(stored[np.argmin(np.abs(stored - t))])
        for name, f in functions:
            io4dolfinx.read_function(
                path,
                f,
                time=t_file,
                name=name,
                backend=IO_BACKEND,
                mesh_name=mesh,
            )
            f.x.scatter_forward()
        # pulse 0.11.0's restart.json has no "problem" entry; its problems had no metadata.
        self.problem.load_restart_metadata(meta.get("problem", {}))
        self._restore_coupling(meta)
        self.mesh = mesh_name(_next_mesh_index(folder, self.comm))
        self._checkpoints = np.zeros(0)  # the new mesh group holds none yet
        self.t = t
        self.step_index = int(meta["step"])
        saved = result_steps(folder, self.comm)
        if saved:
            self._last_saved = saved[-1][0]
        fields = self.csv_fields()
        last_row = [-np.inf]

        def truncate() -> None:
            last_row[0] = _truncate_csv(folder / LOADS, t + tol, fields)

        _on_rank0(self.comm, OSError, truncate)
        # The latest row actually kept, not t: a checkpoint off the old save grid has no row yet.
        self._last_row = float(self.comm.bcast(last_row[0], root=0))
        self.loads.update(t)
        if self.dt_constant is not None:
            self.dt_constant.value = self.conf.time.dt_s()
        logger.info(f"Restarting from t={t} s (step {self.step_index})")


@dataclass(slots=True)
class MechanicsParts:
    """What :func:`build_mechanics` returns: the mechanics, without the simulation object."""

    geo: CLIGeometry
    model: Any
    bcs: Any
    loads: LoadSet
    coupling: Any
    problem: Any
    dt_constant: Any
    monitor: Any
    prestress: Any
    inflation: Any
    physics_hash: str  # of the config as it was when the geometry was read


def build_mechanics(
    conf: Config,
    comm=MPI.COMM_WORLD,
    *,
    geometry: CLIGeometry | None = None,
    active_model: Any = None,
    monitor: Any = None,
    coupling: Any = None,
    fresh: bool = False,
    prepare: bool = True,
) -> MechanicsParts:
    """Build geometry, model, BCs, loads and problem, and nothing else: no output folder, no
    simulation object. ``geometry``/``active_model``/``monitor`` may be injected (simcardemsx);
    an injected active model replaces ``[active]`` and ``coupling`` replaces ``[circulation]``.
    ``fresh`` marks a new run (not a restart or post-processing): a missing prestress cache is
    then expected, not warned about, and with ``prestress.inflate_steps > 0`` the chambers are
    re-inflated: the returned problem is in the imaged state. Without ``fresh`` it is in the
    unloaded state, for a stored state to be read into, and ``inflation`` is None.

    The coupling is not initialized: call ``parts.coupling.initialize(t0)`` before stepping."""
    monitor = monitor if monitor is not None else NullMonitor()
    require_optional_packages(conf.load)
    geo = geometry if geometry is not None else build_geometry(conf.geometry, comm, prepare=prepare)
    hashed = physics_hash(conf)  # now: the prestress may take long, and the files may change
    check_config_markers(conf, geo)
    prestress: PrestressResult | None = None
    if conf.prestress is not None:
        with monitor.track_time("prestress"):
            prestress = build_prestress(conf, geo, comm, warn_if_missing=not fresh)
            geo = apply_prestress(conf, geo, prestress)
    variables = make_load_variables(conf.load, geo.mesh)
    activation = variables.get("activation")
    if activation is not None:
        if active_model is not None:
            raise ConfigError(
                "An activation load cannot drive an injected active model; drop the "
                "[[load]] with target = 'activation' and set Ta from the driver instead",
            )
        if conf.active.type == "passive":
            raise ConfigError(
                "An activation load needs [active] type = 'active_stress' (it is 'passive')",
            )
    model = build_model(conf, geo, activation=activation, active_model=active_model)
    pressures = {load.marker: variables[load.name] for load in conf.load if load.marker}
    bcs = build_bcs(conf.bcs, geo, pressures)
    loads = build_loads(conf.load, variables, conf.time)
    loads.update(conf.time.start_s())  # Ta(t0), for the re-inflation's solves
    coupling = coupling if coupling is not None else build_coupling(conf)
    inflation: InflationState | None = None
    if fresh and prestress is not None and conf.prestress and conf.prestress.inflate_steps > 0:
        with monitor.track_time("inflation"):
            inflation = inflate(
                conf,
                geo,
                model,
                bcs,
                prestress,
                coupled_markers(conf.circulation),
                monitor=monitor,
            )
    problem, dt_constant = build_problem(conf, geo, model, bcs, monitor=monitor, coupling=coupling)
    coupling.attach(problem)
    if inflation is not None:
        inflation.apply(problem)
    return MechanicsParts(
        geo=geo,
        model=model,
        bcs=bcs,
        loads=loads,
        coupling=coupling,
        problem=problem,
        dt_constant=dt_constant,
        monitor=monitor,
        prestress=prestress,
        inflation=inflation,
        physics_hash=hashed,
    )


def build_simulation(
    conf: Config,
    comm=MPI.COMM_WORLD,
    *,
    geometry: CLIGeometry | None = None,
    active_model: Any = None,
    monitor: Any = None,
    coupling: Any = None,
    hooks: Sequence[Any] = (),
    fresh: bool = False,
    prepare: bool = True,
) -> MechanicsSimulation:
    """Build geometry, model, BCs, loads and problem. ``geometry``/``active_model``/``monitor``
    may be injected (simcardemsx); an injected active model replaces ``[active]``.
    ``coupling`` replaces ``[circulation]``; ``hooks`` are advanced, committed and rolled back
    with every step (see ``pulse.coupling.StepHook``). ``fresh`` marks a new run (not a restart
    or post-processing): a missing prestress cache is then expected, not warned about, and the
    chambers are re-inflated; ``start()`` refuses a run with ``inflate_steps > 0`` built without
    it."""
    parts = build_mechanics(
        conf,
        comm,
        geometry=geometry,
        active_model=active_model,
        monitor=monitor,
        coupling=coupling,
        fresh=fresh,
        prepare=prepare,
    )
    return MechanicsSimulation(
        conf=conf,
        geo=parts.geo,
        problem=parts.problem,
        loads=parts.loads,
        t=conf.time.start_s(),
        dt_constant=parts.dt_constant,
        monitor=parts.monitor,
        coupling=parts.coupling,
        hooks=list(hooks),
        prestress=parts.prestress,
        inflation=parts.inflation,
        physics_hash=parts.physics_hash,
    )


def run(
    conf: Config,
    *,
    restart: bool = False,
    overwrite: bool = False,
    prepare: bool = True,
    comm=MPI.COMM_WORLD,
) -> Path:
    """Run the simulation described by ``conf``; return the output folder.

    Raises :class:`ConfigError` (exit code 1) for configuration problems and
    :class:`SolverFailure` (exit code 2) for anything failing at runtime. Everything is built
    -- i.e. the config fully validated against the mesh -- before ``--overwrite`` deletes
    anything.
    """
    action = decide_output(conf, restart=restart, overwrite=overwrite, comm=comm)
    folder = conf.output.folder
    monitor = (
        PerformanceMonitor(log_frequency=conf.output.log_every, comm=comm)
        if conf.output.performance
        else None
    )
    try:
        sim = build_simulation(
            conf,
            comm,
            monitor=monitor,
            fresh=not restart,
            prepare=prepare,
        )
    except (ConfigError, SolverFailure):
        raise
    except Exception as e:
        raise SolverFailure(f"Setting up the simulation failed: {e!r}") from e
    if restart:  # before anything in the folder changes
        check_geometry_file(folder, sim.geo, comm)
    apply_output(conf, action, comm)
    add_logfile_handler(folder, comm=comm)
    try:
        return _run(sim, comm, restart)
    finally:
        remove_logfile_handlers()


def _run(sim: MechanicsSimulation, comm, restart: bool) -> Path:
    conf = sim.conf
    folder = conf.output.folder
    _on_rank0(comm, OSError, lambda: dump_config(conf, folder / "config.resolved.toml"))

    def remove_stale_merges() -> None:  # left by a run killed while merging (merge_meshes)
        for name in (RESULTS, RESTART):
            merging_path(folder / name).unlink(missing_ok=True)

    _on_rank0(comm, OSError, remove_stale_merges)
    record: dict[str, Any] = {
        "pulse": pulse.__version__,
        "dolfinx": dolfinx.__version__,
        "n_ranks": comm.size,
        "start": datetime.datetime.now().isoformat(),
        "restart": restart,
        "status": "running",
        # What `pulse post` compares with when the run stops before its first checkpoint
        NAMESPACE: {"physics_hash": sim.physics_hash, "geometry_file": sim.geo.file_id},
    }
    _write_json(folder / RUN_META, record, comm)
    try:
        _time_loop(sim, restart)
        _merge_outputs(sim)
    except Exception as e:
        record["status"] = "failed"
        record["error"] = str(e) if isinstance(e, ConfigError) else repr(e)
        _write_json(folder / RUN_META, record, comm)
        if isinstance(e, (ConfigError, SolverFailure)):
            raise
        raise SolverFailure(str(e)) from e
    finally:
        # Also on failure: the timings up to a solver failure are what one wants to look at.
        if isinstance(sim.monitor, PerformanceMonitor):
            sim.monitor.display_summary()
            try:
                _on_rank0(comm, OSError, lambda: sim.monitor.save_summary(folder / PERFORMANCE))
            except OSError as e:
                # Never let the timings mask the run's own outcome (or its original error).
                logger.warning(f"Could not write {folder / PERFORMANCE}: {e}")
    record["status"] = "finished"
    record["end"] = datetime.datetime.now().isoformat()
    _write_json(folder / RUN_META, record, comm)
    logger.info(f"Simulation finished. Results in {folder}")
    return folder


def _merge_outputs(sim: MechanicsSimulation) -> None:
    """Gather results.h5 and restart.h5 into one mesh group each (see :func:`merge_meshes`)
    and point restart.json at the merged checkpoint."""
    folder = sim.folder
    comm = sim.comm
    results = {"u": sim.problem.u.function_space}
    if sim.problem.is_incompressible:
        results["p"] = sim.problem.p.function_space
    checkpoints = {name: f.function_space for name, f in sim.restart_functions()}

    def function(spaces: dict[str, Any], path: Path) -> Callable[[str], dolfinx.fem.Function]:
        def make(name: str) -> dolfinx.fem.Function:
            if name not in spaces:
                raise SolverFailure(f"Cannot merge {path}: unexpected function {name!r}")
            return dolfinx.fem.Function(spaces[name])

        return make

    merge_meshes(folder / RESULTS, comm, function(results, folder / RESULTS))
    merged = merge_meshes(folder / RESTART, comm, function(checkpoints, folder / RESTART))
    if merged and (folder / RESTART_META).exists():
        data = json.loads((folder / RESTART_META).read_text())
        data[NAMESPACE]["mesh"] = MESH
        _write_json(folder / RESTART_META, data, comm)
    sim.mesh = MESH


def _time_loop(sim: MechanicsSimulation, restart: bool) -> None:
    conf = sim.conf
    dt = conf.time.dt_s()
    n_steps = conf.time.n_steps()
    save_stride = conf.output.save_stride(dt)
    ckpt_stride = conf.output.checkpoint_stride(dt)
    if restart:
        sim.restore()
        if sim.step_index >= n_steps:
            logger.info("Nothing to do: the restart point is at or beyond the end time")
            return
    else:
        sim.start()
    step0 = sim.step_index
    tic = perf_counter()
    while sim.step_index < n_steps:
        if sim.step_index % save_stride == 0:
            sim.save()
        sim.step(dt)
        if ckpt_stride and sim.step_index % ckpt_stride == 0 and sim.step_index < n_steps:
            sim.checkpoint()
        if sim.step_index % conf.output.log_every == 0:
            rate = (sim.step_index - step0) / (perf_counter() - tic)
            logger.info(
                f"t={sim.t:.6g} s  step {sim.step_index}/{n_steps}  {rate:.2f} steps/s  "
                f"ETA {(n_steps - sim.step_index) / rate:.0f} s",
            )
    sim.save()
    sim.checkpoint()
