"""Postprocess a `pulse run` output folder into ``<output.folder>/post/``.

VTX of ``u``, derived fibre fields (DG1), point traces and plots of loads.csv. The simulation is
rebuilt from the config (so the model, fibres and active tension are available) and filled from
``results.h5``; ``post`` refuses results written with different physics settings.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from mpi4py import MPI

import dolfinx
import io4dolfinx
import numpy as np
import ufl

from ..circulation import mmHg
from .config import Config, ConfigError
from .overrides import load_config, physics_hash
from .runner import (
    IO_BACKEND,
    LOADS,
    NAMESPACE,
    RESTART_META,
    RESULTS,
    RUN_META,
    MechanicsSimulation,
    _on_rank0,
    build_simulation,
    check_geometry_file,
    result_steps,
)

logger = logging.getLogger(__name__)


def _check_matches_run(conf: Config, comm) -> None:
    """Refuse a config whose physics differ from the run that wrote ``results.h5``.

    ``pulse post`` rebuilds the geometry, model and loads from the config, so e.g. an edited
    ``geometry.nx`` would otherwise crash reading ``results.h5`` or, on a same-topology mesh
    (e.g. an edited ``material.mu``), silently produce wrong derived fields. Only what
    ``physics_hash`` excludes (``[output]``, ``[postprocess]``, ``[solver]``, the run length) may
    differ. The recorded hash is taken from ``restart.json`` or, if the run was killed before its
    first checkpoint, from ``run.json``. pulse <= 0.14 did not record it there: it is then
    recomputed from ``config.resolved.toml``, which misses a change in the files the config names.
    If none of them exists the results are refused as unverifiable.
    Checked on rank 0 and broadcast, so every rank raises together.
    """
    folder = conf.output.folder
    resolved = folder / "config.resolved.toml"

    def check() -> None:
        meta = folder / RESTART_META
        started = folder / RUN_META
        at_start = json.loads(started.read_text()) if started.is_file() else {}
        if meta.is_file():
            recorded = json.loads(meta.read_text())[NAMESPACE]["physics_hash"]
        elif NAMESPACE in at_start:
            recorded = at_start[NAMESPACE]["physics_hash"]
        elif resolved.is_file():
            recorded = physics_hash(load_config(resolved, environ={}))
        else:
            raise ConfigError(
                f"Cannot verify that {folder / RESULTS} was written with this config: neither "
                f"{meta} nor {resolved} exists",
            )
        if recorded != physics_hash(conf):
            raise ConfigError(
                f"The config's physics settings differ from the run that wrote "
                f"{folder / RESULTS} (only [output], [postprocess], [solver] and "
                f"time.end_time may change for pulse post). Compare with {resolved}",
            )

    _on_rank0(comm, ConfigError, check)


def _rank0_guarded(comm, ok: bool, step_name: str, fn: Callable[[], None]) -> bool:
    """Run ``fn`` on rank 0 only, if no earlier step already failed, and make the resulting
    "did visualization succeed so far" flag identical on every rank.

    This is the crux of keeping the plots MPI-safe: rank 0's matplotlib plotting (a broken
    backend, disk errors, etc.) must never raise past this point while the other ranks carry
    on into a later collective call that rank 0 then never reaches - that would deadlock
    every other rank waiting on rank 0 forever. Catching the exception here and broadcasting
    ``ok`` (always rank 0's value, via ``root=0``) means every rank agrees, after this call,
    on whether to keep going - so any subsequent collective call is either entered by every
    rank or skipped by every rank together.
    """
    if ok and comm.rank == 0:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - any rendering failure is recoverable here
            ok = False
            logger.warning(f"Visualization failed at {step_name!r}, skipping it: {e!r}")
    return comm.bcast(ok, root=0)


def _interpolation_points(V):
    points = V.element.interpolation_points
    return points() if callable(points) else points


#: The saved times and the mesh group of results.h5 holding each, from :func:`result_steps`.
Steps = list[tuple[float, str]]


def _read_step(sim: MechanicsSimulation, t: float, mesh: str) -> None:
    path = sim.folder / RESULTS
    io4dolfinx.read_function(
        path,
        sim.problem.u,
        time=t,
        name="u",
        backend=IO_BACKEND,
        mesh_name=mesh,
    )
    sim.problem.u.x.scatter_forward()
    if sim.problem.is_incompressible:
        io4dolfinx.read_function(
            path,
            sim.problem.p,
            time=t,
            name="p",
            backend=IO_BACKEND,
            mesh_name=mesh,
        )
        sim.problem.p.x.scatter_forward()
    sim.loads.update(float(t))


def _write_vtx(sim: MechanicsSimulation, steps: Steps, post: Path) -> None:
    out = post / "displacement.bp"
    with dolfinx.io.VTXWriter(sim.comm, out, [sim.problem.u], engine="BP4") as vtx:
        for t, mesh in steps:
            _read_step(sim, t, mesh)
            vtx.write(float(t))
    logger.info(f"VTX output for ParaView written to {out}")


def _write_fields(sim: MechanicsSimulation, steps: Steps, post: Path) -> None:
    names = sim.conf.postprocess.fields
    if sim.geo.f0 is None:
        raise ConfigError("postprocess.fields needs a fibre field (geometry.fibers)")
    mesh = sim.geo.mesh
    V = dolfinx.fem.functionspace(mesh, ("DG", 1))
    u = sim.problem.u
    F = ufl.variable(ufl.grad(u) + ufl.Identity(3))  # model.sigma differentiates w.r.t. F
    f0 = sim.geo.f0
    exprs = {}
    if "fiber_stress" in names:
        f = F * f0 / ufl.sqrt(ufl.inner(F * f0, F * f0))
        sigma = sim.problem.model.sigma(F)
        exprs["fiber_stress"] = ufl.inner(sigma * f, f)
    if "fiber_strain" in names:
        E = 0.5 * (F.T * F - ufl.Identity(3))
        exprs["fiber_strain"] = ufl.inner(E * f0, f0)
    points = _interpolation_points(V)
    compiled = {n: dolfinx.fem.Expression(e, points) for n, e in exprs.items()}
    functions = {n: dolfinx.fem.Function(V, name=n) for n in exprs}
    out = post / "fields.bp"
    with dolfinx.io.VTXWriter(mesh.comm, out, list(functions.values()), engine="BP4") as vtx:
        for t, group in steps:
            _read_step(sim, t, group)
            for n, expr in compiled.items():
                functions[n].interpolate(expr)
            vtx.write(float(t))
    logger.info(f"Derived fields {sorted(exprs)} written to {out}")


def _probe_points(sim: MechanicsSimulation) -> dict[str, np.ndarray]:
    """Reference coordinates of every [postprocess] point and vertex tag (same on all ranks)."""
    conf = sim.conf.postprocess
    points = {name: np.asarray(xyz, dtype=float) for name, xyz in conf.points.items()}
    mesh = sim.geo.mesh
    for name, marker in conf.vertex_tags.items():
        if sim.geo.vfun is None or marker not in sim.geo.markers:
            raise ConfigError(
                f"postprocess.vertex_tags.{name}: no vertex marker {marker!r}; markers: "
                f"{sorted(sim.geo.markers)}",
            )
        vertices = sim.geo.vfun.find(sim.geo.markers[marker][0])
        local = np.zeros((0, 3))
        if len(vertices):
            dofs = dolfinx.mesh.entities_to_geometry(mesh, 0, vertices)
            local = mesh.geometry.x[dofs.reshape(-1)]
        gathered = np.vstack(mesh.comm.allgather(local))
        if len(gathered) == 0:
            raise ConfigError(f"postprocess.vertex_tags.{name}: marker {marker!r} tags no vertex")
        points[name] = gathered[0]
    return points


def _evaluate(u: dolfinx.fem.Function, points: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mesh = u.function_space.mesh
    names = list(points)
    xyz = np.array([points[n] for n in names], dtype=mesh.geometry.x.dtype).reshape(-1, 3)
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = dolfinx.geometry.compute_collisions_points(tree, xyz)
    colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates, xyz)
    values = np.zeros((len(names), 3))
    found = np.zeros(len(names))
    for i in range(len(names)):
        cells = colliding.links(i)
        if len(cells):
            values[i] = u.eval(xyz[i], cells[:1])
            found[i] = 1.0
    values = mesh.comm.allreduce(values, op=MPI.SUM)
    found = mesh.comm.allreduce(found, op=MPI.SUM)
    missing = [n for n, c in zip(names, found) if c == 0]
    if missing:
        raise ConfigError(f"postprocess points outside the mesh: {missing}")
    return {n: values[i] / found[i] for i, n in enumerate(names)}


def _write_points(sim: MechanicsSimulation, steps: Steps, post: Path) -> None:
    points = _probe_points(sim)
    _evaluate(sim.problem.u, points)  # fail before reading every step if a point is outside
    rows = []
    for t, mesh in steps:
        _read_step(sim, t, mesh)
        values = _evaluate(sim.problem.u, points)
        row = {"t": float(t)}
        for name, (ux, uy, uz) in values.items():
            row.update({f"{name}_ux": ux, f"{name}_uy": uy, f"{name}_uz": uz})
        rows.append(row)

    def write() -> None:
        with open(post / "points.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    _on_rank0(sim.comm, OSError, write)


#: Background colours of the five cycle phases, PRELOAD..FILLING (pulse.cycle.Phase order).
PHASE_COLOURS = ("#f0f0f0", "#fde0dd", "#fbb4c4", "#c6dbef", "#e5f5e0")


def column_groups(columns: Iterable[str], load_names: Sequence[str]) -> dict[str, list[str]]:
    """Sort loads.csv's columns by what they are, from their names alone.

    ``loads``: the ``[[load]]`` columns. ``cavities``: markers with both ``volume_<m>`` and
    ``pressure_<m>`` (a pressure load's column counts as the pressure). ``phases``: markers with
    a ``phase_<m>`` column. ``circulation``: 0D columns ``circ_<name>``, without the prefix.
    """
    columns = list(columns)
    present = set(columns)
    volumes = [c[len("volume_") :] for c in columns if c.startswith("volume_")]
    return {
        "loads": [c for c in load_names if c in present],
        "cavities": [m for m in volumes if f"pressure_{m}" in present],
        "phases": [c[len("phase_") :] for c in columns if c.startswith("phase_")],
        "circulation": [c[len("circ_") :] for c in columns if c.startswith("circ_")],
    }


def _shade_phases(ax: Any, t: np.ndarray, phase: np.ndarray) -> None:
    """Shade each run of equal phase. A row's phase is the one its step was solved under, so
    row i colours the interval (t[i-1], t[i])."""
    start = 1
    for i in range(1, len(t) + 1):
        if i == len(t) or phase[i] != phase[start]:
            if start < len(t):
                colour = PHASE_COLOURS[int(phase[start]) % len(PHASE_COLOURS)]
                ax.axvspan(t[start - 1], t[i - 1], color=colour, linewidth=0, zorder=0)
            start = i


def read_loads(folder: Path) -> dict[str, np.ndarray]:
    """``t`` and every other column of loads.csv as float arrays; ``{}`` when it has no rows."""
    with open(folder / LOADS) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _plots(folder: Path, post: Path, load_names: Sequence[str]) -> None:
    """loads.png, cavities.png, pv_loop_<marker>.png and circulation.png from loads.csv."""
    plot_columns(read_loads(folder), post, load_names)


def plot_columns(
    columns: Mapping[str, np.ndarray],
    post: Path,
    load_names: Sequence[str] = (),
) -> list[Path]:
    """Draw loads.png, cavities.png, pv_loop_<marker>.png and circulation.png as far as
    ``columns`` allow, and return the paths written.

    ``columns["t"]`` is in seconds and the others are pulse's SI names (see
    :func:`column_groups`).
    """
    post = Path(post)
    post.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    if "t" not in columns:
        return written
    t = columns["t"]
    columns = {k: v for k, v in columns.items() if k != "t"}
    groups = column_groups(columns, load_names)

    if groups["loads"]:
        fig, ax = plt.subplots(figsize=(5, 4))
        for name in groups["loads"]:
            ax.plot(t, columns[name] / 1e3, label=name)
        ax.set(xlabel="t [s]", ylabel="load [kPa]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(post / "loads.png")
        written.append(post / "loads.png")
        plt.close(fig)

    markers = groups["cavities"]
    if markers:
        fig, (ax_p, ax_v) = plt.subplots(1, 2, figsize=(10, 4))
        for m in markers:
            ax_p.plot(t, columns[f"pressure_{m}"] / mmHg, label=m)
            ax_v.plot(t, columns[f"volume_{m}"] * 1e6, label=m)
        if groups["phases"]:
            phase = columns[f"phase_{groups['phases'][0]}"]
            for ax in (ax_p, ax_v):
                _shade_phases(ax, t, phase)
        ax_p.set(xlabel="t [s]", ylabel="pressure [mmHg]")
        ax_v.set(xlabel="t [s]", ylabel="volume [mL]")
        ax_p.legend()
        fig.tight_layout()
        fig.savefig(post / "cavities.png")
        written.append(post / "cavities.png")
        plt.close(fig)
        for m in markers:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(columns[f"volume_{m}"] * 1e6, columns[f"pressure_{m}"] / mmHg)
            ax.set(xlabel="volume [mL]", ylabel="pressure [mmHg]", title=f"PV loop {m}")
            fig.tight_layout()
            fig.savefig(post / f"pv_loop_{m}.png")
            written.append(post / f"pv_loop_{m}.png")
            plt.close(fig)

    circ = groups["circulation"]
    if circ:
        kinds = [("V_", "volume"), ("p_", "pressure"), ("Q_", "flow")]
        panels = [(p, label) for p, label in kinds if any(n.startswith(p) for n in circ)]
        other = [n for n in circ if not n.startswith(tuple(p for p, _ in kinds))]
        if other:
            panels.append(("", "other"))
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
        for ax, (prefix, label) in zip(axes[0], panels):
            names = [n for n in circ if n.startswith(prefix)] if prefix else other
            for name in names:
                ax.plot(t, columns[f"circ_{name}"], label=name)
            ax.set(xlabel="t [s]", ylabel=f"{label} [.ode units]")
            ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(post / "circulation.png")
        written.append(post / "circulation.png")
        plt.close(fig)
    return written


def run_post(conf: Config, comm=MPI.COMM_WORLD) -> Path:
    folder = conf.output.folder
    path = folder / RESULTS
    if not path.exists():
        raise ConfigError(f"No results found at {path}. Run `pulse run <config>` first.")
    _check_matches_run(conf, comm)
    sim = build_simulation(conf, comm, prepare=False)
    check_geometry_file(folder, sim.geo, comm)
    steps = result_steps(folder, comm)
    post = folder / "post"
    _on_rank0(comm, OSError, lambda: post.mkdir(parents=True, exist_ok=True))
    if conf.postprocess.vtx:
        _write_vtx(sim, steps, post)
    if conf.postprocess.fields:
        _write_fields(sim, steps, post)
    if conf.postprocess.points or conf.postprocess.vertex_tags:
        _write_points(sim, steps, post)
    if conf.postprocess.plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            logger.warning("matplotlib is not installed; skipping plots")
        else:
            _rank0_guarded(
                comm,
                True,
                "plots",
                lambda: _plots(folder, post, [load.name for load in conf.load]),
            )
    logger.info(f"Postprocessing written to {post}")
    return post
