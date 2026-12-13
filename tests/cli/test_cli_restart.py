import csv
import json
from pathlib import Path

from mpi4py import MPI

import io4dolfinx
import numpy as np
import pytest
from cli_helpers import in_input_order, write_cfg

from pulse.cli.config import ConfigError
from pulse.cli.overrides import load_config
from pulse.cli.runner import (
    LOADS,
    MESH,
    RESTART,
    RESTART_META,
    RESULTS,
    build_simulation,
    mesh_names,
    read_result_times,
    result_steps,
    run,
    stored_times,
)


def _final_state(conf):
    sim = build_simulation(conf)
    sim.restore()
    return {name: in_input_order(f) for name, f in sim.restart_functions()}


@pytest.mark.parametrize("rigid_body_constraint", [False, True])
@pytest.mark.parametrize("problem_type", ["static", "dynamic"])
def test_restart_matches_continuous_run(tmp_path, problem_type, rigid_body_constraint):
    problem = {
        "type": problem_type,
        "u_space": "P_1",
        "rigid_body_constraint": rigid_body_constraint,
    }
    full = load_config(
        write_cfg(tmp_path / "a", problem=problem, time={"end_time": "0.6 s", "dt": "0.1 s"}),
        environ={},
    )
    run(full)
    first = load_config(
        write_cfg(tmp_path / "b", problem=problem, time={"end_time": "0.3 s", "dt": "0.1 s"}),
        environ={},
    )
    run(first)
    second = load_config(
        tmp_path / "b" / "config.toml",
        sets=['time.end_time="0.6 s"'],
        environ={},
    )
    run(second, restart=True)
    restarted, continuous = _final_state(second), _final_state(full)
    assert ("mechanics_r" in continuous) == rigid_body_constraint
    assert list(restarted) == list(continuous)
    for name, values in continuous.items():
        assert np.array_equal(restarted[name], values), name  # bit for bit
    times = read_result_times(second.output.folder, MPI.COMM_WORLD)
    np.testing.assert_allclose(times, np.arange(7) * 0.1)
    with open(second.output.folder / LOADS) as f:
        t_rows = [float(r["t"]) for r in csv.DictReader(f)]
    np.testing.assert_allclose(t_rows, np.arange(7) * 0.1)  # no duplicated rows


def test_restart_json_is_namespaced(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    meta = json.loads((conf.output.folder / RESTART_META).read_text())
    assert set(meta) == {"mechanics"}
    assert meta["mechanics"]["step"] == 3
    assert meta["mechanics"]["functions"][0] == "mechanics_u"
    assert meta["mechanics"]["problem"] == {}  # no circulation, so nothing beyond the Functions


def test_restart_accepts_a_checkpoint_without_problem_metadata(tmp_path):
    """pulse 0.11.0 wrote restart.json without the "problem" entry; those still restore."""
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    folder = conf.output.folder
    if MPI.COMM_WORLD.rank == 0:
        meta = json.loads((folder / RESTART_META).read_text())
        del meta["mechanics"]["problem"]
        (folder / RESTART_META).write_text(json.dumps(meta))
    MPI.COMM_WORLD.barrier()
    longer = load_config(write_cfg(tmp_path), sets=['time.end_time="0.5 s"'], environ={})
    run(longer, restart=True)
    np.testing.assert_allclose(_loads_times(folder), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])


@pytest.mark.parametrize("mesh", [None, "mesh-1"])
def test_restart_finds_the_checkpoint_in_the_default_mesh_group(tmp_path, mesh):
    """pulse <= 0.13 did not name the mesh group in restart.json (None), and a run killed
    between merging restart.h5 and rewriting restart.json names a group the merge removed."""
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    folder = conf.output.folder
    if MPI.COMM_WORLD.rank == 0:
        meta = json.loads((folder / RESTART_META).read_text())
        assert meta["mechanics"].pop("mesh") == MESH
        if mesh is not None:
            meta["mechanics"]["mesh"] = mesh
        (folder / RESTART_META).write_text(json.dumps(meta))
    MPI.COMM_WORLD.barrier()
    longer = load_config(write_cfg(tmp_path), sets=['time.end_time="0.5 s"'], environ={})
    run(longer, restart=True)
    np.testing.assert_allclose(_loads_times(folder), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(read_result_times(folder, MPI.COMM_WORLD), np.arange(6) * 0.1)


def _u_at(conf, t, mesh):
    """``u`` saved at ``t`` under the mesh group ``mesh``, in input order."""
    u = build_simulation(conf).problem.u
    io4dolfinx.read_function(
        conf.output.folder / RESULTS,
        u,
        time=t,
        name="u",
        backend="h5py",
        mesh_name=mesh,
    )
    return in_input_order(u)


def test_each_restart_writes_its_own_mesh_group_until_merged(tmp_path, monkeypatch):
    """A restart never appends to an earlier build's mesh group (see pulse.cli.runner); the run
    that finishes merges them all into one."""
    import pulse.cli.runner as runner

    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    folder = conf.output.folder
    comm = MPI.COMM_WORLD
    # A restart that does not finish (e.g. killed by the wall time) is never merged.
    monkeypatch.setattr(runner, "_merge_outputs", lambda sim: None)
    run(load_config(cfg, sets=['time.end_time="0.4 s"'], environ={}), restart=True)
    monkeypatch.undo()
    assert mesh_names(folder / RESULTS, comm) == [MESH, "mesh-1"]
    assert mesh_names(folder / RESTART, comm) == [MESH, "mesh-1"]
    assert json.loads((folder / RESTART_META).read_text())["mechanics"]["mesh"] == "mesh-1"
    steps = result_steps(folder, comm)
    assert [m for _, m in steps] == [MESH] * 4 + ["mesh-1"]
    t_restart = steps[4][0]
    before_merge = _u_at(conf, t_restart, "mesh-1")
    for name in (RESULTS, RESTART):  # left by a merge that was killed
        if comm.rank == 0:
            (folder / name).with_name(f"{Path(name).stem}.merging.h5").write_text("partial")
    comm.barrier()

    run(load_config(cfg, sets=['time.end_time="0.5 s"'], environ={}), restart=True)
    assert mesh_names(folder / RESULTS, comm) == [MESH]
    assert mesh_names(folder / RESTART, comm) == [MESH]
    assert not list(folder.glob("*.merging.h5"))
    assert json.loads((folder / RESTART_META).read_text())["mechanics"]["mesh"] == MESH
    np.testing.assert_allclose(read_result_times(folder, comm), np.arange(6) * 0.1)
    name = json.loads((folder / RESTART_META).read_text())["mechanics"]["functions"][0]
    np.testing.assert_allclose(
        np.unique(stored_times(folder / RESTART, comm, name)),
        [0.3, 0.4, 0.5],
    )
    assert np.array_equal(_u_at(conf, t_restart, MESH), before_merge)  # the merge renumbers

    monkeypatch.setattr(runner, "_merge_outputs", lambda sim: None)
    run(load_config(cfg, sets=['time.end_time="0.6 s"'], environ={}), restart=True)
    monkeypatch.undo()
    run(conf, overwrite=True)
    assert mesh_names(folder / RESULTS, comm) == [MESH]
    assert mesh_names(folder / RESTART, comm) == [MESH]


def test_restart_rejects_changed_physics(tmp_path):
    cfg = write_cfg(tmp_path)
    run(load_config(cfg, environ={}))
    changed = load_config(cfg, sets=['material.mu="16 kPa"'], environ={})
    with pytest.raises(ConfigError, match="physics"):
        run(changed, restart=True)


def test_restart_without_checkpoint_errors(tmp_path):
    with pytest.raises(ConfigError, match="no restart checkpoint"):
        run(load_config(write_cfg(tmp_path), environ={}), restart=True)


def test_checkpoint_every_then_restart_truncates_loads(tmp_path):
    cfg = write_cfg(tmp_path, output={"checkpoint_every": "0.1 s", "folder": str(tmp_path / "o")})
    conf = load_config(cfg, environ={})
    run(conf)
    # pretend the run died after the checkpoint at t=0.1: point restart.json there
    folder = conf.output.folder
    if MPI.COMM_WORLD.rank == 0:
        meta = json.loads((folder / RESTART_META).read_text())
        meta["mechanics"].update(t=0.1, step=1)
        (folder / RESTART_META).write_text(json.dumps(meta))
    MPI.COMM_WORLD.barrier()
    run(conf, restart=True)
    with open(folder / LOADS) as f:
        t_rows = [float(r["t"]) for r in csv.DictReader(f)]
    np.testing.assert_allclose(t_rows, [0.0, 0.1, 0.2, 0.3])


class _Killed(BaseException):
    """Stands in for a job killed partway through writing a checkpoint: no handler sees it."""


def test_restart_after_a_kill_partway_through_a_checkpoint(tmp_path, monkeypatch):
    # The t=0.2 checkpoint was killed after its first function, so restart.json still names
    # t=0.1. The restarted run reaches t=0.2 again and must complete that checkpoint without
    # writing the first function a second time, which io4dolfinx's h5py backend refuses.
    time = {"end_time": "0.3 s", "dt": "0.1 s"}
    full = load_config(write_cfg(tmp_path / "a", time=time), environ={})
    run(full)
    cfg = write_cfg(tmp_path / "b", time=time, output={"checkpoint_every": "0.1 s"})
    conf = load_config(cfg, environ={})
    write = io4dolfinx.write_function
    written: list[str] = []

    def killed_after_the_first(filename, u, *, time, name, **kwargs):
        if Path(filename).name == RESTART and np.isclose(time, 0.2):
            if written:
                raise _Killed
            written.append(name)
        write(filename, u, time=time, name=name, **kwargs)

    monkeypatch.setattr(io4dolfinx, "write_function", killed_after_the_first)
    with pytest.raises(_Killed):
        run(conf)
    monkeypatch.undo()
    assert json.loads((conf.output.folder / RESTART_META).read_text())["mechanics"]["t"] == 0.1

    run(conf, restart=True)
    restarted, continuous = _final_state(conf), _final_state(full)
    for name, values in continuous.items():
        assert np.array_equal(restarted[name], values), name


def test_unknown_marker_is_config_error_before_wipe(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    for over in (
        {
            "load": [
                {
                    "target": "pressure",
                    "marker": "ENDO",
                    "profile": {"type": "constant", "value": "1 kPa"},
                },
            ],
        },
        {"bcs": {"robin": [{"marker": "EPI", "value": "1 Pa/m"}]}},
        {"bcs": {"base_bc": "fixed"}},
    ):
        bad = load_config(write_cfg(tmp_path, **over), environ={})
        with pytest.raises(ConfigError, match="available"):
            run(bad, overwrite=True)
        assert (conf.output.folder / RESULTS).exists()


def _loads_times(folder):
    with open(folder / LOADS) as f:
        return [float(r["t"]) for r in csv.DictReader(f)]


def test_restart_with_finer_save_every_keeps_loads_in_sync(tmp_path, monkeypatch):
    import pulse
    from pulse.cli.runner import SolverFailure

    output = {"folder": str(tmp_path / "o"), "save_every": "0.2 s", "checkpoint_every": "0.1 s"}
    cfg = write_cfg(
        tmp_path,
        time={"end_time": "0.6 s", "dt": "0.1 s"},
        output=output,
        solver={"max_halvings": 0},
    )
    conf = load_config(cfg, environ={})
    # die in the 4th step: checkpoint at t=0.3, which is not on the save_every = 0.2 s grid
    original = pulse.StaticProblem.solve
    calls = {"n": 0}

    def solve(self, *args, **kwargs):
        calls["n"] += 1
        return calls["n"] < 4 and original(self, *args, **kwargs)

    monkeypatch.setattr(pulse.StaticProblem, "solve", solve)
    with pytest.raises(SolverFailure):
        run(conf)
    monkeypatch.setattr(pulse.StaticProblem, "solve", original)
    finer = load_config(cfg, sets=['output.save_every="0.1 s"'], environ={})
    run(finer, restart=True)
    folder = finer.output.folder
    times = read_result_times(folder, MPI.COMM_WORLD)
    rows = _loads_times(folder)
    assert len(rows) == len(set(rows))  # no duplicated rows
    np.testing.assert_allclose(sorted(rows), rows)
    for t in times:
        assert np.min(np.abs(np.asarray(rows) - t)) < 1e-9, (t, rows)


def test_restart_with_empty_loads_csv_rewrites_header(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    folder = conf.output.folder
    with open(folder / LOADS) as f:
        header = f.readline()
    MPI.COMM_WORLD.barrier()  # every rank has read the header before rank 0 empties the file
    if MPI.COMM_WORLD.rank == 0:
        (folder / LOADS).write_text("")
    MPI.COMM_WORLD.barrier()
    longer = load_config(write_cfg(tmp_path), sets=['time.end_time="0.5 s"'], environ={})
    run(longer, restart=True)
    with open(folder / LOADS) as f:
        assert f.readline() == header
    np.testing.assert_allclose(_loads_times(folder), [0.3, 0.4, 0.5])


def test_restart_on_another_partition_matches_continuous_run(tmp_path):
    """A restart whose mesh is partitioned differently must not append to the first run's files.

    io4dolfinx stores a function's dofmap once per file and the values of every later write in
    the writer's own dof numbering, so a second partition appending to one file is read back
    scrambled. Here the restart runs on rank 0 alone, which numbers the dofs differently from a
    run on several ranks; on one rank this is an ordinary restart.
    """
    problem = {"type": "static", "u_space": "P_1"}
    full = load_config(
        write_cfg(tmp_path / "a", problem=problem, time={"end_time": "0.6 s", "dt": "0.1 s"}),
        environ={},
    )
    run(full)
    first = load_config(
        write_cfg(tmp_path / "b", problem=problem, time={"end_time": "0.3 s", "dt": "0.1 s"}),
        environ={},
    )
    run(first)
    second = load_config(
        tmp_path / "b" / "config.toml",
        sets=['time.end_time="0.6 s"'],
        environ={},
    )
    error = None
    if MPI.COMM_WORLD.rank == 0:
        try:
            run(second, restart=True, comm=MPI.COMM_SELF)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            error = repr(e)
    assert MPI.COMM_WORLD.bcast(error, root=0) is None
    restarted, continuous = _final_state(second), _final_state(full)
    for name, values in continuous.items():
        np.testing.assert_allclose(restarted[name], values, rtol=0, atol=1e-14, err_msg=name)
    steps = [result_steps(c.output.folder, MPI.COMM_WORLD) for c in (full, second)]
    assert [t for t, _ in steps[1]] == pytest.approx([t for t, _ in steps[0]])
    us = [build_simulation(c).problem.u for c in (full, second)]
    for (t, a), (_, b) in zip(*steps):
        values = []
        for u, conf, mesh in zip(us, (full, second), (a, b)):
            io4dolfinx.read_function(
                conf.output.folder / RESULTS,
                u,
                time=t,
                name="u",
                backend="h5py",
                mesh_name=mesh,
            )
            values.append(in_input_order(u))
        np.testing.assert_allclose(values[1], values[0], rtol=0, atol=1e-14, err_msg=f"t={t}")
