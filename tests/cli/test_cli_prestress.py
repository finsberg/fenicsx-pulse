"""[prestress]: unload the imaged mesh once, cache it by hash, deform it and remap the fibres."""

import csv
import json
import shutil

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from cli_helpers import (
    LV_GEOMETRY,
    WINDKESSEL,
    in_input_order,
    lv_sections,
    nodes_in_input_order,
    ode_section,
    write_cfg,
    write_file,
)

import pulse
from pulse.cli.config import ConfigError
from pulse.cli.geometry import build_geometry
from pulse.cli.overrides import load_config
from pulse.cli.prestress import _install, build_prestress, cavity_volume, prestress_hash
from pulse.cli.runner import LOADS, SolverFailure, build_mechanics, build_simulation, run

pytest.importorskip("cardiac_geometries")

TARGET = [{"marker": "ENDO", "pressure": "1 kPa"}]


@pytest.fixture(scope="module")
def lv_folder(tmp_path_factory):
    return MPI.COMM_WORLD.bcast(tmp_path_factory.mktemp("lv_geometry"), root=0)


@pytest.fixture(scope="module")
def lv_quadrature_folder(tmp_path_factory):
    return MPI.COMM_WORLD.bcast(tmp_path_factory.mktemp("lv_geometry_quadrature"), root=0)


def _conf(tmp_path, lv_folder, sets=(), **prestress):
    sections = lv_sections(
        lv_folder,
        prestress={"target": TARGET, "ramp_steps": 3, **prestress},
        problem={"u_space": "P_1"},
    )
    return load_config(write_cfg(tmp_path, **sections), sets=list(sets), environ={})


def _entries(conf):
    folder = conf.prestress.cache_folder
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith("."))


def test_prestress_unloads_caches_and_remaps(tmp_path, lv_folder):
    conf = _conf(tmp_path, lv_folder)
    imaged = cavity_volume(conf, build_geometry(conf.geometry), "ENDO")
    sim = build_simulation(conf)
    assert cavity_volume(conf, sim.geo, "ENDO") < imaged
    h = prestress_hash(conf)
    assert _entries(conf) == [h[:16]]
    meta = json.loads((conf.prestress.cache_folder / h[:16] / "meta.json").read_text())
    assert meta["hash"] == h
    assert meta["targets_Pa"] == {"ENDO": pytest.approx(1000.0)}
    assert meta["imaged_volumes_m3"]["ENDO"] == pytest.approx(imaged)
    assert sim.prestress.hash == h
    f0 = sim.geo.f0.x.array.reshape(-1, 3)
    np.testing.assert_allclose(np.linalg.norm(f0, axis=1), 1.0, rtol=1e-10)


def _assert_reused(first, second) -> None:
    """Bit for bit in serial. Under MPI a run that prestresses and one that reads the cache may
    differ at round-off (~1e-20 m on a coordinate that is 0), so compare to that."""
    if MPI.COMM_WORLD.size == 1:
        assert np.array_equal(first, second)
    else:
        np.testing.assert_allclose(second, first, rtol=0, atol=1e-12 * np.abs(first).max())


def test_cached_result_is_reused_bit_for_bit(tmp_path, lv_folder, monkeypatch):
    conf = _conf(tmp_path, lv_folder)
    first = nodes_in_input_order(build_simulation(conf).geo.mesh)

    def recomputed(self):
        raise AssertionError("the cached prestress was recomputed")

    monkeypatch.setattr(pulse.unloading.PrestressProblem, "unload", recomputed)
    second_sim = build_simulation(conf)
    _assert_reused(first, nodes_in_input_order(second_sim.geo.mesh))
    # the remapped fibres too: a restart rebuilds them from the cached u_pre
    first_f0 = in_input_order(build_simulation(conf).geo.f0)
    _assert_reused(first_f0, in_input_order(second_sim.geo.f0))


def test_new_target_gets_a_new_cache_entry(tmp_path, lv_folder):
    cache = str(tmp_path / "cache")
    a = _conf(tmp_path / "a", lv_folder, cache_folder=cache)
    b = _conf(
        tmp_path / "b",
        lv_folder,
        cache_folder=cache,
        target=[{"marker": "ENDO", "pressure": "1.2 kPa"}],
    )
    build_simulation(a)
    build_simulation(b)
    assert len(_entries(a)) == 2


def test_overwrite_keeps_the_cache(tmp_path, lv_folder):
    conf = _conf(tmp_path, lv_folder)
    run(conf)
    run(conf, overwrite=True)
    assert _entries(conf) == [prestress_hash(conf)[:16]]


def test_restart_recomputes_a_deleted_cache_with_a_warning(tmp_path, lv_folder, caplog):
    conf = _conf(tmp_path, lv_folder)
    run(conf)
    x = nodes_in_input_order(build_simulation(conf).geo.mesh)
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        shutil.rmtree(conf.prestress.cache_folder)
    MPI.COMM_WORLD.barrier()
    longer = _conf(tmp_path, lv_folder, sets=['time.end_time="8 ms"'])
    with caplog.at_level("WARNING"):
        run(longer, restart=True)
    if MPI.COMM_WORLD.rank == 0:
        assert "recomputing" in caplog.text
    again = nodes_in_input_order(build_simulation(conf).geo.mesh)
    if MPI.COMM_WORLD.size == 1:
        assert np.array_equal(again, x)
    else:  # parallel MUMPS is not bit-reproducible: the prestress was solved again
        scale = MPI.COMM_WORLD.allreduce(float(np.max(np.abs(x))), op=MPI.MAX)
        np.testing.assert_allclose(again, x, rtol=0, atol=1e-12 * scale)


def test_corrupt_cache_meta_is_recomputed_and_replaced(tmp_path, lv_folder):
    conf = _conf(tmp_path, lv_folder)
    build_simulation(conf)
    meta = conf.prestress.cache_folder / prestress_hash(conf)[:16] / "meta.json"
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        meta.write_bytes(b"\xff\xfe garbage")
    MPI.COMM_WORLD.barrier()
    build_simulation(conf)
    assert json.loads(meta.read_text())["hash"] == prestress_hash(conf)


def test_install_keeps_a_valid_entry(tmp_path, lv_folder):
    """Concurrent tasks may each compute a missing entry: the first valid one stays."""
    conf = _conf(tmp_path, lv_folder)
    first = build_simulation(conf).prestress
    folder = conf.prestress.cache_folder / first.hash[:16]
    meta_text = (folder / "meta.json").read_text()
    late = dolfinx.fem.Function(first.u_pre.function_space, name="u_pre")
    late.x.array[:] = 2.0 * first.u_pre.x.array
    _install(folder, late, {"hash": first.hash, "late": True}, MPI.COMM_WORLD)
    assert (folder / "meta.json").read_text() == meta_text
    if MPI.COMM_WORLD.rank == 0:  # rank 0 removes its tmp folder before it returns
        assert [p.name for p in conf.prestress.cache_folder.iterdir()] == [folder.name]
    cached = build_prestress(conf, build_geometry(conf.geometry))
    assert np.array_equal(in_input_order(cached.u_pre), in_input_order(first.u_pre))


def test_failed_prestress_caches_nothing(tmp_path, lv_folder, monkeypatch):
    conf = _conf(tmp_path, lv_folder)

    def fails(self):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(pulse.unloading.PrestressProblem, "unload", fails)
    with pytest.raises(SolverFailure):
        build_simulation(conf)
    folder = conf.prestress.cache_folder
    assert not folder.exists() or _entries(conf) == []


def _inflated_conf(tmp_path, lv_folder, end_time="2 ms", fiber_space="P_1"):
    pytest.importorskip("gotranx")
    ode = write_file(tmp_path / "circuit.ode", WINDKESSEL.read_text())
    sections = lv_sections(
        lv_folder,
        geometry={**LV_GEOMETRY, "folder": str(lv_folder), "fiber_space": fiber_space},
        circulation=ode_section(ode, "monolithic"),
        prestress={"target": TARGET, "ramp_steps": 3, "inflate_steps": 8},
        problem={"u_space": "P_1"},
        time={"end_time": end_time, "dt": "2 ms"},
    )
    return load_config(write_cfg(tmp_path, **sections), environ={})


@pytest.mark.parametrize(
    ("fiber_space", "folder", "rtol"),
    [
        # Fibres at the quadrature points are pulled back where the forms read them, so the
        # round trip is exact but for the Newton tolerances (tests/test_prestress_problem.py)
        ("Quadrature_4", "lv_quadrature_folder", 1e-6),
        # P1 fibres are pulled back at the nodes, each with the gradient of one of its cells, so
        # the round trip is not exact: measured 5e-5. Pulled back to unit length at the quadrature
        # points, where P1 fibres are shorter, it misses by 11 %.
        ("P_1", "lv_folder", 1e-3),
    ],
)
def test_reinflation_returns_to_the_imaged_volume(tmp_path, request, fiber_space, folder, rtol):
    conf = _inflated_conf(tmp_path, request.getfixturevalue(folder), fiber_space=fiber_space)
    imaged = cavity_volume(conf, build_geometry(conf.geometry), "ENDO")
    run(conf)
    with open(conf.output.folder / LOADS) as f:
        first = next(csv.DictReader(f))
    assert float(first["volume_ENDO"]) == pytest.approx(imaged, rel=1e-6)
    assert float(first["circ_V_LV"]) * 1e-6 == pytest.approx(imaged, rel=1e-6)
    # Re-inflating the unloaded mesh to the imaged volume takes the prestress pressure
    assert float(first["pressure_ENDO"]) == pytest.approx(1000.0, rel=rtol), (
        f"measured {first['pressure_ENDO']} Pa, target 1000 Pa"
    )


def test_restart_does_not_reinflate(tmp_path, lv_folder, monkeypatch):
    conf = _inflated_conf(tmp_path, lv_folder)
    run(conf)

    def no_inflation(*args, **kwargs):
        raise AssertionError("a restart re-inflated")

    monkeypatch.setattr("pulse.cli.runner.inflate", no_inflation)
    run(_inflated_conf(tmp_path, lv_folder, end_time="4 ms"), restart=True)


def test_failed_reinflation_is_a_solver_failure(tmp_path, lv_folder, monkeypatch):
    conf = _inflated_conf(tmp_path, lv_folder)
    monkeypatch.setattr(pulse.StaticProblem, "solve", lambda self, *a, **k: False)
    with pytest.raises(SolverFailure, match="Re-inflation failed at 0.12"):
        build_simulation(conf, fresh=True)


def test_start_without_fresh_refuses_to_skip_reinflation(tmp_path, lv_folder):
    conf = _inflated_conf(tmp_path, lv_folder)
    sim = build_simulation(conf)  # fresh=False: built as for a restart, not re-inflated
    with pytest.raises(ConfigError, match=r"fresh=True"):
        sim.start()


def _cycle_conf(tmp_path, geometry=None, region=None):
    """The complete_cycle template, with its geometry and/or a material region swapped."""
    import toml

    from pulse.cli import TEMPLATES_DIR

    d = toml.load(TEMPLATES_DIR / "complete_cycle" / "config.toml")
    if geometry is not None:
        d["geometry"] = geometry
    if region is not None:
        d["material"]["region"] = [region]
    cfg = tmp_path / "config.toml"
    write_file(cfg, toml.dumps(d))
    return load_config(cfg, environ={})


def test_prestress_hash_of_a_region_is_what_it_was_before_markers_and_scale(tmp_path):
    # computed at 569e1c9 (v0.13.2), before regions had `markers` and `scale`
    conf = _cycle_conf(tmp_path, region={"marker": "1", "a": "2 kPa"})
    assert prestress_hash(conf) == (
        "734a375ab6729f65518d43bfd3d0154a05857cc33e8799a25db22edb7b335d27"
    )
    # a region that does use them is other physics
    other = _cycle_conf(tmp_path, region={"markers": ["1"], "scale": 2})
    assert prestress_hash(other) != prestress_hash(conf)


@pytest.mark.skip_in_parallel  # writes files, no MPI in the hash
def test_prestress_hash_follows_the_geometry_file_not_its_path(tmp_path):
    import shutil

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir(exist_ok=True)
    b.mkdir(exist_ok=True)
    (a / "g.h5").write_bytes(b"one")
    geometry = {"type": "file", "path": "g.h5"}
    first = prestress_hash(_cycle_conf(a, geometry))
    (a / "g.h5").write_bytes(b"two")  # a rebuilt file at the same path
    assert prestress_hash(_cycle_conf(a, geometry)) != first
    # the same content in another folder is the same unloaded configuration
    shutil.copy(a / "g.h5", b / "g.h5")
    assert prestress_hash(_cycle_conf(b, geometry)) == prestress_hash(_cycle_conf(a, geometry))


@pytest.mark.skip_in_parallel  # writes files, no MPI in the hash
def test_prestress_hash_follows_the_geometry_recipe(tmp_path):
    from test_cli_geometry import write_recipe

    write_recipe(tmp_path)
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml"}
    first = prestress_hash(_cycle_conf(tmp_path, geometry))
    write_recipe(tmp_path, dx=0.00025)
    assert prestress_hash(_cycle_conf(tmp_path, geometry)) != first


def test_a_renumbered_geometry_file_is_not_paired_with_the_old_cache(tmp_path):
    """The cached u_pre is stored in the order of the file's cells. Another build of the same
    recipe may order them differently: reading the old cache onto it scrambled the mesh."""
    from test_cli_geometry import reorder_cells

    recipe = '[generator]\ntype = "lv_ellipsoid"\nunit = "mm"\npsize_ref = 5.0\n'
    write_file(tmp_path / "lv.toml", recipe)
    geometry = {
        "type": "file",
        "path": "lv.h5",
        "recipe": "lv.toml",
        "fibers": {"type": "none"},
    }
    conf = load_config(
        write_cfg(
            tmp_path,
            geometry=geometry,
            bcs={"base_bc": "fixed", "dirichlet": []},
            load=[],
            prestress={"target": TARGET, "ramp_steps": 2},
        ),
        environ={},
    )

    def unloaded_volume():
        parts = build_mechanics(conf)
        return parts.prestress.hash, cavity_volume(conf, parts.geo, "ENDO")

    imaged = cavity_volume(conf, build_geometry(conf.geometry), "ENDO")
    first, volume = unloaded_volume()
    assert volume < 0.99 * imaged
    assert unloaded_volume()[0] == first  # the same file: the cache is reused
    assert len(_entries(conf)) == 1
    reorder_cells(conf.geometry.path)
    second, again = unloaded_volume()
    assert second != first
    assert again == pytest.approx(volume, rel=1e-6)


def test_build_mechanics_returns_the_reinflated_problem(tmp_path, lv_folder):
    conf = _inflated_conf(tmp_path, lv_folder)
    imaged = cavity_volume(conf, build_geometry(conf.geometry), "ENDO")
    parts = build_mechanics(conf, fresh=True)
    volume = cavity_volume(conf, parts.geo, "ENDO", u=parts.problem.u)
    assert volume == pytest.approx(imaged, rel=1e-6)
    (pressure,) = parts.problem.cavity_pressures
    assert pressure.x.array[0] == pytest.approx(1000.0, rel=1e-3)
    parts.coupling.initialize(conf.time.start_s())
    assert parts.problem.solve()
    # built to read a stored state into: unloaded, and it says so
    parts = build_mechanics(conf)
    assert parts.inflation is None
    assert cavity_volume(conf, parts.geo, "ENDO", u=parts.problem.u) < 0.99 * imaged
