from mpi4py import MPI

import numpy as np
import pytest

from pulse.cli import TEMPLATES_DIR
from pulse.cli.config import (
    BoxGeometry,
    ConfigError,
    FolderGeometry,
    LDRBAngles,
    LVEllipsoidGeometry,
    SlabGeometry,
    UKBGeometry,
)
from pulse.cli.geometry import (
    _from_folder,
    _geometry_hash,
    build_geometry,
    cache_folder,
    check_markers,
    ldrb_fibers,
)
from pulse.cli.overrides import load_config


def test_box_markers_fibres_and_scale():
    geo = build_geometry(BoxGeometry(lx=2.0, nx=2, ny=1, nz=1, scale=0.5))
    assert sorted(geo.markers) == ["X0", "X1", "Y0", "Y1", "Z0", "Z1"]
    x = geo.mesh.geometry.x
    xmax = geo.mesh.comm.allreduce(x[:, 0].max() if len(x) else 0.0, op=MPI.MAX)
    assert xmax == pytest.approx(1.0)  # 2.0 * 0.5
    assert np.allclose(geo.f0.value, [1, 0, 0])
    assert np.allclose(geo.s0.value, [0, 1, 0])
    assert np.allclose(geo.n0.value, [0, 0, 1])
    # the X1 facets were tagged at the *scaled* coordinate
    n_x1 = geo.geometry.facet_tags.find(geo.markers["X1"][0]).size
    assert geo.mesh.comm.allreduce(n_x1, op=MPI.SUM) > 0


def test_box_axis_direction_and_no_fibres():
    geo = build_geometry(BoxGeometry(nx=1, ny=1, nz=1, fibers={"type": "axis", "direction": "z"}))
    assert np.allclose(geo.f0.value, [0, 0, 1])
    assert np.allclose(geo.s0.value, [1, 0, 0])
    geo = build_geometry(BoxGeometry(nx=1, ny=1, nz=1, fibers={"type": "none"}))
    assert geo.f0 is None


def test_check_markers_lists_available():
    geo = build_geometry(BoxGeometry(nx=1, ny=1, nz=1))
    check_markers(geo, ["X0"], "bcs")
    with pytest.raises(ConfigError, match=r"\['ENDO'\].*available.*X0"):
        check_markers(geo, ["X0", "ENDO"], "load")


def test_cache_folder_ignores_unit_scale_and_quadrature(tmp_path):
    a = LVEllipsoidGeometry(folder=tmp_path, unit="mm", scale=1.0, quadrature_degree=4)
    b = LVEllipsoidGeometry(folder=tmp_path, unit="m", scale=1e-3, quadrature_degree=6)
    c = LVEllipsoidGeometry(folder=tmp_path, psize_ref=2.0)
    assert cache_folder(a) == cache_folder(b)
    assert cache_folder(a) != cache_folder(c)
    assert cache_folder(a).parent == tmp_path


@pytest.mark.slow
def test_lv_ellipsoid_is_generated_once_and_reused(tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    conf = LVEllipsoidGeometry(folder=tmp_path, psize_ref=6.0, unit="mm", fiber_space="P_1")
    geo = build_geometry(conf)
    assert {"ENDO", "EPI", "BASE"} <= set(geo.markers)
    assert geo.f0 is not None
    stamp = (cache_folder(conf) / "pulse_geometry.json").stat().st_mtime
    build_geometry(conf)
    assert (cache_folder(conf) / "pulse_geometry.json").stat().st_mtime == stamp
    assert [p.name for p in tmp_path.iterdir()] == [cache_folder(conf).name]


def test_missing_folder_is_config_error(tmp_path):
    from pulse.cli.config import FolderGeometry

    with pytest.raises(ConfigError, match="does not exist"):
        build_geometry(FolderGeometry(folder=tmp_path / "nope"))


UKB_BCS_GEOMETRY_HASH = "cf99cab62d1dc2f4a1c4d7605f61b7c33583750491bc9510702e22254cce76ef"


def test_ldrb_angles_are_part_of_the_geometry_hash():
    plain = UKBGeometry()
    angled = UKBGeometry(ldrb=LDRBAngles())
    assert _geometry_hash(plain) != _geometry_hash(angled)
    assert "ldrb" not in plain.generator_kwargs()
    conf = load_config(TEMPLATES_DIR / "ukb_bcs" / "config.toml", environ={})
    assert _geometry_hash(conf.geometry) == UKB_BCS_GEOMETRY_HASH  # unchanged without ldrb


@pytest.mark.skip_in_parallel
def test_ldrb_fibers_on_a_biv_ellipsoid_survive_save_and_load(tmp_path):
    pytest.importorskip("ldrb")
    import cardiac_geometries as cg

    g = cg.mesh.biv_ellipsoid(
        outdir=tmp_path / "raw",
        char_length=1.5,
        create_fibers=False,
        comm=MPI.COMM_SELF,
    )
    angled = ldrb_fibers(g, LDRBAngles(), fiber_space="Quadrature_4", clipped=False)
    assert angled.f0 is not None and angled.f0 is not g.f0
    angled.save(tmp_path / "saved.h5")
    back = cg.geometry.Geometry.from_file(comm=MPI.COMM_SELF, path=tmp_path / "saved.h5")
    np.testing.assert_allclose(np.sort(back.f0.x.array), np.sort(angled.f0.x.array))


@pytest.mark.skip_in_parallel
def test_ensure_generated_runs_ldrb_after_rotation_without_generator_fibers(tmp_path, monkeypatch):
    import cardiac_geometries as cg
    import pulse.cli.geometry as geo_mod

    calls: list[str] = []
    seen: dict = {}

    class FakeGeometry:
        def rotate(self, **kwargs):
            calls.append("rotate")
            return self

        def save(self, path):
            calls.append("save")
            assert path.name == "geometry.h5"
            (path.parent / "dummy.txt").write_text("x")

    def fake_ukb(**kwargs):
        calls.append("generate")
        seen["generator"] = kwargs
        return FakeGeometry()

    def fake_ldrb(g, angles, fiber_space, clipped):
        calls.append("ldrb")
        seen["ldrb"] = {"angles": angles, "fiber_space": fiber_space, "clipped": clipped}
        return g

    monkeypatch.setattr(cg.mesh, "ukb", fake_ukb)
    monkeypatch.setattr(geo_mod, "ldrb_fibers", fake_ldrb)
    conf = UKBGeometry(
        ldrb=LDRBAngles(),
        rotate_base_normal=[1.0, 0.0, 0.0],
        folder=tmp_path,
        fiber_space="Quadrature_4",
        clipped=True,
    )
    target = geo_mod.ensure_generated(conf, MPI.COMM_SELF)
    assert (target / "dummy.txt").exists()
    assert seen["generator"]["create_fibers"] is False
    assert calls == ["generate", "rotate", "ldrb", "save"]
    assert seen["ldrb"]["fiber_space"] == "Quadrature_4"
    assert seen["ldrb"]["clipped"] is True
    assert seen["ldrb"]["angles"] == conf.ldrb


@pytest.mark.skip_in_parallel
def test_ukb_endocardia_are_called_lv_and_rv(tmp_path):
    # ukb-atlas >= 1.5 names them LV_ENDO and RV_ENDO, older versions LV and RV. A BiV ellipsoid,
    # saved under both names, stands in for the atlas mesh.
    import dataclasses

    import cardiac_geometries as cg

    g = cg.mesh.biv_ellipsoid(
        outdir=tmp_path / "raw",
        char_length=1.5,
        create_fibers=False,
        comm=MPI.COMM_SELF,
    )
    new_names = {"LV": "LV_ENDO", "RV": "RV_ENDO"}
    markers = {new_names.get(name, name): tag for name, tag in g.markers.items()}
    for folder in ("new", "old"):
        (tmp_path / folder).mkdir()
    dataclasses.replace(g, markers=markers).save(tmp_path / "new" / "geometry.h5")
    g.save(tmp_path / "old" / "geometry.h5")

    no_fibers = {"type": "none"}
    for folder in ("new", "old"):
        conf = UKBGeometry(folder=tmp_path / folder, fibers=no_fibers)
        geo = _from_folder(tmp_path / folder, conf, MPI.COMM_SELF)
        assert {"LV", "RV", "EPI", "BASE"} <= set(geo.markers)
        assert not {"LV_ENDO", "RV_ENDO"} & set(geo.markers)
        assert tuple(geo.markers["LV"]) == tuple(g.markers["LV"])

    # A mesh of your own keeps the names it has
    conf = FolderGeometry(folder=tmp_path / "new", fibers=no_fibers)
    assert "LV_ENDO" in _from_folder(tmp_path / "new", conf, MPI.COMM_SELF).markers


def test_a_folder_without_a_geometry_file_is_refused(tmp_path):
    """A geometry folder is read through its geometry.h5 (or geometry.bp): one with neither,
    such as one written by cardiac-geometriesx's save_folder before io4dolfinx files, is
    refused with the reason."""
    (tmp_path / "mesh.xdmf").write_text("")
    conf = FolderGeometry(folder=tmp_path, fibers={"type": "none"})
    with pytest.raises(ConfigError, match="holds no geometry.h5 or geometry.bp"):
        _from_folder(tmp_path, conf, MPI.COMM_SELF)


def test_slab_defaults_are_si():
    g = SlabGeometry()
    assert g.unit == "m"
    assert (g.lx, g.ly, g.lz, g.dx) == (0.02, 0.007, 0.003, 0.001)


def test_slab_unit_changes_the_cache(tmp_path):
    m = SlabGeometry(folder=tmp_path, unit="m")
    cm = SlabGeometry(folder=tmp_path, unit="cm")
    assert cache_folder(m) != cache_folder(cm)
    assert m.generator_kwargs()["unit"] == "m"


@pytest.mark.slow
@pytest.mark.skip_in_parallel
def test_slab_unit_reaches_the_file(tmp_path):
    import cardiac_geometries as cg

    conf = SlabGeometry(
        folder=tmp_path,
        unit="cm",
        lx=0.2,
        ly=0.1,
        lz=0.05,
        dx=0.05,
        quadrature_degree=2,
    )
    build_geometry(conf)
    path = cg.geometry.find_geometry_file(cache_folder(conf))
    g = cg.geometry.Geometry.from_file(comm=MPI.COMM_WORLD, path=path)
    assert g.unit == "cm"
    assert conf.unit == "cm"  # runner.py passes conf.geometry.unit as mesh_unit


@pytest.mark.slow
@pytest.mark.skip_in_parallel
def test_slab_matches_cardiac_geometries(tmp_path):
    import cardiac_geometries as cg

    dims = {"lx": 0.002, "ly": 0.001, "lz": 0.0005, "dx": 0.0005}
    conf = SlabGeometry(folder=tmp_path / "cache", **dims)
    geo = build_geometry(conf)
    cg.mesh.slab(tmp_path / "ref", unit="m", comm=MPI.COMM_WORLD, **dims)
    # read back like pulse does: the in-memory mesh is in generation order, the file's is not
    ref = cg.geometry.Geometry.from_file(
        comm=MPI.COMM_WORLD,
        path=cg.geometry.find_geometry_file(tmp_path / "ref"),
    )
    assert ref.unit == "m"
    assert conf.unit == "m"
    x = geo.geometry.mesh.geometry.x
    assert x.shape == ref.mesh.geometry.x.shape
    assert np.allclose(x, ref.mesh.geometry.x, atol=1e-14)
    assert ref.ffun is not None
    assert np.array_equal(geo.geometry.facet_tags.values, ref.ffun.values)
    assert dict(geo.markers) == dict(ref.markers)
    assert np.allclose(geo.f0.x.array, ref.f0.x.array, atol=1e-14)


# --- type = "file": a geometry file, built from its recipe when stale -------------------------

SLAB_RECIPE = """\
[generator]
type = "slab"
lx = 0.002
ly = 0.001
lz = 0.0005
dx = {dx}
unit = "{unit}"
"""


def write_recipe(folder, dx=0.0005, unit="m"):
    path = folder / "slab.toml"
    path.write_text(SLAB_RECIPE.format(dx=dx, unit=unit))
    return path


def file_conf(folder, **kwargs):
    from pulse.cli.config import FileGeometry

    return FileGeometry(path=folder / "slab.h5", recipe=folder / "slab.toml", **kwargs)


def n_cells(geo):
    return geo.mesh.topology.index_map(geo.mesh.topology.dim).size_global


def test_file_geometry_reads_the_file(tmp_path):
    import cardiac_geometries as cg

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    if MPI.COMM_WORLD.rank == 0:
        write_recipe(tmp_path)
    MPI.COMM_WORLD.barrier()
    cg.build(tmp_path / "slab.toml", tmp_path / "slab.h5", MPI.COMM_WORLD)
    conf = file_conf(tmp_path)
    assert conf.unit is None
    assert conf.fibers.type == "from_geometry"
    geo = build_geometry(conf, MPI.COMM_WORLD)
    assert {"X0", "X1", "Y0", "Y1", "Z0", "Z1"} <= set(geo.markers)
    assert geo.f0 is not None
    assert geo.unit == "m"


def test_recipe_is_built_once_and_rebuilt_when_stale(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    conf = file_conf(tmp_path)
    first = build_geometry(conf, comm)
    stamp = conf.path.stat().st_mtime_ns
    cells = n_cells(first)
    comm.barrier()
    build_geometry(conf, comm)
    assert conf.path.stat().st_mtime_ns == stamp  # up to date: not rebuilt
    comm.barrier()
    if comm.rank == 0:
        write_recipe(tmp_path, dx=0.00025)
    comm.barrier()
    again = build_geometry(conf, comm)
    assert conf.path.stat().st_mtime_ns != stamp
    assert n_cells(again) > cells


def test_recipe_is_built_on_two_ranks(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geo = build_geometry(file_conf(tmp_path), comm)
    counts = comm.allgather(n_cells(geo))
    assert len(set(counts)) == 1
    assert counts[0] > 0
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".h5"] == ["slab.h5"]


def test_no_prepare_refuses_a_stale_file(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    conf = file_conf(tmp_path)
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*pulse geometry"):
        build_geometry(conf, comm, prepare=False)
    assert not conf.path.exists()  # nothing was built
    build_geometry(conf, comm)
    comm.barrier()
    if comm.rank == 0:
        write_recipe(tmp_path, dx=0.00025)
    comm.barrier()
    stamp = conf.path.stat().st_mtime_ns
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*pulse geometry"):
        build_geometry(conf, comm, prepare=False)
    assert conf.path.stat().st_mtime_ns == stamp


def test_missing_file_without_a_recipe_names_the_file_and_the_command(tmp_path):
    from pulse.cli.config import FileGeometry

    conf = FileGeometry(path=tmp_path / "none.h5")
    with pytest.raises(ConfigError, match=r"none\.h5.*pulse geometry"):
        build_geometry(conf, MPI.COMM_WORLD)


def test_file_unit_mismatch_warns(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    with pytest.warns(UserWarning, match=r"'cm'.*'m'"):
        geo = build_geometry(file_conf(tmp_path, unit="cm"), comm)
    assert geo.unit == "m"
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build_geometry(file_conf(tmp_path, unit="m"), comm).unit == "m"
        assert build_geometry(file_conf(tmp_path), comm).unit == "m"


def test_the_problem_gets_the_files_unit(tmp_path):
    from cli_helpers import write_cfg

    from pulse.cli.runner import build_simulation

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml", "unit": "cm"}
    conf = load_config(write_cfg(tmp_path, geometry=geometry), environ={})
    with pytest.warns(UserWarning):
        sim = build_simulation(conf, comm)
    assert sim.problem.parameters["mesh_unit"] == "m"
    assert sim.mesh_unit == "m"


def test_scale_is_refused_for_a_file(tmp_path):
    from pydantic import ValidationError

    from pulse.cli.config import FileGeometry

    with pytest.raises(ValidationError, match="scale"):
        FileGeometry(path=tmp_path / "a.h5", scale=0.001)


def test_cli_run_no_prepare(tmp_path):
    from cli_helpers import write_cfg

    from pulse.cli import EXIT_CONFIG, main

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml"}
    cfg = write_cfg(tmp_path, geometry=geometry, output={"folder": "out"})
    assert main(["run", str(cfg), "--no-prepare"]) == EXIT_CONFIG
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "slab.h5").exists()


def test_run_prepares_by_default(tmp_path):
    from cli_helpers import write_cfg

    from pulse.cli import EXIT_OK, main

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml"}
    cfg = write_cfg(tmp_path, geometry=geometry, output={"folder": "out"})
    assert main(["run", str(cfg)]) == EXIT_OK
    assert (tmp_path / "slab.h5").exists()
    assert main(["run", str(cfg), "--no-prepare", "--overwrite"]) == EXIT_OK


def test_geometry_command_prepares_and_post_does_not_build(tmp_path):
    from cli_helpers import write_cfg

    from pulse.cli import EXIT_OK, main
    from pulse.cli.postprocess import run_post

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml"}
    cfg = write_cfg(tmp_path, geometry=geometry, output={"folder": "out"})
    conf = load_config(cfg, environ={})
    with pytest.raises(ConfigError, match="results"):  # no results: refused before any build
        run_post(conf, comm)
    assert not conf.geometry.path.exists()
    assert main(["geometry", str(cfg)]) == EXIT_OK
    assert conf.geometry.path.exists()


CYCLE_CAVITY = {
    "marker": "ENDO",
    "period": "0.8 s",
    "t_zero": "50 ms",
    "t_end_diastole": "120 ms",
    "preload_pressure": "500 Pa",
    "p_end_diastole": "1000 Pa",
    "p_fill": "500 Pa",
    "filling_rate": "0.046 mL/ms",
    "windkessel": {
        "p_init": "9 kPa",
        "compliance": "1.5 mL/mmHg",
        "resistance": "1.1 mmHg*s/mL",
        "characteristic_impedance": "0.03 mmHg*s/mL",
    },
}


def _file_cfg(tmp_path, comm, unit="m", **sections):
    from cli_helpers import write_cfg

    if comm.rank == 0:
        write_recipe(tmp_path, unit=unit)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml"}
    return write_cfg(tmp_path, geometry=geometry, output={"folder": "out"}, **sections)


def test_post_does_not_build(tmp_path):
    """The real run_post path: results exist, the file is missing, nothing is built."""
    import json

    from pulse.cli.overrides import physics_hash
    from pulse.cli.postprocess import run_post

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    cfg = _file_cfg(tmp_path, comm)
    conf = load_config(cfg, environ={})
    if comm.rank == 0:
        conf.output.folder.mkdir(parents=True, exist_ok=True)
        (conf.output.folder / "results.h5").touch()
        meta = {"mechanics": {"physics_hash": physics_hash(conf), "t": 0.0}}
        (conf.output.folder / "restart.json").write_text(json.dumps(meta))
    comm.barrier()
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*pulse geometry"):
        run_post(conf, comm)
    assert not conf.geometry.path.exists()


def test_the_physics_check_with_a_recipe_runs_on_rank_0_alone(tmp_path):
    """decide_output and _check_matches_run hash on rank 0 only: that must not wait for the
    other ranks (under two ranks it hung while the recipe was resolved collectively)."""
    import json

    from pulse.cli.overrides import physics_hash
    from pulse.cli.postprocess import _check_matches_run
    from pulse.cli.runner import decide_output

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    conf = load_config(_file_cfg(tmp_path, comm), environ={})
    if comm.rank == 0:
        conf.output.folder.mkdir(parents=True, exist_ok=True)
        meta = {"mechanics": {"physics_hash": physics_hash(conf), "t": 0.0}}
        (conf.output.folder / "restart.json").write_text(json.dumps(meta))
    comm.barrier()
    assert decide_output(conf, restart=True, overwrite=False, comm=comm) == "restart"
    _check_matches_run(conf, comm)


def test_coupled_circulation_needs_the_files_unit_to_be_metres(tmp_path):
    from pulse.cli.runner import check_config_markers

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    circulation = {"type": "cycle", "cavity": [CYCLE_CAVITY]}
    # a metre file, no unit in the config: accepted by the config, and by the unit check (the
    # slab has no ENDO marker, so the marker check after it is what refuses)
    m = tmp_path / "m"
    mm = tmp_path / "mm"
    for folder in (m, mm):
        if comm.rank == 0:
            folder.mkdir()
    comm.barrier()
    conf = load_config(_file_cfg(m, comm, circulation=circulation), environ={})
    geo = build_geometry(conf.geometry, comm)
    with pytest.raises(ConfigError, match="ENDO"):
        check_config_markers(conf, geo)
    conf = load_config(_file_cfg(mm, comm, unit="mm", circulation=circulation), environ={})
    geo = build_geometry(conf.geometry, comm)
    with pytest.raises(ConfigError, match=r"metres.*'mm'"):
        check_config_markers(conf, geo)


def test_a_file_with_another_unit_in_the_config_validates_with_a_circulation(tmp_path):
    """The file is the truth for its unit: `unit = "cm"` against a metre file only warns."""
    from cli_helpers import write_cfg

    from pulse.cli.runner import check_config_markers

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    geometry = {"type": "file", "path": "slab.h5", "recipe": "slab.toml", "unit": "cm"}
    circulation = {"type": "cycle", "cavity": [CYCLE_CAVITY]}
    conf = load_config(write_cfg(tmp_path, geometry=geometry, circulation=circulation), environ={})
    with pytest.warns(UserWarning, match="'cm'"):
        geo = build_geometry(conf.geometry, comm)
    # the metre file passes the runtime unit check; the slab has no ENDO, which refuses next
    with pytest.raises(ConfigError, match="ENDO"):
        check_config_markers(conf, geo)


def test_the_refusal_texts_are_neutral_for_every_command(tmp_path):
    from pulse.cli.config import FileGeometry

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    with pytest.raises(ConfigError, match=r"this command builds nothing") as e:
        build_geometry(file_conf(tmp_path), comm, prepare=False)
    assert "--no-prepare" not in str(e.value)
    with pytest.raises(ConfigError, match=r"make the file, or set `recipe` and run") as e:
        build_geometry(FileGeometry(path=tmp_path / "none.h5"), comm)


def test_an_injected_geometry_without_a_unit_is_refused(tmp_path):
    from types import SimpleNamespace

    from pulse.cli.geometry import mesh_unit

    conf = SimpleNamespace(geometry=SimpleNamespace(unit=None))
    with pytest.raises(ConfigError, match="must carry its unit"):
        mesh_unit(conf, SimpleNamespace(unit=None))
    assert mesh_unit(conf, SimpleNamespace(unit="m")) == "m"


# --- which mesh a file holds: its numbering, and a unit it does not record -------------------


def reorder_cells(path):
    """Reverse the order of the cells in a geometry file, on rank 0: the same mesh, numbered as
    another build of the same recipe may number it."""
    import h5py

    comm = MPI.COMM_WORLD
    comm.barrier()
    if comm.rank == 0:
        with h5py.File(path, "r+") as f:
            cells = f["mesh/Topology"]
            cells[...] = cells[()][::-1]
    comm.barrier()


def _write_file_without_unit(folder):
    import dataclasses

    import cardiac_geometries as cg

    comm = MPI.COMM_WORLD
    g = cg.mesh.slab(folder / "raw", lx=2.0, ly=1.0, lz=0.5, dx=0.5, unit="mm", comm=comm)
    dataclasses.replace(g, unit=None).save(folder / "no_unit.h5")
    comm.barrier()


def _snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def test_file_id_follows_the_order_of_the_cells(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    conf = load_config(_file_cfg(tmp_path, comm), environ={})
    first = build_geometry(conf.geometry, comm).file_id
    assert first is not None
    assert len(set(comm.allgather(first))) == 1
    assert build_geometry(conf.geometry, comm, prepare=False).file_id == first
    reorder_cells(conf.geometry.path)
    # still up to date with its recipe, so nothing else notices
    assert build_geometry(conf.geometry, comm, prepare=False).file_id != first


def test_file_id_holds_the_unit_only_when_the_file_records_none(tmp_path):
    from pulse.cli.config import FileGeometry

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    _write_file_without_unit(tmp_path)
    mm, m = (
        build_geometry(FileGeometry(path=tmp_path / "no_unit.h5", unit=unit), comm)
        for unit in ("mm", "m")
    )
    assert (mm.unit, m.unit) == ("mm", "m")
    assert mm.file_id != m.file_id
    recorded = FileGeometry(path=tmp_path / "raw" / "geometry.h5")
    if recorded.path.exists():
        with pytest.warns(UserWarning, match="'cm'"):
            other = build_geometry(recorded.model_copy(update={"unit": "cm"}), comm)
        assert other.file_id == build_geometry(recorded, comm).file_id


def test_restart_and_post_refuse_a_renumbered_file(tmp_path):
    from pulse.cli import EXIT_CONFIG, EXIT_OK, main
    from pulse.cli.postprocess import run_post
    from pulse.cli.runner import run

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    cfg = _file_cfg(tmp_path, comm)
    assert main(["run", str(cfg)]) == EXIT_OK
    longer = ["--set", 'time.end_time="0.4 s"']
    assert main(["run", str(cfg), "--restart", *longer]) == EXIT_OK  # the same file: accepted
    conf = load_config(cfg, environ={})
    run_post(conf, comm)
    reorder_cells(conf.geometry.path)
    comm.barrier()
    before = _snapshot(conf.output.folder)
    with pytest.raises(ConfigError, match="mesh of the geometry file differs"):
        run(load_config(cfg, sets=['time.end_time="0.5 s"'], environ={}), restart=True, comm=comm)
    assert _snapshot(conf.output.folder) == before  # refused before anything was touched
    with pytest.raises(ConfigError, match="mesh of the geometry file differs"):
        run_post(conf, comm)
    assert main(["post", str(cfg)]) == EXIT_CONFIG


def test_restart_and_post_refuse_another_unit_for_a_file_that_records_none(tmp_path):
    from cli_helpers import write_cfg

    from pulse.cli.postprocess import run_post
    from pulse.cli.runner import run

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    _write_file_without_unit(tmp_path)

    def conf(unit):
        geometry = {"type": "file", "path": "no_unit.h5", "unit": unit}
        return load_config(write_cfg(tmp_path, geometry=geometry), environ={})

    run(conf("mm"), comm=comm)
    with pytest.raises(ConfigError, match=r"geometry\.unit"):
        run(conf("m"), restart=True, comm=comm)
    with pytest.raises(ConfigError, match=r"geometry\.unit"):
        run_post(conf("m"), comm)
    run_post(conf("mm"), comm)


@pytest.mark.parametrize("rebuild", [True, False])
def test_post_refuses_a_changed_recipe_after_a_run_without_checkpoint(tmp_path, rebuild):
    """A run killed before its first checkpoint leaves no restart.json. The recipe is then
    compared with what run.json recorded at the start, not with the recipe as it is now."""
    from pulse.cli.postprocess import run_post
    from pulse.cli.runner import RESTART_META, run

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    conf = load_config(_file_cfg(tmp_path, comm), environ={})
    run(conf, comm=comm)
    comm.barrier()
    if comm.rank == 0:
        (conf.output.folder / RESTART_META).unlink()
    comm.barrier()
    run_post(conf, comm)  # unchanged: accepted
    if comm.rank == 0:
        write_recipe(tmp_path, dx=0.00025)
    comm.barrier()
    if rebuild:
        build_geometry(conf.geometry, comm)
    with pytest.raises(ConfigError, match="physics settings differ"):
        run_post(conf, comm)


def test_a_file_with_ukb_marker_names_gets_lv_and_rv(tmp_path):
    import dataclasses

    import cardiac_geometries as cg
    from pulse.cli.config import CAVITY_MARKERS, FileGeometry

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    g = cg.mesh.biv_ellipsoid(tmp_path / "raw", char_length=1.0, comm=comm)
    tags = {name: g.markers[name] for name in ("LV", "RV")}
    markers = {f"{k}_ENDO" if k in tags else k: v for k, v in g.markers.items()}
    dataclasses.replace(g, markers=markers, unit="mm").save(tmp_path / "ukb.h5")
    comm.barrier()
    geo = build_geometry(FileGeometry(path=tmp_path / "ukb.h5", fibers={"type": "none"}), comm)
    assert {name: tuple(geo.markers[name]) for name in ("LV", "RV")} == {
        name: tuple(tag) for name, tag in tags.items()
    }
    assert not {"LV_ENDO", "RV_ENDO"} & set(geo.markers)
    assert [m for m in CAVITY_MARKERS if m in geo.markers] == ["LV", "RV"]


@pytest.mark.parametrize("edit", ["another recipe", "half-saved"])
def test_checkpoints_keep_the_recipe_the_run_started_with(tmp_path, edit):
    """The recipe is edited for the next run while this one is going."""
    from pulse.cli.postprocess import run_post
    from pulse.cli.runner import build_simulation, run

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    conf = load_config(_file_cfg(tmp_path, comm), environ={})
    sim = build_simulation(conf, comm, fresh=True)
    sim.start()
    sim.save()
    sim.step(conf.time.dt_s())
    sim.save()
    comm.barrier()
    if comm.rank == 0:
        if edit == "half-saved":
            conf.geometry.recipe.write_text("[generator")
        else:
            write_recipe(tmp_path, dx=0.00025)
    comm.barrier()
    sim.checkpoint()
    comm.barrier()
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    run_post(conf, comm)
    run(conf, restart=True, comm=comm)


@pytest.mark.parametrize("when", ["before the read", "during the read"])
@pytest.mark.parametrize("same", [True, False])
def test_a_file_replaced_by_another_job(tmp_path, monkeypatch, when, same):
    """Two jobs with one `path`: another recipe's mesh is refused, the same mesh is not."""
    import shutil

    import cardiac_geometries as cg
    from pulse.cli import geometry

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    other = tmp_path / "other"
    if comm.rank == 0:
        other.mkdir()
        write_recipe(tmp_path)
        write_recipe(other, dx=0.0005 if same else 0.00025)
    comm.barrier()
    cg.build(other / "slab.toml", other / "slab.h5", comm)

    def replacing(function):
        def wrapped(*args, **kwargs):
            out = function(*args, **kwargs)
            comm.barrier()
            if comm.rank == 0:
                shutil.copy(other / "slab.h5", tmp_path / "slab.h5")
            comm.barrier()
            return out

        return wrapped

    if when == "before the read":
        monkeypatch.setattr(geometry, "_prepare_file", replacing(geometry._prepare_file))
    else:
        from_file = cg.geometry.Geometry.from_file
        build_geometry(file_conf(tmp_path), comm)  # cg.build reads through from_file too
        monkeypatch.setattr(cg.geometry.Geometry, "from_file", staticmethod(replacing(from_file)))
    if same:
        assert n_cells(build_geometry(file_conf(tmp_path), comm)) > 0
    else:
        with pytest.raises(ConfigError, match=r"geometry\.path each"):
            build_geometry(file_conf(tmp_path), comm)
