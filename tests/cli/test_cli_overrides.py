from pathlib import Path

from mpi4py import MPI

import pytest
import toml
from cli_helpers import minimal_config_dict, write_cfg, write_file

from pulse.cli.config import ConfigError
from pulse.cli.overrides import (
    dump_config,
    env_overrides,
    load_config,
    parse_petsc_options,
    physics_hash,
)


def test_precedence_file_env_set_flag(tmp_path):
    cfg = write_cfg(tmp_path)
    env = {"PULSE_SOLVER__MAX_HALVINGS": "2", "PULSE_OUTPUT__LOG_EVERY": "7"}
    conf = load_config(cfg, sets=["solver.max_halvings=3"], environ=env)
    assert conf.solver.max_halvings == 3  # --set beats env
    assert conf.output.log_every == 7  # env beats file
    conf = load_config(cfg, environ={}, output_folder=tmp_path / "elsewhere")
    assert conf.output.folder == (tmp_path / "elsewhere").resolve()


def test_env_prefix_is_a_parameter():
    assert env_overrides({"SIM_TIME__DT": '"1 s"'}, prefix="SIM_") == [("time.dt", "1 s")]
    assert env_overrides({"PULSE_TIME__DT": '"1 s"'}) == [("time.dt", "1 s")]


def test_env_vars_without_a_section_are_not_config_overrides(tmp_path):
    # PULSE_MAX_STEPS, PULSE_DYNAMIC, ... drive the demos, not the config
    env = {"PULSE_MAX_STEPS": "100", "PULSE_DYNAMIC": "1", "PULSE_SOLVER__MAX_HALVINGS": "2"}
    assert env_overrides(env) == [("solver.max_halvings", 2)]
    conf = load_config(write_cfg(tmp_path), environ=env)
    assert conf.solver.max_halvings == 2


def test_env_var_with_a_single_underscore_after_a_section_warns():
    with pytest.warns(UserWarning, match="PULSE_SOLVER__MAX_HALVINGS"):
        assert env_overrides({"PULSE_SOLVER_MAX_HALVINGS": "2"}) == []
    with pytest.warns(UserWarning, match="SIM_TIME__DT"):
        assert env_overrides({"SIM_TIME_DT": '"1 s"'}, prefix="SIM_") == []


def test_keys_are_case_insensitive(tmp_path):
    conf = load_config(write_cfg(tmp_path), sets=["SOLVER.MAX_HALVINGS=1"], environ={})
    assert conf.solver.max_halvings == 1


def test_list_items_can_be_overridden(tmp_path):
    conf = load_config(write_cfg(tmp_path), sets=['load.0.marker="X0"'], environ={})
    assert conf.load[0].marker == "X0"


def test_relative_paths_resolve_against_config_dir(tmp_path):
    csv = write_file(tmp_path / "ta.csv", "time,value\n0,0\n1,5\n")
    cfg = write_cfg(
        tmp_path,
        active={"type": "active_stress"},
        load=[{"target": "activation", "profile": {"type": "table", "file": "ta.csv"}}],
        output={"folder": "out"},
    )
    conf = load_config(cfg, environ={})
    assert conf.load[0].profile.file == csv.resolve()
    assert conf.output.folder == (tmp_path / "out").resolve()
    assert conf.geometry.folder == (tmp_path / "geometry").resolve()


def test_petsc_options_flag_merges(tmp_path):
    conf = load_config(
        write_cfg(tmp_path),
        petsc_options="-ksp_type cg -snes_rtol -1e-8",
        environ={},
    )
    assert conf.solver.petsc_options == {"ksp_type": "cg", "snes_rtol": "-1e-8"}
    assert parse_petsc_options("-snes_monitor") == {"snes_monitor": True}


def test_invalid_config_is_config_error(tmp_path):
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path / "missing.toml", environ={})
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_config(write_cfg(tmp_path), sets=['time.dt="1 m"'], environ={})


def test_dump_round_trips_and_keeps_the_hash(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    out = tmp_path / "resolved.toml"
    # Every rank shares tmp_path: dump on rank 0 only, between barriers, or another rank can
    # read the file while it is being rewritten (empty -> "geometry: Field required").
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        dump_config(conf, out)
    MPI.COMM_WORLD.barrier()
    again = load_config(out, environ={})
    assert physics_hash(again) == physics_hash(conf)


def test_physics_hash_ignores_run_length_and_output(tmp_path):
    base = physics_hash(load_config(write_cfg(tmp_path), environ={}))
    longer = load_config(
        write_cfg(tmp_path, time={"end_time": "0.9 s", "dt": "0.1 s"}, output={"folder": "x"}),
        environ={},
    )
    assert physics_hash(longer) == base
    other = load_config(
        write_cfg(tmp_path, material={"type": "neo_hookean", "mu": "16 kPa"}),
        environ={},
    )
    assert physics_hash(other) != base


def test_physics_hash_uses_effective_dt(tmp_path):
    a = load_config(
        write_cfg(tmp_path, time={"end_time": "1 s", "dt": None, "num_steps": 10}),
        environ={},
    )
    b = load_config(
        write_cfg(tmp_path, time={"end_time": "2 s", "dt": None, "num_steps": 10}),
        environ={},
    )
    c = load_config(write_cfg(tmp_path, time={"end_time": "2 s", "dt": "0.1 s"}), environ={})
    assert physics_hash(a) != physics_hash(b)  # same num_steps, different dt
    assert physics_hash(a) == physics_hash(c)  # same dt, different spelling/run length


def test_physics_hash_uses_csv_contents_not_path(tmp_path):
    for sub in ("a", "b"):
        write_file(tmp_path / sub / "ta.csv", "time,value\n0,0\n1,5\n")
    hashes = []
    for sub in ("a", "b"):
        cfg = write_cfg(
            tmp_path / sub,
            active={"type": "active_stress"},
            load=[{"target": "activation", "profile": {"type": "table", "file": "ta.csv"}}],
        )
        hashes.append(physics_hash(load_config(cfg, environ={})))
    assert hashes[0] == hashes[1]
    write_file(tmp_path / "b" / "ta.csv", "time,value\n0,0\n1,6\n")
    cfg = tmp_path / "b" / "config.toml"
    assert physics_hash(load_config(cfg, environ={})) != hashes[0]


def test_geometry_folder_only_hashed_for_folder_type(tmp_path):
    a = load_config(write_cfg(tmp_path, geometry={"folder": "g1"}), environ={})
    b = load_config(write_cfg(tmp_path, geometry={"folder": "g2"}), environ={})
    assert physics_hash(a) == physics_hash(b)
    data = minimal_config_dict(tmp_path)
    data["geometry"] = {"type": "folder", "folder": "g1"}
    path = tmp_path / "f.toml"
    write_file(path, toml.dumps(data))
    h1 = physics_hash(load_config(path, environ={}))
    data["geometry"]["folder"] = "g2"
    write_file(path, toml.dumps(data))
    assert physics_hash(load_config(path, environ={})) != h1


def test_missing_csv_is_config_error_in_hash(tmp_path):
    cfg = write_cfg(
        tmp_path,
        active={"type": "active_stress"},
        load=[{"target": "activation", "profile": {"type": "table", "file": "nope.csv"}}],
    )
    conf = load_config(cfg, environ={})
    with pytest.raises(ConfigError, match="nope.csv"):
        physics_hash(conf)
    assert isinstance(conf.load[0].profile.file, Path)


def test_physics_hash_ignores_solver_section(tmp_path):
    base = physics_hash(load_config(write_cfg(tmp_path), environ={}))
    for sets, petsc in (
        (["solver.max_halvings=8"], None),
        ([], "-ksp_type cg -pc_type hypre"),
    ):
        conf = load_config(write_cfg(tmp_path), sets=sets, petsc_options=petsc, environ={})
        assert physics_hash(conf) == base
    for sets in (['time.dt="0.05 s"'], ['load.0.profile.to_value="0.5 kPa"']):
        conf = load_config(write_cfg(tmp_path), sets=sets, environ={})
        assert physics_hash(conf) != base


# --- [geometry] type = "file" -----------------------------------------------------------------


def _slab_recipe(folder, dx=0.0005):
    path = folder / "slab.toml"
    path.write_text(
        f'[generator]\ntype = "slab"\nlx = 0.002\nly = 0.001\nlz = 0.0005\ndx = {dx}\nunit = "m"\n',
    )
    return path


def _file_conf(tmp_path, **geometry):
    geometry = {"type": "file", "path": "slab.h5", **geometry}
    return load_config(write_cfg(tmp_path, geometry=geometry), environ={})


def test_paths_resolve_against_the_config(tmp_path):
    (tmp_path / "sub").mkdir(exist_ok=True)
    cfg = write_cfg(
        tmp_path / "sub",
        geometry={"type": "file", "path": "../slab.h5", "recipe": "slab.toml"},
    )
    conf = load_config(cfg, environ={})
    assert conf.geometry.path == (tmp_path / "slab.h5").resolve()
    assert conf.geometry.recipe == (tmp_path / "sub" / "slab.toml").resolve()


def test_physics_hash_of_a_file_follows_its_recipe(tmp_path):
    import cardiac_geometries as cg

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        _slab_recipe(tmp_path)
    comm.barrier()
    conf = _file_conf(tmp_path, recipe="slab.toml")
    first = physics_hash(conf)
    cg.build(conf.geometry.recipe, conf.geometry.path, comm)
    assert physics_hash(conf) == first  # the hash is of the recipe, not of the built file
    comm.barrier()
    if comm.rank == 0:
        conf.geometry.path.unlink()
    comm.barrier()
    cg.build(conf.geometry.recipe, conf.geometry.path, comm)
    assert physics_hash(conf) == first
    comm.barrier()
    if comm.rank == 0:
        _slab_recipe(tmp_path, dx=0.00025)
    comm.barrier()
    assert physics_hash(conf) != first


def test_physics_hash_of_a_file_without_recipe_follows_its_contents(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (tmp_path / "a.h5").write_bytes(b"one")
        (tmp_path / "b.h5").write_bytes(b"one")
        (tmp_path / "c.h5").write_bytes(b"two")
    comm.barrier()
    a = physics_hash(_file_conf(tmp_path, path="a.h5"))
    assert physics_hash(_file_conf(tmp_path, path="b.h5")) == a  # same contents, another path
    assert physics_hash(_file_conf(tmp_path, path="c.h5")) != a


def test_the_unit_of_a_file_is_not_hashed(tmp_path):
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (tmp_path / "a.h5").write_bytes(b"one")
    comm.barrier()
    assert physics_hash(_file_conf(tmp_path, path="a.h5", unit="cm")) == physics_hash(
        _file_conf(tmp_path, path="a.h5"),
    )


def test_physics_hash_of_a_region_without_markers_or_scale_is_unchanged():
    template = Path(__file__).parents[2] / "src/pulse/cli/templates/spatial_material/config.toml"
    assert (
        physics_hash(load_config(template, environ={}))
        == "55dc0c713912e087a8f4163af71e636e8f059f4a45c48c5afd26028db9f6884c"
    )
