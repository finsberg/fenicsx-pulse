"""Build the mesh, markers and fibres from ``[geometry]``.

Generated cardiac-geometriesx meshes are cached in ``geometry.folder/<hash16>/`` (the same
layout as beat), installed by an atomic rename; nothing else in ``geometry.folder`` is touched.
"""

import gc
import hashlib
import json
import logging
import os
import shutil
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from mpi4py import MPI

import dolfinx
import numpy as np
import numpy.typing as npt

import pulse

from .config import (
    GENERATED_GEOMETRY_TYPES,
    GENERATORS,
    BoxGeometry,
    ConfigError,
    FibersConfig,
    FileGeometry,
    GeometryConfig,
)
from .overrides import file_hash

logger = logging.getLogger(__name__)

META_FILE = "pulse_geometry.json"
# ukb-atlas >= 1.5 names the endocardia LV_ENDO and RV_ENDO. The CLI calls them LV and RV, as for
# the BiV ellipsoid, so that the same configs work for both, and with UKB meshes cached before.
UKB_MARKER_NAMES = {"LV_ENDO": "LV", "RV_ENDO": "RV"}


@dataclass
class CLIGeometry:
    geometry: pulse.HeartGeometry
    f0: Any = None
    s0: Any = None
    n0: Any = None
    cfun: dolfinx.mesh.MeshTags | None = None
    vfun: dolfinx.mesh.MeshTags | None = None
    unit: str | None = None  # the mesh's length unit; unset: the config's `geometry.unit`
    # Which mesh a geometry file holds (see `file_mesh_id`), and the unit the config gave if the
    # file records none: that changes the mesh as much as its coordinates do.
    file_id: str | None = None

    @property
    def mesh(self) -> dolfinx.mesh.Mesh:
        return self.geometry.mesh

    @property
    def markers(self) -> dict[str, tuple[int, int]]:
        return self.geometry.markers


def mesh_unit(conf: Any, geo: CLIGeometry) -> str:
    """The length unit of ``geo``'s mesh: the geometry's own (a file's), else ``[geometry] unit``.

    ``conf`` is the whole :class:`Config`.
    """
    unit = geo.unit or conf.geometry.unit
    if unit is None:
        raise ConfigError(
            "the geometry has no length unit: a geometry file carries its own, so an injected "
            "CLIGeometry must carry its unit (or [geometry] must set one)",
        )
    return unit


def get_marker(geo: CLIGeometry, name: str) -> tuple[int, int]:
    if name not in geo.markers:
        raise ConfigError(f"Marker {name!r} not found in geometry markers {sorted(geo.markers)}")
    return geo.markers[name]


def check_markers(geo: CLIGeometry, names: Iterable[str], what: str) -> None:
    missing = sorted(set(names) - set(geo.markers))
    if missing:
        raise ConfigError(
            f"{what}: marker(s) {missing} not in the geometry; available: {sorted(geo.markers)}",
        )


def _geometry_hash(conf: GeometryConfig) -> str:
    # unit/scale/quadrature_degree don't change the generated mesh files; folder is the cache
    # location itself. fibers stays in: it drives create_fibers. ldrb (added after 0.11) is
    # left out while unset, so that existing caches keep their hash.
    # The slab's unit is written into its file, so it is part of the mesh.
    exclude = {"folder", "scale", "quadrature_degree"}
    if conf.type != "slab":
        exclude.add("unit")
    data = conf.model_dump(mode="json", exclude=exclude)
    if data.get("ldrb", 0) is None:
        data.pop("ldrb")
    blob = json.dumps(data, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def ldrb_fibers(g: Any, angles: Any, fiber_space: str, clipped: bool) -> Any:
    """``g`` (a cardiac_geometries Geometry) with f0/s0/n0 from per-ventricle LDRB angles."""
    import dataclasses

    import ldrb  # type: ignore[import-untyped]

    from cardiac_geometries.mesh import transform_markers

    system = ldrb.dolfinx_ldrb(
        mesh=g.mesh,
        ffun=g.ffun,
        markers=transform_markers(g.markers, clipped=clipped),
        fiber_space=fiber_space,
        **angles.model_dump(),
    )
    return dataclasses.replace(g, f0=system.f0, s0=system.s0, n0=system.n0)


def _needs_regeneration(meta: Path, current_hash: str) -> tuple[bool, str | None]:
    """Whether the cached geometry at ``meta`` is stale.

    Called on rank 0 only, before the result is broadcast to the other ranks: must never raise,
    or the other ranks would deadlock waiting on the broadcast. A missing, unreadable or corrupt
    metadata file (e.g. left behind by a job killed mid-write) just means "regenerate".
    """
    if not meta.is_file():
        return True, None
    try:
        cached_hash = json.loads(meta.read_text()).get("hash")
    except (OSError, ValueError, AttributeError) as e:
        # ValueError also catches json.JSONDecodeError and UnicodeDecodeError.
        return True, f"Ignoring unreadable/corrupt {meta} ({e}); regenerating geometry"
    return cached_hash != current_hash, None


def cache_folder(conf: GeometryConfig) -> Path:
    """The folder a generated geometry is cached in: ``geometry.folder/<hash16>/``.

    Keyed by the geometry hash so that different geometry parameters (e.g. an array-job sweep
    over ``geometry.dx``) never share, overwrite or delete each other's mesh, and so that
    ``geometry.folder`` itself -- possibly the config's own directory -- is never deleted.
    """
    return Path(conf.folder) / _geometry_hash(conf)[:16]


def _install_generated(tmp: Path, target: Path, geometry_type: str, h: str) -> None:
    """Move the freshly generated ``tmp`` folder into place as ``target`` (rank 0 only).

    ``target`` is a hash-keyed subfolder pulse itself owns, so a stale/corrupt one may be
    replaced. If a concurrent job already installed a complete entry for the same hash, it is
    reused and ``tmp`` discarded. The metadata file is written into ``tmp`` *before* the
    (atomic) rename, so ``target`` only ever appears complete.
    """
    (tmp / META_FILE).write_text(json.dumps({"type": geometry_type, "hash": h}, indent=2))
    for _ in range(3):
        if not _needs_regeneration(target / META_FILE, h)[0]:
            shutil.rmtree(tmp, ignore_errors=True)  # another job finished first: reuse its
            return
        if target.exists():
            # Stale or partial entry pulse created: move it aside first (atomic), then delete.
            trash = target.with_name(f".trash-{target.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
            try:
                os.rename(target, trash)
            except FileNotFoundError:
                pass  # another job removed/replaced it meanwhile; re-check
            else:
                shutil.rmtree(trash, ignore_errors=True)
        try:
            os.rename(tmp, target)
            return
        except OSError:
            continue  # another job installed ``target`` in between; re-check
    raise OSError(f"Could not install the generated geometry into {target}")


def ensure_generated(conf: GeometryConfig, comm: MPI.Intracomm) -> Path:
    """Generate a cardiac-geometriesx mesh into :func:`cache_folder` unless it is up to date."""
    import cardiac_geometries as cg

    from .runner import _on_rank0

    h = _geometry_hash(conf)
    target = cache_folder(conf)
    meta = target / META_FILE
    need = True
    if comm.rank == 0:
        need, warning = _needs_regeneration(meta, h)
        if warning:
            logger.warning(warning)
    need = comm.bcast(need, root=0)
    if not need:
        logger.info(f"Reusing cached {conf.type} geometry in {target}")
        return target

    logger.info(f"Generating {conf.type} geometry in {target}")
    name = f".tmp-{target.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}" if comm.rank == 0 else None
    tmp: Path = target.with_name(comm.bcast(name, root=0))
    raw = tmp.with_name(tmp.name + "-raw")
    generator = getattr(cg.mesh, GENERATORS[conf.type])
    kwargs = conf.generator_kwargs()
    kwargs["create_fibers"] = conf.fibers.type == "from_geometry"
    rotate = getattr(conf, "rotate_base_normal", None)
    angles = getattr(conf, "ldrb", None)
    if angles is not None:
        kwargs["create_fibers"] = False  # ldrb_fibers computes them below

    def generate() -> None:
        # Generated in serial on rank 0 (every rank later reads the cached files, redistributed):
        # cardiac-geometriesx's parallel writers have raced (save_geometry once deleted
        # geometry.bp on one rank while another still wrote it) and its mesh rotation is
        # serial-only.
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if rotate is None and angles is None:
                generator(outdir=tmp, comm=MPI.COMM_SELF, **kwargs)
            else:
                g = generator(outdir=raw, comm=MPI.COMM_SELF, **kwargs)
                if rotate is not None:
                    g = g.rotate(target_normal=list(rotate), base_marker="BASE")
                if angles is not None:
                    g = ldrb_fibers(
                        g,
                        angles,
                        fiber_space=getattr(conf, "fiber_space", "P_1"),
                        clipped=bool(getattr(conf, "clipped", False)),
                    )
                tmp.mkdir(parents=True, exist_ok=True)
                g.save(tmp / "geometry.h5")
        except ImportError as e:
            # e.g. BiV/UKB fibres need fenicsx-ldrb, UKB meshes need ukb-atlas.
            raise ConfigError(
                f"Generating a {conf.type!r} geometry needs an optional package: {e}",
            ) from e
        finally:
            shutil.rmtree(raw, ignore_errors=True)
        _install_generated(tmp, target, conf.type, h)

    try:
        _on_rank0(comm, RuntimeError, generate)
    finally:
        if comm.rank == 0:
            shutil.rmtree(tmp, ignore_errors=True)  # gone already unless something failed
    # Rank 0 just allocated (and dropped) far more objects than the others: collect now, on every
    # rank, so the cyclic garbage collector's later runs -- whose __del__s destroy PETSc objects
    # collectively -- don't fire at different points on different ranks and deadlock.
    gc.collect()
    comm.barrier()
    return target


def _axis_fibers(mesh: dolfinx.mesh.Mesh, fibers: FibersConfig) -> tuple[Any, Any, Any]:
    if fibers.type == "none":
        return None, None, None
    if fibers.type != "axis":
        raise ConfigError("geometry.type = 'box' supports fibers.type = 'axis' or 'none'")
    axis = "xyz".index(fibers.direction)
    vectors = []
    for k in range(3):
        vec = np.zeros(3, dtype=dolfinx.default_scalar_type)
        vec[(axis + k) % 3] = 1.0
        vectors.append(dolfinx.fem.Constant(mesh, vec))
    return vectors[0], vectors[1], vectors[2]


def _coord_locator(axis: int, coord: float) -> Any:
    def locator(x: npt.NDArray[np.float64]) -> Any:
        return np.isclose(x[axis], coord)

    return locator


def _box(conf: BoxGeometry, comm: MPI.Intracomm) -> CLIGeometry:
    cell = getattr(dolfinx.mesh.CellType, conf.cell_type)
    lengths = np.array([conf.lx, conf.ly, conf.lz]) * conf.scale
    mesh = dolfinx.mesh.create_box(
        comm,
        [[0.0, 0.0, 0.0], lengths.tolist()],
        [conf.nx, conf.ny, conf.nz],
        cell,
    )
    boundaries: list[pulse.Marker] = []
    for axis, letter in enumerate("XYZ"):
        for side, coord in ((0, 0.0), (1, float(lengths[axis]))):
            boundaries.append(
                pulse.Marker(
                    name=f"{letter}{side}",
                    marker=2 * axis + side + 1,
                    dim=2,
                    locator=_coord_locator(axis, coord),
                ),
            )
    geometry = pulse.HeartGeometry(
        mesh=mesh,
        boundaries=boundaries,
        metadata={"quadrature_degree": conf.quadrature_degree},
    )
    f0, s0, n0 = _axis_fibers(mesh, conf.fibers)
    return CLIGeometry(geometry=geometry, f0=f0, s0=s0, n0=n0, unit=conf.unit)


def _from_folder(folder: Path, conf: GeometryConfig, comm: MPI.Intracomm) -> CLIGeometry:
    import cardiac_geometries as cg

    if not Path(folder).is_dir():
        raise ConfigError(f"Geometry folder {folder} does not exist")
    # geometry.h5, or geometry.bp (cardiac-geometriesx < 0.24 wrote that by default)
    path = cg.geometry.find_geometry_file(folder)
    if path is None:
        raise ConfigError(f"Geometry folder {folder} holds no geometry.h5 or geometry.bp")
    g = cg.geometry.Geometry.from_file(comm=comm, path=path)
    return _geometry_of(g, conf, conf.unit)


def _geometry_of(g: Any, conf: GeometryConfig, unit: str | None) -> CLIGeometry:
    """The :class:`CLIGeometry` of a cardiac-geometriesx ``Geometry`` read from a file."""
    if conf.type in ("ukb", "file"):  # a file may hold a UKB mesh, e.g. built from a recipe
        g.markers = {
            name if (new := UKB_MARKER_NAMES.get(name, name)) in g.markers else new: tag
            for name, tag in g.markers.items()
        }
    if conf.scale != 1.0:
        g.mesh.geometry.x[:] *= conf.scale
    geometry = pulse.HeartGeometry.from_cardiac_geometries(
        g,
        metadata={"quadrature_degree": conf.quadrature_degree},
    )
    f0 = s0 = n0 = None
    if conf.fibers.type == "from_geometry":
        if g.f0 is None:
            raise ConfigError(
                "geometry.fibers.type = 'from_geometry' but the geometry has no fibre field; "
                "use fibers.type = 'none' or a mesh with fibres",
            )
        f0, s0, n0 = g.f0, g.s0, g.n0
    elif conf.fibers.type == "axis":
        f0, s0, n0 = _axis_fibers(g.mesh, conf.fibers)
    return CLIGeometry(
        geometry=geometry,
        f0=f0,
        s0=s0,
        n0=n0,
        cfun=g.cfun,
        vfun=getattr(g, "vfun", None),
        unit=unit,
    )


def _up_to_date(conf: FileGeometry, comm: MPI.Intracomm) -> bool:
    """Whether the file of ``conf`` was built from its recipe as it is now. Collective."""
    from cardiac_geometries import recipe

    assert conf.recipe is not None
    try:
        return recipe.up_to_date(conf.recipe, conf.path, comm)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {conf.recipe}: {e}") from e


def _prepare_file(conf: FileGeometry, comm: MPI.Intracomm, prepare: bool) -> Path:
    """The geometry file of ``conf``, built from its recipe first when that is stale.

    Collective: every rank takes the same branch. Without ``prepare`` nothing is built, and a
    missing or stale file is a :class:`ConfigError` that points at ``pulse geometry``.
    """
    import cardiac_geometries as cg

    path = Path(conf.path)
    if conf.recipe is None:
        if not comm.bcast(path.is_file() if comm.rank == 0 else None, root=0):
            raise ConfigError(
                f"Geometry file {path} does not exist, and [geometry] sets no recipe to build "
                "it from: make the file, or set `recipe` and run `pulse geometry`",
            )
        return path
    if _up_to_date(conf, comm):
        logger.info(f"Reusing {path}, built from {conf.recipe}")
        return path
    if not prepare:
        raise ConfigError(
            f"Geometry file {path} is missing or out of date with its recipe {conf.recipe}"
            "; this command builds nothing: run `pulse geometry` to build it",
        )
    logger.info(f"Building {path} from {conf.recipe}")
    try:
        cg.build(conf.recipe, path, comm)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {conf.recipe}: {e}") from e
    gc.collect()  # see ensure_generated: collective destructors must fire together
    comm.barrier()
    return path


def _mesh_digest(path: Path) -> str:
    """Hash of the nodes, the cells and the functions (fibres) of a geometry file, in its order.

    Not of the whole file: the metadata and the order of the tags do not change what the stored
    values mean. A file laid out in another way than io4dolfinx's h5py backend does is hashed
    whole.
    """
    import h5py

    digest = hashlib.sha256()
    if path.is_dir():  # adios2's .bp
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(file.relative_to(path)).encode())
            digest.update(file.read_bytes())
        return digest.hexdigest()
    if h5py.is_hdf5(path):
        datasets: dict[str, Any] = {}

        def collect(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset) and not name.startswith("tags/"):
                datasets[name] = item

        with h5py.File(path, "r") as f:
            if isinstance(f.get("mesh"), h5py.Group):
                f["mesh"].visititems(collect)
            if any(name.endswith("Topology") for name in datasets):
                for name, item in sorted(datasets.items()):
                    digest.update(f"{name} {item.dtype.str} {item.shape}".encode())
                    digest.update(item[()].tobytes())
                return digest.hexdigest()
    return file_hash(path)


def file_mesh_id(path: Path, comm: MPI.Intracomm) -> str:
    """Identifies the mesh in a geometry file, for what is stored in its numbering.

    results.h5, restart.h5 and a cached prestress hold their values in the order of the file's
    cells. A recipe does not determine that order: it depends on the number of ranks that built
    the file and on the versions of gmsh and cardiac-geometriesx.
    """
    from .runner import _on_rank0

    ids: list[str] = []
    _on_rank0(comm, OSError, lambda: ids.append(_mesh_digest(Path(path))))
    return comm.bcast(ids[0] if comm.rank == 0 else None, root=0)


def _from_file(conf: FileGeometry, comm: MPI.Intracomm, prepare: bool) -> CLIGeometry:
    import cardiac_geometries as cg

    path = _prepare_file(conf, comm, prepare)
    mesh_id = file_mesh_id(path, comm)
    g = cg.geometry.Geometry.from_file(comm=comm, path=path)
    # Another job with the same `path` may have replaced the file since it was prepared. The same
    # mesh again (jobs sharing one recipe) is fine; another one must not pass for this recipe's.
    if file_mesh_id(path, comm) != mesh_id or (conf.recipe and not _up_to_date(conf, comm)):
        raise ConfigError(
            f"Geometry file {path} or its recipe changed while the file was read. Jobs that run "
            "at the same time with different recipes need a geometry.path each",
        )
    unit = g.unit
    assumed_unit = None
    if unit is None:
        if conf.unit is None:
            raise ConfigError(f"Geometry file {path} records no length unit: set geometry.unit")
        unit = assumed_unit = conf.unit
    elif conf.unit is not None and conf.unit != unit:
        warnings.warn(
            f"geometry.unit = {conf.unit!r} differs from the unit {unit!r} that {path} records; "
            f"using {unit!r}",
            UserWarning,
            stacklevel=3,
        )
    geo = _geometry_of(g, conf, unit)
    geo.file_id = mesh_id if assumed_unit is None else f"{mesh_id}:{assumed_unit}"
    return geo


def build_geometry(
    conf: GeometryConfig,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
    *,
    prepare: bool = True,
) -> CLIGeometry:
    """The mesh, markers and fibres of ``[geometry]``.

    ``prepare`` lets a ``type = "file"`` with a recipe build its file when that is missing or
    stale; without it such a file is a :class:`ConfigError` and nothing is built. The other
    types build their own cache regardless, as they always did.
    """
    if conf.type == "box":
        return _box(conf, comm)
    if conf.type == "file":
        return _from_file(conf, comm, prepare)
    if conf.type == "folder":
        return _from_folder(conf.folder, conf, comm)
    if conf.type in GENERATED_GEOMETRY_TYPES:
        return _from_folder(ensure_generated(conf, comm), conf, comm)
    raise ConfigError(f"Unsupported geometry type {conf.type!r}")  # pragma: no cover
