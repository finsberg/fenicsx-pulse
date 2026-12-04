"""PrestressProblem: loading the unloaded geometry again gives the loaded one back.

The fibres a prestress is given are those of the loaded geometry, as the fibres of an image
are. With a P1 displacement the forward problem on the unloaded mesh is the inverse problem
pulled back cell by cell: the mesh maps affinely, its quadrature points with it, and so do the
fibres pulled back with the inverse displacement. Loading the unloaded geometry then returns
the loaded geometry to the tolerance of the two Newton solves, under pressure and under volume
control.
"""

import math

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

import cardiac_geometries
import cardiac_geometries.geometry
import pulse

PRESSURE = 2e3  # Pa, 15 mmHg
STEPS = 5
# The round trip is exact but for the two Newton solves: measured 3e-9 of the unloading in the
# node positions and 2e-13 in the pressure. The fibres taken the other way round miss by 14 %
# and 12 %.
RTOL = 1e-6


@pytest.fixture(scope="module")
def ventricle_folder(tmp_path_factory):
    """`test_dynamic_problem.py`'s LV ellipsoid, in metres. Its base is at x = 2.6 cm."""
    comm = MPI.COMM_WORLD
    geodir = comm.bcast(tmp_path_factory.mktemp("lv_prestress"), root=0)
    if not (geodir / "geometry.h5").exists():
        comm.barrier()
        cardiac_geometries.mesh.lv_ellipsoid(
            outdir=geodir,
            r_short_endo=0.025,
            r_short_epi=0.035,
            r_long_endo=0.09,
            r_long_epi=0.097,
            psize_ref=0.05,
            mu_apex_endo=-math.pi,
            mu_base_endo=-math.acos(5 / 17),
            mu_apex_epi=-math.pi,
            mu_base_epi=-math.acos(5 / 20),
            comm=comm,
        )
    return geodir


def _geometry(folder):
    geo = cardiac_geometries.geometry.Geometry.from_file(
        comm=MPI.COMM_WORLD,
        path=folder / "geometry.h5",
    )
    return pulse.HeartGeometry.from_cardiac_geometries(geo)


def _fibres(mesh):
    """Unit fibres turning from longitudinal on the axis to 46 degrees circumferential at the
    epicardium, and unit sheets normal to them; one value per cell."""
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))

    def unit(values):
        return values / np.linalg.norm(values, axis=0)

    f0 = dolfinx.fem.Function(V)
    f0.interpolate(lambda x: unit(np.vstack([np.ones_like(x[0]), -30 * x[2], 30 * x[1]])))
    s0 = dolfinx.fem.Function(V)
    s0.interpolate(lambda x: unit(np.vstack([-30 * x[2], -np.ones_like(x[0]), 0 * x[0]])))
    return f0, s0


def _model(f0, s0):
    """Holzapfel-Ogden with sheets, so both the fibres and the sheets carry stress."""
    return pulse.CardiacModel(
        material=pulse.HolzapfelOgden(
            f0=f0,
            s0=s0,
            **pulse.HolzapfelOgden.orthotropic_parameters(),
        ),
        active=pulse.Passive(),
        compressibility=pulse.Compressible(),
    )


def _bcs(geometry, neumann=()):
    """The base held, springs on the epicardium."""

    def fixed_base(V):
        facets = geometry.facet_tags.find(geometry.markers["BASE"][0])
        dofs = dolfinx.fem.locate_dofs_topological(V, 2, facets)
        return [dolfinx.fem.dirichletbc(dolfinx.fem.Function(V), dofs)]

    spring = pulse.RobinBC(
        value=pulse.Variable(
            dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e5)),
            "Pa / m",
        ),
        marker=geometry.markers["EPI"][0],
    )
    return pulse.BoundaryConditions(robin=(spring,), dirichlet=(fixed_base,), neumann=neumann)


def _pressure(geometry):
    traction = pulse.Variable(
        dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)),
        "Pa",
    )
    return traction, (pulse.NeumannBC(traction=traction, marker=geometry.markers["ENDO"][0]),)


def _volume(geometry, u=None):
    return geometry.mesh.comm.allreduce(geometry.volume("ENDO", u=u), op=MPI.SUM)


def _max(comm, array):
    return comm.allreduce(np.abs(array).max(initial=0.0), op=MPI.MAX)


def _unload(folder):
    """Prestress the loaded ventricle, then move it to the unloaded geometry with the fibres
    pulled back. Returns the geometry, the loaded node coordinates and volume, and the fibres
    and sheets of the unloaded geometry."""
    geometry = _geometry(folder)
    f0, s0 = _fibres(geometry.mesh)
    traction, neumann = _pressure(geometry)
    problem = pulse.unloading.PrestressProblem(
        geometry=geometry,
        model=_model(f0, s0),
        bcs=_bcs(geometry, neumann),
        parameters={"u_space": "P_1"},
        targets=[pulse.unloading.TargetPressure(traction=traction, target=PRESSURE)],
        ramp_steps=STEPS,
    )
    u_pre = problem.unload()

    loaded = geometry.mesh.geometry.x.copy()
    loaded_volume = _volume(geometry)
    # Pulled back with the inverse displacement on the loaded mesh, before it moves
    f0_unloaded = pulse.utils.map_vector_field(f=f0, u=u_pre, normalize=True)
    s0_unloaded = pulse.utils.map_vector_field(f=s0, u=u_pre, normalize=True)
    geometry.deform(u_pre)
    return geometry, loaded, loaded_volume, f0_unloaded, s0_unloaded


def test_loading_the_prestressed_geometry_to_its_pressure_gives_the_loaded_one(
    ventricle_folder,
):
    geometry, loaded, _, f0, s0 = _unload(ventricle_folder)
    mesh = geometry.mesh
    unloaded = mesh.geometry.x.copy()
    traction, neumann = _pressure(geometry)
    problem = pulse.StaticProblem(
        model=_model(f0, s0),
        geometry=geometry,
        bcs=_bcs(geometry, neumann),
        parameters={"u_space": "P_1"},
    )
    for p in np.linspace(0.0, PRESSURE, STEPS + 1)[1:]:
        traction.assign(p)
        assert problem.solve()

    reloaded = unloaded + pulse.geometry.nodal_values(problem.u)
    owned = mesh.geometry.index_map().size_local
    error = _max(mesh.comm, (reloaded - loaded)[:owned])
    unloading = _max(mesh.comm, (unloaded - loaded)[:owned])
    assert unloading > 1e-3  # the prestress moved the wall by millimetres
    assert error < RTOL * unloading


def test_filling_the_prestressed_geometry_to_its_volume_gives_its_pressure(ventricle_folder):
    geometry, _, loaded_volume, f0, s0 = _unload(ventricle_folder)
    mesh = geometry.mesh
    unloaded_volume = _volume(geometry)
    volume = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(unloaded_volume))
    problem = pulse.StaticProblem(
        model=_model(f0, s0),
        geometry=geometry,
        bcs=_bcs(geometry),
        cavities=[pulse.problem.Cavity(marker="ENDO", volume=volume)],
        parameters={"u_space": "P_1"},
    )
    for fraction in np.linspace(0.0, 1.0, STEPS + 1)[1:]:
        volume.value = unloaded_volume + fraction * (loaded_volume - unloaded_volume)
        assert problem.solve()

    pressure = mesh.comm.allgather(problem.cavity_pressures[0].x.array)[0][0]
    assert loaded_volume > 1.1 * unloaded_volume  # the prestress emptied the cavity
    assert pressure == pytest.approx(PRESSURE, rel=RTOL)
