# # Biventricular geometry
#
# This example is very similar to the [LV example](lv_ellipsoid.py), only that we now will use a biventricular geometry, meaning that there are two different pressure boundary conditions, one for the left ventricle and one for the right ventricle. We will also use different parameters for the Bestel pressure model for the left and right ventricle.
#
# ## Background
# This example implements the second benchmark, the biventricular one, of {cite}`arostica2025software` (Section 4 of the paper).
#
# The formulation and numerical methods (generalized $\alpha$-method, viscoelasticity, active stress) are identical to the LV case. The differences are:
#
# - the geometry and the fibers, which the benchmark provides: an idealized biventricular domain and fibers from a rule-based (LDRB) algorithm, at two mesh resolutions (Table 6 of the paper);
# - distinct pressure loads on the LV and RV endocardial surfaces (Table 9);
# - the activation, which starts slightly later and lasts longer ($t_{\mathrm{sys}} = 0.163$ s and $t_{\mathrm{dias}} = 0.5$ s, Table 8);
# - a stiffer spring on the base, $\alpha_{\rm top} = 10^6$ Pa/m (Table 7).
#
# The boundary conditions are otherwise those of the LV benchmark, Eq. (17) of the paper:
#
# $$
# \begin{aligned}
#   \rho \ddot{u} - \nabla\cdot P &= 0, \mbox{ in } \Omega ,\\
#   PN &= p_{\rm lv}JF^{-T}N, \mbox{ on } \Gamma_{\rm endo-lv}, \\
#   PN &= p_{\rm rv}JF^{-T}N, \mbox{ on } \Gamma_{\rm endo-rv}, \\
#   PN\cdot N + \alpha_{\rm epi}u\cdot N + \beta_{\rm epi}\dot{u}\cdot N &= 0, \mbox{ on }  \Gamma_{\rm epi}, \\
#   PN\times N &=0, \mbox{ on }  \Gamma_{\rm epi}, \\
#   PN + \alpha_{\rm top}u + \beta_{\rm top}\dot{u} &= 0, \mbox{ on } \Gamma_{\rm top}.
# \end{aligned}
# $$
#
# The reader is referred to the [LV example](lv_ellipsoid.py) for a detailed description of the mathematical models and equations used.
#
# This demo runs on the coarse mesh by default. Choose the fine one with the environment variable `PULSE_BIV_MESH=fine`, and run in parallel, for example
#
# ```bash
# PULSE_BIV_MESH=fine mpirun -n 14 python3 biventricular.py
# ```
#
# The fine mesh needs a lot of memory: MUMPS's LU factorization of its first Newton step takes about 17 GB in total (on 6 processes, by MUMPS's own estimate). With less memory, MUMPS can keep the factors on disk (out of core), which needs about 7 GB and costs 40 to 45 s per time step on 12 processes. PETSc reads the options from the environment, for example
#
# ```bash
# export MUMPS_OOC_TMPDIR=/path/to/scratch
# export PETSC_OPTIONS="-pulse_problem_mat_mumps_icntl_22 1 -pulse_problem_mat_mumps_icntl_28 2 -pulse_problem_mat_mumps_icntl_29 1"
# PULSE_BIV_MESH=fine mpirun -n 12 python3 biventricular.py
# ```

from pathlib import Path
import logging
import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
import basix
import basix.ufl
import dolfinx
import h5py
import io4dolfinx
from scipy.integrate import solve_ivp
import circulation.bestel
import pulse

# and two modules next to this demo: one to compare with the benchmark's results, and one to record the displacement for a video

import comparison
import media


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pulse")
comm = MPI.COMM_WORLD


# ## Geometry and fibers
#
# The benchmark's mesh and fibers are published in the
# [cardiac-benchmark-toolkit](https://github.com/Reidmen/cardiac_benchmark_toolkit) repository
# (MIT license), as legacy FEniCS HDF5 files. There are two meshes, `"coarse"` (45 304
# tetrahedra) and `"fine"` (121 133 tetrahedra), and we use the fibers given there as quadratic
# functions, which go with a quadratic displacement. We download the files of one mesh, from a
# fixed commit of that repository, unless they are already here.

mesh_name = os.getenv("PULSE_BIV_MESH", "coarse")
assert mesh_name in ("coarse", "fine"), mesh_name
outdir = Path(f"results-biv-{mesh_name}")
outdir.mkdir(parents=True, exist_ok=True)
toolkit = (
    "https://raw.githubusercontent.com/Reidmen/cardiac_benchmark_toolkit/"
    "e8d47553cfc83eb274eba3e177de33148e7f441c/data/"
    f"biv_mesh_and_fibers_{mesh_name}_p2"
)
geodir = Path(f"biv-geometry-{mesh_name}")
files = {
    "mesh": "bi_ventricular.h5",
    "fiber": "fibers/h5_format/bi_ventricular_fiber.h5",
    "sheet": "fibers/h5_format/bi_ventricular_sheet.h5",
}
if comm.rank == 0:
    geodir.mkdir(parents=True, exist_ok=True)
    for name in files.values():
        path = geodir / Path(name).name
        if not path.exists():
            logger.info(f"Downloading {name}")
            urllib.request.urlretrieve(f"{toolkit}/{name}", path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
comm.barrier()

# We read the mesh with `io4dolfinx`, which keeps the original numbering of the cells so that we
# can read the fibers onto it afterwards

mesh = io4dolfinx.read_mesh_from_legacy_h5(geodir / files["mesh"], comm, group="/Mesh/mesh")

# The facet markers are stored for every facet of the mesh, with 0 for the interior ones. We read
# them on one process and let dolfinx distribute them. The benchmark numbers the base 10, the RV
# endocardium 20, the LV endocardium 30 and the epicardium 40.

if comm.rank == 0:
    with h5py.File(geodir / files["mesh"], "r") as f:
        facets = f["MeshFunction/0/mesh/topology"][:].astype(np.int64)
        values = f["MeshFunction/0/values"][:].ravel().astype(np.int32)
    facets, values = facets[values > 0], values[values > 0]
else:
    facets, values = np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int32)
mesh.topology.create_connectivity(2, 3)
entities, entity_values = dolfinx.io.distribute_entity_data(mesh, 2, facets, values)
facet_tags = dolfinx.mesh.meshtags_from_entities(
    mesh, 2, dolfinx.graph.adjacencylist(entities), entity_values.astype(np.int32),
)
markers = {"BASE": (10, 2), "RV": (20, 2), "LV": (30, 2), "EPI": (40, 2)}

# The fibers and sheets are given as quadratic vector functions, unit length at the nodes

V_fiber = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
fiber, sheet = (dolfinx.fem.Function(V_fiber) for _ in range(2))
for function, name in zip((fiber, sheet), ("fiber", "sheet")):
    io4dolfinx.read_function_from_legacy_h5(geodir / Path(files[name]).name, comm, function, group=name)

# We cannot use them as they are. The sign of a fiber direction means nothing ($\mathbf{f}$ and
# $-\mathbf{f}$ give the same stress), and the rule-based algorithm that made them does not keep
# it the same from one node to the next: in about a fifth of the cells of the coarse mesh two
# nodes have opposite fiber vectors. Interpolated between such nodes, the fibers are anything
# from 0.03 to 1.5 long, and a fiber 1.5 long is stretched by 125 % at rest, which the
# exponential fiber term of the Holzapfel-Ogden model turns into a stress of order $10^8$ Pa.
#
# So we evaluate the fibers at the quadrature points ourselves, cell by cell: within each cell
# we first turn every node vector to the same side as the cell's first one, then interpolate,
# normalize, and make the sheet orthogonal to the fiber. Where the nodes of a cell agree in
# sign this is the interpolated field, normalized. The result lives on a quadrature space of
# the same degree as the integrals of the problem.

quadrature_degree = 6


def directions_at_quadrature_points(fiber, sheet, degree):
    V = fiber.function_space
    Q = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.quadrature_element(mesh.basix_cell(), value_shape=(3,), degree=degree),
    )
    points, _ = basix.make_quadrature(mesh.basix_cell(), degree)
    # The quadratic Lagrange basis of dolfinx, tabulated at those points
    element = basix.create_element(
        basix.ElementFamily.P, mesh.basix_cell(), 2, basix.LagrangeVariant.gll_warped,
    )
    phi = element.tabulate(0, points)[0, :, :, 0]  # points x nodes
    cell_nodes = V.dofmap.list
    values = []
    for function in (fiber, sheet):
        nodes = function.x.array.reshape(-1, 3)[cell_nodes]  # cells x nodes x 3
        sign = np.where(np.einsum("cik,ck->ci", nodes, nodes[:, 0]) < 0.0, -1.0, 1.0)
        values.append(np.einsum("qi,cik->cqk", phi, nodes * sign[:, :, None]))
    f, s = values
    f /= np.linalg.norm(f, axis=2, keepdims=True)
    s -= np.einsum("cqk,cqk->cq", s, f)[:, :, None] * f
    s /= np.linalg.norm(s, axis=2, keepdims=True)
    n = np.cross(f, s)
    functions = []
    for array, name in zip((f, s, n), ("f0", "s0", "n0")):
        function = dolfinx.fem.Function(Q, name=name)
        function.x.array[:] = array.reshape(-1)
        functions.append(function)
    return functions


f0, s0, n0 = directions_at_quadrature_points(fiber, sheet, quadrature_degree)

# We create the geometry object and print the volumes of the LV and RV cavities

geometry = pulse.HeartGeometry(
    mesh=mesh, facet_tags=facet_tags, markers=markers, metadata={"quadrature_degree": quadrature_degree},
)
logger.info(
    f"Volumes: LV {geometry.volume('LV') * 1e6:.2f} mL, RV {geometry.volume('RV') * 1e6:.2f} mL",
)

material_params = pulse.HolzapfelOgden.orthotropic_parameters()
material = pulse.HolzapfelOgden(f0=f0, s0=s0, **material_params)  # type: ignore

Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "Pa")
active_model = pulse.ActiveStress(f0, activation=Ta)
comp_model = pulse.compressibility.Compressible2()
viscoeleastic_model = pulse.viscoelasticity.Viscous()
model = pulse.CardiacModel(
    material=material,
    active=active_model,
    compressibility=comp_model,
    viscoelasticity=viscoeleastic_model,
)

# One difference with the LV example is that we now have two different pressure boundary conditions, one for the LV and one for the RV

traction_lv = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "Pa")
neumann_lv = pulse.NeumannBC(traction=traction_lv, marker=geometry.markers["LV"][0])

traction_rv = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "Pa")
neumann_rv = pulse.NeumannBC(traction=traction_rv, marker=geometry.markers["RV"][0])

# Otherwise we have the same Robin boundary conditions as in the LV example: on the epicardium a
# spring and a dashpot along the reference normal $N$, and on the base a spring and a dashpot on
# the whole displacement and velocity, which we get as one along $N$ plus one perpendicular to
# it. The only change is the stiffer spring on the base.

reference = pulse.boundary_conditions.RobinNormal.reference
alpha_epi = pulse.Variable(
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e8)), "Pa / m",
)
robin_epi_u = pulse.RobinBC(value=alpha_epi, marker=geometry.markers["EPI"][0], normal=reference)
beta_epi = pulse.Variable(
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(5e3)), "Pa s/ m",
)
robin_epi_v = pulse.RobinBC(
    value=beta_epi, marker=geometry.markers["EPI"][0], damping=True, normal=reference,
)

alpha_base = pulse.Variable(
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e6)), "Pa / m",
)
beta_base = pulse.Variable(
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(5e3)), "Pa s/ m",
)
robin_base = []
for perpendicular in (False, True):
    robin_base.append(
        pulse.RobinBC(
            value=alpha_base,
            marker=geometry.markers["BASE"][0],
            normal=reference,
            perpendicular=perpendicular,
        ),
    )
    robin_base.append(
        pulse.RobinBC(
            value=beta_base,
            marker=geometry.markers["BASE"][0],
            damping=True,
            normal=reference,
            perpendicular=perpendicular,
        ),
    )

bcs = pulse.BoundaryConditions(
    neumann=(neumann_lv, neumann_rv), robin=(robin_epi_u, robin_epi_v, *robin_base),
)

# As in the LV example the base is free to move, held only by the springs

problem = pulse.problem.DynamicProblem(
    model=model, geometry=geometry, bcs=bcs, parameters={"base_bc": pulse.problem.BaseBC.free},
)


# log.set_log_level(log.LogLevel.INFO)
problem.solve()

# The step from $t_i$ to $t_{i+1}$ solves for the displacement at $t_{i+1}$, so we evaluate the loads at the end of each step, $t_{i+1}$

dt = problem.parameters["dt"].to_base_units()
times = dt * np.arange(1, round(1.0 / dt) + 1)

# We now solve the Bestel pressure model using different parameters for the LV and RV (Table 9 of the paper)

lv_pressure_model = circulation.bestel.BestelPressure(
    parameters=dict(
        t_sys_pre=0.17,
        t_dias_pre=0.484,
        gamma=0.005,
        a_max=5.0,
        a_min=-30.0,
        alpha_pre=5.0,
        alpha_mid=15.0,
        sigma_pre=12000.0,
        sigma_mid=16000.0,
    ),
)
res_lv = solve_ivp(
    lv_pressure_model,
    [0.0, times[-1]],
    [0.0],
    t_eval=times,
    method="Radau",
)
lv_pressure = res_lv.y[0]


rv_pressure_model = circulation.bestel.BestelPressure(
    parameters=dict(
        t_sys_pre=0.17,
        t_dias_pre=0.484,
        gamma=0.005,
        a_max=5.0,
        a_min=-30.0,
        alpha_pre=1.0,
        alpha_mid=10.0,
        sigma_pre=3000.0,
        sigma_mid=4000.0,
    ),
)
res_rv = solve_ivp(
    rv_pressure_model,
    [0.0, times[-1]],
    [0.0],
    t_eval=times,
    method="Radau",
)
rv_pressure = res_rv.y[0]

# and the activation with the benchmark's biventricular parameters (Table 8 of the paper)

activation_model = circulation.bestel.BestelActivation(
    parameters=dict(
        t_sys=0.163,
        t_dias=0.5,
        gamma=0.005,
        a_max=5.0,
        a_min=-30.0,
        sigma_0=1.5e5,
    ),
)
res = solve_ivp(
    activation_model,
    [0.0, times[-1]],
    [0.0],
    t_eval=times,
    method="Radau",
)
# The active tension, in Pa
activation = res.y[0]

# The peaks should be those the paper reports: 16491 Pa (LV), 4171 Pa (RV) and 120776 Pa (activation)

logger.info(
    f"Peak LV pressure {lv_pressure.max():.0f} Pa, RV pressure {rv_pressure.max():.0f} Pa, "
    f"activation {activation.max():.0f} Pa",
)

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 10))
ax[0].plot(times, lv_pressure, label="LV")
ax[0].plot(times, rv_pressure, label="RV")
ax[0].set_title("Pressure")
ax[0].legend()
ax[1].plot(times, activation)
ax[1].set_title("Activation")
fig.savefig(outdir / "pressure_activation.png")


vtx = dolfinx.io.VTXWriter(geometry.mesh.comm, outdir / "displacement.bp", [problem.u], engine="BP4")
vtx.write(0.0)

lv_volume_form = dolfinx.fem.form(
    geometry.volume_form(u=problem.u, marker="LV") * geometry.ds(geometry.markers["LV"][0]),
)
rv_volume_form = dolfinx.fem.form(
    geometry.volume_form(u=problem.u, marker="RV") * geometry.ds(geometry.markers["RV"][0]),
)


def volume(form):
    return comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)


# The benchmark compares the displacement at three points (Section 4.4 of the paper). None of them is a node of the mesh, so we evaluate the displacement there

points = comparison.PointRecorder(problem.u, comparison.POINTS["biv"])

# and every cell every 10 ms, for a video that shows the walls cut along the long axis

frames = media.SurfaceRecorder(problem.u, every=10, volume=True)

lv_volumes = []
rv_volumes = []
for i, (tai, plv, prv, ti) in enumerate(zip(activation, lv_pressure, rv_pressure, times)):
    logger.info(f"Solving for time {ti:.3f}, activation {tai:.1f}, lv pressure {plv:.1f} and rv pressure {prv:.1f}")
    traction_lv.assign(plv)
    traction_rv.assign(prv)
    Ta.assign(tai)
    converged = problem.solve()
    if not converged:
        raise RuntimeError(f"Newton did not converge at t = {ti:.3f} s")
    vtx.write(ti)
    points.record(ti)
    frames.record(ti, i + 1)

    lv_volumes.append(volume(lv_volume_form))
    rv_volumes.append(volume(rv_volume_form))

    if comm.rank == 0:
        fig, ax = plt.subplots(4, 1, figsize=(10, 10))
        ax[0].plot(times[:i + 1], lv_pressure[:i + 1], label="LV")
        ax[0].plot(times[:i + 1], rv_pressure[:i + 1], label="RV")
        ax[0].set_title("Pressure")
        ax[1].plot(times[:i + 1], activation[:i + 1], label="Activation")
        ax[1].set_title("Activation")
        ax[2].plot(times[:i + 1], lv_volumes, label="LV")
        ax[2].plot(times[:i + 1], rv_volumes, label="RV")
        ax[2].set_title("Volume")
        ax[3].plot(lv_volumes, lv_pressure[:i + 1], label="LV")
        ax[3].plot(rv_volumes, rv_pressure[:i + 1], label="RV")

        for a in ax:
            a.legend()
        fig.savefig(outdir / "pressure_volume.png")
        plt.close(fig)

    if os.getenv("CI") and i > 2:
        # Early stopping for CI
        break

# Finally we compare the displacement at the three points with the participants' results: the grey band spans the smallest to the largest value over the codes, the grey line is their median

if comm.rank == 0:
    points.save(outdir / "points.npz")
    comparison.plot_comparison(
        f"biv_{mesh_name}", np.array(points.time), points.displacement(), outdir / "comparison.png",
        title=f"BiV, {mesh_name} mesh",
    )
    for key, value in comparison.compare(f"biv_{mesh_name}", np.array(points.time), points.displacement()).items():
        logger.info(
            f"{key}: at most {value['max_outside_m'] * 1e3:.3f} mm outside the codes' band "
            f"(at most {value['max_band_width_m'] * 1e3:.3f} mm wide)",
        )
frames.save(outdir / "volume.npz")

# ![comparison](../../_static/benchmark_biv_fine.png)
#
# This is the result of a complete run on the fine mesh, against the participants' range. The [overview](README.md) has both meshes, and the videos.
#
# <video width="720" controls loop autoplay muted>
#   <source src="../../_static/benchmark_biv_fine.mp4" type="video/mp4">
#   <p>Video showing the motion of the BiV.</p>
# </video>
#
# ## References
# ```{bibliography}
# :filter: docname in docnames
# ```
