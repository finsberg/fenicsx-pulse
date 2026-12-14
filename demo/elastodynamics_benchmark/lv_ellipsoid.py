# # LV ellipsoid
#
# In this example we will solve a time dependent mechanics problem for the left ventricle ellipsoid geometry: the first benchmark, the monoventricular one, of {cite}`arostica2025software` (Section 3 of the paper).
#
# ## Background
#
# The benchmark provides a verification test for cardiac elastodynamics solvers, incorporating orthotropic passive material properties, time-dependent active stress, viscoelasticity, and dynamic boundary conditions. It comes in six cases, which all share the geometry, fibers and boundary conditions:
#
# | Case | Paper | Pressure | Active stress | Material |
# |---|---|---|---|---|
# | `step0A` | Section 3.3.1 | none | $\sigma_0 = 1.5 \times 10^5$ Pa | Table 2 |
# | `step0B` | Section 3.3.2 | Table 4 | none | Table 2 |
# | `step1` | Section 3.4 | Table 4 | $\sigma_0 = 1.5 \times 10^5$ Pa | Table 2 |
# | `step2A` | Section 3.5, Table 5 | Table 4 | $\sigma_0 = 2 \times 10^5$ Pa | $a, a_f, a_{fs}, a_s$ three times stiffer |
# | `step2B` | Section 3.5, Table 5 | Table 4 | $\sigma_0 = 1 \times 10^5$ Pa | $a, a_f, a_{fs}, a_s$ five times stiffer |
# | `step2C` | Section 3.5, Table 5 | Table 4 | $\sigma_0 = 2 \times 10^5$ Pa | $a, a_f, a_{fs}, a_s$ three times softer |
#
# Step 0 splits the active and the passive response, step 1 is the complete problem, and step 2 was run blinded by the participants. Each participating code reported the displacement at two points, $\mathbf{p}_0 = (0.025, 0.03, 0)$ m and $\mathbf{p}_1 = (0, 0.03, 0)$ m, which we compare with at the end. The [overview](README.md) shows the results of every case.
#
# This demo runs `step1` by default. Choose another case with the environment variable `PULSE_BENCHMARK_CASE`, and the mesh size with `PULSE_BENCHMARK_PSIZE` (in metres, default 0.03). To compare with the participants, run on the benchmark's mesh size in parallel, for example
#
# ```bash
# PULSE_BENCHMARK_CASE=step2A PULSE_BENCHMARK_PSIZE=0.005 mpirun -n 14 python3 lv_ellipsoid.py
# ```
#
# ## Mathematical Formulation
#
# The equations of motion can be expressed using the following notation in the reference configuration
#
# $$
# \begin{aligned}
#   \rho \ddot{u} - \nabla\cdot P &= 0, \mbox{ in } \Omega ,\\
#   PN &= pJF^{-T}N, \mbox{ on } \Gamma_{\rm endo}, \\
#   PN\cdot N + \alpha_{\rm epi}u\cdot N + \beta_{\rm epi}\dot{u}\cdot N &= 0, \mbox{ on }  \Gamma_{\rm epi}, \\
#   PN\times N &=0, \mbox{ on }  \Gamma_{\rm epi}, \\
#   PN + \alpha_{\rm top}u + \beta_{\rm top}\dot{u} &= 0, \mbox{ on } \Gamma_{\rm top}.
# \end{aligned}
# $$ (dyn_bc)
#
# If we introduce the notation $a= \ddot{u}, v=\dot{u}$ for the acceleration and velocity, respectively, a weak form of {eq}`dyn_bc` can be written as
#
# $$
# \begin{aligned}
# \int_{\Omega} \rho a \cdot w \, \mathop{}\!\mathrm{d}{}X+ \int_{\Omega} P:Grad(w) \, \mathop{}\!\mathrm{d}{}X-\int_{\Gamma_{\rm endo}} p I JF^{-T}N \cdot w \, \mathop{}\!\mathrm{d}{}S\\
# +\int_{\Gamma_{\rm epi}} \big(\alpha_{\rm epi} u \cdot N + \beta_{\rm epi} v \cdot N \big) w \cdot N \, \mathop{}\!\mathrm{d}{}S\\
# +\int_{\Gamma_{\rm top}} \alpha_{\rm top} u \cdot w + \beta_{\rm top} v \cdot w \, \mathop{}\!\mathrm{d}{}S= 0 \quad \forall w \in H^1(\Omega).
# \end{aligned}
# $$ (weak1)
#
# In order to integrate {eq}`weak1` in time, we need to express $a$ and $v$ in terms of the displacement $u$. For this we use the Generalized $\alpha$-method
#
# ### The generalized $\alpha$ method
#
# The generalized $\alpha$ or G-$\alpha$ methods introduce additional parameters
# $\alpha_f$ and $\alpha_m$ to approximate $v$ and $a$ by evaluating the terms of the
# weak form at times $t_{i+1}-\Delta t\alpha_m$ and  $t_{i+1}-\Delta t\alpha_f$.
# Specifically, the inertia term is evaluated at $t_{i+1}-\Delta t\alpha_m$, and the
# other terms at $t_{i+1}-\Delta t\alpha_f$. The weak form becomes
#
# $$
# \begin{aligned}
# \int_{\Omega} \rho a_{i+1-\alpha_m} \cdot w \, \mathrm{d}X + \int_{\Omega} P_{i+1-\alpha_f}:Grad(w) \, \mathrm{d}X -\int_{\Gamma_{\rm endo}} p I JF_{i+1-\alpha_f}^{-T}N \cdot w \, dS  \\
# +\int_{\Gamma_{\rm epi}} \big(\alpha_{\rm epi} u_{i+1-\alpha_f} \cdot N + \beta_{\rm epi} v_{i+1-\alpha_f} \cdot N \big) w \cdot N \, dS  \\
# +\int_{\Gamma_{\rm top}} \alpha_{\rm top} u_{i+1-\alpha_f} \cdot w + \beta_{\rm top} v_{i+1-\alpha_f} \cdot w \, dS = 0 \quad \forall w \in H^1(\Omega),
# \end{aligned}
# $$ (weak3)
#
# with
#
# $$
# \begin{aligned}
#   u_{i+1-\alpha_f} &= (1-\alpha_f)u_{i+1}+\alpha_f u_i, \\
#   v_{i+1-\alpha_f} &= (1-\alpha_f)v_{i+1}+\alpha_f v_i, \\
#   a_{i+1-\alpha_m} &= (1-\alpha_m)a_{i+1}+\alpha_m a_i,
# \end{aligned}
# $$
#
# $v_{i+1},a_{i+1}$ given by
#
# $$
# v_{i+1} = v_i + (1-\gamma) \Delta t ~ a_i + \gamma \Delta t ~ a_{i+1}
# $$ (N_v)
#
# $$
# a_{i+1} = \frac{u_{i+1} - (u_i + \Delta t ~ v_i + (0.5 - \beta) \Delta t^2 ~ a_i)}{\beta \Delta t^2}
# $$ (N_a)
#
# and
#
# $$
# \begin{aligned}
# F_{i+1-\alpha_f} &= I + \nabla u_{i+1-\alpha_f}, \\
# P_{i+1-\alpha_f} &= P(u_{i+1-\alpha_f}, v_{i+1-\alpha_f}).
# \end{aligned}
# $$
#
# Different choices of the four parameters $\alpha_m, \alpha_f, \beta, \gamma$ yield
# methods with different accuracy and stability properties. Tables 1--3 in {cite}`erlicher2002analysis`
# provides an overview of parameter choices for methods in the literature,
# as well as conditions for stability and convergence. We have used the choice $\alpha_m =0.2, \alpha_f=0.4$, and
#
# $$
# \begin{aligned}
#   \gamma &= 1/2 + \alpha_f-\alpha_m ,\\
#   \beta &= \frac{(\gamma + 1/2)^2}{4} .
# \end{aligned}
# $$
#
# For this choice the solver converges through the time interval of interest, and the convergence is second order.
#
# ### Pressure and activation model
#
# We will use a pressure and activation model from {cite}`bestel2001biomechanical` to drive the simulation. We consider a time-dependent pressure derived from the Bestel model. The solution $p = p(t)$  is characterized as solution to the evolution equation
#
# $$
#         \dot{p}(t) = -|b(t)|p(t) + \sigma_{\mathrm{mid}}|b(t)|_+
#         + \sigma_{\mathrm{pre}}|g_{\mathrm{pre}}(t)|
# $$
#
# with $b(\cdot)$ being the activation function described below:
#
# $$
# \begin{aligned}
#         b(t) &= a_{\mathrm{pre}}(t) + \alpha_{\mathrm{pre}}g_{\mathrm{pre}}(t)
#         + \alpha_{\mathrm{mid}} \\
#         a_{\mathrm{pre}}(t) &:= \alpha_{\mathrm{max}} \cdot f_{\mathrm{pre}}(t)
#         + \alpha_{\mathrm{min}} \cdot (1 - f_{\mathrm{pre}}(t)) \\
#         f_{\mathrm{pre}}(t) &= S^+(t - t_{\mathrm{sys}-\mathrm{pre}}) \cdot
#          S^-(t - t_{\mathrm{dias} - \mathrm{pre}}) \\
#         g_{\mathrm{pre}}(t) &= S^-(t - t_{\mathrm{dias} - \mathrm{pre}})
# \end{aligned}
# $$
# with $S^{\pm}$ given by
#
# $$
# S^{\pm}(\Delta t) = \frac{1}{2}(1 \pm \mathrm{tanh}(\frac{\Delta t}{\gamma}))
# $$
#
# Similarly, the active stress is characterized through a time-dependent stress function $\tau$ solution to the evolution equation
#
# $$
#         \dot{\tau}(t) = -|a(t)|\tau(t) + \sigma_0|a(t)|_+
# $$
#
# with $a(\cdot)$ being the activation function and $\sigma_0$ the contractility, where each remaining term is described below:
#
# $$
# \begin{aligned}
#         |a(t)|_+ &= \mathrm{max}\{a(t), 0\} \\
#         a(t) &:= \alpha_{\mathrm{max}} \cdot f(t)
#         + \alpha_{\mathrm{min}} \cdot (1 - f(t)) \\
#         f(t) &= S^+(t - t_{\mathrm{sys}}) \cdot S^-(t - t_{\mathrm{dias}}) \\
#         S^{\pm}(\Delta t) &= \frac{1}{2}(1 \pm \mathrm{tanh}(\frac{\Delta t}{\gamma}))
# \end{aligned}
# $$
#
# ### Constitutive model
#
# We will use a nearly incompressible, orthotropic and viscoelastic version of the Holzapfel Ogden model. The material parameters are taken from {cite}`holzapfel2009constitutive`. The anisotropic material strain energy function is given by
#
# $$
# \Psi_{\text{aniso}} = \frac{a}{2 b} \left( e^{ b (I_1 - 3)}  -1 \right)
#         + \frac{a_f}{2 b_f} \mathcal{H}(I_{4\mathbf{f}_0} - 1)
#         \left( e^{ b_f (I_{4\mathbf{f}_0} - 1)_+^2} -1 \right)
#         + \frac{a_s}{2 b_s} \mathcal{H}(I_{4\mathbf{s}_0} - 1)
#         \left( e^{ b_s (I_{4\mathbf{s}_0} - 1)_+^2} -1 \right)
#         + \frac{a_{fs}}{2 b_{fs}} \left( e^{ b_{fs}
#         I_{8 \mathbf{f}_0 \mathbf{s}_0}^2} -1 \right)
# $$
#
# The viscoelastic energy is given by
#
# $$
# \Psi_{\text{visco}} = \frac{\eta}{2} \mathrm{tr} ( \dot{\mathbf{E}}^2 )
# $$
#
# where $\dot{\mathbf{E}}$ is the temporal derivative of the Green-Lagrange strain tensor and $\eta$ is the viscosity parameter. Here the temporal derivative is computed by first computing the temporal deformation gradient
#
# $$
# \dot{\mathbf{F}} = \dot{\mathbf{I} + \nabla \mathbf{u}} = \nabla \dot{\mathbf{u}} = \nabla \mathbf{v}
# $$
#
# and then
#
# $$
# \mathbf{l} = \dot{\mathbf{F}} \mathbf{F}^{-1} \\
# \mathbf{d} = \frac{1}{2} ( \mathbf{l} + \mathbf{l}^T ) \\
# \dot{\mathbf{E}} = \mathbf{F}^T \mathbf{d} \mathbf{F}
# $$
#
# see {cite}`holzapfel2002nonlinear` Equation 2.139 and 2.163 for more details.
#
# For compressibility we use the following strain energy function
#
# $$
# \Psi_{\text{comp}} = \frac{\kappa}{4} \left( J^2 - 1 - 2 \mathrm{ln}(J) \right)
# $$
#
# where $J$ is the determinant of the deformation gradient.
#
# To solve the problem we first import the necessary packages
#

from pathlib import Path
import logging
import math
import os
from mpi4py import MPI
import dolfinx
from dolfinx import log
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import circulation.bestel
import cardiac_geometries
import cardiac_geometries.geometry
import pulse

# and two modules next to this demo: one to compare with the benchmark's results, and one to record the surface for a video

import comparison
import media

# Next we set up the logging and the MPI communicator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pulse")
comm = MPI.COMM_WORLD

# and create an output directory

case = os.getenv("PULSE_BENCHMARK_CASE", "step1")
psize = float(os.getenv("PULSE_BENCHMARK_PSIZE", "0.03"))
outdir = Path(f"results-lv-{case}")
outdir.mkdir(parents=True, exist_ok=True)

# Each case is a choice of pressure, active stress and material (see the table above). The step-2 cases change the four stiffnesses $a, a_f, a_{fs}, a_s$ (Table 5 of the paper, in Pa) and the contractility $\sigma_0$

cases = {
    "step0A": {"pressure": False, "activation": True, "sigma_0": 1.5e5, "stiffness": None},
    "step0B": {"pressure": True, "activation": False, "sigma_0": 1.5e5, "stiffness": None},
    "step1": {"pressure": True, "activation": True, "sigma_0": 1.5e5, "stiffness": None},
    "step2A": {
        "pressure": True, "activation": True, "sigma_0": 2e5,
        "stiffness": {"a": 177.0, "a_f": 55416.0, "a_fs": 648.0, "a_s": 7443.0},
    },
    "step2B": {
        "pressure": True, "activation": True, "sigma_0": 1e5,
        "stiffness": {"a": 295.0, "a_f": 92360.0, "a_fs": 1080.0, "a_s": 12405.0},
    },
    "step2C": {
        "pressure": True, "activation": True, "sigma_0": 2e5,
        "stiffness": {"a": 19.0, "a_f": 6157.0, "a_fs": 72.0, "a_s": 827.0},
    },
}
assert case in cases, f"PULSE_BENCHMARK_CASE must be one of {list(cases)}, not {case!r}"
setup = cases[case]
logger.info(f"Benchmark case {case}, mesh size {psize} m")

# Next we create the geometry, which is an ellipsoid with a fiber field varying from -60 degrees on the endocardium to 60 degrees on the epicardium, as in the benchmark, and interpolated into a Quadrature_6 function space.
#
# ```{note}
# To keep the demo quick it uses a coarse mesh by default (`psize_ref=0.03`). The benchmark's mesh has a size of 0.005 m, and on this problem the displacements are far from mesh converged at 0.03 m: in step 1, at 0.4 s, the $x$-displacement of $\mathbf{p}_0$ is about -23 mm at 0.03 m, -27 mm at 0.02 m, -30 mm at 0.01 m and -35 mm at 0.005 m, against the participants' range of -35.5 to -33.9 mm.
# ```

geodir = Path(f"lv-geometry-psize{psize:g}")
if not (geodir / "geometry.h5").exists():
    comm.barrier()
    cardiac_geometries.mesh.lv_ellipsoid(
        outdir=geodir,
        create_fibers=True,
        fiber_space="Quadrature_6",
        r_short_endo=0.025,
        r_short_epi=0.035,
        r_long_endo=0.09,
        r_long_epi=0.097,
        psize_ref=psize,
        mu_apex_endo=-math.pi,
        mu_base_endo=-math.acos(5 / 17),
        mu_apex_epi=-math.pi,
        mu_base_epi=-math.acos(5 / 20),
        comm=comm,
        fiber_angle_epi=60,
        fiber_angle_endo=-60,
    )

# We load the geometry and convert it to the format used by `fenicsx-pulse`.

geo = cardiac_geometries.geometry.Geometry.from_file(
    comm=comm,
    path=geodir / "geometry.h5",
)
geometry = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 6})

# Next we create the material object using the class {py:class}`Holzapfel Ogden model <pulse.material_models.holzapfelogden.HolzapfelOgden>`

material_params = pulse.HolzapfelOgden.orthotropic_parameters()
if setup["stiffness"] is not None:
    for name, value in setup["stiffness"].items():
        material_params[name] = pulse.Variable(value, "Pa")
material = pulse.HolzapfelOgden(f0=geo.f0, s0=geo.s0, **material_params)  # type: ignore
print(material)

# We set up the active stress model

Ta = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "Pa")
active_model = pulse.ActiveStress(geo.f0, activation=Ta)
print(active_model)

# and define the compressibility

comp_model = pulse.compressibility.Compressible2()
print(comp_model)

# and viscoelasticity model

viscoelastic_model = pulse.viscoelasticity.Viscous()
print(viscoelastic_model)

# Finally we assembles the `CardiacModel`

model = pulse.CardiacModel(
    material=material,
    active=active_model,
    compressibility=comp_model,
    viscoelasticity=viscoelastic_model,
)

# Next we define the boundary conditions. First we define a traction on the endocardium

traction = pulse.Variable(dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(0.0)), "Pa")
neumann = pulse.NeumannBC(traction=traction, marker=geometry.markers["ENDO"][0])

# and Robin boundary conditions on the epicardium and base. As in {eq}`dyn_bc`, the
# epicardial spring and dashpot act along the reference normal $N$ only, while those on the
# base act on the whole displacement and velocity. We get the latter by adding a spring along
# $N$ and one perpendicular to it, since $\alpha u = \alpha (N \otimes N) u + \alpha (I - N \otimes N) u$.
#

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
    dolfinx.fem.Constant(geometry.mesh, dolfinx.default_scalar_type(1e5)), "Pa / m",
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

# We assemble the boundary conditions
#

bcs = pulse.BoundaryConditions(robin=(robin_epi_u, robin_epi_v, *robin_base), neumann=(neumann,))

# Finally we create a `DynamicProblem`

problem = pulse.problem.DynamicProblem(model=model, geometry=geometry, bcs=bcs, parameters={"base_bc": pulse.problem.BaseBC.free})

# Note that we also specify that the base is free to move, meaning that there will be no Dirichlet boundary conditions on the base. Now we can do an initial solve of the problem

# log.set_log_level(log.LogLevel.INFO)
problem.solve()

# The next step is to get the activation and pressure as a function of time. For this we use the time step from the problem parameters. The step from $t_i$ to $t_{i+1}$ solves for the displacement at $t_{i+1}$, so we evaluate the loads at the end of each step, $t_{i+1}$

dt = problem.parameters["dt"].to_base_units()
times = dt * np.arange(1, round(1.0 / dt) + 1)

# We solve the Bestel model for the pressure and activation which is already implemented in the [`circulation` package](https://computationalphysiology.github.io/circulation/examples/bestel.html)

pressure_model = circulation.bestel.BestelPressure()
res = solve_ivp(
    pressure_model,
    [0.0, times[-1]],
    [0.0],
    t_eval=times,
    method="Radau",
)
# The pressure, in Pa
pressure = res.y[0]

activation_model = circulation.bestel.BestelActivation(
    parameters={**circulation.bestel.BestelActivation.default_parameters(), "sigma_0": setup["sigma_0"]},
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

# Step 0 drops one of the two loads

if not setup["pressure"]:
    pressure[:] = 0.0
if not setup["activation"]:
    activation[:] = 0.0

# Let us also plot the profiles of the pressure and activation

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 10))
ax[0].plot(times, pressure)
ax[0].set_title("Pressure")
ax[1].plot(times, activation)
ax[1].set_title("Activation")
fig.savefig(outdir / "pressure_activation.png")

# New let us write the displacement to a file using the `VTXWriter` from dolfinx
#

vtx = dolfinx.io.VTXWriter(geometry.mesh.comm, outdir / "displacement.bp", [problem.u], engine="BP4")
vtx.write(0.0)

# We can also calculate the volume of the left ventricle at each time step, so let us first define the volume form
#

volume_form = dolfinx.fem.form(
    geometry.volume_form(u=problem.u, marker="ENDO") * geometry.ds(geometry.markers["ENDO"][0]),
)
initial_volume = geo.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(volume_form))
logger.info(f"Initial volume: {initial_volume}")

# We record the displacement at the benchmark's points every step, and the surface every 10 ms for a video

points = comparison.PointRecorder(problem.u, comparison.POINTS["lv"])
surface = media.SurfaceRecorder(problem.u, every=10)

# and then loop over the time steps and solve the problem for each time step

volumes = []
for i, (tai, pi, ti) in enumerate(zip(activation, pressure, times)):
    logger.info(f"Solving for time {ti}, activation {tai}, pressure {pi}")
    traction.assign(pi)
    Ta.assign(tai)
    converged = problem.solve()
    if not converged:
        raise RuntimeError(f"Newton did not converge at t = {ti:.3f} s")
    vtx.write(ti)
    points.record(ti)
    surface.record(ti, i + 1)

    volumes.append(geo.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(volume_form)))

    if geo.mesh.comm.rank == 0:
        # Plot data as we go
        fig, ax = plt.subplots(4, 1, figsize=(10, 10))
        ax[0].plot(times[:i + 1], pressure[:i + 1])
        ax[0].set_title("Pressure")
        ax[1].plot(times[:i + 1], activation[:i + 1])
        ax[1].set_title("Activation")
        ax[2].plot(times[:i + 1], volumes)
        ax[2].set_title("Volume")
        ax[3].plot(volumes, pressure[:i + 1])
        fig.savefig(outdir / "pressure_volume.png")
        plt.close(fig)

    if os.getenv("CI"):
        # A whole beat takes hours on the benchmark's meshes, so the documentation build stops
        # after the first step
        break


# Finally we compare the displacement at the two points with the participants' results: the grey band spans the smallest to the largest value over the codes, the grey line is their median

if comm.rank == 0:
    points.save(outdir / "points.npz")
    comparison.plot_comparison(
        f"lv_{case}", np.array(points.time), points.displacement(), outdir / "comparison.png",
        title=f"LV, {case}, mesh size {psize:g} m",
    )
    for key, value in comparison.compare(f"lv_{case}", np.array(points.time), points.displacement()).items():
        logger.info(
            f"{key}: at most {value['max_outside_m'] * 1e3:.3f} mm outside the codes' band "
            f"(at most {value['max_band_width_m'] * 1e3:.3f} mm wide)",
        )
surface.save(outdir / "surface.npz")

# ![comparison](../../_static/benchmark_lv_step1.png)
#
# This is the result of a complete run of step 1 on the benchmark's mesh (0.005 m), against the participants' range. The [overview](README.md) has every case, and the videos.
#
# <video controls loop autoplay muted>
#   <source src="../../_static/benchmark_lv_step1.mp4" type="video/mp4">
#   <p>Video showing the motion of the LV in step 1.</p>
# </video>
#
# ## References
# ```{bibliography}
# :filter: docname in docnames
# ```
