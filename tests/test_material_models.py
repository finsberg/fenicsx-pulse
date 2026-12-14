import math

import dolfinx
import pytest
import ufl

import pulse


@pytest.mark.parametrize(
    "params_func, expected_value",
    (
        (pulse.HolzapfelOgden.orthotropic_parameters, 1235.2937267586497),
        (pulse.HolzapfelOgden.partly_orthotropic_parameters, 1435.8702731579442),
        (
            pulse.HolzapfelOgden.transversely_isotropic_parameters,
            53646.81246074524,
        ),
    ),
)
def test_holzapfel_ogden(params_func, expected_value, mesh, u) -> None:
    params = params_func()
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    s0 = dolfinx.fem.Constant(mesh, (0.0, 1.0, 0.0))
    model = pulse.HolzapfelOgden(f0=f0, s0=s0, **params)

    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    # F = I + 0.1 I, C = 1.21 I
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))

    assert math.isclose(value.real, expected_value)


def test_holzapfel_ogden_invalid_range():
    with pytest.raises(pulse.exceptions.InvalidRangeError):
        pulse.HolzapfelOgden(a=-1.0)


@pytest.mark.parametrize(
    "params, attr",
    (
        ({"a_f": 1}, "f0"),
        ({"a_s": 1}, "s0"),
        ({"a_fs": 1}, "f0 and/or s0"),
    ),
)
def test_holzapfel_ogden_raises_MissingModelAttribute(params, attr):
    with pytest.raises(pulse.exceptions.MissingModelAttribute) as e:
        pulse.HolzapfelOgden(**params)
    assert e.value == pulse.exceptions.MissingModelAttribute(
        attr=attr,
        model="HolzapfelOgden",
    )


def test_holzapfel_ogden_neohookean(u):
    model = pulse.HolzapfelOgden(a=1.0)
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, C = 1.21 I, I1= 3*1.21
    # psi = (a / 2) * (I1 - 3) = 0.5 (3 * 1.21 - 3) = 0.315
    # Convert to Pa

    assert math.isclose(value, 315.0)


def test_holzapfel_ogden_pure_fiber(u, mesh):
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    model = pulse.HolzapfelOgden(a_f=1.0, f0=f0)
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, C = 1.21 I, I4f = 1.21
    # psi = (a_f / 2) * (I4 - 1)**2 = 0.5 * 0.21**2
    assert math.isclose(value, 1000 * 0.5 * 0.21**2)


@pytest.mark.parametrize("scale", (1.01, 0.9))
@pytest.mark.parametrize("b_f", (0.0, 2.0))
def test_holzapfel_ogden_sigmoid_switch(u, mesh, scale, b_f):
    """The fibre switch is the sigmoid 1 / (1 + exp(-k (I4 - 1))) of the cardiac elastodynamics
    benchmark, on both sides of I4 = 1, with and without the exponential."""
    k = 10.0
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    model = pulse.HolzapfelOgden(
        a_f=1.0,
        b_f=b_f,
        f0=f0,
        switch_steepness=k,
        use_subplus=False,
    )
    u.interpolate(lambda x: (scale - 1) * x)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    I4 = scale**2
    switch = 1 / (1 + math.exp(-k * (I4 - 1)))
    if b_f > 0:
        expected = 1000 / (2 * b_f) * switch * (math.exp(b_f * (I4 - 1) ** 2) - 1)
    else:
        expected = 1000 / 2 * switch * (I4 - 1) ** 2
    assert math.isclose(value, expected, rel_tol=1e-12)


def test_holzapfel_ogden_sigmoid_switch_refuses_no_switch_and_non_positive_steepness(mesh):
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="use_heaviside"):
        pulse.HolzapfelOgden(a_f=1.0, f0=f0, switch_steepness=100.0, use_heaviside=False)
    with pytest.raises(ValueError, match="switch_steepness"):
        pulse.HolzapfelOgden(a_f=1.0, f0=f0, switch_steepness=0.0)


def _value(expr):
    # Without a degree, UFL's estimate for these exponential forms is huge
    dx = ufl.dx(metadata={"quadrature_degree": 4})
    return dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * dx))


@pytest.mark.parametrize("isochoric_anisotropic", (True, False))
def test_holzapfel_ogden_anisotropic_invariants_on_full_or_isochoric_C(
    u,
    mesh,
    isochoric_anisotropic,
):
    """With isochoric_anisotropic=False only I1 sees the isochoric C, as in the cardiac
    elastodynamics benchmark; I4f and I8fs see the full C."""
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    s0 = dolfinx.fem.Constant(mesh, (0.0, 1.0, 0.0))
    model = pulse.HolzapfelOgden(
        a=1.0,
        a_f=1.0,
        a_fs=1.0,
        f0=f0,
        s0=s0,
        isochoric_anisotropic=isochoric_anisotropic,
    )
    # F = 1.1 I: C = 1.21 I, J = 1.331, and the isochoric C is I
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    value = _value(model.isochoric_strain_energy(C))
    # I1 of the isochoric C is 3; I8fs is 0 for orthogonal f0 and s0
    expected = 0.0 if isochoric_anisotropic else 1000 * 0.5 * 0.21**2
    assert math.isclose(value, expected, abs_tol=1e-9)


@pytest.mark.parametrize("isochoric_anisotropic", (True, False))
def test_holzapfel_ogden_stress_and_energy_use_the_same_split(u, mesh, isochoric_anisotropic):
    """S and P with dev=True, and CardiacModel's energy, all derive from
    isochoric_strain_energy, for a deformation with J != 1 and both fibre terms active."""
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    s0 = dolfinx.fem.Constant(mesh, (0.0, 1.0, 0.0))
    model = pulse.HolzapfelOgden(
        f0=f0,
        s0=s0,
        isochoric_anisotropic=isochoric_anisotropic,
        **pulse.HolzapfelOgden.orthotropic_parameters(),
    )
    u.interpolate(lambda x: (0.15 * x[0] + 0.05 * x[1], 0.02 * x[1], -0.03 * x[2]))
    F = ufl.variable(pulse.kinematics.DeformationGradient(u))
    C = ufl.variable(F.T * F)
    psi = model.isochoric_strain_energy(C)
    S = model.S(C, dev=True)
    assert math.isclose(
        _value(ufl.inner(S, S)),
        _value(ufl.inner(2 * ufl.diff(psi, C), 2 * ufl.diff(psi, C))),
    )
    psi_F = model.isochoric_strain_energy(F.T * F)
    P = model.P(F, dev=True)
    assert math.isclose(
        _value(ufl.inner(P, P)),
        _value(ufl.inner(ufl.diff(psi_F, F), ufl.diff(psi_F, F))),
    )
    comp = pulse.Compressible()
    cardiac = pulse.CardiacModel(
        material=model,
        active=pulse.active_model.Passive(),
        compressibility=comp,
    )
    assert math.isclose(
        _value(cardiac.strain_energy(C)),
        _value(psi + comp.strain_energy(C)),
    )


def test_holzapfel_ogden_default_split_is_the_isochoric_C_everywhere(u, mesh):
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    s0 = dolfinx.fem.Constant(mesh, (0.0, 1.0, 0.0))
    model = pulse.HolzapfelOgden(
        f0=f0,
        s0=s0,
        **pulse.HolzapfelOgden.orthotropic_parameters(),
    )
    u.interpolate(lambda x: (0.15 * x[0] + 0.05 * x[1], 0.02 * x[1], -0.03 * x[2]))
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    assert math.isclose(
        _value(model.isochoric_strain_energy(C)),
        _value(model.strain_energy(pulse.kinematics.Cdev(C))),
    )


def test_holzapfel_ogden_pure_fiber_sheets(u, mesh):
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    model = pulse.HolzapfelOgden(a_fs=1.0, f0=f0, s0=f0)
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, = 1.1 -> I8fs = 1.21
    # psi = (a_f / 2) * I8fs**2 = 0.5 * 1.21**2
    assert math.isclose(value, 1000 * 0.5 * 1.21**2)


def test_neo_hookean(u, mesh):
    model = pulse.NeoHookean(mu=1.0)
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, C = 1.21 I
    # psi = (mu / 2) * (I1 - 3) = 0.5 * (3.63 - 3)
    assert math.isclose(value, 1000 * 0.5 * 0.63)


def test_saint_venant_kirchhoff(u):
    lmbda = 1.0
    mu = 1.0
    model = pulse.SaintVenantKirchhoff(lmbda=lmbda, mu=mu)
    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # gradu = 0.1 I, C = 1.21 I , E = 0.5 * (C - I) = 0.105 I
    # tr(E) = 0.105 * 3 = 0.315, tr(E * E) = 0.105**2 * 3
    # psi = lmbda / 2 * tr(E)**2 + mu * tr(E * E)
    expected = 0.5 * lmbda * 0.315**2 + mu * 3 * (0.105**2)

    assert math.isclose(value, expected)


def test_guccione_isotropic(u):
    C = 10.0
    bf = bt = bfs = 1.0
    model = pulse.Guccione(C=C, bf=bf, bt=bt, bfs=bfs)
    assert model.is_isotropic()

    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, C = 1.21 I, E = 0.5 * (C - I) = 0.105 I
    # E * E = 0.105**2 I, tr(E * E) = 0.105**2 * 3
    # psi = 0.5 * C * (exp(E * E) - 1) = 0.5 * 10.0 * (exp(0.105 ** 2) - 1)
    assert math.isclose(value, 1000 * 0.5 * 10.0 * (math.exp(3 * (0.105**2)) - 1))


def test_guccione_anisotropic(u, mesh):
    f0 = dolfinx.fem.Constant(mesh, (1.0, 0.0, 0.0))
    s0 = dolfinx.fem.Constant(mesh, (0.0, 1.0, 0.0))
    n0 = dolfinx.fem.Constant(mesh, (0.0, 0.0, 1.0))

    C = 10.0
    bf = 1.0
    bt = 2.0
    bfs = 3.0
    model = pulse.Guccione(C=C, bf=bf, bt=bt, bfs=bfs, f0=f0, s0=s0, n0=n0)
    assert not model.is_isotropic()

    u.interpolate(lambda x: x / 10)
    F = pulse.kinematics.DeformationGradient(u)
    C = F.T * F
    psi = model.strain_energy(C)
    value = dolfinx.fem.assemble_scalar(dolfinx.fem.form(psi * ufl.dx))
    # F = I + 0.1 I, C = 1.21 I, E = 0.5 * (C - I) = 0.105 I
    # E11 = E22 = E33 = 0.105, E12 = E13 = E23 = 0
    # Q = bf * E11**2 + bt * (E22**2 + E33**2 + 2 * E23**2) + bfs * (2 * E12**2 + 2 * E13**2)
    # Q = E11**2 (bf + 2 bt)
    Q = (0.105**2) * (1 + 2 * 2)
    assert math.isclose(value, 1000 * 0.5 * 10.0 * (math.exp(Q) - 1))
