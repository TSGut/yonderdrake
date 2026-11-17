"""Firedrake tests for the Caputo-Wismer acoustic application."""

from __future__ import annotations

from math import pi

import mpmath as mp
import numpy as np
import pytest
from scipy.linalg import eigh

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    AlikhanovL21Sigma,
    BirkSong,
    Cayley,
    Diethelm2008,
    Diethelm2022,
    FastObliviousCQ,
    FullHistory,
    Jacobi,
    LubichCQ,
    SineDiffusive,
    SumOfExponentials,
    YuanAgrawal,
)
from yonderdrake.applications import (  # noqa: E402
    CaputoWismerArraySource,
    CaputoWismerImpedanceBoundary,
    CaputoWismerInverseProblem,
    CaputoWismerMaterial,
    CaputoWismerModel,
    CaputoWismerPML,
    CaputoWismerSource,
    CaputoWismerStepper,
    ReconstructionConvergenceWarning,
    SensorArray,
    reconstruct_initial_pressure,
    time_reverse_sensor_data,
)


def _material(
    *,
    indicator: object | None = None,
    density: object = 1.0,
    wave_speed: object = 1.0,
    damping: object = 0.01,
    alpha: float = 0.5,
) -> CaputoWismerMaterial:
    return CaputoWismerMaterial(
        indicator=fd.Constant(1.0) if indicator is None else indicator,
        density=density,
        wave_speed=wave_speed,
        damping=damping,
        alpha=alpha,
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_sensor_sampling_and_lifting_are_adjoint(dimension: int) -> None:
    mesh = fd.UnitSquareMesh(3, 3) if dimension == 2 else fd.UnitCubeMesh(2, 2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    coordinates = fd.SpatialCoordinate(mesh)
    field = fd.Function(space).interpolate(sum(coordinates) + 0.25)
    sensors = (
        SensorArray.ring(space, 2, 0.2, width=0.2, center=(0.5, 0.5))
        if dimension == 2
        else SensorArray.sphere(
            space,
            2,
            0.2,
            width=0.2,
            center=(0.5, 0.5, 0.5),
        )
    )
    coefficients = np.asarray((0.7, -1.2))
    observed = float(np.dot(sensors.sample(field), coefficients))
    backprojected = sensors.adjoint_field(coefficients)
    expected = float(fd.assemble(field * backprojected * fd.dx))
    assert observed == pytest.approx(expected, rel=2.0e-13, abs=2.0e-13)


def test_sensor_array_rejects_incompatible_spaces_and_unresolved_sensors() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    scalar = fd.FunctionSpace(mesh, "CG", 1)
    vector = fd.VectorFunctionSpace(mesh, "CG", 1)
    discontinuous = fd.FunctionSpace(mesh, "DG", 0)
    with pytest.raises(NotImplementedError, match="continuous Lagrange"):
        SensorArray(discontinuous, ((0.5, 0.5),), width=0.2)
    with pytest.raises(NotImplementedError, match="scalar"):
        SensorArray(vector, ((0.5, 0.5),), width=0.2)
    for locations in ((), ((0.5,),), ((np.nan, 0.5),)):
        with pytest.raises(ValueError, match="locations"):
            SensorArray(scalar, locations, width=0.2)
    with pytest.raises(TypeError, match="real scalar"):
        SensorArray(scalar, ((0.5, 0.5),), width=object())
    with pytest.raises(ValueError, match="positive"):
        SensorArray(scalar, ((0.5, 0.5),), width=0.0)
    with pytest.raises(ValueError, match="no resolvable support"):
        SensorArray(scalar, ((1.0e6, 1.0e6),), width=1.0e-3)


def test_sensor_array_validates_sampling_and_adjoint_buffers() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    other = fd.FunctionSpace(mesh, "CG", 2)
    sensors = SensorArray(space, ((0.4, 0.5), (0.6, 0.5)), width=0.2)
    with pytest.raises(ValueError, match="sensor function space"):
        sensors.sample(fd.Function(other))
    for values, error in (
        ((1.0,), "shape"),
        ((1.0, np.nan), "finite"),
    ):
        with pytest.raises(ValueError, match=error):
            sensors.adjoint_field(values)
        with pytest.raises(ValueError, match=error):
            sensors.adjoint_covector(values)
    with pytest.raises(ValueError, match="sensor function space"):
        sensors.adjoint_field((1.0, -1.0), out=fd.Function(other))
    with pytest.raises(ValueError, match="dual sensor space"):
        sensors.adjoint_covector(
            (1.0, -1.0),
            out=fd.Cofunction(other.dual()),
        )
    field_out = fd.Function(space)
    covector_out = fd.Cofunction(space.dual())
    assert sensors.adjoint_field((1.0, -1.0), out=field_out) is field_out
    assert sensors.adjoint_covector((1.0, -1.0), out=covector_out) is covector_out
    # Without ``out``, each call returns a field of its own.
    first = sensors.adjoint_field((1.0, -1.0))
    values = first.dat.data_ro.copy()
    second = sensors.adjoint_field((0.5, 2.0))
    assert second is not first
    assert np.linalg.norm(second.dat.data_ro - values) > 0.0
    np.testing.assert_array_equal(first.dat.data_ro, values)


def test_caputo_wismer_stepper_advances_conservative_density_model() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, _ = fd.SpatialCoordinate(mesh)
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    right = 1.0 - left
    # A constant field at rest is an exact solution whatever the density
    # jump, the two fractional terms and the impedance boundary (which acts
    # on the velocity), so any coefficient leaking into a zeroth-order term
    # would move it.
    field = fd.Function(space).assign(0.7)
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(0.02),
        materials=(
            _material(indicator=left, density=1.0, alpha=0.3),
            _material(
                indicator=right,
                density=1.4,
                wave_speed=1.2,
                damping=0.02,
                alpha=0.6,
            ),
        ),
        num_modes=4,
        boundaries=(CaputoWismerImpedanceBoundary(coefficient=1.0),),
        solver_parameters={
            "snes_type": "ksponly",
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    )
    for _ in range(3):
        stepper.advance()
        stepper.t.assign(stepper.t + 0.02)
    np.testing.assert_allclose(field.dat.data_ro, 0.7, rtol=0.0, atol=1.0e-10)
    assert stepper.solver_stats()["num_fractional_terms"] == 2
    bump = fd.Function(space).interpolate(x * (1.0 - x))
    stepper.reset(bump, t0=0.0)
    np.testing.assert_allclose(field.dat.data_ro, bump.dat.data_ro)
    assert float(stepper.t) == 0.0


def test_caputo_wismer_stepper_holds_a_constant_under_an_inhomogeneous_bc() -> None:
    # A constant field with a matching Dirichlet value, no sources and no
    # damping is an exact solution. The starting acceleration solve must use
    # homogenised conditions: with the raw value it starts dt^2 g / 2 off on
    # the boundary and the field drifts.
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    field = fd.Function(space).assign(1.0)
    dt = 0.05
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(dt),
        materials=(_material(damping=0.0, wave_speed=1.0),),
        num_modes=2,
        bcs=fd.DirichletBC(space, 1.0, "on_boundary"),
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    np.testing.assert_allclose(stepper.older.dat.data_ro, 1.0, rtol=0.0, atol=1e-12)
    for _ in range(5):
        stepper.advance()
        stepper.t.assign(stepper.t + dt)
    np.testing.assert_allclose(field.dat.data_ro, 1.0, rtol=0.0, atol=1e-10)
    stepper.reset(field)
    np.testing.assert_allclose(stepper.older.dat.data_ro, 1.0, rtol=0.0, atol=1e-12)


def test_caputo_wismer_stepper_accepts_plain_zero_coefficients() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, _ = fd.SpatialCoordinate(mesh)
    solver_parameters = {
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    fields = []
    for zero in (0.0, fd.Constant(0.0)):
        field = fd.Function(space).interpolate(x * (1.0 - x))
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(0.02),
            materials=(_material(damping=zero),),
            num_modes=2,
            boundaries=(CaputoWismerImpedanceBoundary(coefficient=zero),),
            solver_parameters=solver_parameters,
        )
        stepper.advance()
        assert np.all(np.isfinite(field.dat.data_ro))
        fields.append(field.dat.data_ro.copy())
    np.testing.assert_allclose(fields[0], fields[1], rtol=0.0, atol=1e-14)


def test_caputo_wismer_enforces_sum_of_exponentials_interval() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    material = (_material(),)
    with pytest.raises(ValueError, match="below.*min_step"):
        CaputoWismerModel(
            space,
            materials=material,
            dt=0.025,
            num_steps=2,
            representation=SumOfExponentials(
                target_error=0.1,
                t_final=0.1,
                min_step=0.05,
            ),
        )
    with pytest.raises(ValueError, match="exceeds.*t_final"):
        CaputoWismerModel(
            space,
            materials=material,
            dt=0.05,
            num_steps=2,
            representation=SumOfExponentials(
                target_error=0.1,
                t_final=0.075,
                min_step=0.05,
            ),
        )


def test_caputo_wismer_rejects_sine_diffusive_representation() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    material = (_material(),)
    with pytest.raises(NotImplementedError, match="time steppers only"):
        CaputoWismerModel(
            space,
            materials=material,
            dt=0.05,
            num_steps=2,
            representation=SineDiffusive(4),
        )
    field = fd.Function(space)
    with pytest.raises(NotImplementedError, match="time steppers only"):
        CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(0.05),
            materials=material,
            representation=SineDiffusive(4),
        )
    # L2-1-sigma evaluates the whole residual at t + sigma dt, which is not
    # the time level of the three-level wave update.
    with pytest.raises(NotImplementedError, match="time steppers only"):
        CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(0.05),
            materials=material,
            representation=AlikhanovL21Sigma(),
        )


@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(FullHistory(), id="full-history"),
        pytest.param(LubichCQ(), id="lubich-cq"),
        pytest.param(FastObliviousCQ(), id="fast-cq"),
        pytest.param(AlikhanovL21Sigma(), id="alikhanov"),
    ],
)
def test_caputo_wismer_model_rejects_direct_methods(representation) -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    with pytest.raises(NotImplementedError, match="time steppers only") as raised:
        CaputoWismerModel(
            space,
            materials=(_material(),),
            dt=0.05,
            num_steps=2,
            representation=representation,
        )
    assert str(raised.value).startswith(type(representation).__name__)


def test_caputo_wismer_model_names_the_representations_it_accepts() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    base = {"materials": (_material(),), "dt": 0.05, "num_steps": 2}
    accepted = (
        BirkSong(4),
        Cayley(4, power=3.0),
        Jacobi(4, sigma=2.0, rho=3.0),
        Diethelm2008(4),
        Diethelm2022(4),
        YuanAgrawal(4),
        SumOfExponentials(target_error=0.1, t_final=0.1, min_step=0.05),
    )
    with pytest.raises(TypeError, match="representation must be one of") as raised:
        CaputoWismerModel(space, **base, representation=object())
    for representation in accepted:
        assert type(representation).__name__ in str(raised.value)
        model = CaputoWismerModel(space, **base, representation=representation)
        assert model.representation is representation


def test_caputo_wismer_accepts_distinct_sum_of_exponential_mode_counts() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, _ = fd.SpatialCoordinate(mesh)
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    model = CaputoWismerModel(
        space,
        materials=(
            _material(indicator=left, alpha=0.2),
            _material(indicator=1.0 - left, alpha=0.8),
        ),
        dt=0.1,
        num_steps=2,
        representation=SumOfExponentials(
            target_error=0.1,
            t_final=0.2,
            min_step=0.1,
        ),
    )
    mode_counts = tuple(len(item.decay) for item in model._recurrence)
    assert mode_counts[0] != mode_counts[1]


@pytest.mark.parametrize("degree", [1, 2])
def test_pressure_model_and_adjoint_are_exact_with_density(degree: int) -> None:
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y = fd.SpatialCoordinate(mesh)
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    initial = fd.Function(space).interpolate(
        fd.sin(fd.pi * x) * fd.sin(2.0 * fd.pi * y)
    )
    sensors = SensorArray.ring(space, 4, 0.3, width=0.16, center=(0.5, 0.5))
    model = CaputoWismerModel(
        space,
        materials=(
            _material(indicator=left, density=0.9, alpha=0.4),
            _material(
                indicator=1.0 - left,
                density=1.3,
                wave_speed=1.15,
                damping=0.02,
                alpha=0.6,
            ),
        ),
        dt=0.025,
        num_steps=5,
        num_modes=4,
        sensors=sensors,
        boundaries=(CaputoWismerImpedanceBoundary(coefficient=1.0),),
    )
    rng = np.random.default_rng(3412)
    sensor_values = rng.standard_normal((6, sensors.num_sensors))
    observed_pairing = float(
        np.sum(model.propagate(initial).sensor_data * sensor_values)
    )
    adjoint_pairing = float(fd.assemble(initial * model.adjoint(sensor_values) * fd.dx))
    assert observed_pairing == pytest.approx(adjoint_pairing, rel=3.0e-10, abs=3.0e-10)


@pytest.mark.parametrize("dimension", [2, 3])
def test_pml_model_and_adjoint_are_exact(dimension: int) -> None:
    if dimension == 2:
        mesh = fd.UnitSquareMesh(4, 4)
        center = (0.5, 0.5)
        interior = ((0.2, 0.8),) * 2
    else:
        mesh = fd.UnitCubeMesh(2, 2, 2)
        center = (0.5, 0.5, 0.5)
        interior = ((0.2, 0.8),) * 3
    space = fd.FunctionSpace(mesh, "CG", 1)
    coordinates = fd.SpatialCoordinate(mesh)
    profile = coordinates[0] * (1.0 - coordinates[0])
    for axis in range(1, dimension):
        profile *= coordinates[axis] * (1.0 - coordinates[axis])
    initial = fd.Function(space).interpolate(profile)
    sensors = (
        SensorArray.ring(space, 3, 0.18, width=0.16, center=center)
        if dimension == 2
        else SensorArray.sphere(space, 3, 0.18, width=0.18, center=center)
    )
    pml = CaputoWismerPML.box(
        mesh,
        interior,
        reference_speed=1.0,
        reflection=1.0e-3,
    )
    model = CaputoWismerModel(
        space,
        materials=(_material(density=1.1),),
        dt=0.01,
        num_steps=2,
        num_modes=2,
        sensors=sensors,
        pml=pml,
    )
    rng = np.random.default_rng(781 + dimension)
    values = rng.standard_normal((3, sensors.num_sensors))
    observed = float(np.sum(model.propagate(initial).sensor_data * values))
    expected = float(fd.assemble(initial * model.adjoint(values) * fd.dx))
    assert observed == pytest.approx(expected, rel=3.0e-10, abs=3.0e-10)


@pytest.mark.parametrize("update", ["newmark", "central-difference", "pml"])
@pytest.mark.parametrize("representation", ["BirkSong", "SumOfExponentials"])
def test_model_adjoint_is_exact_with_strong_attenuation(
    update: str,
    representation: str,
) -> None:
    # Nine steps exercise every delayed term of the attenuation: the memory
    # reads the previous increment and three time levels of the derivative.
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    initial = fd.Function(space).interpolate(
        fd.sin(fd.pi * x) * fd.sin(2.0 * fd.pi * y)
    )
    sensors = SensorArray.ring(space, 4, 0.3, width=0.16, center=(0.5, 0.5))
    options = {
        "newmark": {"stiffness_theta": 0.25},
        "central-difference": {},
        "pml": {
            "pml": CaputoWismerPML.box(
                mesh,
                ((0.2, 0.8),) * 2,
                reference_speed=1.0,
                reflection=1.0e-3,
            )
        },
    }[update]
    model = CaputoWismerModel(
        space,
        materials=(
            _material(indicator=left, damping=1.0, alpha=0.3),
            _material(
                indicator=1.0 - left,
                density=1.3,
                wave_speed=1.15,
                damping=0.6,
                alpha=0.8,
            ),
        ),
        dt=0.02,
        num_steps=9,
        representation=(
            BirkSong(4)
            if representation == "BirkSong"
            else SumOfExponentials(target_error=1.0e-3, t_final=0.2, min_step=0.02)
        ),
        sensors=sensors,
        **options,
    )
    values = np.random.default_rng(5).standard_normal((10, sensors.num_sensors))
    observed = float(np.sum(model.propagate(initial).sensor_data * values))
    expected = float(fd.assemble(initial * model.adjoint(values) * fd.dx))
    assert observed == pytest.approx(expected, rel=3.0e-10, abs=3.0e-10)


def test_pml_box_profiles_and_validation() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    pml = CaputoWismerPML.box(
        mesh,
        ((0.2, 0.8), (0.25, 0.75)),
        outer_bounds=((0.0, 1.0), (0.0, 1.0)),
        reference_speed=1.5,
        reflection=1.0e-4,
        polynomial_order=2,
        outer_boundary=False,
    )
    space = fd.FunctionSpace(mesh, "CG", 1)
    profiles = [fd.Function(space).interpolate(value) for value in pml.damping]
    assert pml.interior_bounds == ((0.2, 0.8), (0.25, 0.75))
    assert pml.reflection == pytest.approx(1.0e-4)
    assert pml.polynomial_order == 2
    assert not pml.outer_boundary
    for profile in profiles:
        assert np.all(profile.dat.data_ro >= 0.0)
        assert np.max(profile.dat.data_ro) > 0.0

    invalid = (
        ({"interior_bounds": ((0.2, 0.8),), "reference_speed": 1.0}, "shape"),
        (
            {"interior_bounds": ((0.8, 0.2), (0.2, 0.8)), "reference_speed": 1.0},
            "positive width",
        ),
        (
            {"interior_bounds": ((0.2, 0.8),) * 2, "reference_speed": object()},
            "real scalar",
        ),
        (
            {"interior_bounds": ((0.2, 0.8),) * 2, "reference_speed": 0.0},
            "positive",
        ),
        (
            {
                "interior_bounds": ((0.2, 0.8),) * 2,
                "reference_speed": 1.0,
                "reflection": object(),
            },
            "real scalar",
        ),
        (
            {
                "interior_bounds": ((0.2, 0.8),) * 2,
                "reference_speed": 1.0,
                "reflection": 1.0,
            },
            "0 < reflection < 1",
        ),
        (
            {
                "interior_bounds": ((0.2, 0.8),) * 2,
                "reference_speed": 1.0,
                "polynomial_order": True,
            },
            "positive integer",
        ),
        (
            {
                "interior_bounds": ((0.0, 0.8), (0.2, 0.8)),
                "reference_speed": 1.0,
            },
            "positive PML width",
        ),
    )
    for arguments, error in invalid:
        with pytest.raises((TypeError, ValueError), match=error):
            CaputoWismerPML.box(mesh, **arguments)

    interval = fd.UnitIntervalMesh(2)
    with pytest.raises(NotImplementedError, match="2D or 3D"):
        CaputoWismerPML.box(
            interval,
            ((0.2, 0.8),),
            reference_speed=1.0,
        )


def _standing_wave_problem(subdivisions: int):
    mesh = fd.UnitSquareMesh(subdivisions, subdivisions)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    initial = fd.Function(space).interpolate(
        fd.cos(pi * x) + 0.3 * fd.cos(pi * y) * fd.cos(2.0 * pi * x)
    )
    zero = fd.Function(space)
    return space, initial, zero


@pytest.mark.parametrize(
    "options",
    [
        {"stiffness_theta": 0.0},
        {"stiffness_theta": 0.25},
        {"stiffness_theta": 0.5},
        "pml",
        "stepper",
    ],
    ids=["newmark-0", "newmark-quarter", "newmark-half", "trapezoidal-pml", "stepper"],
)
def test_lossless_wave_updates_preserve_amplitude(options) -> None:
    # A lossless standing wave over two periods must not lose amplitude to the
    # time discretization; backward Euler lost 18 % here.
    space, _, zero = _standing_wave_problem(16)
    x, _ = fd.SpatialCoordinate(space.mesh())
    initial = fd.Function(space).interpolate(fd.cos(pi * x))
    materials = (_material(damping=0.0, wave_speed=1.0),)
    dt, steps_per_period = 0.02, 100
    if options == "stepper":
        u = fd.Function(space).assign(initial)
        stepper = CaputoWismerStepper(
            u,
            fd.Constant(0.0),
            fd.Constant(dt),
            materials=materials,
            num_modes=2,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        history = [u.copy(deepcopy=True)]
        for _ in range(2 * steps_per_period):
            stepper.advance()
            stepper.t.assign(stepper.t + dt)
            history.append(u.copy(deepcopy=True))
    else:
        if options == "pml":
            options = {
                "pml": CaputoWismerPML(damping=(zero, zero), outer_boundary=False)
            }
        model = CaputoWismerModel(
            space,
            materials=materials,
            dt=dt,
            num_steps=2 * steps_per_period,
            num_modes=2,
            **options,
        )
        history = model.propagate(initial, record_history=True).field_history
    norms = [fd.norm(field) for field in history]
    first = max(norms[: steps_per_period + 1])
    last = max(norms[steps_per_period:])
    assert last == pytest.approx(first, rel=1.0e-3)


@pytest.mark.parametrize(
    "options,damping",
    [
        pytest.param({"stiffness_theta": 0.25}, 0.0, id="newmark-lossless"),
        pytest.param({"stiffness_theta": 0.25}, 0.05, id="newmark-lossy"),
        pytest.param(
            {
                "stiffness_theta": 0.25,
                "boundaries": (CaputoWismerImpedanceBoundary(coefficient=1.0),),
            },
            0.0,
            id="newmark-impedance",
        ),
        pytest.param("pml", 0.0, id="trapezoidal-pml-lossless"),
        pytest.param("pml", 0.05, id="trapezoidal-pml-lossy"),
        pytest.param("stepper", 0.0, id="stepper-lossless"),
        # The stepper centres the attenuation at the time level of the
        # acceleration, so its lossy update is second order as well.
        pytest.param("stepper", 0.05, id="stepper-lossy"),
    ],
)
def test_wave_updates_are_second_order_in_time(options, damping) -> None:
    space, initial, zero = _standing_wave_problem(8)
    materials = (_material(damping=damping, wave_speed=1.0),)
    final_time = 1.0

    def final_pressure(dt: float):
        steps = round(final_time / dt)
        if options == "stepper":
            u = fd.Function(space).assign(initial)
            stepper = CaputoWismerStepper(
                u,
                fd.Constant(0.0),
                fd.Constant(dt),
                materials=materials,
                num_modes=4,
                solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
            )
            for _ in range(steps):
                stepper.advance()
                stepper.t.assign(stepper.t + dt)
            return u
        model_options = (
            {"pml": CaputoWismerPML(damping=(zero, zero), outer_boundary=False)}
            if options == "pml"
            else options
        )
        model = CaputoWismerModel(
            space,
            materials=materials,
            dt=dt,
            num_steps=steps,
            num_modes=4,
            **model_options,
        )
        return model.propagate(initial).final_pressure

    reference = final_pressure(1.0 / 320.0)
    errors = [
        fd.norm(final_pressure(dt) - reference) for dt in (1.0 / 20.0, 1.0 / 40.0)
    ]
    rate = np.log2(errors[0] / errors[1])
    assert rate > 1.7


def _advance_stepper(stepper: CaputoWismerStepper, steps: int) -> None:
    step_size = float(stepper.dt)
    for _ in range(steps):
        stepper.advance()
        stepper.t.assign(stepper.t + step_size)


def _fractional_oscillator(
    stiffness: float,
    damping: float,
    alpha: float,
    time: float,
    *,
    displacement: float = 1.0,
    velocity: float = 0.0,
) -> float:
    """Solve q'' + stiffness (q + damping D^alpha q) = 0 at ``time``.

    The initial data are q(0) = displacement and q'(0) = velocity. The value
    is the numerical inverse of the Laplace transform of q, so it shares
    nothing with a time-stepping scheme.
    """
    strength = damping * stiffness
    with mp.workdps(30):
        return float(
            mp.invertlaplace(
                lambda s: (
                    (displacement * (s + strength * s ** (alpha - 1)) + velocity)
                    / (s * s + strength * s**alpha + stiffness)
                ),
                time,
                method="talbot",
            )
        )


def _discrete_eigenmode():
    """Return a space, its mass matrix and one eigenpair of the stiffness matrix.

    A discrete eigenvector of the stiffness matrix against the mass matrix
    stays an eigenvector for all time, and its amplitude solves a scalar
    oscillator. The error of a run is therefore the time error alone.
    """
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    trial, test = fd.TrialFunction(space), fd.TestFunction(space)
    mass = fd.assemble(fd.inner(trial, test) * fd.dx).petscmat[:, :]
    stiffness = fd.assemble(fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx).petscmat[
        :, :
    ]
    # eigh normalises the eigenvectors in the mass inner product.
    eigenvalues, eigenvectors = eigh(stiffness, mass)
    return space, mass, eigenvalues[2], eigenvectors[:, 2]


@pytest.mark.parametrize(
    "alpha,stiffness_theta,bound",
    [
        pytest.param(0.3, 0.25, 1.2e-4, id="alpha-0.3"),
        pytest.param(0.8, 0.25, 1.0e-4, id="alpha-0.8"),
        pytest.param(0.5, 0.0, 2.5e-5, id="central-difference"),
        pytest.param(0.5, 0.5, 3.0e-4, id="theta-0.5"),
    ],
)
def test_caputo_wismer_stepper_matches_the_exact_fractional_oscillator(
    alpha: float,
    stiffness_theta: float,
    bound: float,
) -> None:
    space, mass, eigenvalue, mode = _discrete_eigenmode()
    damping, final_time = 0.05, 1.0
    exact = _fractional_oscillator(eigenvalue, damping, alpha, final_time)

    errors = []
    for steps in (20, 40, 80):
        field = fd.Function(space)
        field.dat.data[:] = mode
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(final_time / steps),
            materials=(_material(damping=damping, alpha=alpha),),
            num_modes=64,
            stiffness_theta=stiffness_theta,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        _advance_stepper(stepper, steps)
        errors.append(abs(mode @ mass @ field.dat.data_ro - exact))
    assert np.log2(errors[0] / errors[1]) > 1.85
    assert np.log2(errors[1] / errors[2]) > 1.85
    assert errors[2] < bound


def test_caputo_wismer_stepper_order_with_an_initial_velocity() -> None:
    # The pressure starts like v0 t, so its Caputo derivative starts like
    # t^(1 - alpha) and the damped update loses part of its second order. The
    # maximum over ten times avoids the sign changes of the error at one time.
    space, mass, eigenvalue, mode = _discrete_eigenmode()
    damping, alpha = 0.2, 0.8
    sample_times = [0.1 * sample for sample in range(1, 11)]
    exact = np.array(
        [
            _fractional_oscillator(
                eigenvalue,
                damping,
                alpha,
                time,
                displacement=0.0,
                velocity=1.0,
            )
            for time in sample_times
        ]
    )

    errors = []
    for steps in (20, 40, 80):
        field = fd.Function(space)
        velocity = fd.Function(space)
        velocity.dat.data[:] = mode
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(1.0 / steps),
            materials=(_material(damping=damping, alpha=alpha),),
            num_modes=64,
            initial_velocity=velocity,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        amplitudes = []
        for _ in sample_times:
            _advance_stepper(stepper, steps // 10)
            amplitudes.append(mode @ mass @ field.dat.data_ro)
        errors.append(np.max(np.abs(np.array(amplitudes) - exact)))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > 2.0 - alpha)
    assert np.all(rates < 1.6)


@pytest.mark.parametrize("load_kind", ["assigned", "expression of t"])
def test_caputo_wismer_stepper_reads_a_load_at_the_start_of_the_step(
    load_kind: str,
) -> None:
    # The update is centred at t, so a load needs its value at t: the caller
    # assigns it, or the stepper moves an expression of t back from t + dt.
    # A load at t + dt gives first order and fails the bounds below. The
    # reference is the closed-form amplitude of the forced lossless oscillator
    # that starts at rest.
    space, mass, eigenvalue, mode = _discrete_eigenmode()
    forcing_frequency, final_time = 2.0, 1.0
    frequency = np.sqrt(eigenvalue)
    exact = (
        np.sin(forcing_frequency * final_time)
        - forcing_frequency / frequency * np.sin(frequency * final_time)
    ) / (eigenvalue - forcing_frequency**2)
    shape = fd.Function(space)
    shape.dat.data[:] = mode

    errors = []
    for steps in (20, 40, 80):
        field = fd.Function(space)
        time = fd.Constant(0.0)
        load_time = fd.Constant(0.0) if load_kind == "assigned" else time
        stepper = CaputoWismerStepper(
            field,
            time,
            fd.Constant(final_time / steps),
            materials=(_material(damping=0.0),),
            num_modes=4,
            volume_source=fd.sin(forcing_frequency * load_time) * shape,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        for _ in range(steps):
            if load_kind == "assigned":
                load_time.assign(stepper.t)
            stepper.advance()
            stepper.t.assign(stepper.t + final_time / steps)
        errors.append(abs(mode @ mass @ field.dat.data_ro - exact))
    assert np.log2(errors[0] / errors[1]) > 1.9
    assert np.log2(errors[1] / errors[2]) > 1.9
    assert errors[2] < 1.0e-5


def _two_order_materials(mesh) -> tuple[CaputoWismerMaterial, CaputoWismerMaterial]:
    x, _ = fd.SpatialCoordinate(mesh)
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    return (
        _material(indicator=left, damping=0.05, alpha=0.3),
        _material(
            indicator=1.0 - left,
            density=1.4,
            wave_speed=1.2,
            damping=0.08,
            alpha=0.7,
        ),
    )


def test_caputo_wismer_stepper_with_two_orders_converges_to_the_model() -> None:
    # The model has its own update code. Both classes use the same memory
    # modes, so their difference is the time error of the stepper.
    space, initial, _ = _standing_wave_problem(8)
    materials = _two_order_materials(space.mesh())
    boundaries = (CaputoWismerImpedanceBoundary(coefficient=1.0),)
    final_time, reference_steps = 1.0, 320
    reference = (
        CaputoWismerModel(
            space,
            materials=materials,
            dt=final_time / reference_steps,
            num_steps=reference_steps,
            num_modes=8,
            boundaries=boundaries,
            stiffness_theta=0.25,
        )
        .propagate(initial)
        .final_pressure
    )

    errors = []
    for steps in (20, 40):
        field = fd.Function(space).assign(initial)
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(final_time / steps),
            materials=materials,
            num_modes=8,
            boundaries=boundaries,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        _advance_stepper(stepper, steps)
        errors.append(fd.norm(field - reference) / fd.norm(reference))
    assert np.log2(errors[0] / errors[1]) > 1.8
    assert errors[1] < 3.5e-3


@pytest.mark.parametrize("dt", [0.2, 2.0, 20.0])
def test_caputo_wismer_stepper_energy_stays_bounded_at_large_steps(dt: float) -> None:
    # Random data excites every mode of the mesh, and the largest step is
    # about 1000 times the limit of the explicit update. With beta = 1/4 the
    # lossless update conserves the energy below, and the centred fractional
    # term must not feed it.
    mesh = fd.UnitSquareMesh(8, 8)
    space = fd.FunctionSpace(mesh, "CG", 1)
    materials = _two_order_materials(mesh)
    field = fd.Function(space)
    field.dat.data[:] = np.random.default_rng(3).standard_normal(
        field.dat.data_ro.shape
    )
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(dt),
        materials=materials,
        num_modes=8,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    inverse_modulus = sum(
        material.indicator / (material.density * material.wave_speed**2)
        for material in materials
    )
    inverse_density = sum(
        material.indicator / material.density for material in materials
    )

    def energy() -> float:
        velocity = (stepper.previous - stepper.older) / dt
        average = 0.5 * (stepper.previous + stepper.older)
        return fd.assemble(
            0.5 * inverse_modulus * velocity**2 * fd.dx
            + 0.5
            * inverse_density
            * fd.inner(fd.grad(average), fd.grad(average))
            * fd.dx
        )

    initial_energy = energy()
    energies = []
    for _ in range(200):
        _advance_stepper(stepper, 1)
        energies.append(energy())
    assert max(energies) < initial_energy
    assert energies[-1] > 0.0


@pytest.mark.parametrize(
    "alpha,damping",
    [(0.5, 0.05), (0.9, 1.0)],
)
def test_caputo_wismer_stepper_keeps_the_explicit_step_limit(
    alpha: float,
    damping: float,
) -> None:
    # The central difference is stable for dt below 2 / omega_max without
    # damping. The centred fractional term must keep that limit.
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    trial, test = fd.TrialFunction(space), fd.TestFunction(space)
    mass = fd.assemble(fd.inner(trial, test) * fd.dx).petscmat[:, :]
    stiffness = fd.assemble(fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx).petscmat[
        :, :
    ]
    largest_frequency = np.sqrt(eigh(stiffness, mass, eigvals_only=True)[-1])
    field = fd.Function(space)
    field.dat.data[:] = np.random.default_rng(3).standard_normal(
        field.dat.data_ro.shape
    )
    initial_norm = fd.norm(field)
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(1.9 / largest_frequency),
        materials=(_material(damping=damping, alpha=alpha),),
        num_modes=8,
        stiffness_theta=0.0,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    norms = []
    for _ in range(400):
        _advance_stepper(stepper, 1)
        norms.append(fd.norm(field))
    assert max(norms) < initial_norm


@pytest.mark.parametrize(
    "alpha,damping,update,bound",
    [
        pytest.param(0.8, 1.0, "newmark", 1.0e-4, id="newmark-alpha-0.8"),
        pytest.param(0.5, 1.0, "newmark", 3.0e-4, id="newmark-alpha-0.5"),
        pytest.param(0.5, 0.05, "central-difference", 1.5e-4, id="central-difference"),
        pytest.param(0.3, 1.0, "pml", 6.0e-4, id="trapezoidal-pml"),
        pytest.param(0.8, 1.0, "sum-of-exponentials", 1.0e-4, id="sum-of-exponentials"),
    ],
)
def test_caputo_wismer_model_matches_the_exact_fractional_oscillator(
    alpha: float,
    damping: float,
    update: str,
    bound: float,
) -> None:
    # The memory of the model integrates the quadratic interpolant of the
    # pressure, so the damped update is second order. A linear interpolant
    # gives the order 2 - alpha and fails the bounds. The maximum over ten
    # times avoids the sign changes of the error at one time.
    space, mass, eigenvalue, mode = _discrete_eigenmode()
    sample_times = [0.1 * sample for sample in range(1, 11)]
    exact = np.array(
        [
            _fractional_oscillator(eigenvalue, damping, alpha, time)
            for time in sample_times
        ]
    )
    zero = fd.Function(space)

    errors = []
    for steps in (20, 40, 80):
        options = {
            "newmark": {"num_modes": 64, "stiffness_theta": 0.25},
            "central-difference": {"num_modes": 64},
            "pml": {
                "num_modes": 64,
                "pml": CaputoWismerPML(damping=(zero, zero), outer_boundary=False),
            },
            "sum-of-exponentials": {
                "representation": SumOfExponentials(
                    target_error=1.0e-8,
                    t_final=1.0,
                    min_step=1.0 / steps,
                ),
                "stiffness_theta": 0.25,
            },
        }[update]
        initial = fd.Function(space)
        initial.dat.data[:] = mode
        history = (
            CaputoWismerModel(
                space,
                materials=(_material(damping=damping, alpha=alpha),),
                dt=1.0 / steps,
                num_steps=steps,
                **options,
            )
            .propagate(initial, record_history=True)
            .field_history
        )
        amplitudes = np.array(
            [
                mode @ mass @ history[sample * steps // 10].dat.data_ro
                for sample in range(1, 11)
            ]
        )
        errors.append(np.max(np.abs(amplitudes - exact)))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > 1.7)
    assert errors[2] < bound


def test_caputo_wismer_model_agrees_with_the_stepper() -> None:
    # Both classes average the fractional derivative with the weights 1/4,
    # 1/2, 1/4 and integrate the quadratic interpolant of the pressure. The
    # stepper starts its memory with one linear step, so the two results
    # differ by less than the time error and the difference falls faster
    # than second order.
    space, initial, _ = _standing_wave_problem(8)
    materials = _two_order_materials(space.mesh())
    boundaries = (CaputoWismerImpedanceBoundary(coefficient=1.0),)
    final_time = 1.0

    differences = []
    for steps in (40, 80):
        pressure = (
            CaputoWismerModel(
                space,
                materials=materials,
                dt=final_time / steps,
                num_steps=steps,
                num_modes=8,
                boundaries=boundaries,
                stiffness_theta=0.25,
            )
            .propagate(initial)
            .final_pressure
        )
        field = fd.Function(space).assign(initial)
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(final_time / steps),
            materials=materials,
            num_modes=8,
            boundaries=boundaries,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        _advance_stepper(stepper, steps)
        differences.append(fd.norm(field - pressure) / fd.norm(pressure))
    assert differences[0] < 5.0e-5
    assert differences[1] < 1.0e-5
    assert np.log2(differences[0] / differences[1]) > 2.1


@pytest.mark.parametrize("dt", [0.2, 2.0, 20.0])
def test_caputo_wismer_model_energy_stays_bounded_at_large_steps(dt: float) -> None:
    # The model twin of the stepper test above: random data, and a largest
    # step about 1000 times the limit of the explicit update. The reference
    # is the energy of the first step.
    mesh = fd.UnitSquareMesh(8, 8)
    space = fd.FunctionSpace(mesh, "CG", 1)
    materials = _two_order_materials(mesh)
    initial = fd.Function(space)
    initial.dat.data[:] = np.random.default_rng(3).standard_normal(
        initial.dat.data_ro.shape
    )
    history = (
        CaputoWismerModel(
            space,
            materials=materials,
            dt=dt,
            num_steps=200,
            num_modes=8,
            stiffness_theta=0.25,
        )
        .propagate(initial, record_history=True)
        .field_history
    )
    inverse_modulus = sum(
        material.indicator / (material.density * material.wave_speed**2)
        for material in materials
    )
    inverse_density = sum(
        material.indicator / material.density for material in materials
    )

    def energy(older, newer) -> float:
        velocity = (newer - older) / dt
        average = 0.5 * (newer + older)
        return fd.assemble(
            0.5 * inverse_modulus * velocity**2 * fd.dx
            + 0.5
            * inverse_density
            * fd.inner(fd.grad(average), fd.grad(average))
            * fd.dx
        )

    energies = [
        energy(older, newer)
        for older, newer in zip(history[:-1], history[1:], strict=True)
    ]
    assert max(energies[1:]) < energies[0]
    assert energies[-1] > 0.0


@pytest.mark.parametrize(
    "alpha,damping",
    [(0.5, 0.05), (0.9, 1.0)],
)
def test_caputo_wismer_model_keeps_the_explicit_step_limit(
    alpha: float,
    damping: float,
) -> None:
    # The model twin of the stepper test above. An average of the fractional
    # term over the levels n + 1 and n - 1 alone lowers the limit to
    # sqrt(2) / omega_max and fails here.
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    trial, test = fd.TrialFunction(space), fd.TestFunction(space)
    mass = fd.assemble(fd.inner(trial, test) * fd.dx).petscmat[:, :]
    stiffness = fd.assemble(fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx).petscmat[
        :, :
    ]
    largest_frequency = np.sqrt(eigh(stiffness, mass, eigvals_only=True)[-1])
    initial = fd.Function(space)
    initial.dat.data[:] = np.random.default_rng(3).standard_normal(
        initial.dat.data_ro.shape
    )
    history = (
        CaputoWismerModel(
            space,
            materials=(_material(damping=damping, alpha=alpha),),
            dt=1.9 / largest_frequency,
            num_steps=400,
            num_modes=8,
        )
        .propagate(initial, record_history=True)
        .field_history
    )
    assert max(fd.norm(field) for field in history[1:]) < fd.norm(initial)


@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(None, id="birk-song"),
        pytest.param(FullHistory(), id="full-history"),
        pytest.param(LubichCQ(order="bdf2"), id="lubich-bdf2"),
    ],
)
def test_caputo_wismer_stepper_reset_and_restart_reproduce_a_run(
    representation,
) -> None:
    space, initial, _ = _standing_wave_problem(4)
    materials = _two_order_materials(space.mesh())
    field = fd.Function(space).assign(initial)
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(0.05),
        materials=materials,
        representation=representation,
        num_modes=4,
        boundaries=(CaputoWismerImpedanceBoundary(coefficient=1.0),),
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    stored = (
        field,
        stepper.previous,
        stepper.older,
        *stepper.memory_previous,
        *stepper.memory_older,
    )
    assert all(fd.norm(level) == 0.0 for level in stored[3:])

    _advance_stepper(stepper, 3)
    saved = [level.copy(deepcopy=True) for level in stored]
    state = stepper.fractional_stepper.checkpoint_state()
    assert all(fd.norm(level) > 0.0 for level in stored[3:])
    _advance_stepper(stepper, 3)
    final = field.copy(deepcopy=True)

    # A restart needs the pressures, the stored derivatives and the checkpoint
    # of the time stepper.
    for level, value in zip(stored, saved, strict=True):
        level.assign(value)
    stepper.fractional_stepper.restore_checkpoint(state)
    assert float(stepper.t) == pytest.approx(0.15)
    _advance_stepper(stepper, 3)
    assert fd.norm(field - final) < 1.0e-12

    stepper.reset(initial, t0=0.0)
    assert all(fd.norm(level) == 0.0 for level in stored[3:])
    _advance_stepper(stepper, 6)
    assert fd.norm(field - final) < 1.0e-12


@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(None, id="birk-song"),
        pytest.param(FullHistory(), id="full-history"),
        pytest.param(LubichCQ(), id="lubich-cq"),
        pytest.param(
            FastObliviousCQ(num_levels=4, nodes_per_level=4, direct_steps=6),
            id="fast-cq",
        ),
    ],
)
def test_caputo_wismer_stepper_requires_a_uniform_time_step(representation) -> None:
    space, initial, _ = _standing_wave_problem(2)
    field = fd.Function(space).assign(initial)
    stepper = CaputoWismerStepper(
        field,
        fd.Constant(0.0),
        fd.Constant(0.05),
        materials=(_material(),),
        representation=representation,
        num_modes=2,
    )
    # ``older`` holds the start value for the step size of the construction.
    stepper.dt.assign(0.025)
    with pytest.raises(ValueError, match="requires a uniform time step"):
        stepper.advance()
    stepper.dt.assign(0.05)
    _advance_stepper(stepper, 2)
    advanced = field.dat.data_ro.copy()
    stepper.dt.assign(0.025)
    with pytest.raises(ValueError, match="requires a uniform time step"):
        stepper.advance()
    np.testing.assert_array_equal(field.dat.data_ro, advanced)
    # reset() computes ``older`` again, so it accepts the new step size.
    stepper.reset(initial, t0=0.0)
    _advance_stepper(stepper, 2)


def test_caputo_wismer_stepper_shares_the_memory_of_equal_orders() -> None:
    # Two orders of the same value give two markers when one of them is a
    # Constant. Both materials must still see one pair of stored derivatives,
    # and the result must equal that of one material on the whole domain.
    space, initial, _ = _standing_wave_problem(4)
    x, _ = fd.SpatialCoordinate(space.mesh())
    left = fd.conditional(x <= 0.5, 1.0, 0.0)
    fields = []
    for materials in (
        (_material(damping=0.05, alpha=0.4),),
        (
            _material(indicator=left, damping=0.05, alpha=0.4),
            _material(indicator=1.0 - left, damping=0.05, alpha=fd.Constant(0.4)),
        ),
    ):
        field = fd.Function(space).assign(initial)
        stepper = CaputoWismerStepper(
            field,
            fd.Constant(0.0),
            fd.Constant(0.05),
            materials=materials,
            num_modes=4,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        _advance_stepper(stepper, 6)
        fields.append(field)
    assert stepper.solver_stats()["num_fractional_terms"] == 2
    assert stepper.memory_previous[0] is stepper.memory_previous[1]
    assert stepper.memory_older[0] is stepper.memory_older[1]
    assert fd.norm(fields[0] - fields[1]) < 1.0e-12


def test_pml_suppresses_the_returning_boundary_wave() -> None:
    mesh = fd.UnitSquareMesh(24, 24)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    initial = fd.Function(space).interpolate(
        fd.exp(-180.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    )
    sensor = SensorArray(space, ((0.5, 0.5),), width=0.07)
    parameters = {
        "materials": (_material(damping=0.0),),
        "dt": 0.008,
        "num_steps": 220,
        "num_modes": 1,
        "sensors": sensor,
    }
    reflecting = CaputoWismerModel(space, **parameters)
    pml = CaputoWismerPML.box(
        mesh,
        ((0.2, 0.8), (0.2, 0.8)),
        reference_speed=1.0,
        reflection=1.0e-4,
    )
    absorbing = CaputoWismerModel(space, pml=pml, **parameters)
    reflecting_trace = reflecting.propagate(initial).sensor_data[:, 0]
    absorbing_trace = absorbing.propagate(initial).sensor_data[:, 0]
    returning = slice(175, None)
    reflecting_return = np.linalg.norm(reflecting_trace[returning])
    absorbing_return = np.linalg.norm(absorbing_trace[returning])
    assert np.all(np.isfinite(absorbing_trace))
    assert np.max(np.abs(absorbing_trace)) < 2.0 * np.max(np.abs(initial.dat.data_ro))
    assert absorbing_return < 0.35 * reflecting_return


def test_volume_boundary_and_array_sources_drive_the_model() -> None:
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    array = SensorArray(
        space,
        ((0.35, 0.5), (0.65, 0.5)),
        width=0.14,
    )
    signal = np.asarray((0.0, 1.0, -0.3, 0.1))
    array_signals = np.column_stack((signal, -0.4 * signal))
    model = CaputoWismerModel(
        space,
        materials=(_material(damping=0.0),),
        dt=0.02,
        num_steps=3,
        sources=(
            CaputoWismerSource.volume(
                fd.exp(-30.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)),
                signal,
            ),
            CaputoWismerSource.boundary(
                fd.Constant(0.2),
                signal,
                boundary_id=1,
            ),
            CaputoWismerArraySource(array=array, signals=array_signals),
        ),
    )
    result = model.propagate(fd.Function(space), record_history=True)
    assert len(result.field_history) == 4
    # From rest the response is linear in the sources: each source type
    # drives the field on its own and the three responses superpose, so a
    # dropped, doubled or sign-flipped source term shows up here.
    responses = []
    for source in model.sources:
        single = CaputoWismerModel(
            space,
            materials=(_material(damping=0.0),),
            dt=0.02,
            num_steps=3,
            sources=(source,),
        )
        response = np.asarray(
            single.propagate(fd.Function(space)).final_pressure.dat.data_ro
        )
        assert np.linalg.norm(response) > 1.0e-6
        responses.append(response)
    np.testing.assert_allclose(
        np.asarray(result.final_pressure.dat.data_ro),
        sum(responses),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    # Superposition cannot see a mis-scaled source. A uniform volume source
    # with a constant signal f on a reflecting domain gives the exact
    # spatially uniform solution u = rho c^2 f t^2 / 2, which the trapezoidal
    # update reproduces exactly (measured to 1e-16).
    for density, speed in ((1.0, 1.0), (2.0, 1.5)):
        uniform = CaputoWismerModel(
            space,
            materials=(_material(damping=0.0, density=density, wave_speed=speed),),
            dt=0.02,
            num_steps=4,
            sources=(CaputoWismerSource.volume(fd.Constant(1.0), np.full(5, 3.0)),),
        )
        final = uniform.propagate(fd.Function(space)).final_pressure
        np.testing.assert_allclose(
            final.dat.data_ro,
            density * speed**2 * 3.0 * 0.08**2 / 2.0,
            rtol=1.0e-12,
        )


def test_affine_source_model_retains_exact_initial_pressure_adjoint() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    initial = fd.Function(space).interpolate(x * (1.0 - y))
    sensors = SensorArray.ring(space, 3, 0.25, width=0.2, center=(0.5, 0.5))
    model = CaputoWismerModel(
        space,
        materials=(_material(),),
        dt=0.03,
        num_steps=3,
        sensors=sensors,
        sources=(CaputoWismerSource.volume(x * (1.0 - x), (0.0, 0.4, 0.2, 0.0)),),
    )
    zero_data = model.propagate(fd.Function(space)).sensor_data
    data = model.propagate(initial).sensor_data
    assert zero_data is not None and data is not None
    rng = np.random.default_rng(92)
    values = rng.standard_normal(data.shape)
    observed = float(np.sum((data - zero_data) * values))
    expected = float(fd.assemble(initial * model.adjoint(values) * fd.dx))
    assert observed == pytest.approx(expected, rel=3.0e-10, abs=3.0e-10)


def test_reversed_attenuation_is_filtered_and_has_exact_adjoint() -> None:
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    sensors = SensorArray.ring(space, 3, 0.25, width=0.18, center=(0.5, 0.5))
    initial = fd.Function(space).interpolate(
        fd.exp(-20.0 * ((x - 0.4) ** 2 + (y - 0.55) ** 2))
    )
    with pytest.raises(ValueError, match="filter"):
        CaputoWismerModel(
            space,
            materials=(_material(damping=0.03),),
            dt=0.02,
            num_steps=3,
            sensors=sensors,
            attenuation="reversed",
        )
    model = CaputoWismerModel(
        space,
        materials=(_material(damping=0.03),),
        dt=0.02,
        num_steps=3,
        num_modes=3,
        sensors=sensors,
        attenuation="reversed",
        attenuation_filter_length=0.08,
        attenuation_filter_order=2,
        pml=CaputoWismerPML.box(
            mesh,
            ((0.15, 0.85), (0.15, 0.85)),
            reference_speed=1.0,
            reflection=1.0e-2,
        ),
    )
    rng = np.random.default_rng(18)
    values = rng.standard_normal((4, sensors.num_sensors))
    observed = float(np.sum(model.propagate(initial).sensor_data * values))
    expected = float(fd.assemble(initial * model.adjoint(values) * fd.dx))
    assert observed == pytest.approx(expected, rel=3.0e-10, abs=3.0e-10)


def test_lossless_time_reversal_is_the_adjoint_of_a_lossless_model() -> None:
    # Time reversal applies the modified model's adjoint to the trapezoid
    # weighted traces, so on a model without attenuation it must agree with
    # method="adjoint" up to round-off.
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    sensors = SensorArray.ring(space, 8, 0.38, width=0.13, center=(0.5, 0.5))
    truth = fd.Function(space).interpolate(
        fd.exp(-35.0 * ((x - 0.4) ** 2 + (y - 0.55) ** 2))
    )
    model = CaputoWismerModel(
        space,
        materials=(_material(damping=0.02),),
        dt=0.025,
        num_steps=8,
        num_modes=3,
        sensors=sensors,
        boundaries=(CaputoWismerImpedanceBoundary(coefficient=1.0),),
        attenuation="none",
    )
    data = model.propagate(truth).sensor_data
    reversed_image = time_reverse_sensor_data(model, data, compensate_attenuation=False)
    adjoint_image = reconstruct_initial_pressure(model, data, method="adjoint")
    np.testing.assert_allclose(
        reversed_image.dat.data_ro,
        adjoint_image.dat.data_ro,
        rtol=1.0e-12,
        atol=1.0e-14 * np.max(np.abs(adjoint_image.dat.data_ro)),
    )


def test_iterative_objective_gradient_passes_taylor_test_with_pml() -> None:
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    truth = fd.Function(space).interpolate(x * (1.0 - y))
    direction = fd.Function(space).interpolate(fd.sin(fd.pi * x) * fd.sin(fd.pi * y))
    sensors = SensorArray.ring(space, 3, 0.24, width=0.18, center=(0.5, 0.5))
    pml = CaputoWismerPML.box(
        mesh,
        ((0.15, 0.85), (0.15, 0.85)),
        reference_speed=1.0,
        reflection=1.0e-2,
    )
    model = CaputoWismerModel(
        space,
        materials=(_material(alpha=0.45),),
        dt=0.03,
        num_steps=3,
        num_modes=3,
        sensors=sensors,
        pml=pml,
    )
    problem = CaputoWismerInverseProblem(
        model,
        model.propagate(truth).sensor_data,
        regularization=2.0e-4,
    )
    candidate = fd.Function(space).interpolate(0.3 + 0.1 * x)
    objective, gradient = problem.objective_gradient(candidate)
    with (
        gradient.dat.vec_ro as gradient_vector,
        direction.dat.vec_ro as direction_vector,
    ):
        derivative = float(gradient_vector.dot(direction_vector))
    errors = []
    for epsilon in (1.0e-3, 5.0e-4, 2.5e-4):
        perturbed = candidate.copy(deepcopy=True)
        perturbed += epsilon * direction
        perturbed_objective, _ = problem.objective_gradient(perturbed)
        errors.append(abs(perturbed_objective - objective - epsilon * derivative))
    assert errors[1] < 0.3 * errors[0]
    assert errors[2] < 0.3 * errors[1]


def test_iterative_solver_reduces_sensor_misfit() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    truth = fd.Function(space).interpolate(
        fd.exp(-18.0 * ((x - 0.4) ** 2 + (y - 0.55) ** 2))
    )
    sensors = SensorArray.ring(space, 5, 0.32, width=0.18, center=(0.5, 0.5))
    model = CaputoWismerModel(
        space,
        materials=(_material(),),
        dt=0.04,
        num_steps=5,
        num_modes=3,
        sensors=sensors,
    )
    problem = CaputoWismerInverseProblem(
        model,
        model.propagate(truth).sensor_data,
        regularization=1.0e-8,
    )
    initial_objective, _ = problem.objective_gradient(fd.Function(space))
    result = problem.solve(
        max_iterations=8,
        tolerance=1.0e-10,
        positivity=False,
        warm_start=False,
    )
    assert result.objective < 1.0e-3 * initial_objective
    assert result.iterations <= 8
    assert np.all(np.isfinite(result.pressure.dat.data_ro))
    assert not result.converged
    assert result.message == "DIVERGED_MAXITS"
    converged = problem.solve(
        max_iterations=200,
        tolerance=1.0e-6,
        positivity=False,
        warm_start=False,
    )
    assert converged.converged
    assert converged.message.startswith("CONVERGED_")
    assert converged.objective < result.objective


def test_inverse_problem_validates_data_and_solver_controls() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    sensors = SensorArray(space, ((0.5, 0.5),), width=0.25)
    model = CaputoWismerModel(
        space,
        materials=(_material(),),
        dt=0.05,
        num_steps=2,
        num_modes=2,
        sensors=sensors,
    )
    data = np.zeros((3, 1))
    with pytest.raises(TypeError, match="CaputoWismerModel"):
        CaputoWismerInverseProblem(object(), data)
    for entry_point in (reconstruct_initial_pressure, time_reverse_sensor_data):
        with pytest.raises(TypeError, match="model must be a CaputoWismerModel"):
            entry_point(object(), data)
    no_sensors = CaputoWismerModel(
        space,
        materials=(_material(),),
        dt=0.05,
        num_steps=2,
        num_modes=2,
    )
    with pytest.raises(ValueError, match="sensor array"):
        CaputoWismerInverseProblem(no_sensors, data)
    with pytest.raises(ValueError, match="shape"):
        CaputoWismerInverseProblem(model, np.zeros((2, 1)))
    invalid_data = data.copy()
    invalid_data[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CaputoWismerInverseProblem(model, invalid_data)
    with pytest.raises(ValueError, match="nonnegative"):
        CaputoWismerInverseProblem(model, data, regularization=-1.0)

    problem = CaputoWismerInverseProblem(model, data)
    other = fd.FunctionSpace(mesh, "CG", 2)
    with pytest.raises(ValueError, match="inversion space"):
        problem.objective_gradient(fd.Function(other))
    with pytest.raises(ValueError, match="positive integer"):
        problem.solve(max_iterations=0)
    with pytest.raises(ValueError, match="positive"):
        problem.solve(tolerance=0.0)
    with pytest.raises(ValueError, match="initial_guess"):
        problem.solve(initial_guess=fd.Function(other))

    result = problem.solve(
        max_iterations=1,
        tolerance=1.0e-6,
        positivity=True,
        warm_start=True,
    )
    assert result.objective == pytest.approx(0.0)
    assert np.all(result.pressure.dat.data_ro >= 0.0)


def test_reconstruction_entry_points_cover_adjoint_and_time_reversal_controls() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    sensors = SensorArray.ring(space, 3, 0.25, width=0.2, center=(0.5, 0.5))
    truth = fd.Function(space).interpolate(x * (1.0 - x) * y * (1.0 - y))
    model = CaputoWismerModel(
        space,
        materials=(_material(damping=0.015),),
        dt=0.03,
        num_steps=3,
        num_modes=2,
        sensors=sensors,
    )
    data = model.propagate(truth).sensor_data
    adjoint = reconstruct_initial_pressure(model, data, method="adjoint")
    default_filtered = time_reverse_sensor_data(
        model,
        data,
        compensate_attenuation=True,
        positivity=True,
    )
    assert np.linalg.norm(adjoint.dat.data_ro) > 0.0
    assert np.all(default_filtered.dat.data_ro >= 0.0)
    with pytest.raises(ValueError, match="only used"):
        time_reverse_sensor_data(
            model,
            data,
            compensate_attenuation=False,
            filter_length=0.1,
        )


def test_unconverged_reconstruction_returns_last_iterate_with_warning() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    sensors = SensorArray.ring(space, 3, 0.25, width=0.2, center=(0.5, 0.5))
    truth = fd.Function(space).interpolate(x * (1.0 - x) * y * (1.0 - y))
    model = CaputoWismerModel(
        space,
        materials=(_material(damping=0.015),),
        dt=0.03,
        num_steps=3,
        num_modes=2,
        sensors=sensors,
    )
    data = model.propagate(truth).sensor_data
    problem = CaputoWismerInverseProblem(model, data, regularization=1.0e-8)
    status = problem.solve(max_iterations=1, tolerance=1.0e-14)
    assert not status.converged
    assert status.message == "DIVERGED_MAXITS"
    with pytest.warns(ReconstructionConvergenceWarning, match="1 iterations"):
        pressure = reconstruct_initial_pressure(
            model,
            data,
            regularization=1.0e-8,
            max_iterations=1,
            tolerance=1.0e-14,
        )
    assert np.allclose(pressure.dat.data_ro, status.pressure.dat.data_ro)


def test_source_validation_rejects_inconsistent_signals_and_spaces() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    profile = fd.Constant(1.0)
    base = {
        "space": space,
        "materials": (_material(),),
        "dt": 0.1,
        "num_steps": 2,
        "num_modes": 1,
    }
    invalid_sources = (
        (CaputoWismerSource.volume(profile, (0.0, 1.0)), "shape"),
        (CaputoWismerSource.volume(profile, (0.0, np.nan, 0.0)), "finite"),
        (
            CaputoWismerSource(
                profile=profile,
                signal=(0.0, 1.0, 0.0),
                region="volume",
                boundary_id=1,
            ),
            "boundary_id",
        ),
        (
            CaputoWismerSource(
                profile=profile,
                signal=(0.0, 1.0, 0.0),
                region="invalid",  # type: ignore[arg-type]
            ),
            "region",
        ),
        (object(), "sources must contain"),
    )
    for source, error in invalid_sources:
        with pytest.raises((TypeError, ValueError), match=error):
            CaputoWismerModel(**base, sources=(source,))

    array = SensorArray(space, ((0.5, 0.5),), width=0.2)
    array_cases = (
        (np.zeros((2, 1)), "shape"),
        (np.array([[0.0], [np.nan], [0.0]]), "finite"),
    )
    for signals, error in array_cases:
        with pytest.raises(ValueError, match=error):
            CaputoWismerModel(
                **base,
                sources=(CaputoWismerArraySource(array=array, signals=signals),),
            )

    other_mesh = fd.UnitSquareMesh(1, 1)
    other_space = fd.FunctionSpace(other_mesh, "CG", 1)
    other_array = SensorArray(other_space, ((0.5, 0.5),), width=0.2)
    with pytest.raises(ValueError, match="model space"):
        CaputoWismerModel(
            **base,
            sources=(
                CaputoWismerArraySource(
                    array=other_array,
                    signals=np.zeros((3, 1)),
                ),
            ),
        )


def test_caputo_wismer_stepper_validation_and_public_stepper() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    field = fd.Function(space)
    base = {"u": field, "t": fd.Constant(0.0), "dt": fd.Constant(0.1)}
    for changes, error in (
        ({"materials": ()}, "at least one"),
        ({"materials": (object(),)}, "CaputoWismerMaterial"),
        ({"materials": (_material(),), "num_modes": True}, "positive integer"),
        ({"materials": (_material(),), "stiffness_theta": object()}, "real scalar"),
        ({"materials": (_material(),), "stiffness_theta": 1.1}, "between"),
        ({"materials": (_material(),), "boundaries": (object(),)}, "ImpedanceBoundary"),
        ({"materials": (_material(alpha="half"),)}, "alpha must be a real scalar"),
    ):
        with pytest.raises((TypeError, ValueError), match=error):
            CaputoWismerStepper(**base, **changes)

    vector = fd.Function(fd.VectorFunctionSpace(mesh, "CG", 1))
    with pytest.raises(NotImplementedError, match="scalar"):
        CaputoWismerStepper(
            vector,
            fd.Constant(0.0),
            fd.Constant(0.1),
            materials=(_material(),),
        )
    discontinuous = fd.Function(fd.FunctionSpace(mesh, "DG", 0))
    with pytest.raises(NotImplementedError, match="continuous Lagrange"):
        CaputoWismerStepper(
            discontinuous,
            fd.Constant(0.0),
            fd.Constant(0.1),
            materials=(_material(),),
        )
    stepper = CaputoWismerStepper(**base, materials=(_material(),), num_modes=1)
    assert stepper.fractional_stepper is not None


def test_model_validation() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    sensors = SensorArray(space, ((0.5, 0.5),), width=0.25)
    material = _material()
    base = {
        "materials": (material,),
        "dt": 0.1,
        "num_steps": 1,
        "num_modes": 1,
        "sensors": sensors,
    }
    for changes, error in (
        ({"dt": object()}, "real scalar"),
        ({"dt": -0.1}, "nonnegative"),
        ({"dt": 0.0}, "positive"),
        ({"num_steps": 0}, "positive integer"),
        ({"num_modes": 0}, "positive integer"),
        ({"stiffness_theta": -0.1}, "between"),
        ({"stiffness_theta": object()}, "real scalar"),
        ({"materials": ()}, "at least one"),
        ({"materials": (object(),)}, "CaputoWismerMaterial"),
        ({"materials": (_material(alpha="half"),)}, "alpha must be a real scalar"),
        ({"materials": (_material(alpha=1.5),)}, "0 < alpha < 1"),
        ({"attenuation": "invalid"}, "attenuation"),
        ({"attenuation_filter_length": 0.0}, "positive"),
        ({"attenuation_filter_length": 0.1}, "only used"),
        ({"pml": object()}, "CaputoWismerPML"),
        (
            {"pml": CaputoWismerPML(damping=(fd.Constant(0.0),))},
            "directional fields",
        ),
        ({"boundaries": (object(),)}, "ImpedanceBoundary"),
    ):
        arguments = dict(base)
        arguments.update(changes)
        with pytest.raises((TypeError, ValueError), match=error):
            CaputoWismerModel(space, **arguments)
    model = CaputoWismerModel(space, **base)
    other_mesh = fd.UnitSquareMesh(1, 1)
    other_space = fd.FunctionSpace(other_mesh, "CG", 1)
    other_sensors = SensorArray(other_space, ((0.5, 0.5),), width=0.2)
    with pytest.raises(ValueError, match="model space"):
        CaputoWismerModel(space, **{**base, "sensors": other_sensors})
    with pytest.raises(NotImplementedError, match="continuous Lagrange"):
        CaputoWismerModel(
            fd.FunctionSpace(mesh, "DG", 0),
            materials=(material,),
            dt=0.1,
            num_steps=1,
        )
    with pytest.raises(NotImplementedError, match="scalar pressure"):
        CaputoWismerModel(
            fd.VectorFunctionSpace(mesh, "CG", 1),
            materials=(material,),
            dt=0.1,
            num_steps=1,
        )
    with pytest.raises(NotImplementedError, match="2D or 3D"):
        CaputoWismerModel(
            fd.FunctionSpace(fd.UnitIntervalMesh(1), "CG", 1),
            materials=(material,),
            dt=0.1,
            num_steps=1,
        )
    with pytest.raises(ValueError, match="model space"):
        model.propagate(fd.Function(fd.FunctionSpace(mesh, "CG", 2)))
    with pytest.raises(ValueError, match="shape"):
        model.adjoint(np.zeros((1, 1)))
    invalid_values = np.zeros((2, 1))
    invalid_values[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.adjoint_covector(invalid_values)
    model_without_sensors = CaputoWismerModel(
        space,
        materials=(material,),
        dt=0.1,
        num_steps=1,
        num_modes=1,
    )
    with pytest.raises(ValueError, match="no sensor array"):
        model_without_sensors.adjoint_covector(np.zeros((2, 1)))
    with pytest.raises(ValueError, match="method"):
        reconstruct_initial_pressure(
            model,
            np.zeros((2, 1)),
            method="invalid",  # type: ignore[arg-type]
        )
