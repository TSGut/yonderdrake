"""Fractional time-stepper API validation and lifecycle tests."""

from __future__ import annotations

from math import gamma

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    AlikhanovL21Sigma,
    AuxiliaryODE,
    BirkSong,
    CaputoDerivative,
    FastObliviousCQ,
    FullHistory,
    LubichCQ,
    Oscillator,
    Recurrence,
    RiemannLiouvilleDerivative,
    SineDiffusive,
    SumOfExponentials,
    TimeMemoryStepper,
)
from yonderdrake.time.coefficients import (  # noqa: E402
    oscillator_coefficients,
    recurrence_coefficients,
)

TIME_VARIANTS = [
    pytest.param(BirkSong(2), Recurrence(), id="recurrence"),
    pytest.param(BirkSong(2), AuxiliaryODE(), id="auxiliary"),
    pytest.param(FullHistory(), None, id="full-history"),
    pytest.param(SineDiffusive(2), Oscillator(), id="oscillator"),
]


def first_step_implicit_weight(representation, formulation, alpha, step_size):
    """Closed-form coefficient of ``u^1 - u^0`` in each variant's first step."""
    if isinstance(representation, FullHistory):
        return step_size ** (-alpha) / gamma(2.0 - alpha)
    spectrum = representation.spectrum(alpha)
    if isinstance(formulation, Oscillator):
        return oscillator_coefficients(spectrum, alpha, step_size)[-1]
    if isinstance(formulation, AuxiliaryODE):
        response = 1.0 / (1.0 + spectrum.rates * step_size)
        return float(np.dot(spectrum.weights, response))
    return recurrence_coefficients(spectrum, step_size)[-1]


def make_stepper(
    mesh,
    representation,
    formulation,
    *,
    alpha=0.5,
    initial_value: float = 1.0,
    u0=None,
    solver_parameters=None,
    time_value: float = 0.0,
    dt_value: float = 0.1,
):
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space).assign(initial_value)
    test = fd.TestFunction(space)
    time = fd.Constant(time_value)
    dt = fd.Constant(dt_value)
    residual = (fd.inner(CaputoDerivative(u, alpha), test) + fd.inner(u, test)) * fd.dx
    options = {}
    if formulation is not None:
        options["formulation"] = formulation
    stepper = TimeMemoryStepper(
        residual,
        representation,
        time,
        dt,
        u,
        u0=u0,
        solver_parameters=solver_parameters,
        **options,
    )
    return u, time, dt, stepper


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_marker_must_wrap_stepper_solution(
    representation,
    formulation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    other = fd.Function(space)
    test = fd.TestFunction(space)
    residual = fd.inner(CaputoDerivative(other, 0.5), test) * fd.dx
    options = {}
    if formulation is not None:
        options["formulation"] = formulation
    with pytest.raises(ValueError, match="stepper solution"):
        TimeMemoryStepper(
            residual,
            representation,
            fd.Constant(0.0),
            fd.Constant(0.1),
            u,
            **options,
        )


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_time_stepping_requires_continuous_lagrange(
    representation,
    formulation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "DG", 0)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    residual = fd.inner(CaputoDerivative(u, 0.5), test) * fd.dx
    options = {}
    if formulation is not None:
        options["formulation"] = formulation
    with pytest.raises(NotImplementedError, match="continuous Lagrange") as raised:
        TimeMemoryStepper(
            residual,
            representation,
            fd.Constant(0.0),
            fd.Constant(0.1),
            u,
            **options,
        )
    # The message names the formulation that the stepper selected.
    selected = representation if formulation is None else formulation
    assert str(raised.value).startswith(type(selected).__name__)


@pytest.mark.verification
def test_auxiliary_requires_one_scalar_marker() -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    ordinary = fd.inner(u, test) * fd.dx
    multiple = (
        fd.inner(CaputoDerivative(u, 0.4), test)
        + fd.inner(CaputoDerivative(u, 0.6), test)
    ) * fd.dx
    for residual in (ordinary, multiple):
        with pytest.raises(ValueError, match="exactly one"):
            TimeMemoryStepper(
                residual,
                BirkSong(2),
                fd.Constant(0.0),
                fd.Constant(0.1),
                u,
                formulation=AuxiliaryODE(),
            )

    vector_space = fd.VectorFunctionSpace(mesh, "CG", 1)
    vector = fd.Function(vector_space)
    vector_test = fd.TestFunction(vector_space)
    residual = fd.inner(CaputoDerivative(vector, 0.5), vector_test) * fd.dx
    with pytest.raises(NotImplementedError, match="scalar"):
        TimeMemoryStepper(
            residual,
            BirkSong(2),
            fd.Constant(0.0),
            fd.Constant(0.1),
            vector,
            formulation=AuxiliaryODE(),
        )

    trial = fd.TrialFunction(space)
    residual = (
        fd.inner(CaputoDerivative(u, 0.5), test) + fd.inner(trial, test)
    ) * fd.dx
    with pytest.raises(ValueError, match="one test argument"):
        TimeMemoryStepper(
            residual,
            BirkSong(2),
            fd.Constant(0.0),
            fd.Constant(0.1),
            u,
            formulation=AuxiliaryODE(),
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(FullHistory(), id="full-history"),
        pytest.param(LubichCQ(), id="lubich-cq"),
        pytest.param(FastObliviousCQ(), id="fast-cq"),
        pytest.param(AlikhanovL21Sigma(), id="alikhanov"),
    ],
)
def test_direct_method_names_itself_on_a_discontinuous_space(
    representation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "DG", 0)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    residual = fd.inner(CaputoDerivative(u, 0.5), test) * fd.dx
    with pytest.raises(NotImplementedError) as raised:
        TimeMemoryStepper(
            residual,
            representation,
            fd.Constant(0.0),
            fd.Constant(0.1),
            u,
        )
    message = str(raised.value)
    assert "continuous Lagrange" in message
    assert message.startswith(type(representation).__name__ + " stepping")


@pytest.mark.unit
@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(FullHistory(), id="full-history"),
        pytest.param(LubichCQ(), id="lubich-cq"),
        pytest.param(FastObliviousCQ(), id="fast-cq"),
        pytest.param(AlikhanovL21Sigma(), id="alikhanov"),
    ],
)
def test_direct_methods_take_no_formulation(representation) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    residual = fd.inner(CaputoDerivative(u, 0.5), test) * fd.dx

    def build(**options):
        return TimeMemoryStepper(
            residual,
            representation,
            fd.Constant(0.0),
            fd.Constant(0.1),
            u,
            **options,
        )

    for formulation in (
        Recurrence(interpolant="linear"),
        Recurrence(),
        AuxiliaryODE(),
        Oscillator(),
    ):
        with pytest.raises(NotImplementedError, match="takes no formulation"):
            build(formulation=formulation)
    assert build().formulation is None
    assert build(formulation=None).formulation is None


@pytest.mark.verification
def test_formulation_and_representation_are_validated() -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    residual = fd.inner(CaputoDerivative(u, 0.5), test) * fd.dx
    time = fd.Constant(0.0)
    dt = fd.Constant(0.1)

    with pytest.raises(TypeError, match="formulation"):
        TimeMemoryStepper(
            residual,
            BirkSong(2),
            time,
            dt,
            u,
            formulation=object(),
        )
    with pytest.raises(NotImplementedError, match="takes no formulation"):
        TimeMemoryStepper(
            residual,
            FullHistory(),
            time,
            dt,
            u,
            formulation=AuxiliaryODE(),
        )
    with pytest.raises(TypeError, match="representation"):
        TimeMemoryStepper(residual, object(), time, dt, u)
    with pytest.raises(TypeError, match="representation"):
        TimeMemoryStepper(
            residual,
            object(),
            time,
            dt,
            u,
            formulation=AuxiliaryODE(),
        )
    ordinary = fd.inner(u, test) * fd.dx
    with pytest.raises(ValueError, match="at least one"):
        TimeMemoryStepper(
            ordinary,
            FullHistory(),
            time,
            dt,
            u,
        )


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_initial_state_reset_and_jacobian_invalidation(
    representation,
    formulation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    initial = fd.Function(space).assign(2.0)
    u, time, dt, stepper = make_stepper(
        mesh,
        representation,
        formulation,
        initial_value=9.0,
        u0=initial,
    )
    np.testing.assert_array_equal(u.dat.data_ro, initial.dat.data_ro)
    assert stepper.transformed_residual is not None
    if isinstance(formulation, AuxiliaryODE):
        assert len(stepper.mode_residuals) == 2
        assert stepper.appctx["yonderdrake"]["scheme"] == "backward_euler"

    stepper.advance()
    time.assign(time + dt)
    # Rebuilding the solver must be transparent: the invalidated stepper
    # continues exactly like an uninterrupted twin.
    twin_u, twin_time, _, twin = make_stepper(
        mesh,
        representation,
        formulation,
        initial_value=9.0,
        u0=initial,
    )
    twin.advance()
    twin_time.assign(twin_time + dt)
    stepper.invalidate_jacobian()
    stepper.advance()
    twin.advance()
    assert fd.norm(u - twin_u) < 2.0e-12
    assert stepper.solver_stats()["solves"] == 2

    current_time = float(time)
    stepper.reset(3.0)
    assert float(time) == current_time
    assert fd.norm(u - 3.0) < 1.0e-14
    assert all(fd.norm(memory) == 0.0 for memory in stepper.history)
    assert stepper.solver_stats()["solves"] == 0
    stepper.reset(4.0, t0=1.5)
    assert float(time) == 1.5


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    [
        pytest.param(BirkSong(2), AuxiliaryODE(), id="auxiliary"),
        pytest.param(FullHistory(), None, id="full-history"),
    ],
)
def test_order_is_immutable_and_step_size_is_validated(
    representation,
    formulation,
) -> None:
    alpha = fd.Constant(0.5)
    _, _, dt, stepper = make_stepper(
        fd.UnitIntervalMesh(1),
        representation,
        formulation,
        alpha=alpha,
    )
    alpha.assign(0.6)
    with pytest.raises(RuntimeError, match="changing alpha"):
        stepper.advance()
    alpha.assign(0.5)
    dt.assign(0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
@pytest.mark.parametrize("alpha", [0.0, float("nan")])
def test_fractional_order_is_validated(
    representation,
    formulation,
    alpha: float,
) -> None:
    with pytest.raises(ValueError, match="0 < alpha < 1"):
        make_stepper(
            fd.UnitIntervalMesh(1),
            representation,
            formulation,
            alpha=alpha,
        )


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_nonfinite_step_size_is_rejected(
    representation,
    formulation,
) -> None:
    _, _, dt, stepper = make_stepper(
        fd.UnitIntervalMesh(1),
        representation,
        formulation,
    )
    dt.assign(float("inf"))
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize(
    "time_value,error",
    [
        pytest.param(float("nan"), "t must be finite", id="nonfinite"),
        pytest.param(
            float.fromhex("0x1.fffffffffffffp+1023"),
            r"t \+ dt",
            id="nonincreasing-target",
        ),
    ],
)
def test_full_history_validates_time(time_value: float, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _, _, _, stepper = make_stepper(
            fd.UnitIntervalMesh(1),
            FullHistory(),
            None,
            time_value=time_value,
        )
        stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    TIME_VARIANTS
    + [
        pytest.param(LubichCQ(), None, id="lubich-cq"),
        pytest.param(AlikhanovL21Sigma(), None, id="alikhanov"),
        pytest.param(FastObliviousCQ(), None, id="fast-cq"),
    ],
)
def test_step_that_does_not_move_the_time_is_rejected(
    representation,
    formulation,
) -> None:
    """At ``t = 1e20`` a step of ``1e-3`` is lost in rounding."""
    _, _, _, stepper = make_stepper(
        fd.UnitIntervalMesh(1),
        representation,
        formulation,
        time_value=1.0e20,
        dt_value=1.0e-3,
    )
    with pytest.raises(
        ValueError,
        match=r"t \+ dt must be finite and greater than t",
    ):
        stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize("formulation", [Recurrence(), AuxiliaryODE()])
def test_riemann_liouville_time_must_exceed_lower_limit(formulation) -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space).assign(1.0)
    test = fd.TestFunction(space)
    time = fd.Constant(0.0)
    residual = (
        fd.inner(
            RiemannLiouvilleDerivative(u, 0.5),
            test,
        )
        * fd.dx
    )
    stepper = TimeMemoryStepper(
        residual,
        BirkSong(2),
        time,
        fd.Constant(0.1),
        u,
        formulation=formulation,
    )
    # Moving t below the lower limit now trips the stale-time check first;
    # the trace itself is only evaluated at t + dt > t0.
    time.assign(-1.0)
    with pytest.raises(RuntimeError, match="t must be advanced"):
        stepper.advance()
    time.assign(float("nan"))
    with pytest.raises(ValueError, match="t must be finite"):
        stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_initial_checkpoint_state_roundtrips(
    representation,
    formulation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    source_u, _, _, source = make_stepper(
        mesh,
        representation,
        formulation,
        initial_value=2.0,
    )
    target_u, _, _, target = make_stepper(
        mesh,
        representation,
        formulation,
        initial_value=9.0,
    )
    target.restore_checkpoint(source.checkpoint_state())
    np.testing.assert_array_equal(target_u.dat.data_ro, source_u.dat.data_ro)
    assert target.solver_stats()["last_step_size"] is None


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_stale_time_is_rejected_after_a_successful_step(
    representation,
    formulation,
) -> None:
    """Every stepper evaluates at ``t + dt``, so a caller that forgets to
    advance ``t`` must hear about it rather than silently shift the clock."""
    mesh = fd.UnitIntervalMesh(1)
    u, time, dt, stepper = make_stepper(mesh, representation, formulation)
    stepper.advance()
    with pytest.raises(RuntimeError, match="t must be advanced"):
        stepper.advance()
    # A checkpoint taken now would store the old t with the new u.
    with pytest.raises(RuntimeError, match="t must be advanced"):
        stepper.checkpoint_state()
    time.assign(time + dt)
    stepper.advance()
    # reset() and a checkpoint round trip both resynchronise the clock.
    stepper.reset(fd.Function(u.function_space()).assign(1.0), t0=0.3)
    stepper.advance()
    with pytest.raises(RuntimeError, match="t must be advanced"):
        stepper.advance()
    time.assign(0.3 + float(dt))
    state = stepper.checkpoint_state()
    time.assign(99.0)
    stepper.restore_checkpoint(state)
    stepper.advance()


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    TIME_VARIANTS
    + [
        pytest.param(LubichCQ(), None, id="lubich-cq"),
        pytest.param(
            FastObliviousCQ(num_levels=4, nodes_per_level=4, direct_steps=6),
            None,
            id="fast-cq",
        ),
    ],
)
def test_plain_number_time_is_rejected_before_restore_or_reset_mutates(
    representation,
    formulation,
) -> None:
    """Floats are accepted for ``t``/``dt`` at construction but cannot be
    written back, so the stepper must say so before touching any state."""
    mesh = fd.UnitIntervalMesh(1)
    _, _, _, source = make_stepper(mesh, representation, formulation)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space).assign(3.0)
    test = fd.TestFunction(space)
    residual = (fd.inner(CaputoDerivative(u, 0.5), test) + fd.inner(u, test)) * fd.dx
    options = {} if formulation is None else {"formulation": formulation}
    stepper = TimeMemoryStepper(residual, representation, 0.0, 0.1, u, **options)
    stepper.advance()
    # A plain-number t cannot be advanced, so a second step is refused with a
    # message that names the remedy.
    with pytest.raises(RuntimeError, match="pass t as a Firedrake Constant"):
        stepper.advance()
    before = u.copy(deepcopy=True)
    with pytest.raises(TypeError, match="Firedrake Constant"):
        stepper.restore_checkpoint(source.checkpoint_state())
    np.testing.assert_array_equal(u.dat.data_ro, before.dat.data_ro)
    with pytest.raises(TypeError, match="Firedrake Constant"):
        stepper.reset(fd.Function(space).assign(1.0), t0=0.5)
    np.testing.assert_array_equal(u.dat.data_ro, before.dat.data_ro)
    # Resetting without a new time still works with plain numbers.
    stepper.reset(fd.Function(space).assign(1.0))
    assert float(u.dat.data_ro[0]) == 1.0


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_steppers_accept_quadrilateral_lagrange_spaces(
    representation,
    formulation,
) -> None:
    # Firedrake reports continuous Lagrange on quadrilaterals as "Q".
    mesh = fd.UnitSquareMesh(2, 2, quadrilateral=True)
    u, time, dt, stepper = make_stepper(
        mesh,
        representation,
        formulation,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    assert u.function_space().ufl_element().family() == "Q"
    stepper.advance()
    # The relaxation is spatially constant, so the first step has the
    # closed form u^1 = w u^0 / (w + 1) with w the variant's implicit weight.
    weight = first_step_implicit_weight(representation, formulation, 0.5, float(dt))
    assert fd.norm(u - weight / (weight + 1.0)) < 2.0e-11
    time.assign(time + dt)
    stepper.advance()
    assert stepper.solver_stats()["solves"] == 2


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation",
    [
        pytest.param(LubichCQ(), id="lubich-cq"),
        pytest.param(AlikhanovL21Sigma(), id="alikhanov"),
        pytest.param(
            FastObliviousCQ(num_levels=4, nodes_per_level=4, direct_steps=6),
            id="fast-cq",
        ),
    ],
)
def test_direct_method_checkpoints_roundtrip_before_first_step(
    representation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    source_u, source_time, source_dt, source = make_stepper(
        mesh,
        representation,
        None,
        initial_value=2.0,
    )
    target_u, _, _, target = make_stepper(
        mesh,
        representation,
        None,
        initial_value=9.0,
    )
    target.restore_checkpoint(source.checkpoint_state())
    np.testing.assert_array_equal(target_u.dat.data_ro, source_u.dat.data_ro)
    assert target.solver_stats()["last_step_size"] is None

    for _ in range(2):
        source.advance()
        source_time.assign(source_time + source_dt)
    source.reset(fd.Constant(3.0), t0=0.0)
    target.restore_checkpoint(source.checkpoint_state())
    np.testing.assert_array_equal(target_u.dat.data_ro, source_u.dat.data_ro)
    assert target.solver_stats()["solves"] == 0
    source.advance()
    target.advance()
    np.testing.assert_array_equal(target_u.dat.data_ro, source_u.dat.data_ro)


@pytest.mark.verification
def test_auxiliary_failed_solve_restores_physical_and_mode_state() -> None:
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space).assign(0.25)
    test = fd.TestFunction(space)
    residual = (
        fd.inner(CaputoDerivative(u, 0.5), test) + fd.inner(u**3 - 10.0, test)
    ) * fd.dx
    stepper = TimeMemoryStepper(
        residual,
        BirkSong(2),
        fd.Constant(0.0),
        fd.Constant(0.1),
        u,
        formulation=AuxiliaryODE(),
        solver_parameters={"snes_max_it": 0},
    )
    committed = u.copy(deepcopy=True)
    committed_history = stepper.history

    with pytest.raises(fd.ConvergenceError):
        stepper.advance()

    np.testing.assert_array_equal(u.dat.data_ro, committed.dat.data_ro)
    assert stepper.solver_stats()["failures"] == 1
    for observed, expected in zip(
        stepper.history,
        committed_history,
        strict=True,
    ):
        np.testing.assert_array_equal(observed.dat.data_ro, expected.dat.data_ro)


TERM_VALUE_VARIANTS = [
    *TIME_VARIANTS,
    pytest.param(BirkSong(2), Recurrence(interpolant="linear"), id="recurrence-linear"),
    pytest.param(
        SumOfExponentials(target_error=1.0e-4, t_final=1.0, min_step=0.1),
        Recurrence(),
        id="sum-of-exponentials",
    ),
    pytest.param(LubichCQ(order="bdf1"), None, id="lubich-bdf1"),
    pytest.param(LubichCQ(order="bdf2"), None, id="lubich-bdf2"),
    pytest.param(AlikhanovL21Sigma(), None, id="alikhanov"),
    pytest.param(
        FastObliviousCQ(num_levels=4, nodes_per_level=4, direct_steps=6),
        None,
        id="fast-cq",
    ),
]


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TERM_VALUE_VARIANTS)
def test_term_values_hold_the_marker_of_the_accepted_step(
    representation,
    formulation,
) -> None:
    alpha = 0.5
    mesh = fd.UnitIntervalMesh(2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    (x,) = fd.SpatialCoordinate(mesh)
    initial = fd.Function(space).interpolate(1.0 + x)
    u, time, dt, stepper = make_stepper(
        mesh,
        representation,
        formulation,
        alpha=alpha,
        u0=initial,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    # L2-1-sigma evaluates the whole residual at t + sigma dt.
    sigma = 1.0 - 0.5 * alpha if isinstance(representation, AlikhanovL21Sigma) else 1.0

    def step_and_check() -> None:
        previous = u.copy(deepcopy=True)
        stepper.advance()
        time.assign(time + dt)
        # The residual is D u + u = 0 against every test function, and the
        # mass matrix is invertible, so the discrete derivative is -u.
        (value,) = stepper.term_values
        assert fd.norm(value + sigma * u + (1.0 - sigma) * previous) < 1.0e-12
        assert fd.norm(value) > 0.1

    (value,) = stepper.term_values
    assert value.function_space() == space
    assert fd.norm(value) == 0.0
    # Eight steps take FastObliviousCQ past its direct steps.
    for _ in range(8):
        step_and_check()

    # The property returns copies.
    stepper.term_values[0].assign(7.0)
    assert fd.norm(stepper.term_values[0] - 7.0) > 1.0

    state = stepper.checkpoint_state()
    step_and_check()
    stepper.restore_checkpoint(state)
    with pytest.raises(RuntimeError, match="unknown after a checkpoint restore"):
        _ = stepper.term_values
    step_and_check()

    stepper.reset(initial, t0=0.0)
    assert fd.norm(stepper.term_values[0]) == 0.0
    step_and_check()


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    [
        pytest.param(BirkSong(2), Recurrence(), id="recurrence"),
        pytest.param(FullHistory(), None, id="full-history"),
        pytest.param(SineDiffusive(2), Oscillator(), id="oscillator"),
    ],
)
def test_term_values_follow_the_marker_order(representation, formulation) -> None:
    mesh = fd.UnitIntervalMesh(2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    (x,) = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(1.0 + x)
    initial = u.copy(deepcopy=True)
    test = fd.TestFunction(space)
    step_size = 0.1
    residual = (
        fd.inner(CaputoDerivative(u, 0.3), test)
        + 2.0 * fd.inner(CaputoDerivative(u, 0.7), test)
        + fd.inner(u, test)
    ) * fd.dx
    options = {} if formulation is None else {"formulation": formulation}
    stepper = TimeMemoryStepper(
        residual,
        representation,
        fd.Constant(0.0),
        fd.Constant(step_size),
        u,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        **options,
    )
    stepper.advance()
    orders = stepper.alphas if formulation is None else stepper.parameters
    values = stepper.term_values
    assert sorted(orders) == [0.3, 0.7]
    assert len(values) == 2
    # In the first step each marker is its closed-form weight times u^1 - u^0.
    for order, value in zip(orders, values, strict=True):
        weight = first_step_implicit_weight(
            representation,
            formulation,
            order,
            step_size,
        )
        assert fd.norm(value - weight * (u - initial)) < 1.0e-12 * weight


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    [
        pytest.param(BirkSong(2), Recurrence(), id="recurrence"),
        pytest.param(BirkSong(2), AuxiliaryODE(), id="auxiliary"),
        pytest.param(FullHistory(), None, id="full-history"),
    ],
)
def test_term_values_include_the_riemann_liouville_trace(
    representation,
    formulation,
) -> None:
    alpha, step_size = 0.5, 0.1
    mesh = fd.UnitIntervalMesh(2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    (x,) = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(1.0 + x)
    initial = u.copy(deepcopy=True)
    test = fd.TestFunction(space)
    residual = (
        fd.inner(RiemannLiouvilleDerivative(u, alpha), test) + fd.inner(u, test)
    ) * fd.dx
    options = {} if formulation is None else {"formulation": formulation}
    stepper = TimeMemoryStepper(
        residual,
        representation,
        fd.Constant(0.0),
        fd.Constant(step_size),
        u,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        **options,
    )
    stepper.advance()
    (value,) = stepper.term_values
    weight = first_step_implicit_weight(representation, formulation, alpha, step_size)
    trace = step_size ** (-alpha) / gamma(1.0 - alpha)
    assert fd.norm(value - weight * (u - initial) - trace * initial) < 1.0e-12
    assert fd.norm(value + u) < 1.0e-12


@pytest.mark.verification
@pytest.mark.parametrize("representation,formulation", TIME_VARIANTS)
def test_term_values_keep_the_last_accepted_step_after_a_failed_solve(
    representation,
    formulation,
) -> None:
    mesh = fd.UnitIntervalMesh(1)
    _, _, _, stepper = make_stepper(
        mesh,
        representation,
        formulation,
        solver_parameters={"snes_max_it": 0},
    )
    with pytest.raises(fd.ConvergenceError):
        stepper.advance()
    assert stepper.solver_stats()["failures"] == 1
    assert fd.norm(stepper.term_values[0]) == 0.0
