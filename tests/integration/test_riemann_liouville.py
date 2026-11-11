"""Verification of the left Riemann-Liouville time derivative."""

from __future__ import annotations

import copy
from math import gamma

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    AuxiliaryODE,
    BirkSong,
    CaputoDerivative,
    Diethelm2008,
    FastObliviousCQ,
    FullHistory,
    LubichCQ,
    Recurrence,
    RiemannLiouvilleDerivative,
    TimeMemoryStepper,
)

DIRECT_METHODS = [
    pytest.param(FullHistory(), id="full-history"),
    pytest.param(LubichCQ(order="bdf1"), id="lubich-bdf1"),
    pytest.param(LubichCQ(order="bdf2"), id="lubich-bdf2"),
    pytest.param(
        FastObliviousCQ(num_levels=4, nodes_per_level=4, direct_steps=6),
        id="fast-cq",
    ),
]


def make_constant_problem(
    representation,
    formulation,
    *,
    initial_value: float = 2.0,
    lower_limit: float = 0.0,
    step_size: float = 0.1,
):
    alpha = 0.6
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space, name="u").assign(initial_value)
    v = fd.TestFunction(space)
    t = fd.Constant(lower_limit)
    dt = fd.Constant(step_size)
    source = fd.Constant(0.0)
    residual = (
        fd.inner(RiemannLiouvilleDerivative(u, alpha), v)
        + fd.inner(u, v)
        - fd.inner(source, v)
    ) * fd.dx
    stepper = TimeMemoryStepper(
        residual,
        representation,
        t,
        dt,
        u,
        formulation=formulation,
        solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    return alpha, u, t, dt, source, stepper


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation,formulation",
    [
        pytest.param(representation, formulation, id=f"{name}-{scheme}")
        for name, representation in (
            ("birk-song", BirkSong(8)),
            ("diethelm2008", Diethelm2008(8)),
        )
        for scheme, formulation in (
            ("recurrence", Recurrence()),
            ("backward-euler", AuxiliaryODE(scheme="backward_euler")),
            ("trapezoidal", AuxiliaryODE(scheme="trapezoidal")),
        )
    ]
    + [
        pytest.param(method.values[0], None, id=method.id)
        for method in DIRECT_METHODS
    ],
)
def test_constant_has_exact_riemann_liouville_derivative(
    representation,
    formulation,
) -> None:
    initial_value = 2.0
    alpha, u, t, dt, source, stepper = make_constant_problem(
        representation,
        formulation,
        initial_value=initial_value,
    )
    for index in range(1, 4):
        elapsed = index * float(dt)
        source.assign(
            initial_value * elapsed ** (-alpha) / gamma(1.0 - alpha)
            + initial_value
        )
        stepper.advance()
        t.assign(t + dt)

    assert fd.norm(u - initial_value) < 2.0e-11
    assert all(fd.norm(mode) < 2.0e-11 for mode in stepper.history)


@pytest.mark.verification
@pytest.mark.parametrize(
    "representation",
    [pytest.param(BirkSong(8), id="birk-song"), *DIRECT_METHODS],
)
def test_riemann_liouville_matches_caputo_with_analytic_trace(
    representation,
) -> None:
    # With u(t0) = u0 the two markers differ by u0 (t - t0)^-a / Gamma(1-a)
    # exactly, so moving that term into the forcing must reproduce the Caputo
    # solve to rounding for every discretization of the Caputo part.
    alpha = 0.6
    initial_value = 2.0
    mesh = fd.UnitIntervalMesh(1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    solutions = []
    for marker in (CaputoDerivative, RiemannLiouvilleDerivative):
        u = fd.Function(space, name="u").assign(initial_value)
        v = fd.TestFunction(space)
        t = fd.Constant(0.0)
        dt = fd.Constant(0.05)
        forcing = 2.0 * t ** (2.0 - alpha) / gamma(3.0 - alpha)
        if marker is RiemannLiouvilleDerivative:
            forcing = forcing + initial_value * t ** (-alpha) / gamma(1.0 - alpha)
        residual = (
            fd.inner(marker(u, alpha), v)
            + fd.inner(u, v)
            - fd.inner(forcing + initial_value + t**2, v)
        ) * fd.dx
        stepper = TimeMemoryStepper(
            residual,
            representation,
            t,
            dt,
            u,
            solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
        for _ in range(6):
            stepper.advance()
            t.assign(t + dt)
        solutions.append(u.copy(deepcopy=True))
    caputo, riemann = solutions
    assert fd.norm(riemann - caputo) < 1.0e-10 * fd.norm(caputo)


@pytest.mark.verification
def test_reset_changes_lower_limit_and_initial_trace() -> None:
    alpha, u, t, dt, source, stepper = make_constant_problem(
        BirkSong(8),
        Recurrence(),
    )
    stepper.reset(3.0, t0=1.25)
    elapsed = float(dt)
    source.assign(3.0 * elapsed ** (-alpha) / gamma(1.0 - alpha) + 3.0)
    stepper.advance()

    assert float(t) == pytest.approx(1.25)
    assert fd.norm(u - 3.0) < 2.0e-11


@pytest.mark.verification
@pytest.mark.parametrize(
    "formulation",
    [Recurrence(), AuxiliaryODE(scheme="backward_euler")],
)
def test_checkpoint_preserves_lower_limit_and_initial_trace(formulation) -> None:
    # An unforced relaxation keeps the modes non-trivial; the restarted
    # stepper is built with a different initial value and lower limit, so
    # the restored trace, lower limit and modes all have to be right.
    alpha, u_a, t_a, dt_a, source_a, uninterrupted = make_constant_problem(
        Diethelm2008(6),
        formulation,
        initial_value=1.5,
        lower_limit=0.4,
    )
    for _ in range(2):
        uninterrupted.advance()
        t_a.assign(t_a + dt_a)
    assert fd.norm(u_a - 1.5) > 0.1
    assert max(fd.norm(mode) for mode in uninterrupted.history) > 1.0e-3
    state = copy.deepcopy(uninterrupted.checkpoint_state())

    _, u_b, t_b, dt_b, source_b, restarted = make_constant_problem(
        Diethelm2008(6),
        formulation,
        initial_value=99.0,
        lower_limit=0.9,
    )
    restarted.restore_checkpoint(state)
    assert float(t_b) == pytest.approx(float(t_a))
    assert float(dt_b) == pytest.approx(float(dt_a))
    for _ in range(2):
        uninterrupted.advance()
        restarted.advance()
        t_a.assign(t_a + dt_a)
        t_b.assign(t_b + dt_b)

    np.testing.assert_allclose(u_a.dat.data_ro, u_b.dat.data_ro, atol=2.0e-11)
    for mode_a, mode_b in zip(
        uninterrupted.history,
        restarted.history,
        strict=True,
    ):
        np.testing.assert_allclose(
            mode_a.dat.data_ro,
            mode_b.dat.data_ro,
            atol=2.0e-11,
        )


@pytest.mark.verification
def test_checkpoint_rejects_a_different_fractional_operator() -> None:
    _, _, _, _, _, stepper = make_constant_problem(
        BirkSong(4),
        Recurrence(),
    )
    state = stepper.checkpoint_state()
    state["operator_kinds"] = ("caputo",)
    with pytest.raises(ValueError, match="operators do not match"):
        stepper.restore_checkpoint(state)
