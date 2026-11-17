"""Solves whose Jacobian contains a fractional operator with Dirichlet bcs.

SUSPECTED-FIREDRAKE-BUG(action-bcs): the strict xfail test below is a tripwire
for a suspected Firedrake bug. It starts to pass, and strict mode then fails
it, if Firedrake's assembled default solves the steady problem.
"""

from __future__ import annotations

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    BirkSong,
    CaputoDerivative,
    RieszFractionalLaplacian,
    SpectralFractionalLaplacian,
    TimeMemoryStepper,
)

OPERATORS = ["spectral", "riesz"]


def dirichlet_operator(kind: str, u, bc):
    if kind == "spectral":
        return SpectralFractionalLaplacian(
            u,
            0.4,
            bcs=bc,
            shift_cache="all",
            shift_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
        )
    return RieszFractionalLaplacian(u, 0.6, bcs=bc)


def steady_problem(kind: str):
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    test = fd.TestFunction(space)
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    residual = (
        fd.inner(dirichlet_operator(kind, u, bc), test)
        - fd.inner(fd.Constant(1.0), test)
    ) * fd.dx
    return space, u, bc, residual


@pytest.mark.verification
@pytest.mark.parametrize("kind", OPERATORS)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "SUSPECTED-FIREDRAKE-BUG(action-bcs): suspected Firedrake bug in "
        "in-place Action(Matrix, Matrix)"
    ),
)
def test_steady_dirichlet_solve_with_firedrake_default_parameters(kind: str) -> None:
    _, u, bc, residual = steady_problem(kind)
    fd.solve(residual == 0, u, bcs=bc)


@pytest.mark.verification
@pytest.mark.parametrize("kind", OPERATORS)
def test_time_step_with_default_parameters_matches_matrix_free(kind: str) -> None:
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    test = fd.TestFunction(space)
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    matrix_free = {
        "snes_type": "ksponly",
        "mat_type": "matfree",
        "ksp_type": "gmres",
        "ksp_rtol": 1.0e-14,
        "ksp_atol": 1.0e-30,
        "pc_type": "python",
        "pc_python_type": "firedrake.MassInvPC",
    }
    solutions = []
    for parameters in (None, matrix_free):
        u = fd.Function(space).interpolate(fd.sin(fd.pi * x) * fd.sin(fd.pi * y))
        time = fd.Constant(0.0)
        residual = (
            fd.inner(CaputoDerivative(u, 0.5), test)
            + fd.inner(dirichlet_operator(kind, u, bc), test)
            - fd.inner(fd.Constant(1.0), test)
        ) * fd.dx
        stepper = TimeMemoryStepper(
            residual,
            BirkSong(16),
            time,
            fd.Constant(0.05),
            u,
            bcs=bc,
            solver_parameters=parameters,
        )
        stepper.advance()
        solutions.append(u.dat.data_ro.copy())
    default, reference = solutions
    assert np.max(np.abs(reference)) > 0.5
    assert np.max(np.abs(default - reference)) < 1.0e-12
    assert np.all(default[bc.nodes] == 0.0)
