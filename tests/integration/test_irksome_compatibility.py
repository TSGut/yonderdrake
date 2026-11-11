"""Optional composition with Irksome's classical time steppers."""

from __future__ import annotations

from math import atan, cos, sin

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")
irksome = pytest.importorskip("irksome")

from yonderdrake import (  # noqa: E402
    RieszFractionalLaplacian,
    SpectralFractionalLaplacian,
)


@pytest.mark.verification
def test_spectral_fractional_laplacian_inside_irksome_dt_form() -> None:
    mesh = fd.UnitIntervalMesh(8)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x = fd.SpatialCoordinate(mesh)[0]
    u = fd.Function(space, name="u").interpolate(fd.sin(fd.pi * x))
    initial = u.copy(deepcopy=True)
    test = fd.TestFunction(space)
    boundary = fd.DirichletBC(space, 0.0, "on_boundary")
    time = fd.Constant(0.0)
    dt = fd.Constant(0.02)

    spatial = SpectralFractionalLaplacian(
        u,
        0.6,
        bcs=boundary,
        sinc_truncation_target=1.0e-8,
        shift_cache="all",
        shift_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    spatial_initial = fd.assemble(spatial)
    eigenvalue = float(
        fd.assemble(fd.inner(spatial_initial, initial) * fd.dx)
        / fd.assemble(fd.inner(initial, initial) * fd.dx)
    )
    residual = (fd.inner(irksome.Dt(u), test) + fd.inner(spatial, test)) * fd.dx
    stepper = irksome.TimeStepper(
        residual,
        irksome.GaussLegendre(1),
        time,
        dt,
        u,
        bcs=boundary,
        solver_parameters={
            "mat_type": "matfree",
            "snes_type": "ksponly",
            "ksp_type": "gmres",
            "ksp_rtol": 1.0e-11,
            "pc_type": "none",
        },
    )
    stepper.advance()

    step_size = float(dt)
    amplification = (1.0 - 0.5 * step_size * eigenvalue) / (
        1.0 + 0.5 * step_size * eigenvalue
    )
    expected = initial.copy(deepcopy=True)
    expected *= amplification
    assert fd.norm(u - expected) < 2.0e-7
    assert np.allclose(u.dat.data_ro[boundary.nodes], 0.0)


@pytest.mark.verification
def test_vector_cg2_spectral_operator_inside_irksome_dt_form() -> None:
    mesh = fd.UnitIntervalMesh(4)
    space = fd.VectorFunctionSpace(mesh, "CG", 2, dim=2)
    x = fd.SpatialCoordinate(mesh)[0]
    u = fd.Function(space, name="u").interpolate(
        fd.as_vector(
            (
                fd.sin(fd.pi * x),
                0.4 * fd.sin(fd.pi * x),
            )
        )
    )
    test = fd.TestFunction(space)
    boundary = fd.DirichletBC(
        space,
        fd.as_vector((0.0, 0.0)),
        "on_boundary",
    )
    time = fd.Constant(0.0)
    dt = fd.Constant(0.01)
    spatial = SpectralFractionalLaplacian(
        u,
        0.7,
        bcs=boundary,
        sinc_truncation_target=1.0e-7,
        shift_cache="all",
        shift_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    rotated = fd.as_vector((-spatial[1], spatial[0]))
    residual = fd.inner(irksome.Dt(u) + rotated, test) * fd.dx
    stepper = irksome.TimeStepper(
        residual,
        irksome.GaussLegendre(1),
        time,
        dt,
        u,
        bcs=boundary,
        solver_parameters={
            "mat_type": "matfree",
            "snes_type": "ksponly",
            "ksp_type": "gmres",
            "ksp_rtol": 1.0e-10,
            "pc_type": "python",
            "pc_python_type": "firedrake.MassInvPC",
            "Mp_pc_type": "lu",
        },
    )
    initial = u.copy(deepcopy=True)
    applied = fd.assemble(spatial)
    eigenvalue = float(
        fd.assemble(fd.inner(applied[0], initial[0]) * fd.dx)
        / fd.assemble(fd.inner(initial[0], initial[0]) * fd.dx)
    )
    stepper.advance()

    # The rotated operator is skew-adjoint in the mass inner product, so the
    # midpoint rule conserves the norm exactly, and on the near-eigenvector
    # sin(pi x) it rotates the pair by -2 atan(lambda dt / 2). The interpolant
    # is not an exact discrete eigenvector (relative residual 5e-3); measured
    # rotation error 2.6e-4 against a 4.9e-2 rotation.
    assert abs(fd.norm(u) - fd.norm(initial)) < 1.0e-9 * fd.norm(initial)
    angle = -2.0 * atan(0.5 * eigenvalue * float(dt))
    expected = fd.Function(space)
    expected.sub(0).assign(cos(angle) * initial.sub(0) - sin(angle) * initial.sub(1))
    expected.sub(1).assign(sin(angle) * initial.sub(0) + cos(angle) * initial.sub(1))
    assert fd.norm(u - initial) > 0.5 * abs(angle) * fd.norm(initial)
    assert fd.norm(u - expected) < 1.0e-3 * fd.norm(initial)
    assert np.allclose(u.dat.data_ro[boundary.nodes], 0.0)


@pytest.mark.verification
def test_riesz_fractional_laplacian_inside_irksome_dt_form() -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space, name="u").interpolate(fd.sin(fd.pi * x) * fd.sin(fd.pi * y))
    initial = u.copy(deepcopy=True)
    test = fd.TestFunction(space)
    boundary = fd.DirichletBC(space, 0.0, "on_boundary")
    time = fd.Constant(0.0)
    dt = fd.Constant(0.01)
    spatial = RieszFractionalLaplacian(
        u,
        0.6,
        bcs=boundary,
        assembly="hmatrix",
        target_quadrature_degree=2,
        compression_tolerance=1.0e-3,
        leaf_size=4,
    )
    # With one interior degree of freedom the operator acts as a scalar
    # lambda, so RadauIIA(1) (backward Euler) must give u0 / (1 + dt lambda).
    assert space.dim() - len(boundary.nodes) == 1
    applied = fd.assemble(spatial)
    eigenvalue = float(
        fd.assemble(fd.inner(applied, initial) * fd.dx)
        / fd.assemble(fd.inner(initial, initial) * fd.dx)
    )
    residual = (fd.inner(irksome.Dt(u), test) + fd.inner(spatial, test)) * fd.dx
    stepper = irksome.TimeStepper(
        residual,
        irksome.RadauIIA(1),
        time,
        dt,
        u,
        bcs=boundary,
        solver_parameters={
            "mat_type": "matfree",
            "snes_type": "ksponly",
            "ksp_type": "gmres",
            "ksp_rtol": 1.0e-10,
            "pc_type": "none",
        },
    )
    stepper.advance()

    expected = initial.copy(deepcopy=True)
    expected *= 1.0 / (1.0 + float(dt) * eigenvalue)
    assert eigenvalue > 1.0
    assert fd.norm(u - expected) < 1.0e-9 * fd.norm(initial)
    assert np.allclose(u.dat.data_ro[boundary.nodes], 0.0)
