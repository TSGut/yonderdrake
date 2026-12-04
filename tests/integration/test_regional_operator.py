"""Firedrake integration tests for the regional fractional Laplacian."""

from __future__ import annotations

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    RegionalFractionalLaplacian,
    RieszFractionalLaplacian,
)

_GMRES = {
    "snes_type": "ksponly",
    "mat_type": "matfree",
    "ksp_type": "gmres",
    "ksp_rtol": 1.0e-12,
    "ksp_atol": 1.0e-14,
    "pc_type": "python",
    "pc_python_type": "firedrake.MassInvPC",
    "Mp_pc_type": "lu",
}


def _weak_matrix(space, order: float, **options) -> np.ndarray:
    """Assemble the weak operator column by column through the public API."""
    test = fd.TestFunction(space)
    columns = []
    for index in range(space.dim()):
        basis = fd.Function(space)
        basis.dat.data[index] = 1.0
        operator = RegionalFractionalLaplacian(basis, order, **options)
        columns.append(fd.assemble(fd.inner(operator, test) * fd.dx).dat.data_ro.copy())
    return np.column_stack(columns)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.7])
def test_regional_backends_agree_and_apply_the_conservative_matrix(
    order: float,
) -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(fd.sin(3 * x) + y**2)
    test = fd.TestFunction(space)
    actions = {}
    for assembly in ("dense", "matfree", "hmatrix"):
        operator = RegionalFractionalLaplacian(
            u, order, assembly=assembly, leaf_size=2, compression_tolerance=1.0e-10
        )
        actions[assembly] = fd.assemble(fd.inner(operator, test) * fd.dx).dat.data_ro
        assert operator.diagnostics()["realization"] == "regional"
    scale = np.abs(actions["dense"]).max()
    assert np.abs(actions["matfree"] - actions["dense"]).max() < 1.0e-12 * scale
    assert np.abs(actions["hmatrix"] - actions["dense"]).max() < 1.0e-7 * scale

    operator = RegionalFractionalLaplacian(u, order, assembly="dense")
    fd.assemble(operator)
    galerkin = operator.operator_data["manager"].backend.assemble()
    symmetric = 0.5 * (galerkin + galerkin.T)
    conservative = symmetric - np.diag(symmetric.sum(axis=1))
    weak = _weak_matrix(space, order, assembly="dense")
    np.testing.assert_allclose(weak, conservative, rtol=0.0, atol=1.0e-13 * scale)
    ones = np.ones(space.dim())
    assert np.abs(weak @ ones).max() < 1.0e-14 * np.abs(weak).max()
    assert np.abs(ones @ weak).max() < 1.0e-14 * np.abs(weak).max()
    eigenvalues = np.linalg.eigvalsh(weak)
    assert eigenvalues[0] > -1.0e-14 * eigenvalues[-1]
    assert eigenvalues[1] > 1.0e-3 * eigenvalues[-1]


@pytest.mark.verification
@pytest.mark.parametrize(
    ("make_mesh", "degree"),
    [
        (lambda: fd.UnitSquareMesh(2, 2), 2),
        (lambda: fd.UnitCubeMesh(1, 1, 1), 1),
    ],
)
def test_regional_constants_are_in_the_kernel(make_mesh, degree: int) -> None:
    mesh = make_mesh()
    space = fd.FunctionSpace(mesh, "CG", degree)
    test = fd.TestFunction(space)
    for order in (0.3, 0.7):
        actions = {}
        for assembly in ("dense", "matfree"):
            operator = RegionalFractionalLaplacian(
                fd.Function(space).assign(2.5),
                order,
                assembly=assembly,
                target_quadrature_degree=3,
            )
            actions[assembly] = fd.assemble(
                fd.inner(operator, test) * fd.dx
            ).dat.data_ro.copy()
        x = fd.SpatialCoordinate(mesh)
        field = fd.Function(space).interpolate(x[0] * x[1] + x[0] ** 2)
        operator = RegionalFractionalLaplacian(
            field, order, assembly="dense", target_quadrature_degree=3
        )
        scale = np.abs(fd.assemble(fd.inner(operator, test) * fd.dx).dat.data_ro).max()
        assert scale > 1.0e-2
        for values in actions.values():
            assert np.abs(values).max() < 1.0e-13 * scale


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.58, 0.8])
def test_regional_evolution_conserves_the_mean_and_dissipates_energy(
    order: float,
) -> None:
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    test = fd.TestFunction(space)
    u = fd.Function(space)
    bump = fd.exp(-20 * ((x - 0.3) ** 2 + (y - 0.6) ** 2))
    old = fd.Function(space).interpolate(bump)
    u.assign(old)
    operator = RegionalFractionalLaplacian(u, order, assembly="dense")
    step = fd.Constant(0.02)
    residual = ((u - old) / step * test + fd.inner(operator, test)) * fd.dx
    solver = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, u), solver_parameters=_GMRES
    )
    weak = _weak_matrix(space, order, assembly="dense")
    mass = fd.assemble(old * fd.dx)
    energies = [0.5 * old.dat.data_ro @ weak @ old.dat.data_ro]
    for _ in range(10):
        solver.solve()
        old.assign(u)
        energies.append(0.5 * u.dat.data_ro @ weak @ u.dat.data_ro)
    assert abs(fd.assemble(u * fd.dx) - mass) < 1.0e-12 * mass
    assert np.all(np.diff(energies) < 0.0)

    # A balanced source from zero initial data keeps the mean at zero.
    source = fd.Function(space).interpolate(
        fd.exp(-30 * ((x - 0.25) ** 2 + (y - 0.25) ** 2))
        - fd.exp(-30 * ((x - 0.75) ** 2 + (y - 0.7) ** 2))
    )
    source -= fd.assemble(source * fd.dx)
    u.assign(0.0)
    old.assign(0.0)
    forced = residual - source * test * fd.dx
    solver = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(forced, u), solver_parameters=_GMRES
    )
    for _ in range(5):
        solver.solve()
        old.assign(u)
    assert abs(fd.assemble(u * fd.dx)) < 1.0e-12 * fd.norm(u)
    assert fd.norm(u) > 1.0e-3


@pytest.mark.verification
def test_regional_steady_neumann_solve_with_the_constant_nullspace() -> None:
    order = 0.58
    mesh = fd.UnitSquareMesh(4, 4)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    test = fd.TestFunction(space)
    source = fd.Function(space).interpolate(
        fd.exp(-30 * ((x - 0.25) ** 2 + (y - 0.25) ** 2))
        - fd.exp(-30 * ((x - 0.75) ** 2 + (y - 0.7) ** 2))
    )
    source -= fd.assemble(source * fd.dx)
    u = fd.Function(space)
    operator = RegionalFractionalLaplacian(u, order, assembly="dense")
    nullspace = fd.VectorSpaceBasis(constant=True, comm=mesh.comm)
    fd.solve(
        (fd.inner(operator, test) - source * test) * fd.dx == 0,
        u,
        nullspace=nullspace,
        transpose_nullspace=nullspace,
        solver_parameters=_GMRES,
    )
    u -= fd.assemble(u * fd.dx)
    weak = _weak_matrix(space, order, assembly="dense")
    load = fd.assemble(source * test * fd.dx).dat.data_ro
    residual = weak @ u.dat.data_ro - load
    assert np.linalg.norm(residual) < 1.0e-10 * np.linalg.norm(load)
    assert abs(fd.assemble(u * fd.dx)) < 1.0e-14
    assert fd.norm(u) > 1.0e-2


@pytest.mark.verification
def test_regional_dirichlet_realization_restricts_the_neumann_matrix() -> None:
    order = 0.7
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", 1)
    boundary = fd.DirichletBC(space, 0.0, "on_boundary")
    interior = np.setdiff1d(np.arange(space.dim()), boundary.nodes)
    neumann = _weak_matrix(space, order, assembly="dense")
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(x * (1 - x) * y * (1 - y))
    operator = RegionalFractionalLaplacian(u, order, assembly="dense", bcs=boundary)
    weak = fd.assemble(fd.inner(operator, fd.TestFunction(space)) * fd.dx).dat.data_ro
    np.testing.assert_allclose(
        weak[interior],
        (neumann @ u.dat.data_ro)[interior],
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    assert np.all(fd.assemble(operator).dat.data_ro[boundary.nodes] == 0.0)


@pytest.mark.unit
def test_regional_validation() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    # No order requires bcs, unlike the zero-exterior operator.
    operator = RegionalFractionalLaplacian(u, 0.9)
    assert operator.diagnostics()["realization"] == "regional"
    assert RieszFractionalLaplacian(u, 0.3).diagnostics()["realization"] == (
        "zero_exterior"
    )
    with pytest.raises(ValueError, match="0 < s < 1"):
        RegionalFractionalLaplacian(u, 1.0)
    with pytest.raises(ValueError, match="assembly"):
        RegionalFractionalLaplacian(u, 0.5, assembly="fmm")
    with pytest.raises(TypeError, match="DirichletBC"):
        RegionalFractionalLaplacian(u, 0.5, bcs=object())
    vector = fd.VectorFunctionSpace(mesh, "CG", 1)
    with pytest.raises(NotImplementedError, match="RegionalFractionalLaplacian"):
        RegionalFractionalLaplacian(fd.Function(vector), 0.5)
