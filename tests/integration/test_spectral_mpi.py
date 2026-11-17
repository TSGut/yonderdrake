"""Two- and four-rank checks for distributed spectral shifted solves."""

from __future__ import annotations

import pytest

fd = pytest.importorskip("firedrake")

from mpi4py import MPI  # noqa: E402

from yonderdrake import SpectralFractionalLaplacian  # noqa: E402


def assert_distributed_linearization(
    space,
    u,
    operator,
    direction,
) -> None:
    jacobian = fd.derivative(operator, u, fd.TrialFunction(space))
    action = fd.assemble(fd.action(jacobian, direction))
    matrix = fd.assemble(jacobian)
    matrix_action = fd.Function(space)
    with direction.dat.vec_ro as source, matrix_action.dat.vec as target:
        matrix.petscmat.mult(source, target)
    assert fd.norm(action - matrix_action) < 2.0e-8

    test = fd.TestFunction(space)
    covector = fd.assemble(fd.inner(direction, test) * fd.dx)
    adjoint = fd.assemble(fd.action(fd.adjoint(jacobian), covector))
    reference = fd.Cofunction(space.dual())
    with covector.dat.vec_ro as source, reference.dat.vec as target:
        matrix.petscmat.multTranspose(source, target)
    with adjoint.dat.vec_ro as actual, reference.dat.vec_ro as expected:
        difference = actual.copy()
        difference.axpy(-1.0, expected)
        assert difference.norm() < 2.0e-8


def distributed_spectral_check(expected_size: int) -> None:
    mesh = fd.UnitSquareMesh(4, 4)
    assert mesh.comm.size == expected_size
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(fd.sin(fd.pi * x) * fd.sin(fd.pi * y))
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    order = 0.4
    operator = SpectralFractionalLaplacian(
        u,
        order,
        bcs=bc,
        sinc_truncation_target=1.0e-4,
        shift_cache="all",
        shift_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    action = fd.assemble(operator)
    continuum = fd.Function(space).interpolate((2.0 * fd.pi**2) ** order * u)
    relative_error = fd.norm(action - continuum) / fd.norm(continuum)
    assert relative_error < 0.1
    fd.assemble(operator)
    assert operator.diagnostics()["cache_reuses"] == 1
    direction = fd.Function(space).interpolate(
        (1.0 + x) * fd.sin(fd.pi * x) * fd.sin(fd.pi * y)
    )
    assert_distributed_linearization(space, u, operator, direction)

    neumann_mode = fd.Function(space).interpolate(fd.cos(fd.pi * x))
    neumann_operator = SpectralFractionalLaplacian(
        neumann_mode,
        order,
        sinc_truncation_target=1.0e-4,
        shift_cache="all",
        shift_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    neumann_action = fd.assemble(neumann_operator)
    neumann_continuum = fd.Function(space).interpolate(
        (fd.pi**2) ** order * neumann_mode
    )
    neumann_error = fd.norm(neumann_action - neumann_continuum) / fd.norm(
        neumann_continuum
    )
    assert neumann_error < 0.1

    constant = fd.Function(space).assign(1.0)
    constant_action = fd.assemble(
        SpectralFractionalLaplacian(
            constant,
            order,
            sinc_truncation_target=1.0e-4,
            shift_cache="all",
            shift_solver_parameters={
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        )
    )
    assert fd.norm(constant_action) < 2.0e-9


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
def test_distributed_spectral_two_ranks() -> None:
    distributed_spectral_check(2)


@pytest.mark.parallel(nprocs=4)
@pytest.mark.verification
def test_distributed_spectral_four_ranks() -> None:
    distributed_spectral_check(4)


@pytest.mark.parallel(nprocs=4)
@pytest.mark.verification
def test_exterior_bcs_validate_collectively_four_ranks() -> None:
    # Interior ranks of a partitioned interval own no boundary nodes, so the
    # rank-local node sets disagree and the validation must be collective.
    mesh = fd.UnitIntervalMesh(16)
    assert mesh.comm.size == 4
    space = fd.FunctionSpace(mesh, "CG", 1)
    local_boundary_nodes = fd.DirichletBC(space, 0.0, "on_boundary").nodes.size
    assert mesh.comm.allreduce(local_boundary_nodes, op=MPI.MIN) == 0
    u = fd.Function(space)
    options = {
        "sinc_truncation_target": 1.0e-4,
        "shift_solver_parameters": {"ksp_type": "preonly", "pc_type": "lu"},
    }

    operator = SpectralFractionalLaplacian(
        u,
        0.5,
        bcs=fd.DirichletBC(space, 0.0, "on_boundary"),
        **options,
    )
    assert fd.norm(fd.assemble(operator)) == 0.0

    inhomogeneous = fd.Function(space)
    values = inhomogeneous.dat.data
    if mesh.comm.rank == 1 and values.size:
        values[0] = 1.0
    with pytest.raises(ValueError, match="homogeneous"):
        SpectralFractionalLaplacian(
            u,
            0.5,
            bcs=fd.DirichletBC(space, inhomogeneous, "on_boundary"),
            **options,
        )
    with pytest.raises(ValueError, match="complete exterior boundary"):
        SpectralFractionalLaplacian(
            u,
            0.5,
            bcs=fd.DirichletBC(space, 0.0, 1),
            **options,
        )


@pytest.mark.parallel(nprocs=2)
@pytest.mark.unit
def test_spectral_rejects_discontinuous_space_two_ranks() -> None:
    mesh = fd.UnitSquareMesh(4, 4)
    assert mesh.comm.size == 2
    u = fd.Function(fd.FunctionSpace(mesh, "DG", 1))
    raised = False
    try:
        SpectralFractionalLaplacian(u, 0.5)
    except NotImplementedError as error:
        raised = "continuous Lagrange" in str(error)
    # Every rank must raise. A raise on one rank only would leave the other
    # rank waiting in the next collective call.
    assert mesh.comm.allreduce(raised, op=MPI.LAND)
