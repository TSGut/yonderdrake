"""Two- and four-rank checks for the distributed Riesz backends."""

from __future__ import annotations

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from mpi4py import MPI  # noqa: E402

from yonderdrake import RieszFractionalLaplacian  # noqa: E402
from yonderdrake.riesz.dense import unshared_facets  # noqa: E402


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
    assert fd.norm(action - matrix_action) < 3.0e-10

    test = fd.TestFunction(space)
    covector = fd.assemble(fd.inner(direction, test) * fd.dx)
    adjoint = fd.assemble(fd.action(fd.adjoint(jacobian), covector))
    reference = fd.Cofunction(space.dual())
    with covector.dat.vec_ro as source, reference.dat.vec as target:
        matrix.petscmat.multTranspose(source, target)
    with adjoint.dat.vec_ro as actual, reference.dat.vec_ro as expected:
        difference = actual.copy()
        difference.axpy(-1.0, expected)
        assert difference.norm() < 3.0e-10


def distributed_matfree_check(expected_size: int) -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    assert mesh.comm.size == expected_size
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(0.2 + x * (1.0 - y))
    operator = RieszFractionalLaplacian(
        u,
        0.3,
        assembly="matfree",
        source_evaluation="hybrid",
        source_quadrature_degree=8,
        target_quadrature_degree=3,
    )
    action = fd.assemble(operator)
    test = fd.TestFunction(space)
    distributed_weak = fd.assemble(fd.inner(action, test) * fd.dx)

    manager = operator.operator_data["manager"]
    # Exterior facets come from the mesh, so partition boundaries are not
    # fitted as domain boundary: the gathered mesh sees exactly the facets
    # no other cell shares, with the same local (opposite-vertex) indices.
    mesh_data = manager.backend.mesh_data
    assert mesh_data.exterior_facets == unshared_facets(mesh_data.geometry_cells)
    assert sum(len(cell_facets) for cell_facets in mesh_data.exterior_facets) == 8
    with u.dat.vec_ro as vector:
        start, end = vector.getOwnershipRange()
        local_values = np.asarray(vector.array_r).copy()
    parts = mesh.comm.allgather((start, end, local_values))
    coefficients = np.empty(space.dim())
    for part_start, part_end, values in parts:
        coefficients[part_start:part_end] = values
    serial_reference = manager.backend.apply(coefficients)

    with distributed_weak.dat.vec_ro as vector:
        local_start, local_end = vector.getOwnershipRange()
        np.testing.assert_allclose(
            vector.array_r,
            serial_reference[local_start:local_end],
            rtol=3.0e-11,
            atol=3.0e-11,
        )
    direction = fd.Function(space).interpolate(0.1 + x * y)
    assert_distributed_linearization(space, u, operator, direction)


def distributed_hmatrix_check(expected_size: int, degree: int) -> None:
    mesh = fd.UnitSquareMesh(4, 4)
    assert mesh.comm.size == expected_size
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(0.2 + x * (1.0 - y) + 0.1 * x * y)
    reference = fd.assemble(
        RieszFractionalLaplacian(
            u,
            0.3,
            assembly="matfree",
            source_evaluation="hybrid",
            source_quadrature_degree=8,
            target_quadrature_degree=3,
        )
    )
    operator = RieszFractionalLaplacian(
        u,
        0.3,
        assembly="hmatrix",
        source_evaluation="hybrid",
        source_quadrature_degree=8,
        target_quadrature_degree=3,
        compression_tolerance=1.0e-8,
        leaf_size=2,
    )
    action = fd.assemble(operator)
    assert fd.norm(action - reference) < 2.0e-7 * max(
        1.0,
        fd.norm(reference),
    )
    diagnostics = operator.diagnostics()
    assert diagnostics["distribution"] == "rank_block"
    assert diagnostics["replicated_source_dofs"] == 0
    assert diagnostics["admissible_blocks"] > 0
    if expected_size == 2:
        direction = fd.Function(space).interpolate(0.1 + x * y)
        assert_distributed_linearization(
            space,
            u,
            operator,
            direction,
        )
        # One reverse exchange, not one application per degree of freedom.
        assert operator.diagnostics()["transpose_applications"] == 1


def distributed_tetrahedral_hmatrix_check(expected_size: int, degree: int) -> None:
    mesh = fd.UnitCubeMesh(1, 1, 1)
    assert mesh.comm.size == expected_size
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y, z = fd.SpatialCoordinate(mesh)
    source = fd.Function(space).interpolate(
        0.2 + x * (1.0 - y) + 0.1 * z + 0.05 * x * z
    )
    reference = fd.assemble(
        RieszFractionalLaplacian(
            source,
            0.3,
            assembly="matfree",
            source_evaluation="hybrid",
            source_quadrature_degree=8,
            target_quadrature_degree=1,
        )
    )
    operator = RieszFractionalLaplacian(
        source,
        0.3,
        assembly="hmatrix",
        source_evaluation="hybrid",
        source_quadrature_degree=8,
        target_quadrature_degree=1,
        compression_tolerance=1.0e-8,
        leaf_size=2,
    )
    action = fd.assemble(operator)
    assert fd.norm(action - reference) < 3.0e-10 * max(
        1.0,
        fd.norm(reference),
    )
    diagnostics = operator.diagnostics()
    assert diagnostics["distribution"] == "rank_block"
    assert diagnostics["replicated_source_dofs"] == 0
    direction = fd.Function(space).interpolate(0.1 + x * y - 0.2 * z)
    assert_distributed_linearization(space, source, operator, direction)
    assert operator.diagnostics()["transpose_applications"] == 1


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
def test_distributed_matfree_two_ranks() -> None:
    distributed_matfree_check(2)


@pytest.mark.parallel(nprocs=4)
@pytest.mark.verification
def test_distributed_matfree_four_ranks() -> None:
    distributed_matfree_check(4)


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_distributed_hmatrix_two_ranks(degree: int) -> None:
    distributed_hmatrix_check(2, degree)


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_distributed_tetrahedral_hmatrix_two_ranks(degree: int) -> None:
    distributed_tetrahedral_hmatrix_check(2, degree)


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
def test_dense_backend_rejects_distributed_mesh() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    with pytest.raises(NotImplementedError, match="serial execution"):
        RieszFractionalLaplacian(
            fd.Function(space),
            0.3,
            assembly="dense",
        )


@pytest.mark.parallel(nprocs=4)
@pytest.mark.verification
def test_distributed_hmatrix_four_ranks() -> None:
    distributed_hmatrix_check(4, 1)


@pytest.mark.parallel(nprocs=4)
@pytest.mark.verification
def test_exterior_bcs_validate_collectively_four_ranks() -> None:
    # Boundary values and node sets are rank-local. The inhomogeneity below
    # lives on one rank only, and the partial marker is owned by at most two
    # ranks, so the other ranks accept the conditions locally and must be told
    # collectively; a rank-local verdict would deadlock in the first collective
    # call of the operator build.
    mesh = fd.RectangleMesh(8, 2, 4.0, 1.0)
    assert mesh.comm.size == 4
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(x * (4.0 - x) * y * (1.0 - y))
    options = {
        "assembly": "matfree",
        "source_evaluation": "hybrid",
        "source_quadrature_degree": 8,
        "target_quadrature_degree": 3,
    }

    # A Function-valued homogeneous condition is accepted, and the assembled
    # action vanishes on every rank's boundary nodes.
    zero = fd.Function(space)
    operator = RieszFractionalLaplacian(
        u,
        0.7,
        bcs=fd.DirichletBC(space, zero, "on_boundary"),
        **options,
    )
    action = fd.assemble(operator)
    boundary = fd.DirichletBC(space, 0.0, "on_boundary").nodes
    local_values = np.asarray(action.dat.data_ro)
    owned = boundary[boundary < local_values.size]
    np.testing.assert_allclose(local_values[owned], 0.0)
    assert fd.norm(action) > 0.0

    inhomogeneous = fd.Function(space)
    values = inhomogeneous.dat.data
    if mesh.comm.rank == 1 and values.size:
        values[0] = 1.0
    assert mesh.comm.allreduce(int(np.any(values != 0.0)), op=MPI.SUM) == 1
    with pytest.raises(ValueError, match="homogeneous"):
        RieszFractionalLaplacian(
            u,
            0.7,
            bcs=fd.DirichletBC(space, inhomogeneous, "on_boundary"),
            **options,
        )
    with pytest.raises(ValueError, match="complete exterior boundary"):
        RieszFractionalLaplacian(
            u,
            0.7,
            bcs=fd.DirichletBC(space, 0.0, 1),
            **options,
        )
    with pytest.raises(ValueError, match="bcs is required"):
        RieszFractionalLaplacian(u, 0.7, **options)
    # Below s = 1/2 the trace is free and no condition is needed.
    assert fd.norm(fd.assemble(RieszFractionalLaplacian(u, 0.3, **options))) > 0.0


@pytest.mark.parallel(nprocs=2)
@pytest.mark.verification
def test_distributed_regional_two_ranks() -> None:
    from yonderdrake import RegionalFractionalLaplacian

    mesh = fd.UnitSquareMesh(3, 3)
    assert mesh.comm.size == 2
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(0.2 + x * (1.0 - y))
    operator = RegionalFractionalLaplacian(
        u,
        0.7,
        assembly="matfree",
        source_quadrature_degree=8,
        target_quadrature_degree=3,
    )
    test = fd.TestFunction(space)
    distributed_weak = fd.assemble(fd.inner(fd.assemble(operator), test) * fd.dx)
    manager = operator.operator_data["manager"]
    with u.dat.vec_ro as vector:
        start, end = vector.getOwnershipRange()
        local_values = np.asarray(vector.array_r).copy()
    coefficients = np.empty(space.dim())
    for part_start, part_end, values in mesh.comm.allgather((start, end, local_values)):
        coefficients[part_start:part_end] = values
    # The serial reference: C = S - diag(S 1) from the gathered backend.
    backend = manager.backend
    ones = np.ones(space.dim())
    cells = range(len(backend.mesh_data.cell_dofs))
    row_sums = 0.5 * (
        backend.apply_owned(ones, cells) + backend.apply_transpose_owned(ones, cells)
    )
    serial_reference = (
        0.5
        * (
            backend.apply_owned(coefficients, cells)
            + backend.apply_transpose_owned(coefficients, cells)
        )
        - row_sums * coefficients
    )
    with distributed_weak.dat.vec_ro as vector:
        local_start, local_end = vector.getOwnershipRange()
        np.testing.assert_allclose(
            vector.array_r,
            serial_reference[local_start:local_end],
            rtol=3.0e-11,
            atol=3.0e-12,
        )
    constant = fd.assemble(
        fd.inner(
            fd.assemble(
                RegionalFractionalLaplacian(
                    fd.Function(space).assign(1.0),
                    0.7,
                    target_quadrature_degree=3,
                )
            ),
            test,
        )
        * fd.dx
    )
    with constant.dat.vec_ro as vector:
        assert mesh.comm.allreduce(np.abs(vector.array_r).max(), op=MPI.MAX) < 1e-14
    hierarchical = RegionalFractionalLaplacian(
        u,
        0.7,
        assembly="hmatrix",
        source_quadrature_degree=8,
        target_quadrature_degree=3,
        compression_tolerance=1.0e-9,
        leaf_size=2,
    )
    hierarchical_weak = fd.assemble(fd.inner(fd.assemble(hierarchical), test) * fd.dx)
    assert hierarchical.diagnostics()["distribution"] == "rank_block"
    assert hierarchical.diagnostics()["admissible_blocks"] > 0
    with hierarchical_weak.dat.vec_ro as vector:
        local_start, local_end = vector.getOwnershipRange()
        np.testing.assert_allclose(
            vector.array_r,
            serial_reference[local_start:local_end],
            rtol=0.0,
            atol=2.0e-7 * np.abs(serial_reference).max(),
        )
    hierarchical_constant = fd.assemble(
        fd.inner(
            fd.assemble(
                RegionalFractionalLaplacian(
                    fd.Function(space).assign(1.0),
                    0.7,
                    assembly="hmatrix",
                    target_quadrature_degree=3,
                    leaf_size=2,
                )
            ),
            test,
        )
        * fd.dx
    )
    with hierarchical_constant.dat.vec_ro as vector:
        assert mesh.comm.allreduce(np.abs(vector.array_r).max(), op=MPI.MAX) < 1e-14
