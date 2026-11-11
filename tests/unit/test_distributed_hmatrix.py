"""Distributed H-matrix data preparation without Firedrake."""

from __future__ import annotations

import numpy as np
import pytest

MPI = pytest.importorskip("mpi4py").MPI

from tests.unit.test_riesz_hmatrix import structured_unit_square  # noqa: E402

from yonderdrake.riesz.dense import DenseRieszBackend, RieszMeshData  # noqa: E402
from yonderdrake.riesz.distributed_hmatrix import (  # noqa: E402
    DistributedColumn,
    DistributedDof,
    DistributedHierarchicalRieszBackend,
    PairEntryEvaluator,
    distribute_dofs,
    validate_geometry,
)
from yonderdrake.riesz.geometry import (  # noqa: E402
    TetrahedronGeometry,
    TriangleGeometry,
)
from yonderdrake.riesz.outer_quadrature import (  # noqa: E402
    tetrahedron_quadrature,
    triangle_quadrature,
)
from yonderdrake.riesz.triangle_action import (  # noqa: E402
    AffinePolynomial,
    SimplexPiece,
)


class SerialComm:
    rank = 0
    size = 1

    def __init__(self) -> None:
        self.broadcasts: list[object] = []

    def bcast(self, value, root):
        self.broadcasts.append(value)
        return value

    @staticmethod
    def alltoall(values):
        return values

    @staticmethod
    def allreduce(value):
        return value

    @staticmethod
    def allgather(value):
        return [value]


def triangle_piece() -> SimplexPiece:
    geometry = TriangleGeometry.from_vertices(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    )
    return SimplexPiece(
        geometry,
        AffinePolynomial(1.0, np.zeros(2)),
    )


def tetrahedron_piece() -> SimplexPiece:
    geometry = TetrahedronGeometry.from_vertices(
        np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
    )
    return SimplexPiece(
        geometry,
        AffinePolynomial(1.0, np.zeros(3)),
    )


@pytest.mark.unit
def test_distribute_dofs_builds_owned_support() -> None:
    piece = triangle_piece()
    records = distribute_dofs(
        SerialComm(),
        ((0, 1),),
        [(0, np.array([0.0, 0.0]), piece, ())],
        triangle_quadrature(2),
    )
    assert len(records) == 1
    assert records[0].global_index == 0
    assert records[0].support == (piece,)
    assert np.sum(records[0].row_weights) == pytest.approx(piece.geometry.area)


@pytest.mark.unit
def test_distribute_dofs_builds_three_dimensional_support() -> None:
    piece = tetrahedron_piece()
    records = distribute_dofs(
        SerialComm(),
        ((0, 1),),
        [(0, np.zeros(3), piece, ())],
        tetrahedron_quadrature(2),
    )
    assert records[0].coordinate.shape == (3,)
    assert records[0].support_lower.shape == (3,)
    assert np.sum(records[0].row_weights) == pytest.approx(
        piece.geometry.volume
    )
    validate_geometry(SerialComm(), [piece.geometry.vertices])
    with pytest.raises(ValueError, match="overlapping cell geometry"):
        validate_geometry(
            SerialComm(),
            [piece.geometry.vertices, piece.geometry.vertices],
        )


@pytest.mark.unit
def test_distribute_dofs_validates_ownership_and_support() -> None:
    piece = triangle_piece()
    with pytest.raises(ValueError, match="has no owner"):
        distribute_dofs(
            SerialComm(),
            ((0, 1),),
            [(1, np.array([0.0, 0.0]), piece, ())],
            triangle_quadrature(1),
        )
    with pytest.raises(RuntimeError, match="does not match PETSc ownership"):
        distribute_dofs(
            SerialComm(),
            ((0, 1),),
            [],
            triangle_quadrature(1),
        )


def serial_records(
    mesh: RieszMeshData,
    quadrature,
) -> tuple[DistributedDof, ...]:
    """Distribute every cell-basis piece of a serial mesh to the one rank."""
    contributions = []
    for cell, geometry, basis, facets in zip(
        mesh.cells,
        mesh.geometries,
        mesh.local_basis,
        mesh.exterior_facets,
        strict=True,
    ):
        for index, polynomial in zip(cell, basis, strict=True):
            contributions.append(
                (
                    int(index),
                    mesh.coordinates[index].copy(),
                    SimplexPiece(geometry, polynomial),
                    facets,
                )
            )
    return distribute_dofs(
        MPI.COMM_SELF,
        ((0, mesh.dimension),),
        contributions,
        quadrature,
    )


@pytest.mark.verification
def test_pair_evaluator_matches_dense_galerkin_entries() -> None:
    # DOF-support assembly (one row per owned DOF) against cell-pair
    # assembly; the two share the kernel but not the bookkeeping.
    coordinates, cells = structured_unit_square(3)
    mesh = RieszMeshData.build(coordinates, cells)
    quadrature = triangle_quadrature(3)
    order = 0.4
    dense = DenseRieszBackend(mesh, order, quadrature).assemble()
    assert np.linalg.norm(dense) > 0.1
    records = serial_records(mesh, quadrature)
    evaluator = PairEntryEvaluator(records, records, order)
    indices = np.arange(mesh.dimension)
    np.testing.assert_allclose(
        evaluator.block(indices, indices),
        dense,
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    assert evaluator.evaluation_count == mesh.dimension**2
    value = evaluator.entry(2, 5)
    assert evaluator.entry(2, 5) == value
    np.testing.assert_allclose(evaluator.column(np.array([2]), 5), [value])
    assert evaluator.evaluation_count == mesh.dimension**2


@pytest.mark.verification
@pytest.mark.parametrize("source_evaluation", ["endpoint", "hybrid"])
def test_distributed_backend_matches_dense_on_one_rank(
    source_evaluation: str,
) -> None:
    # The rank-block hierarchy with its request/response exchange, run on a
    # single rank, against the serial dense action and transpose. The hybrid
    # Gauss route at degree 6 agrees with the endpoint reference to 3e-11.
    coordinates, cells = structured_unit_square(3)
    mesh = RieszMeshData.build(coordinates, cells)
    quadrature = triangle_quadrature(3)
    order = 0.4
    dense = DenseRieszBackend(mesh, order, quadrature).assemble()
    backend = DistributedHierarchicalRieszBackend(
        MPI.COMM_SELF,
        serial_records(mesh, quadrature),
        order,
        quadrature,
        source_evaluation=source_evaluation,
        source_quadrature_degree=6,
        compression_tolerance=1.0e-10,
        admissibility=1.0,
        leaf_size=2,
    )
    rng = np.random.default_rng(7)
    coefficients = rng.standard_normal(mesh.dimension)
    weights = rng.standard_normal(mesh.dimension)
    expected = dense @ coefficients
    assert np.linalg.norm(expected) > 0.1
    np.testing.assert_allclose(
        backend.apply_local(coefficients),
        expected,
        rtol=1.0e-9,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        backend.apply_transpose_local(weights),
        dense.T @ weights,
        rtol=1.0e-9,
        atol=1.0e-10,
    )
    diagnostics = backend.diagnostics()
    assert diagnostics["admissible_blocks"] > 0
    assert diagnostics["transpose_applications"] == 1


@pytest.mark.unit
def test_validate_geometry_rejects_overlapping_cells() -> None:
    vertices = triangle_piece().geometry.vertices
    validate_geometry(SerialComm(), [vertices])
    with pytest.raises(ValueError, match="overlapping cell geometry"):
        validate_geometry(SerialComm(), [vertices, vertices])


@pytest.mark.unit
def test_distributed_backend_validates_local_coefficient_shape() -> None:
    piece = triangle_piece()
    records = distribute_dofs(
        SerialComm(),
        ((0, 1),),
        [(0, np.array([0.0, 0.0]), piece, ())],
        triangle_quadrature(1),
    )
    backend = DistributedHierarchicalRieszBackend(
        SerialComm(),
        records,
        0.3,
        triangle_quadrature(1),
        compression_tolerance=1.0e-6,
        admissibility=1.0,
        leaf_size=1,
    )
    with pytest.raises(ValueError, match="local coefficients must have shape"):
        backend.apply_local(np.empty(0))


@pytest.mark.unit
def test_distributed_backend_broadcasts_the_column_view_only() -> None:
    # Other ranks cluster and evaluate against a source DOF; they never use
    # its target quadrature, which is most of the record.
    piece = triangle_piece()
    comm = SerialComm()
    records = distribute_dofs(
        comm,
        ((0, 1),),
        [(0, np.array([0.0, 0.0]), piece, ())],
        triangle_quadrature(3),
    )
    DistributedHierarchicalRieszBackend(
        comm,
        records,
        0.3,
        triangle_quadrature(3),
        compression_tolerance=1.0e-6,
        admissibility=1.0,
        leaf_size=1,
    )
    assert len(comm.broadcasts) == 1
    (columns,) = comm.broadcasts
    assert isinstance(columns, tuple) and len(columns) == 1
    column = columns[0]
    assert type(column) is DistributedColumn
    assert column.support == (piece,)
    np.testing.assert_array_equal(column.coordinate, records[0].coordinate)
    np.testing.assert_array_equal(column.support_lower, records[0].support_lower)
    np.testing.assert_array_equal(column.support_upper, records[0].support_upper)
    assert not hasattr(column, "row_points")


@pytest.mark.unit
def test_distributed_backend_accepts_an_empty_rank() -> None:
    backend = DistributedHierarchicalRieszBackend(
        SerialComm(),
        (),
        0.3,
        triangle_quadrature(1),
        compression_tolerance=1.0e-6,
        admissibility=1.0,
        leaf_size=1,
    )
    assert backend.local_dofs == ()
