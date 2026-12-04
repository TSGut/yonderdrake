"""Tests for Riesz source-evaluation routing."""

from __future__ import annotations

import numpy as np
import pytest

from yonderdrake.riesz.dense import DenseRieszBackend, RieszMeshData
from yonderdrake.riesz.geometry import TetrahedronGeometry, TriangleGeometry
from yonderdrake.riesz.matfree import MatrixFreeRieszBackend
from yonderdrake.riesz.outer_quadrature import triangle_quadrature
from yonderdrake.riesz.source_evaluation import (
    PreparedSourcePiece,
    SourceActionEvaluator,
    SourceEvaluation,
)
from yonderdrake.riesz.tetrahedron_action import (
    _tetrahedron_actions_many_unchecked,
    _tetrahedron_piece_action_many_unchecked,
)
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    _triangle_boundary_actions_many,
)


def source_piece() -> SimplexPiece:
    geometry = TriangleGeometry.from_vertices([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return SimplexPiece(
        geometry,
        AffinePolynomial(0.7, np.array([0.2, -0.1])),
    )


def tetrahedron_source_piece() -> SimplexPiece:
    geometry = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    return SimplexPiece(
        geometry,
        AffinePolynomial(0.7, np.array([0.2, -0.1, 0.3])),
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("dimension", [2, 3])
def test_source_modes_agree_on_well_separated_pairs(
    dimension: int,
    order: float,
) -> None:
    # The Gauss route samples the plain kernel; the endpoint route is the
    # boundary reduction (edge integrals in 2D, Appell face moments in 3D).
    # For a distant target the face moments cancel, and in 3D at s = 0.1 the
    # endpoint route amplifies the error of the Appell values (tolerance
    # 2e-13) about 3e4-fold: measured 2e-9 on macOS and 2e-8 on Linux.
    if dimension == 2:
        piece = source_piece()
        targets = np.array([[4.0, 3.0], [5.0, -2.0]])
    else:
        piece = tetrahedron_source_piece()
        targets = np.array([[4.0, 3.0, 5.0], [6.0, -2.0, 3.0]])
    endpoint = SourceActionEvaluator(dimension, order, "endpoint", 8)
    hybrid = SourceActionEvaluator(dimension, order, "hybrid", 8)
    expected = endpoint.action(
        endpoint.prepare(piece),
        targets,
        admissible=True,
        coincident=False,
    )
    sampled = hybrid.action(
        hybrid.prepare(piece),
        targets,
        admissible=True,
        coincident=False,
    )
    assert np.all(np.abs(expected) > 1.0e-7)
    np.testing.assert_allclose(sampled, expected, rtol=5.0e-8, atol=0.0)
    assert hybrid.quadrature_evaluations == 1
    assert hybrid.endpoint_evaluations == 0
    assert endpoint.quadrature_evaluations == 0


@pytest.mark.unit
def test_hybrid_uses_endpoint_evaluation_for_near_pairs() -> None:
    piece = source_piece()
    targets = np.array([[0.2, 0.3], [1.1, 0.2]])
    endpoint = SourceActionEvaluator(2, 0.4, "endpoint", 1)
    hybrid = SourceActionEvaluator(2, 0.4, "hybrid", 8)
    expected = endpoint.action(
        endpoint.prepare(piece),
        targets,
        admissible=False,
        coincident=False,
    )
    actual = hybrid.action(
        hybrid.prepare(piece),
        targets,
        admissible=False,
        coincident=False,
    )
    np.testing.assert_array_equal(actual, expected)
    assert hybrid.quadrature_evaluations == 0


@pytest.mark.unit
def test_hybrid_uses_endpoint_evaluation_for_coincident_support() -> None:
    piece = source_piece()
    targets = np.array([[0.2, 0.3], [0.6, 0.2]])
    endpoint = SourceActionEvaluator(2, 0.4, "endpoint", 1)
    hybrid = SourceActionEvaluator(2, 0.4, "hybrid", 8)
    expected = endpoint.action(
        endpoint.prepare(piece),
        targets,
        admissible=True,
        coincident=True,
    )
    actual = hybrid.action(
        hybrid.prepare(piece),
        targets,
        admissible=True,
        coincident=True,
    )
    np.testing.assert_array_equal(actual, expected)
    assert hybrid.quadrature_evaluations == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "expected_edge_evaluation"),
    [("endpoint", "appell"), ("hybrid", "automatic")],
)
def test_three_dimensional_boundary_route_follows_source_evaluation(
    mode: SourceEvaluation,
    expected_edge_evaluation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_action(
        geometry: object,
        polynomials: tuple[object, ...],
        points: np.ndarray,
        order: float,
        *,
        edge_evaluation: str = "appell",
    ) -> np.ndarray:
        del geometry, order
        calls.append(edge_evaluation)
        return np.zeros((len(polynomials), points.shape[0]))

    monkeypatch.setattr(
        "yonderdrake.riesz.tetrahedron_action._tetrahedron_actions_many_unchecked",
        fake_action,
    )
    evaluator = SourceActionEvaluator(3, 0.4, mode, 8)
    piece = tetrahedron_source_piece()
    evaluator.action(
        evaluator.prepare(piece),
        np.array([[0.3, 0.2, 0.1]]),
        admissible=False,
        coincident=False,
    )
    assert calls == [expected_edge_evaluation]


@pytest.mark.unit
def test_source_quadrature_is_stable_under_large_coordinate_offsets() -> None:
    evaluator = SourceActionEvaluator(3, 0.4, "hybrid", 8)
    source = evaluator.prepare(tetrahedron_source_piece())
    offset = np.array([1.0e6, -2.0e6, 0.5e6])
    translated = PreparedSourcePiece(
        source.piece,
        source.points + offset,
        source.weighted_values,
    )
    targets = np.array([[4.0, 3.0, 5.0], [6.0, -2.0, 3.0]]) + offset
    differences = targets[:, None, :] - translated.points[None, :, :]
    squared_distances = np.einsum("ijk,ijk->ij", differences, differences)
    expected = -evaluator.normalization * (
        np.power(squared_distances, -0.5 * (3.0 + 2.0 * evaluator.order))
        @ translated.weighted_values
    )

    actual = evaluator.quadrature_action_many((translated,), targets)

    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=0.0)


@pytest.mark.unit
def test_source_quadrature_degree_is_inert_under_endpoint() -> None:
    coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cells = np.array([[0, 1, 3], [1, 2, 3]])
    mesh = RieszMeshData.build(coordinates, cells)
    target = triangle_quadrature(5)
    coefficients = np.array([0.2, 1.0, -0.3, 0.4])
    low = MatrixFreeRieszBackend(
        mesh,
        0.35,
        target,
        source_quadrature_degree=1,
    ).apply(coefficients)
    high = MatrixFreeRieszBackend(
        mesh,
        0.35,
        target,
        source_quadrature_degree=20,
    ).apply(coefficients)
    np.testing.assert_array_equal(low, high)


@pytest.mark.verification
def test_hybrid_preserves_dense_and_matrix_free_agreement() -> None:
    source_evaluation = "hybrid"
    coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cells = np.array([[0, 1, 3], [1, 2, 3]])
    mesh = RieszMeshData.build(coordinates, cells)
    target = triangle_quadrature(5)
    coefficients = np.array([0.2, 1.0, -0.3, 0.4])
    dense = DenseRieszBackend(
        mesh,
        0.35,
        target,
        source_evaluation=source_evaluation,
        source_quadrature_degree=8,
    ).apply(coefficients)
    matrix_free = MatrixFreeRieszBackend(
        mesh,
        0.35,
        target,
        source_evaluation=source_evaluation,
        source_quadrature_degree=8,
    ).apply(coefficients)
    np.testing.assert_allclose(matrix_free, dense, rtol=3.0e-12, atol=3.0e-12)


@pytest.mark.unit
def test_shared_gauss_kernel_matches_one_source_at_a_time() -> None:
    geometry = TriangleGeometry.from_vertices([[0.0, 0.0], [1.0, 0.1], [0.2, 0.9]])
    evaluator = SourceActionEvaluator(2, 0.6, "hybrid", 6)
    sources = tuple(
        evaluator.prepare(
            SimplexPiece(
                geometry,
                QuadraticPolynomial(value, np.array([0.3, -value]), np.zeros((2, 2))),
            )
        )
        for value in (1.0, -0.4, 2.5)
    )
    targets = np.array([[3.0, 2.0], [-1.5, 0.4], [0.5, 4.0]])
    shared = evaluator.quadrature_action_each(sources, targets)
    separate = np.vstack(
        [evaluator.quadrature_action_each((source,), targets) for source in sources]
    )
    np.testing.assert_allclose(shared, separate, rtol=1.0e-14, atol=0.0)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.7])
def test_shared_boundary_integrals_match_one_polynomial_at_a_time(order: float) -> None:
    rng = np.random.default_rng(5)
    triangle = TriangleGeometry.from_vertices([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    polynomials = (
        AffinePolynomial(0.4, np.array([0.3, -0.2])),
        QuadraticPolynomial(
            -0.2, np.array([0.1, 0.5]), np.array([[0.6, 0.1], [0.1, -0.4]])
        ),
        AffinePolynomial(1.1, np.array([-0.7, 0.05])),
    )
    points = np.vstack([rng.uniform(-1.0, 2.0, size=(20, 2)), [[0.5, 0.3]]])
    shared = _triangle_boundary_actions_many(triangle, polynomials, points, order)
    for row, polynomial in zip(shared, polynomials, strict=True):
        alone = _triangle_boundary_actions_many(triangle, (polynomial,), points, order)
        np.testing.assert_allclose(row, alone[0], rtol=1.0e-13, atol=1.0e-13)

    tetrahedron = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [0.2, 0.9, 0.1], [0.3, 0.2, 1.1]]
    )
    affine = tuple(
        AffinePolynomial(value, rng.normal(size=3)) for value in (0.4, -1.0, 2.0)
    )
    points = np.vstack([rng.uniform(-1.0, 2.0, size=(8, 3)), [[0.3, 0.3, 0.3]]])
    shared = _tetrahedron_actions_many_unchecked(tetrahedron, affine, points, order)
    for row, polynomial in zip(shared, affine, strict=True):
        alone = _tetrahedron_piece_action_many_unchecked(
            SimplexPiece(tetrahedron, polynomial), points, order
        )
        np.testing.assert_allclose(row, alone, rtol=1.0e-12, atol=1.0e-12)
