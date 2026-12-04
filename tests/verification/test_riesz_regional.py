"""The regional Neumann realization against independent references."""

from __future__ import annotations

import numpy as np
import pytest
from tests.reference.riesz import regional_energy_matrix_p1, regional_polar_oracle

from yonderdrake.riesz.dense import DenseRieszBackend, RieszMeshData
from yonderdrake.riesz.geometry import TriangleGeometry
from yonderdrake.riesz.outer_quadrature import (
    FacetFittedQuadrature,
    edge_triangle_quadrature,
)
from yonderdrake.riesz.regional import constant_source_weights
from yonderdrake.riesz.source_evaluation import SourceActionEvaluator
from yonderdrake.riesz.triangle_action import (
    QuadraticPolynomial,
    SimplexPiece,
)

# A square with one interior vertex: every basis function has a nonzero
# trace except the interior one, and all four cells touch the boundary.
_VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.4, 0.55]])
_CELLS = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])


def _regional_matrix(order: float, degree: int, source_evaluation: str) -> np.ndarray:
    """Return ``C = S - diag(S 1)``, ``S`` the symmetric part of ``A``."""
    quadrature = FacetFittedQuadrature.build(
        lambda facets: edge_triangle_quadrature(
            degree, order, zero_trace=True, exterior_facets=facets
        )
    )
    matrix = DenseRieszBackend(
        RieszMeshData.build(_VERTICES, _CELLS),
        order,
        quadrature,
        source_evaluation=source_evaluation,
        source_quadrature_degree=8,
        regional=True,
    ).assemble()
    symmetric = 0.5 * (matrix + matrix.T)
    return symmetric - np.diag(symmetric.sum(axis=1))


@pytest.mark.verification
@pytest.mark.parametrize(
    ("order", "coarse_bound", "fine_bound"),
    [(0.3, 1.0e-2, 1.6e-3), (0.5, 4.0e-2, 1.1e-2), (0.75, 1.3e-2, 3.2e-3)],
)
@pytest.mark.parametrize("source_evaluation", ["endpoint", "hybrid"])
def test_regional_matrix_converges_to_the_symmetric_energy(
    order: float,
    coarse_bound: float,
    fine_bound: float,
    source_evaluation: str,
) -> None:
    # The reference integrates a_s(phi_i, phi_j) directly as a double
    # integral; it converges to about 1e-7 at this resolution.
    reference = regional_energy_matrix_p1(
        _VERTICES, _CELLS, order, outer_points=24, angular_points=64
    )
    errors = [
        np.linalg.norm(_regional_matrix(order, degree, source_evaluation) - reference)
        / np.linalg.norm(reference)
        for degree in (6, 14)
    ]
    assert errors[0] < coarse_bound
    assert errors[1] < fine_bound
    assert errors[1] < 0.4 * errors[0]


def _pointwise_regional(
    geometry: TriangleGeometry,
    polynomial: QuadraticPolynomial,
    points: np.ndarray,
    order: float,
) -> np.ndarray:
    """``(-Delta)^s(u 1_T) - u (-Delta)^s 1_T`` on a one-cell domain."""
    evaluator = SourceActionEvaluator(2, order, "endpoint", 4)
    zero_extension = evaluator.boundary_action_many(
        (SimplexPiece(geometry, polynomial),), points
    )
    weights = constant_source_weights(
        (geometry,), (points,), [0], evaluator, admissibility=1.0
    )[0]
    values = np.array([polynomial(point) for point in points])
    return zero_extension - values * weights


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.5, 0.75])
def test_pointwise_regional_action_near_the_boundary(order: float) -> None:
    # Both terms grow like dist^(-2s) toward an edge, their difference only
    # like dist^(1-2s). The trace of u on that edge is nonzero.
    vertices = np.array([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    geometry = TriangleGeometry.from_vertices(vertices)
    gradient = np.array([0.7, -0.4])
    hessian = np.array([[0.5, 0.2], [0.2, -0.3]])
    polynomial = QuadraticPolynomial(0.9, gradient, hessian)
    foot = vertices[0] + 0.37 * (vertices[1] - vertices[0])
    inward = -geometry.outward_normals[0]
    distances = np.array([1.0e-1, 1.0e-3, 1.0e-5, 1.0e-7])
    points = foot[None, :] + distances[:, None] * inward[None, :]
    actual = _pointwise_regional(geometry, polynomial, points, order)
    for point, distance, value in zip(points, distances, actual, strict=True):
        local_gradient = gradient + hessian @ point
        expected = regional_polar_oracle(
            vertices, local_gradient, hessian, point, order
        )
        # Rounding of the two large terms: eps times dist^(-2s), against a
        # value of size dist^(1-2s) or one.
        tolerance = 1.0e-12 + 1.0e-15 / distance
        assert value == pytest.approx(expected, rel=tolerance)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.75])
def test_pointwise_regional_action_of_a_constant_is_zero(order: float) -> None:
    vertices = np.array([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    geometry = TriangleGeometry.from_vertices(vertices)
    constant = QuadraticPolynomial(2.5, np.zeros(2), np.zeros((2, 2)))
    foot = vertices[0] + 0.37 * (vertices[1] - vertices[0])
    points = (
        foot[None, :]
        - np.array([1.0e-1, 1.0e-4, 1.0e-8])[:, None]
        * geometry.outward_normals[0][None, :]
    )
    weights = constant_source_weights(
        (geometry,),
        (points,),
        [0],
        SourceActionEvaluator(2, order, "endpoint", 4),
        admissibility=1.0,
    )[0]
    actual = _pointwise_regional(geometry, constant, points, order)
    assert np.all(np.abs(actual) <= 8.0 * np.finfo(float).eps * 2.5 * weights)


@pytest.mark.verification
def test_regional_matrix_is_not_the_absorbing_matrix_with_free_boundary_rows() -> None:
    # Below one half the zero-exterior operator needs no bcs. With the
    # boundary rows kept it loses mass to the exterior: it does not map
    # constants to zero, and it differs from the regional matrix by the
    # weighted mass matrix of (-Delta)^s 1_Omega, which is not small.
    order = 0.3
    quadrature = FacetFittedQuadrature.build(
        lambda facets: edge_triangle_quadrature(
            8, order, zero_trace=True, exterior_facets=facets
        )
    )
    mesh = RieszMeshData.build(_VERTICES, _CELLS)
    absorbing = DenseRieszBackend(
        mesh, order, quadrature, source_evaluation="endpoint"
    ).assemble()
    regional = DenseRieszBackend(
        mesh, order, quadrature, source_evaluation="endpoint", regional=True
    ).assemble()
    ones = np.ones(len(_VERTICES))
    assert np.linalg.norm(regional @ ones) < 1.0e-14 * np.linalg.norm(regional)
    assert np.linalg.norm(absorbing @ ones) > 0.5 * np.linalg.norm(absorbing)
    difference = absorbing - regional
    # The difference is the symmetric positive killing term.
    assert np.linalg.eigvalsh(0.5 * (difference + difference.T))[0] > 0.0
    assert np.linalg.norm(difference) > 0.5 * np.linalg.norm(regional)


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
    )
    # Kuhn split of the unit cube into six tetrahedra along the 0-7 diagonal.
    cells = np.array(
        [
            [0, 1, 3, 7],
            [0, 1, 5, 7],
            [0, 2, 3, 7],
            [0, 2, 6, 7],
            [0, 4, 5, 7],
            [0, 4, 6, 7],
        ]
    )
    return vertices, cells


@pytest.mark.verification
@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("source_evaluation", ["endpoint", "hybrid"])
@pytest.mark.parametrize("case", ["triangles", "quadratic triangles", "tetrahedra"])
def test_fused_matrix_free_pass_matches_apply_and_transpose(
    regional: bool,
    source_evaluation: str,
    case: str,
) -> None:
    from yonderdrake.riesz.matfree import MatrixFreeRieszBackend
    from yonderdrake.riesz.outer_quadrature import face_tetrahedron_quadrature

    order = 0.6
    if case == "tetrahedra":
        vertices, cells = _cube_mesh()
        mesh = RieszMeshData.build(vertices, cells)
        quadrature = FacetFittedQuadrature.build(
            lambda facets: face_tetrahedron_quadrature(
                2, order, zero_trace=True, exterior_facets=facets
            )
        )
    else:
        xs = np.linspace(0.0, 1.0, 4)
        vertices = np.array([[x, y] for y in xs for x in xs])
        cells = np.array(
            [
                cell
                for j in range(3)
                for i in range(3)
                for cell in (
                    [4 * j + i, 4 * j + i + 1, 4 * j + i + 5],
                    [4 * j + i, 4 * j + i + 5, 4 * j + i + 4],
                )
            ]
        )
        mesh = RieszMeshData.build(vertices, cells)
        if case == "quadratic triangles":
            edges = sorted(
                {
                    tuple(sorted((int(a), int(b))))
                    for cell in cells
                    for a, b in (cell[[0, 1]], cell[[1, 2]], cell[[2, 0]])
                }
            )
            midpoint = {edge: len(vertices) + index for index, edge in enumerate(edges)}
            dof_coordinates = np.vstack(
                [vertices, [0.5 * (vertices[a] + vertices[b]) for a, b in edges]]
            )
            cell_dofs = np.array(
                [
                    [
                        *cell,
                        midpoint[tuple(sorted((int(cell[1]), int(cell[2]))))],
                        midpoint[tuple(sorted((int(cell[0]), int(cell[2]))))],
                        midpoint[tuple(sorted((int(cell[0]), int(cell[1]))))],
                    ]
                    for cell in cells
                ]
            )
            mesh = RieszMeshData.build(
                vertices,
                cells,
                dof_coordinates=dof_coordinates,
                cell_dofs=cell_dofs,
                degree=2,
            )
        quadrature = FacetFittedQuadrature.build(
            lambda facets: edge_triangle_quadrature(
                4, order, zero_trace=True, exterior_facets=facets
            )
        )
    backend = MatrixFreeRieszBackend(
        mesh,
        order,
        quadrature,
        source_evaluation=source_evaluation,
        source_quadrature_degree=4,
        admissibility=3.0,
        regional=regional,
    )
    coefficients = np.random.default_rng(3).normal(size=mesh.dimension)
    forward, transpose = backend.apply_pair(coefficients)
    expected_forward = backend.apply(coefficients)
    expected_transpose = backend.apply_transpose(coefficients)
    scale = np.abs(expected_forward).max()
    assert np.abs(forward - expected_forward).max() < 1.0e-12 * scale
    assert np.abs(transpose - expected_transpose).max() < 1.0e-12 * scale
    # The hybrid route takes the Gauss rule for some pairs of the square;
    # the six tetrahedra of the cube all touch.
    if source_evaluation == "hybrid" and case != "tetrahedra":
        assert backend.diagnostics()["source_gauss_evaluations"] > 0
