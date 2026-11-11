"""Pure numerical tests for target quadrature and serial backends."""

from __future__ import annotations

from itertools import product
from math import factorial

import numpy as np
import pytest
from tests.reference.riesz import piecewise_action_oracle
from tests.reference.riesz_galerkin import unit_square_symmetric_energy_matrix

from yonderdrake.riesz.dense import (
    CellPairAssembler,
    DenseRieszBackend,
    GalerkinEntryEvaluator,
    RieszMeshData,
    local_polynomial_basis,
    unshared_facets,
)
from yonderdrake.riesz.matfree import MatrixFreeRieszBackend
from yonderdrake.riesz.outer_quadrature import (
    FacetFittedQuadrature,
    SimplexQuadrature,
    edge_triangle_quadrature,
    face_tetrahedron_quadrature,
    tetrahedron_quadrature,
    triangle_quadrature,
)
from yonderdrake.riesz.triangle_action import (
    SimplexPiece,
    combine_polynomials,
)

COORDINATES = np.array(
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
)
CELLS = np.array([[0, 1, 3], [1, 2, 3]])
CG2_COORDINATES = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.0],
        [0.5, 0.5],
        [0.0, 0.5],
        [1.0, 0.5],
        [0.5, 1.0],
    ]
)
CG2_CELLS = np.array(
    [
        [0, 1, 3, 4, 5, 6],
        [1, 2, 3, 7, 8, 5],
    ]
)
TETRAHEDRON_COORDINATES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
TETRAHEDRON_CELLS = np.array([[0, 1, 2, 3]])
TETRAHEDRON_CG2_COORDINATES = np.vstack(
    (
        TETRAHEDRON_COORDINATES,
        [
            0.5 * (TETRAHEDRON_COORDINATES[left] + TETRAHEDRON_COORDINATES[right])
            for left in range(4)
            for right in range(left + 1, 4)
        ],
    )
)
TETRAHEDRON_CG2_CELLS = np.arange(10, dtype=np.int64)[None, :]


def structured_mesh(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.asarray(
        [
            (column / subdivisions, row / subdivisions)
            for row in range(subdivisions + 1)
            for column in range(subdivisions + 1)
        ]
    )
    cells = []
    width = subdivisions + 1
    for row in range(subdivisions):
        for column in range(subdivisions):
            lower_left = row * width + column
            lower_right = lower_left + 1
            upper_left = lower_left + width
            upper_right = upper_left + 1
            cells.extend(
                [
                    (lower_left, lower_right, upper_left),
                    (lower_right, upper_right, upper_left),
                ]
            )
    return coordinates, np.asarray(cells)


def independent_oracle_action(
    mesh: RieszMeshData,
    coefficients: np.ndarray,
    order: float,
    rule: SimplexQuadrature,
) -> np.ndarray:
    """Weak action from the independent pointwise oracles on the target rule.

    The target quadrature is the code's own (verified separately below); the
    kernel values at its points come from ``tests.reference.riesz``.
    """
    pieces = tuple(
        SimplexPiece(geometry, combine_polynomials(basis, coefficients[cell]))
        for cell, geometry, basis in zip(
            mesh.cells, mesh.geometries, mesh.local_basis, strict=True
        )
    )
    result = np.zeros_like(coefficients)
    for cell, geometry, basis in zip(
        mesh.cells, mesh.geometries, mesh.local_basis, strict=True
    ):
        points = rule.barycentric @ geometry.vertices
        weights = geometry.reference_jacobian * rule.weights
        for point, weight in zip(points, weights, strict=True):
            action = piecewise_action_oracle(pieces, point, order)
            result[cell] += weight * action * np.array(
                [polynomial(point) for polynomial in basis]
            )
    return result


def _simplex_monomial_moments(
    rule: SimplexQuadrature,
    degree: int,
) -> list[tuple[tuple[int, ...], float, float]]:
    """All ``(exponents, quadrature, exact)`` barycentric moments up to degree.

    On the reference simplex of dimension ``d`` the exact value is
    ``prod(a_i!) / (|a| + d)!``.
    """
    dimension = rule.dimension
    moments = []
    for exponents in product(range(degree + 1), repeat=dimension + 1):
        if sum(exponents) > degree:
            continue
        integrand = np.prod(rule.barycentric**np.asarray(exponents), axis=1)
        quadrature = float(np.sum(rule.weights * integrand))
        exact = np.prod([factorial(a) for a in exponents]) / factorial(
            sum(exponents) + dimension
        )
        moments.append((exponents, quadrature, float(exact)))
    return moments


@pytest.mark.unit
@pytest.mark.parametrize("degree", [1, 2, 4, 7])
def test_triangle_quadrature_is_exact_to_its_degree(degree: int) -> None:
    rule = triangle_quadrature(degree)
    assert np.all(rule.barycentric > 0.0)
    assert np.all(rule.weights > 0.0)
    for exponents, quadrature, exact in _simplex_monomial_moments(rule, degree):
        assert quadrature == pytest.approx(exact, rel=1e-13), exponents


@pytest.mark.unit
@pytest.mark.parametrize("degree", [1, 2, 4, 5])
def test_tetrahedron_quadrature_is_exact_to_its_degree(degree: int) -> None:
    rule = tetrahedron_quadrature(degree)
    assert np.all(rule.barycentric > 0.0)
    assert np.all(rule.weights > 0.0)
    for exponents, quadrature, exact in _simplex_monomial_moments(rule, degree):
        assert quadrature == pytest.approx(exact, rel=1e-13), exponents


@pytest.mark.unit
def test_quadrature_arguments_are_validated() -> None:
    for degree in (0, 1.5, True):
        with pytest.raises(ValueError, match="quadrature_degree"):
            triangle_quadrature(degree)
        with pytest.raises(ValueError, match="quadrature_degree"):
            edge_triangle_quadrature(degree, 0.4, zero_trace=True)
    with pytest.raises(ValueError, match="0 < order < 1"):
        edge_triangle_quadrature(2, 1.0, zero_trace=True)
    with pytest.raises(ValueError, match="exterior_facets"):
        edge_triangle_quadrature(2, 0.4, zero_trace=True, exterior_facets=(3,))
    with pytest.raises(ValueError, match="exterior_facets"):
        face_tetrahedron_quadrature(2, 0.4, zero_trace=True, exterior_facets=(4,))


@pytest.mark.unit
def test_mesh_data_layout_is_validated() -> None:
    with pytest.raises(ValueError, match="basis coordinates"):
        local_polynomial_basis(np.zeros((2, 2)), 1)
    with pytest.raises(ValueError, match="basis coordinates"):
        local_polynomial_basis(np.zeros((3, 2)), 2)
    with pytest.raises(ValueError, match="triangular cells"):
        RieszMeshData.build(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    with pytest.raises(NotImplementedError, match="degree 1 or 2"):
        RieszMeshData.build(COORDINATES, CELLS, degree=3)
    with pytest.raises(ValueError, match="DOF coordinates"):
        RieszMeshData.build(
            COORDINATES,
            CELLS,
            dof_coordinates=np.zeros((4, 3)),
        )
    with pytest.raises(ValueError, match="field DOFs"):
        RieszMeshData.build(
            COORDINATES,
            CELLS,
            cell_dofs=np.array([[0, 1], [1, 2]]),
        )


def _sector_moments(
    rule: SimplexQuadrature,
    exponents: tuple[float, ...],
) -> list[float]:
    """Integrate each sector's fitted ``distance**exponent`` family.

    A centroid-to-facet sector is where that facet's barycentric coordinate is
    the smallest, and the sector measures distance from its facet by that
    coordinate scaled to one at the centroid.
    """
    vertices = rule.dimension + 1
    sector = np.argmin(rule.barycentric, axis=1)
    moments = []
    for opposite, exponent in enumerate(exponents):
        inside = sector == opposite
        distance = vertices * rule.barycentric[inside, opposite]
        moments.append(float(np.sum(rule.weights[inside] * distance**exponent)))
    return moments


def _exact_sector_moment(dimension: int, exponent: float) -> float:
    """One sector's share of ``int (d+1 min(lambda))**exponent``."""
    if dimension == 2:
        return 1.0 / (3.0 * (exponent + 1.0) * (exponent + 2.0))
    return 1.0 / (4.0 * (exponent + 1.0) * (exponent + 2.0) * (exponent + 3.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("order", "zero_trace", "exterior_facets", "exponents"),
    [
        (0.3, True, (), (0.0, 0.0, 0.0)),
        (0.3, True, (1,), (0.0, 0.0, 0.0)),
        (0.3, False, (), (0.0, 0.0, 0.0)),
        (0.3, False, (1,), (0.0, -0.6, 0.0)),
        (0.3, False, (0, 2), (-0.6, 0.0, -0.6)),
        (0.8, True, (), (-0.6, -0.6, -0.6)),
        (0.8, False, (1,), (-0.6, -0.6, -0.6)),
    ],
)
def test_edge_quadrature_fits_each_sector_to_its_facet(
    order: float,
    zero_trace: bool,
    exterior_facets: tuple[int, ...],
    exponents: tuple[float, float, float],
) -> None:
    # The boundary jump is fitted on exterior edges only, below order one
    # half and without a trace; every other edge keeps the kink exponent.
    rule = edge_triangle_quadrature(
        6,
        order,
        zero_trace=zero_trace,
        exterior_facets=exterior_facets,
    )
    assert rule.rule == "boundary"
    assert rule.singular_exponent == pytest.approx(min(exponents))
    assert rule.num_points == 3 * triangle_quadrature(6).num_points
    assert np.all(rule.barycentric > 0.0)
    assert np.all(rule.weights > 0.0)
    moments = _sector_moments(rule, exponents)
    for exponent, moment in zip(exponents, moments, strict=True):
        assert moment == pytest.approx(_exact_sector_moment(2, exponent), rel=1e-13)
    # No rescaling: a plain-Gauss sector integrates constants exactly and a
    # fitted one does not.
    sector = np.argmin(rule.barycentric, axis=1)
    for opposite, exponent in enumerate(exponents):
        share = float(np.sum(rule.weights[sector == opposite]))
        if exponent == 0.0:
            assert share == pytest.approx(1.0 / 6.0)
        else:
            assert abs(share / (1.0 / 6.0) - 1.0) > 1.0e-3


@pytest.mark.unit
@pytest.mark.parametrize("order", [1.0e-6, 0.499999, 0.5, 0.999999])
def test_edge_quadrature_is_finite_at_limiting_orders(order: float) -> None:
    rule = edge_triangle_quadrature(
        6,
        order,
        zero_trace=order >= 0.5,
        exterior_facets=(0,),
    )
    assert np.all(np.isfinite(rule.barycentric))
    assert np.all(np.isfinite(rule.weights))
    exponent = rule.singular_exponent
    assert exponent is not None
    exponents = (exponent, min(0.0, 1.0 - 2.0 * order), min(0.0, 1.0 - 2.0 * order))
    for value, moment in zip(exponents, _sector_moments(rule, exponents), strict=True):
        assert moment == pytest.approx(_exact_sector_moment(2, value), rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("order", [1.0e-6, 0.3, 0.499999, 0.5, 0.8, 0.999999])
@pytest.mark.parametrize("exterior_facets", [(), (2,), (0, 1, 3)])
def test_face_quadrature_fits_each_sector_to_its_facet(
    order: float,
    exterior_facets: tuple[int, ...],
) -> None:
    rule = face_tetrahedron_quadrature(
        4,
        order,
        zero_trace=order >= 0.5,
        exterior_facets=exterior_facets,
    )
    assert rule.rule == "boundary"
    assert np.all(np.isfinite(rule.barycentric))
    assert np.all(np.isfinite(rule.weights))
    assert np.all(rule.weights > 0.0)
    kink = min(0.0, 1.0 - 2.0 * order)
    jump = -2.0 * order if order < 0.5 else kink
    exponents = tuple(
        jump if opposite in exterior_facets else kink for opposite in range(4)
    )
    assert rule.singular_exponent == pytest.approx(min(exponents))
    for value, moment in zip(exponents, _sector_moments(rule, exponents), strict=True):
        assert moment == pytest.approx(_exact_sector_moment(3, value), rel=1e-12)
    if all(value == 0.0 for value in exponents):
        assert np.sum(rule.weights) == pytest.approx(1.0 / 6.0)


@pytest.mark.unit
def test_facet_fitted_quadrature_caches_one_rule_per_pattern() -> None:
    calls: list[tuple[int, ...]] = []

    def factory(facets: tuple[int, ...]) -> SimplexQuadrature:
        calls.append(facets)
        return edge_triangle_quadrature(
            4, 0.3, zero_trace=False, exterior_facets=facets
        )

    fitted = FacetFittedQuadrature.build(factory)
    assert calls == [()]
    assert fitted.for_cell(()) is fitted
    first = fitted.for_cell((2, 0))
    assert fitted.for_cell((0, 2)) is first
    assert calls == [(), (0, 2)]
    assert first.singular_exponent == pytest.approx(-0.6)
    assert fitted.singular_exponent == 0.0
    assert fitted.num_points == first.num_points
    plain = triangle_quadrature(4)
    assert plain.for_cell((1,)) is plain


@pytest.mark.unit
def test_mesh_data_records_exterior_facets() -> None:
    # Two triangles sharing the diagonal edge: the shared edge is interior.
    coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    assert unshared_facets(cells) == ((0, 2), (0, 1))
    mesh = RieszMeshData.build(coordinates, cells)
    assert mesh.exterior_facets == ((0, 2), (0, 1))
    explicit = RieszMeshData.build(coordinates, cells, exterior_facets=[(2,), ()])
    assert explicit.exterior_facets == ((2,), ())
    with pytest.raises(ValueError, match="exterior_facets"):
        RieszMeshData.build(coordinates, cells, exterior_facets=[(3,), ()])
    with pytest.raises(ValueError, match="exterior_facets"):
        RieszMeshData.build(coordinates, cells, exterior_facets=[(0,)])


@pytest.mark.verification
def test_edge_quadrature_resolves_high_order_interface_action() -> None:
    coordinates, cells = structured_mesh(3)
    interior = (
        (coordinates[:, 0] > 0.0)
        & (coordinates[:, 0] < 1.0)
        & (coordinates[:, 1] > 0.0)
        & (coordinates[:, 1] < 1.0)
    )
    coordinates[interior] += np.array(
        [[0.06, -0.03], [-0.04, 0.05], [0.03, 0.04], [-0.05, -0.02]]
    )
    mesh = RieszMeshData.build(coordinates, cells)
    indices = np.flatnonzero(interior)
    order = 0.9
    edge_coarse = GalerkinEntryEvaluator(
        mesh,
        order,
        edge_triangle_quadrature(
            6,
            order,
            zero_trace=True,
        ),
    ).block(indices, indices)
    edge_fine = GalerkinEntryEvaluator(
        mesh,
        order,
        edge_triangle_quadrature(
            12,
            order,
            zero_trace=True,
        ),
    ).block(indices, indices)
    ordinary = GalerkinEntryEvaluator(
        mesh,
        order,
        triangle_quadrature(12),
    ).block(indices, indices)
    edge_error = np.linalg.norm(edge_coarse - edge_fine)
    ordinary_error = np.linalg.norm(ordinary - edge_fine)
    assert edge_error < ordinary_error
    edge_asymmetry = np.linalg.norm(edge_coarse - edge_coarse.T)
    ordinary_asymmetry = np.linalg.norm(ordinary - ordinary.T)
    assert edge_asymmetry < ordinary_asymmetry


@pytest.mark.verification
def test_edge_quadrature_resolves_nonzero_trace() -> None:
    mesh = RieszMeshData.build(COORDINATES, CELLS)
    coefficients = np.ones(mesh.dimension)
    order = 0.49
    # Without a trace the jump is fitted on the exterior edges of the
    # boundary cells, which the facet-fitted wrapper selects per cell.
    def fitted(degree: int) -> FacetFittedQuadrature:
        return FacetFittedQuadrature.build(
            lambda facets: edge_triangle_quadrature(
                degree,
                order,
                zero_trace=False,
                exterior_facets=facets,
            )
        )

    edge_coarse = MatrixFreeRieszBackend(mesh, order, fitted(6)).apply(coefficients)
    edge_fine = MatrixFreeRieszBackend(mesh, order, fitted(12)).apply(coefficients)
    ordinary = MatrixFreeRieszBackend(
        mesh,
        order,
        triangle_quadrature(12),
    ).apply(coefficients)
    assert np.linalg.norm(edge_coarse - edge_fine) < np.linalg.norm(
        ordinary - edge_fine
    )


@pytest.mark.verification
def test_dense_and_matrix_free_weak_actions_agree() -> None:
    # Bookkeeping check only: both backends share the source kernel, so the
    # reference must be nonzero for the comparison to mean anything.
    mesh = RieszMeshData.build(COORDINATES, CELLS)
    rule = triangle_quadrature(5)
    dense = DenseRieszBackend(mesh, 0.35, rule)
    matrix_free = MatrixFreeRieszBackend(mesh, 0.35, rule)
    coefficients = np.array([0.2, 1.0, -0.3, 0.4])
    reference = dense.apply(coefficients)
    assert np.linalg.norm(reference) > 0.1
    np.testing.assert_allclose(
        matrix_free.apply(coefficients),
        reference,
        rtol=3.0e-12,
        atol=3.0e-12,
    )
    assert matrix_free.diagnostics()["stored_entries"] == 0


@pytest.mark.unit
def test_cell_pair_batching_is_invisible() -> None:
    # One target cell per batch forces every flush and offset path that the
    # default batch bound never reaches on small meshes; the results must not
    # depend on how the target cells are grouped. Repeated indices in a
    # sampled block are evaluated once and expanded.
    coordinates = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    )
    cells = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]])
    mesh = RieszMeshData.build(coordinates, cells)
    rule = triangle_quadrature(4)
    all_cells = range(len(cells))
    for mode in ("endpoint", "hybrid"):
        assembler = CellPairAssembler(
            mesh, 0.4, rule, source_evaluation=mode, admissibility=0.5
        )
        default = assembler.evaluate(all_cells, all_cells)
        single = assembler.evaluate(all_cells, all_cells, points_per_batch=1)
        for (rows, columns, values), (rows1, columns1, values1) in zip(
            default, single, strict=True
        ):
            np.testing.assert_array_equal(rows, rows1)
            np.testing.assert_array_equal(columns, columns1)
            np.testing.assert_allclose(values, values1, rtol=1e-14, atol=1e-15)
        matrix_free = MatrixFreeRieszBackend(
            mesh, 0.4, rule, source_evaluation=mode, admissibility=0.5
        )
        coefficients = np.array([0.2, 1.0, -0.3, 0.4, 0.7, -0.1])
        weights = np.array([1.0, -2.0, 0.5, 0.0, 0.3, 0.9])
        expected = matrix_free.apply(coefficients)
        expected_transpose = matrix_free.apply_transpose(weights)
        matrix_free.points_per_batch = 1
        np.testing.assert_allclose(
            matrix_free.apply(coefficients), expected, rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            matrix_free.apply_transpose(weights),
            expected_transpose,
            rtol=1e-14,
            atol=1e-15,
        )
        evaluator = GalerkinEntryEvaluator(
            mesh, 0.4, rule, source_evaluation=mode, admissibility=0.5, cache=True
        )
        full = evaluator.block(np.arange(6), np.arange(6))
        rows = np.array([0, 0, 5, 2])
        columns = np.array([3, 0, 0])
        np.testing.assert_allclose(
            evaluator.block(rows, columns), full[np.ix_(rows, columns)]
        )
        np.testing.assert_allclose(evaluator.row(2, columns), full[2, columns])


@pytest.mark.verification
def test_cg2_dense_and_matrix_free_weak_actions_agree() -> None:
    mesh = RieszMeshData.build(
        COORDINATES,
        CELLS,
        dof_coordinates=CG2_COORDINATES,
        cell_dofs=CG2_CELLS,
        degree=2,
    )
    rule = triangle_quadrature(6)
    dense = DenseRieszBackend(mesh, 0.35, rule)
    matrix_free = MatrixFreeRieszBackend(mesh, 0.35, rule)
    coefficients = np.random.default_rng(42).standard_normal(mesh.dimension)
    reference = dense.apply(coefficients)
    assert np.linalg.norm(reference) > 0.1
    np.testing.assert_allclose(
        matrix_free.apply(coefficients),
        reference,
        rtol=4.0e-12,
        atol=4.0e-12,
    )


@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_tetrahedral_dense_and_matrix_free_actions_agree(degree: int) -> None:
    mesh = RieszMeshData.build(
        TETRAHEDRON_COORDINATES,
        TETRAHEDRON_CELLS,
        dof_coordinates=(
            None if degree == 1 else TETRAHEDRON_CG2_COORDINATES
        ),
        cell_dofs=None if degree == 1 else TETRAHEDRON_CG2_CELLS,
        degree=degree,
    )
    basis = mesh.local_basis[0]
    nodal_values = np.asarray(
        [[polynomial(point) for polynomial in basis] for point in mesh.dof_coordinates]
    )
    np.testing.assert_allclose(nodal_values, np.eye(mesh.dimension), atol=3.0e-14)
    rule = face_tetrahedron_quadrature(
        2,
        0.3,
        zero_trace=False,
    )
    coefficients = np.random.default_rng(42).standard_normal(mesh.dimension)
    dense = DenseRieszBackend(mesh, 0.3, rule).apply(coefficients)
    matrix_free = MatrixFreeRieszBackend(mesh, 0.3, rule).apply(coefficients)
    np.testing.assert_allclose(matrix_free, dense, rtol=2.0e-12, atol=2.0e-12)
    assert float(coefficients @ dense) > 0.0


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.1, 0.49, 0.8])
def test_backends_match_independent_pointwise_oracle(order: float) -> None:
    # The independent mpmath/scipy source integrals evaluated at the target
    # points of a degree-2 rule (four per cell), accumulated with the same
    # target weights the backends use; measured agreement is about 1e-13.
    mesh = RieszMeshData.build(COORDINATES, CELLS)
    rule = triangle_quadrature(2)
    coefficients = np.array([0.2, 1.0, -0.3, 0.4])
    expected = independent_oracle_action(mesh, coefficients, order, rule)
    assert np.linalg.norm(expected) > 0.1
    matrix_free = MatrixFreeRieszBackend(mesh, order, rule).apply(coefficients)
    dense = DenseRieszBackend(mesh, order, rule).apply(coefficients)
    np.testing.assert_allclose(matrix_free, expected, rtol=1.0e-9, atol=1.0e-11)
    np.testing.assert_allclose(dense, expected, rtol=1.0e-9, atol=1.0e-11)


@pytest.mark.verification
def test_dense_entries_converge_to_independent_symmetric_energy() -> None:
    # The symmetric double-integral reference resolves the near-diagonal
    # singularity only to a few per cent, hence the loose tolerance; the
    # pointwise-oracle test above is the tight assembly check.
    mesh = RieszMeshData.build(COORDINATES, CELLS)
    coarse = DenseRieszBackend(mesh, 0.25, triangle_quadrature(2))
    fine = DenseRieszBackend(mesh, 0.25, triangle_quadrature(8))
    coarse.assemble()
    dense = fine.assemble()
    reference = unit_square_symmetric_energy_matrix(
        mesh,
        0.25,
        triangle_quadrature(14),
    )
    relative_error = np.linalg.norm(dense - reference) / np.linalg.norm(reference)
    assert relative_error < 5.0e-2
    vector = np.array([0.3, -0.7, 1.1, 0.2])
    assert float(vector @ dense @ vector) > 0.0
    assert np.min(np.linalg.eigvalsh(reference)) > 0.0
    # Rows integrate over different supports, so the assembled matrix is
    # symmetric only up to target-quadrature error, which refines.
    coarse_asymmetry = float(coarse.diagnostics()["relative_asymmetry"])
    fine_asymmetry = float(fine.diagnostics()["relative_asymmetry"])
    assert fine_asymmetry < coarse_asymmetry < 0.1


@pytest.mark.verification
def test_cg2_dense_entries_converge_to_independent_symmetric_energy() -> None:
    mesh = RieszMeshData.build(
        COORDINATES,
        CELLS,
        dof_coordinates=CG2_COORDINATES,
        cell_dofs=CG2_CELLS,
        degree=2,
    )
    dense = DenseRieszBackend(mesh, 0.25, triangle_quadrature(8)).assemble()
    reference = unit_square_symmetric_energy_matrix(
        mesh,
        0.25,
        triangle_quadrature(14),
    )
    relative_error = np.linalg.norm(dense - reference) / np.linalg.norm(reference)
    assert relative_error < 7.0e-2


@pytest.mark.unit
def test_quadrature_validation() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        triangle_quadrature(0)
