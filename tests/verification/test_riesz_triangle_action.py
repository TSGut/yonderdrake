"""Independent verification of the exact triangle boundary formula."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
from scipy.integrate import quad
from tests.reference.riesz import (
    inside_triangle_polar_oracle,
    outside_triangle_float_oracle,
    outside_triangle_oracle,
    riesz_normalization,
    support_triangle_polar_oracle,
)

from yonderdrake.riesz.geometry import TetrahedronGeometry, TriangleGeometry
from yonderdrake.riesz.tetrahedron_action import (
    _support_cone_flux as tetrahedron_cone_flux,
)
from yonderdrake.riesz.tetrahedron_action import tetrahedron_action
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    SingularPointError,
    _line_power_integral_many,
    _piece_boundary_action_many,
    _support_cone_flux,
    combine_polynomials,
    line_power_integral,
    piecewise_affine_action,
    triangle_affine_action,
    triangle_affine_action_many,
    triangle_quadratic_action,
)


@pytest.mark.verification
@pytest.mark.parametrize(
    ("left", "right", "distance", "exponent"),
    [
        (-0.7, 1.3, 0.4, 0.2),
        (-2.0, -0.2, 0.0, 0.7),
        (-0.4, 0.8, 0.0, 0.3),
        (0.2, 1.5, 1.0e-4, 1.4),
    ],
)
def test_exact_line_integral_against_adaptive_quadrature(
    left: float,
    right: float,
    distance: float,
    exponent: float,
) -> None:
    actual = line_power_integral(left, right, distance, exponent)
    expected = quad(
        lambda z: (distance**2 + z**2) ** (-exponent),
        left,
        right,
        epsabs=1.0e-12,
        epsrel=1.0e-12,
        points=[0.0] if left < 0.0 < right else None,
    )[0]
    assert actual == pytest.approx(expected, rel=2.0e-10, abs=2.0e-11)


@pytest.mark.unit
def test_line_integral_orientations_and_singular_limits() -> None:
    forward = line_power_integral(0.2, 1.4, 0.3, 0.5)
    reverse = line_power_integral(1.4, 0.2, 0.3, 0.5)
    assert reverse == pytest.approx(-forward)
    assert forward == pytest.approx(np.arcsinh(1.4 / 0.3) - np.arcsinh(0.2 / 0.3))
    assert np.isinf(line_power_integral(-1.0, 1.0, 0.0, 0.7))
    assert line_power_integral(1.0, 2.0, 0.0, 0.5) == pytest.approx(np.log(2.0))


@pytest.mark.verification
def test_batched_line_integrals_match_adaptive_quadrature() -> None:
    left = np.array([-0.7, -2.0, -0.4, 0.2, 1.4])
    right = np.array([1.3, -0.2, 0.8, 1.5, 0.2])
    distance = np.array([0.4, 0.0, 0.0, 1.0e-4, 0.3])
    exponent = 0.7
    actual = _line_power_integral_many(
        left,
        right,
        distance,
        exponent,
        tolerance=1.0e-14,
    )
    expected = []
    for a, b, h in zip(left, right, distance, strict=True):
        if h == 0.0 and a <= 0.0 <= b:
            expected.append(float("inf"))
            continue
        expected.append(
            quad(
                lambda z, distance_value=h: (distance_value**2 + z**2) ** (-exponent),
                a,
                b,
                epsabs=1.0e-12,
                epsrel=1.0e-12,
            )[0]
        )
    np.testing.assert_allclose(actual, expected, rtol=2.0e-10, atol=2.0e-11)
    with pytest.raises(ValueError, match="matching shapes"):
        _line_power_integral_many(
            np.zeros(2),
            np.zeros(3),
            np.zeros(2),
            exponent,
            tolerance=1.0e-14,
        )


@pytest.mark.unit
def test_polynomial_data_and_combinations_are_validated() -> None:
    with pytest.raises(ValueError, match="gradient"):
        AffinePolynomial(0.0, np.zeros(4))
    with pytest.raises(ValueError, match="constant"):
        AffinePolynomial(float("nan"), np.zeros(2))
    with pytest.raises(ValueError, match="gradient"):
        QuadraticPolynomial(0.0, np.zeros(4), np.eye(4))
    with pytest.raises(ValueError, match="hessian"):
        QuadraticPolynomial(0.0, np.zeros(2), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        QuadraticPolynomial(
            0.0,
            np.zeros(2),
            np.array([[0.0, 1.0], [0.0, 0.0]]),
        )
    with pytest.raises(ValueError, match="constant"):
        QuadraticPolynomial(float("nan"), np.zeros(2), np.eye(2))

    affine = AffinePolynomial(1.0, np.array([2.0, -1.0]))
    quadratic = QuadraticPolynomial(0.5, np.zeros(2), np.eye(2))
    with pytest.raises(ValueError, match="equal length"):
        combine_polynomials([affine], [1.0, 2.0])
    combined = combine_polynomials([affine, quadratic], [2.0, -1.0])
    point = np.array([0.2, 0.3])
    assert combined(point) == pytest.approx(2.0 * affine(point) - quadratic(point))
    np.testing.assert_allclose(
        quadratic.gradient_at(point),
        point,
    )


@pytest.mark.verification
@pytest.mark.parametrize(
    ("point", "order"),
    [([1.4, 0.2], 0.2), ([-0.1, 0.15], 0.45), ([8.0, -4.0], 0.75)],
)
def test_outside_action_matches_high_precision_source_integral(
    point: list[float],
    order: float,
) -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0.2, 0.9]])
    polynomial = AffinePolynomial(0.7, np.array([0.3, -0.2]))
    actual = triangle_affine_action(geometry, polynomial, point, order)
    expected = float(outside_triangle_oracle(geometry, polynomial, point, order))
    assert actual == pytest.approx(expected, rel=3.0e-10, abs=3.0e-11)
    # The float64 scipy version of the same oracle backs the assembly tests.
    cheap = outside_triangle_float_oracle(geometry, polynomial, point, order)
    assert cheap == pytest.approx(expected, rel=1.0e-11, abs=1.0e-12)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.2, 0.55, 0.8])
def test_inside_action_matches_independent_polar_pv(order: float) -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0.2, 0.9]])
    polynomial = AffinePolynomial(0.7, np.array([0.3, -0.2]))
    point = np.array([0.3, 0.25])
    actual = triangle_affine_action(geometry, polynomial, point, order)
    expected = float(inside_triangle_polar_oracle(geometry, polynomial, point, order))
    assert actual == pytest.approx(expected, rel=5.0e-9, abs=5.0e-10)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.2, 0.55, 0.8])
@pytest.mark.parametrize("point", [[0.3, 0.25], [1.4, 0.2]])
def test_quadratic_action_matches_independent_integral(
    order: float,
    point: list[float],
) -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0.2, 0.9]])
    polynomial = QuadraticPolynomial(
        0.7,
        np.array([0.3, -0.2]),
        np.array([[0.4, 0.1], [0.1, -0.3]]),
    )
    actual = triangle_quadratic_action(geometry, polynomial, point, order)
    oracle = (
        inside_triangle_polar_oracle
        if geometry.classify(point) == "inside"
        else outside_triangle_oracle
    )
    expected = float(oracle(geometry, polynomial, point, order))
    assert actual == pytest.approx(expected, rel=8.0e-9, abs=8.0e-10)


@pytest.mark.verification
def test_orientation_rigid_motion_and_scaling_covariance() -> None:
    vertices = np.array([[0.0, 0.0], [1.2, 0.1], [0.1, 0.9]])
    polynomial = AffinePolynomial(0.4, np.array([0.3, -0.5]))
    point = np.array([1.7, -0.2])
    order = 0.37
    reference = triangle_affine_action(
        TriangleGeometry.from_vertices(vertices),
        polynomial,
        point,
        order,
    )
    for permutation in permutations(range(3)):
        value = triangle_affine_action(
            TriangleGeometry.from_vertices(vertices[list(permutation)]),
            polynomial,
            point,
            order,
        )
        assert value == pytest.approx(reference, rel=2.0e-12)

    angle = 0.73
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    shift = np.array([2.0, -1.0])
    transformed_vertices = vertices @ rotation.T + shift
    transformed_gradient = rotation @ polynomial.gradient
    transformed_polynomial = AffinePolynomial(
        polynomial.constant - np.dot(transformed_gradient, shift),
        transformed_gradient,
    )
    transformed_point = rotation @ point + shift
    transformed = triangle_affine_action(
        TriangleGeometry.from_vertices(transformed_vertices),
        transformed_polynomial,
        transformed_point,
        order,
    )
    assert transformed == pytest.approx(reference, rel=2.0e-11)

    scale = 3.4
    scaled = triangle_affine_action(
        TriangleGeometry.from_vertices(scale * vertices),
        AffinePolynomial(polynomial.constant, polynomial.gradient / scale),
        scale * point,
        order,
    )
    assert scaled == pytest.approx(scale ** (-2.0 * order) * reference, rel=2.0e-11)


@pytest.mark.verification
def test_far_field_decay() -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0, 1]])
    polynomial = AffinePolynomial(1.0, np.zeros(2))
    order = 0.4
    near = abs(triangle_affine_action(geometry, polynomial, [100.0, 0.0], order))
    far = abs(triangle_affine_action(geometry, polynomial, [200.0, 0.0], order))
    assert near / far == pytest.approx(2.0 ** (2.0 + 2.0 * order), rel=1.5e-2)


@pytest.mark.verification
def test_scalar_and_batched_action_interfaces_agree() -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0, 1]])
    polynomial = AffinePolynomial(0.3, np.array([0.2, -0.1]))
    points = np.array([[0.2, 0.3], [1.1, 0.2], [4.0, -2.0]])
    batched = triangle_affine_action_many(geometry, polynomial, points, 0.4)
    scalar = np.array(
        [triangle_affine_action(geometry, polynomial, point, 0.4) for point in points]
    )
    tolerance = 8.0 * np.finfo(float).eps
    np.testing.assert_allclose(batched, scalar, rtol=tolerance, atol=tolerance)
    with pytest.raises(ValueError, match="num_points"):
        triangle_affine_action_many(
            geometry,
            polynomial,
            np.zeros(2),
            0.4,
        )


@pytest.mark.verification
@pytest.mark.parametrize(
    "polynomial",
    [
        AffinePolynomial(0.3, np.array([0.2, -0.1])),
        QuadraticPolynomial(
            0.7,
            np.array([0.3, -0.2]),
            np.array([[0.4, 0.1], [0.1, -0.3]]),
        ),
    ],
)
def test_batched_boundary_kernel_matches_independent_integrals(
    polynomial: AffinePolynomial | QuadraticPolynomial,
) -> None:
    geometry = TriangleGeometry.from_vertices([[0.0, 0.0], [1.2, 0.1], [0.1, 0.9]])
    piece = SimplexPiece(geometry, polynomial)
    points = np.array([[0.2, 0.3], [1.1, 0.2], [4.0, -2.0]])
    order = 0.4
    actual = (
        float(riesz_normalization(2, order))
        * _piece_boundary_action_many(piece, points, order)
        / (2.0 * order)
    )
    expected = np.asarray(
        [
            float(
                (
                    inside_triangle_polar_oracle
                    if geometry.classify(point) == "inside"
                    else outside_triangle_oracle
                )(geometry, polynomial, point, order)
            )
            for point in points
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=8.0e-9, atol=8.0e-10)


def hat_patch() -> tuple[SimplexPiece, ...]:
    center = np.array([0.0, 0.0])
    boundary = (
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, -1.0]),
    )
    pieces = []
    for left, right in zip(boundary, boundary[1:] + boundary[:1], strict=True):
        geometry = TriangleGeometry.from_vertices([center, left, right])
        matrix = np.vstack(
            [
                np.ones(3),
                geometry.vertices[:, 0],
                geometry.vertices[:, 1],
            ]
        ).T
        coefficients = np.linalg.solve(matrix, np.array([1.0, 0.0, 0.0]))
        pieces.append(
            SimplexPiece(
                geometry,
                AffinePolynomial(coefficients[0], coefficients[1:]),
            )
        )
    return tuple(pieces)


@pytest.mark.verification
def test_global_hat_sums_incident_triangles_at_edge_and_vertex() -> None:
    pieces = hat_patch()
    order = 0.3
    edge_point = np.array([0.25, 0.0])
    edge_value = piecewise_affine_action(pieces, edge_point, order)

    def symmetric_limit(offset: float) -> float:
        left = piecewise_affine_action(
            pieces,
            edge_point + np.array([0.0, offset]),
            order,
        )
        right = piecewise_affine_action(
            pieces,
            edge_point - np.array([0.0, offset]),
            order,
        )
        return 0.5 * (left + right)

    coarse = symmetric_limit(1.0e-4)
    fine = symmetric_limit(1.0e-7)
    assert abs(fine - edge_value) < abs(coarse - edge_value)

    vertex_value = piecewise_affine_action(pieces, [0.0, 0.0], order)
    coarse_vertex = piecewise_affine_action(pieces, [1.0e-4, 2.0e-4], order)
    nearby = piecewise_affine_action(pieces, [1.0e-7, 2.0e-7], order)
    assert abs(nearby - vertex_value) < abs(coarse_vertex - vertex_value)
    with pytest.raises(SingularPointError, match="divergent"):
        piecewise_affine_action(pieces, edge_point, 0.7)


@pytest.mark.unit
def test_boundary_singularities_are_explicit() -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(SingularPointError, match="divergent"):
        triangle_affine_action(
            geometry,
            AffinePolynomial(1.0, np.zeros(2)),
            [0.4, 0.0],
            0.2,
        )
    quadratic = QuadraticPolynomial(1.0, np.zeros(2), np.eye(2))
    with pytest.raises(SingularPointError, match="divergent"):
        triangle_quadratic_action(
            geometry,
            quadratic,
            [0.4, 0.0],
            0.2,
        )
    assert piecewise_affine_action([], [0.2, 0.2], 0.4) == 0.0
    with pytest.raises(ValueError, match="0 < order < 1"):
        triangle_affine_action(
            geometry,
            AffinePolynomial(1.0, np.zeros(2)),
            [0.2, 0.2],
            1.0,
        )


@pytest.mark.unit
def test_zero_trace_interface_actions_remain_finite_below_half_order() -> None:
    geometry = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0, 1]])
    point = [0.4, 0.0]
    affine = AffinePolynomial(0.0, np.array([0.0, 1.0]))
    quadratic = QuadraticPolynomial(
        0.0,
        np.array([0.0, 1.0]),
        np.zeros((2, 2)),
    )
    assert np.isfinite(triangle_affine_action(geometry, affine, point, 0.2))
    assert np.isfinite(triangle_quadratic_action(geometry, quadratic, point, 0.2))


_SUPPORT_TRIANGLE = np.array([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
_SUPPORT_HESSIAN = np.array([[0.6, -0.25], [-0.25, 0.4]])


def _centred_quadratic(point: np.ndarray, gradient: np.ndarray) -> QuadraticPolynomial:
    """``P(y) = gradient . (y - x) + (y - x) . H (y - x) / 2``."""
    return QuadraticPolynomial(
        0.5 * point @ _SUPPORT_HESSIAN @ point - gradient @ point,
        gradient - _SUPPORT_HESSIAN @ point,
        _SUPPORT_HESSIAN,
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.25, 0.5, 0.75, 0.95])
def test_finite_triangle_support_actions_match_the_polar_formula(
    order: float,
) -> None:
    # Near a boundary point x the integrand is P(y)|y-x|^(-2-2s) over the
    # tangent cone K. With P(x) = 0 the linear part gives
    # grad P(x) . c_K int r^(-2s) dr and the quadratic part is integrable, so
    # the action is finite when grad P(x) . c_K = 0: for a source vanishing to
    # second order, a tangential gradient on an edge, and n_0 - n_1 at the
    # vertex between edges 0 and 1.
    geometry = TriangleGeometry.from_vertices(_SUPPORT_TRIANGLE)
    vertices, normals = geometry.vertices, geometry.outward_normals
    # Not exactly on the edge line in binary.
    edge_point = vertices[0] + (vertices[1] - vertices[0]) / 3.0
    vertex = vertices[1]
    assert geometry.classify(edge_point) == "edge"
    assert geometry.classify(vertex) == "vertex"
    tangent = geometry.tangents[0]
    balanced = normals[0] - normals[1]
    cases = [
        (_centred_quadratic(edge_point, np.zeros(2)), edge_point),
        (_centred_quadratic(edge_point, tangent), edge_point),
        (AffinePolynomial(-tangent @ edge_point, tangent), edge_point),
        (_centred_quadratic(vertex, np.zeros(2)), vertex),
        (AffinePolynomial(-balanced @ vertex, balanced), vertex),
    ]
    for polynomial, point in cases:
        expected = float(
            support_triangle_polar_oracle(_SUPPORT_TRIANGLE, polynomial, point, order)
        )
        if isinstance(polynomial, AffinePolynomial):
            actual = triangle_affine_action(geometry, polynomial, point, order)
            batch = triangle_affine_action_many(
                geometry, polynomial, [[2.0, 2.0], point], order
            )
            assert batch[1] == pytest.approx(actual, rel=1.0e-11)
        else:
            actual = triangle_quadratic_action(geometry, polynomial, point, order)
        assert actual == pytest.approx(expected, rel=1.0e-10)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.5, 0.75, 0.95])
def test_divergent_triangle_support_actions_are_rejected(order: float) -> None:
    geometry = TriangleGeometry.from_vertices(_SUPPORT_TRIANGLE)
    vertices, normals = geometry.vertices, geometry.outward_normals
    edge_point = vertices[0] + (vertices[1] - vertices[0]) / 3.0
    vertex = vertices[1]
    cases = [
        (AffinePolynomial(-normals[0] @ edge_point, normals[0]), edge_point),
        (AffinePolynomial(-normals[0] @ vertex, normals[0]), vertex),
        (
            AffinePolynomial(
                -(normals[0] + normals[1]) @ vertex, normals[0] + normals[1]
            ),
            vertex,
        ),
    ]
    for polynomial, point in cases:
        with pytest.raises(SingularPointError, match="divergent"):
            triangle_affine_action(geometry, polynomial, point, order)
        with pytest.raises(SingularPointError, match="divergent"):
            triangle_affine_action_many(geometry, polynomial, [point], order)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.25, 0.45])
def test_triangle_vertex_action_with_a_rounded_edge_end(order: float) -> None:
    # At this vertex the far end of one edge is computed as -2.2e-16 instead
    # of zero; the edge integral |z|^(1-2s) / (1-2s) of that end gave a
    # relative error of 7e2 at s = 0.45.
    vertices = np.array(
        [
            [0.0013684946431638, 0.5706567187406839],
            [0.28867428112262616, -0.8100090471645607],
            [-0.0964522023758776, 0.9580383830469432],
        ]
    )
    geometry = TriangleGeometry.from_vertices(vertices)
    point = vertices[1]
    gradient = geometry.outward_normals[1]
    polynomial = AffinePolynomial(-gradient @ point, gradient)
    expected = float(support_triangle_polar_oracle(vertices, polynomial, point, order))
    actual = triangle_affine_action(geometry, polynomial, point, order)
    assert actual == pytest.approx(expected, rel=1.0e-10)


_FAN_VERTICES = {
    2: _SUPPORT_TRIANGLE,
    3: np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [0.2, 0.9, 0.1], [0.3, 0.2, 1.1]]),
}

_Simplex = TriangleGeometry | TetrahedronGeometry


def _centroid_fan(
    dimension: int,
) -> tuple[_Simplex, list[_Simplex]]:
    """Return a simplex and its split into simplices sharing its centroid."""
    vertices = _FAN_VERTICES[dimension]
    geometry_type = TriangleGeometry if dimension == 2 else TetrahedronGeometry
    centre = vertices.mean(axis=0)
    pieces = [
        geometry_type.from_vertices(np.vstack([centre, np.delete(vertices, i, 0)]))
        for i in range(dimension + 1)
    ]
    return geometry_type.from_vertices(vertices), pieces


def _whole_action(
    geometry: _Simplex,
    polynomial: QuadraticPolynomial,
    point: np.ndarray,
    order: float,
) -> float:
    if isinstance(geometry, TriangleGeometry):
        return triangle_quadratic_action(geometry, polynomial, point, order)
    return tetrahedron_action(geometry, polynomial, point, order)


@pytest.mark.verification
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("order", [0.25, 0.5, 0.75, 0.95])
def test_piecewise_sum_matches_the_whole_simplex_at_interfaces(
    dimension: int,
    order: float,
) -> None:
    # One polynomial on a simplex T and on the pieces of its centroid fan
    # has the same action. Fan interfaces are interior points of T; points
    # on the boundary of T are support points shared by several pieces.
    # Each piece has a nonzero cone flux there; only their sum vanishes.
    whole, geometries = _centroid_fan(dimension)
    vertices = _FAN_VERTICES[dimension]
    centre = vertices.mean(axis=0)
    rng = np.random.default_rng(11 + dimension)
    hessian = rng.normal(size=(dimension, dimension))
    hessian = hessian + hessian.T
    generic = QuadraticPolynomial(0.4, rng.normal(size=dimension), hessian)
    interior = [centre, centre + 0.4 * (vertices[1] - centre)]
    boundary = [vertices[0], vertices[1] + (vertices[2] - vertices[1]) / 3.0]
    if dimension == 3:
        interior.append(
            centre + 0.3 * (vertices[1] - centre) + 0.25 * (vertices[2] - centre)
        )
        boundary.append(vertices[1:].mean(axis=0))
    flux = _support_cone_flux if dimension == 2 else tetrahedron_cone_flux
    cases = [(generic, point) for point in interior]
    for point in boundary:
        weights = np.array([flux(whole, point, unit) for unit in np.eye(dimension)])
        gradient = rng.normal(size=dimension)
        gradient -= (gradient @ weights) / (weights @ weights) * weights
        polynomial = QuadraticPolynomial(
            0.5 * point @ hessian @ point - gradient @ point,
            gradient - hessian @ point,
            hessian,
        )
        cases.append((polynomial, point))
    for polynomial, point in cases:
        pieces = [SimplexPiece(geometry, polynomial) for geometry in geometries]
        expected = _whole_action(whole, polynomial, point, order)
        actual = piecewise_affine_action(pieces, point, order)
        assert actual == pytest.approx(expected, rel=1.0e-10)


@pytest.mark.verification
@pytest.mark.parametrize("dimension", [2, 3])
def test_divergent_piecewise_interface_actions_are_rejected(dimension: int) -> None:
    whole, geometries = _centroid_fan(dimension)
    vertices = _FAN_VERTICES[dimension]
    centre = vertices.mean(axis=0)
    point = centre + 0.4 * (vertices[1] - centre)
    zero = np.zeros((dimension, dimension))

    def pieces(gradients: list[np.ndarray], values: list[float]) -> list[SimplexPiece]:
        return [
            SimplexPiece(
                geometry,
                QuadraticPolynomial(value - gradient @ point, gradient, zero),
            )
            for geometry, gradient, value in zip(
                geometries, gradients, values, strict=True
            )
        ]

    count = len(geometries)
    smooth = [np.ones(dimension)] * count
    kinked = [np.ones(dimension) + 0.3 * i * np.eye(dimension)[0] for i in range(count)]
    jump = pieces(smooth, [0.4 + 0.1 * i for i in range(count)])
    kink = pieces(kinked, [0.4] * count)
    with pytest.raises(SingularPointError, match="divergent"):
        piecewise_affine_action(jump, point, 0.3)
    # A kink is finite below one half and diverges from one half on.
    assert np.isfinite(piecewise_affine_action(kink, point, 0.3))
    for order in (0.5, 0.75):
        with pytest.raises(SingularPointError, match="divergent"):
            piecewise_affine_action(kink, point, order)
    # A nonzero value on the outer boundary diverges at every order.
    with pytest.raises(SingularPointError, match="divergent"):
        piecewise_affine_action(pieces(smooth, [0.4] * count), vertices[0], 0.3)
    overlapping = [SimplexPiece(whole, kink[0].polynomial), *kink]
    with pytest.raises(ValueError, match="overlap"):
        piecewise_affine_action(overlapping, point, 0.3)
