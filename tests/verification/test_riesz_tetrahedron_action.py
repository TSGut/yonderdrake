"""Independent volume checks for the tetrahedral Riesz action."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import nquad, quad
from tests.reference.riesz import (
    outside_tetrahedron_volume_oracle,
    riesz_normalization,
    tetrahedron_face_formula_oracle,
)

from yonderdrake.riesz.geometry import TetrahedronGeometry
from yonderdrake.riesz.tetrahedron_action import (
    _automatic_appell_mask,
    _edge_geometry,
    _face_integrals_many,
    _projected_turns,
    _tetrahedron_piece_action_many_unchecked,
    tetrahedron_action,
    tetrahedron_action_many,
)
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    SingularPointError,
)


@pytest.mark.verification
@pytest.mark.parametrize(
    "polynomial",
    [
        AffinePolynomial(0.7, np.array([0.2, -0.3, 0.4])),
        QuadraticPolynomial(
            0.7,
            np.array([0.2, -0.3, 0.4]),
            np.array(
                [
                    [0.5, 0.1, -0.2],
                    [0.1, -0.4, 0.3],
                    [-0.2, 0.3, 0.2],
                ]
            ),
        ),
    ],
)
def test_tetrahedron_action_matches_independent_outside_volume_integral(
    polynomial: AffinePolynomial | QuadraticPolynomial,
) -> None:
    geometry = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    point = np.array([1.2, 0.3, 0.4])
    order = 0.3

    def integrand(third: float, second: float, first: float) -> float:
        source = np.array([first, second, third])
        return polynomial(source) / np.linalg.norm(source - point) ** (
            3.0 + 2.0 * order
        )

    integral, error = nquad(
        integrand,
        [
            lambda second, first: [0.0, 1.0 - first - second],
            lambda first: [0.0, 1.0 - first],
            [0.0, 1.0],
        ],
        opts={"epsabs": 2.0e-11, "epsrel": 2.0e-11},
    )
    expected = -float(riesz_normalization(3, order)) * integral
    actual = tetrahedron_action(geometry, polynomial, point, order)
    assert error < 2.0e-10
    assert actual == pytest.approx(expected, rel=3.0e-10, abs=3.0e-11)
    np.testing.assert_allclose(
        tetrahedron_action_many(geometry, polynomial, [point], order),
        [actual],
    )


@pytest.mark.verification
def test_tetrahedron_action_handles_zero_trace_on_a_support_face() -> None:
    geometry = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    point = np.array([0.23, 0.31, 0.0])
    zero_trace = AffinePolynomial(0.0, np.array([0.0, 0.0, 1.0]))
    value = tetrahedron_action(geometry, zero_trace, point, 0.3)
    assert np.isfinite(value)
    np.testing.assert_allclose(
        tetrahedron_action_many(
            geometry,
            zero_trace,
            [[1.2, 0.3, 0.4], point],
            0.3,
        ),
        [
            tetrahedron_action(geometry, zero_trace, [1.2, 0.3, 0.4], 0.3),
            value,
        ],
    )

    nonzero_trace = AffinePolynomial(1.0, np.zeros(3))
    with pytest.raises(SingularPointError, match="divergent"):
        tetrahedron_action(geometry, nonzero_trace, point, 0.3)
    with pytest.raises(SingularPointError, match="divergent"):
        tetrahedron_action(geometry, zero_trace, point, 0.6)


@pytest.mark.verification
def test_vectorized_face_integrals_handle_mixed_coplanar_targets() -> None:
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    points = np.array([[0.23, 0.31, 0.0], [0.3, 0.2, 0.4]])
    for edge_evaluation in ("appell", "quadrature"):
        together = _face_integrals_many(
            face,
            normal,
            points,
            0.3,
            moment_count=3,
            line_count=3,
            edge_evaluation=edge_evaluation,
        )
        separate = [
            _face_integrals_many(
                face,
                normal,
                point[None, :],
                0.3,
                moment_count=3,
                line_count=3,
                edge_evaluation=edge_evaluation,
            )
            for point in points
        ]
        for name in ("signed_distances", "moments", "lines", "offsets"):
            np.testing.assert_allclose(
                getattr(together, name),
                np.concatenate([getattr(part, name) for part in separate], axis=-1),
            )
        # In the plane of the face only the moment of the gradient term is kept.
        assert together.signed_distances[0] == 0.0
        assert np.all(together.moments[[0, 2], 0] == 0.0)
        assert np.all(together.lines[:, :, 0] == 0.0)


@pytest.mark.verification
@pytest.mark.parametrize(
    ("point", "order"),
    [
        (np.array([0.2, 0.3, 0.4]), 0.3),
        (np.array([0.5, -0.01, 0.01]), 0.5),
    ],
)
def test_appell_face_integrals_match_independent_integrals(
    point: np.ndarray,
    order: float,
) -> None:
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    actual = _face_integrals_many(
        face,
        normal,
        point[None, :],
        order,
        moment_count=4,
        line_count=4,
        edge_evaluation="appell",
    )

    def surface_integral(exponent: float) -> float:
        def integrand(second: float, first: float) -> float:
            relative = np.array([first, second, 0.0]) - point
            return float(np.dot(relative, relative) ** (-exponent))

        value, error = nquad(
            integrand,
            [lambda first: [0.0, 1.0 - first], [0.0, 1.0]],
            opts={"epsabs": 2.0e-10, "epsrel": 2.0e-10, "limit": 300},
        )
        assert error < 2.0e-7 * max(1.0, abs(value))
        return float(value)

    # The moments I_e with e = 3/2 + s - i.
    expected = np.array([surface_integral(1.5 + order - index) for index in range(4)])
    np.testing.assert_allclose(
        actual.moments[:, 0], expected, rtol=2.0e-9, atol=2.0e-11
    )

    projection = point - np.dot(point - face[0], normal) * normal
    for edge_index, (left, right) in enumerate(
        zip(face, np.roll(face, -1, axis=0), strict=True)
    ):
        edge = right - left
        foot = np.dot(projection - left, edge) / np.dot(edge, edge)
        # The signed distance from the projected target to the edge line, in
        # edge lengths, positive where the face lies on the left of the edge.
        offset = np.dot(np.cross(left - projection, edge), normal) / np.dot(edge, edge)
        assert actual.offsets[edge_index, 0] == pytest.approx(offset, abs=1.0e-15)
        for moment in range(4):
            value, error = quad(
                _line_moment_integrand,
                0.0,
                1.0,
                args=(left, edge, point, foot, moment, order),
                epsabs=1.0e-13,
                epsrel=1.0e-13,
            )
            assert error < 1.0e-9 * max(1.0, abs(value))
            assert actual.lines[edge_index, moment, 0] == pytest.approx(
                value, rel=2.0e-9, abs=2.0e-11
            )


def _line_moment_integrand(
    parameter: float,
    left: np.ndarray,
    edge: np.ndarray,
    point: np.ndarray,
    foot: float,
    moment: int,
    order: float,
) -> float:
    relative = left + parameter * edge - point
    return float(
        (parameter - foot) ** moment * np.dot(relative, relative) ** (-0.5 - order)
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.2, 0.5, 0.8])
def test_appell_face_integrals_match_high_order_edge_quadrature(order: float) -> None:
    face = np.array([[0.1, -0.2, 0.3], [1.2, 0.1, 0.4], [-0.1, 0.9, 0.6]])
    raw_normal = np.cross(face[1] - face[0], face[2] - face[0])
    normal = raw_normal / np.linalg.norm(raw_normal)
    points = np.array([[0.3, 0.2, 1.1], [1.4, -0.4, 0.8], [-0.5, 0.1, -0.2]])
    expected = _face_integrals_many(
        face,
        normal,
        points,
        order,
        moment_count=4,
        line_count=5,
        tangent_count=128,
        edge_evaluation="quadrature",
    )
    actual = _face_integrals_many(
        face,
        normal,
        points,
        order,
        moment_count=4,
        line_count=5,
        edge_evaluation="appell",
    )
    for name in ("moments", "lines", "offsets"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), rtol=4.0e-10, atol=2.0e-11
        )


@pytest.mark.verification
def test_automatic_edge_evaluation_routes_by_projected_edge_separation() -> None:
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    points = np.array([[0.5, -0.01, 0.01], [3.0, 2.0, 4.0]])
    np.testing.assert_array_equal(
        _automatic_appell_mask(face, normal, points),
        [True, False],
    )

    def integrals(targets: np.ndarray, edge_evaluation: str) -> object:
        return _face_integrals_many(
            face,
            normal,
            targets,
            0.5,
            moment_count=3,
            line_count=2,
            edge_evaluation=edge_evaluation,
        )

    automatic = integrals(points, "automatic")
    near_appell = integrals(points[:1], "appell")
    far_quadrature = integrals(points[1:], "quadrature")
    for name in ("signed_distances", "moments", "lines", "offsets"):
        values = getattr(automatic, name)
        np.testing.assert_array_equal(
            values[..., 0], getattr(near_appell, name)[..., 0]
        )
        np.testing.assert_array_equal(
            values[..., 1], getattr(far_quadrature, name)[..., 0]
        )

    scale = 37.0
    np.testing.assert_array_equal(
        _automatic_appell_mask(scale * face, normal, scale * points),
        [True, False],
    )


@pytest.mark.verification
def test_appell_is_default_for_direct_tetrahedron_actions() -> None:
    geometry = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    polynomial = QuadraticPolynomial(
        0.7,
        np.array([0.2, -0.3, 0.4]),
        np.array([[0.5, 0.1, -0.2], [0.1, -0.4, 0.3], [-0.2, 0.3, 0.2]]),
    )
    points = np.array([[0.5, -0.01, 0.01], [1.2, 0.3, 0.4]])
    expected = _tetrahedron_piece_action_many_unchecked(
        SimplexPiece(geometry, polynomial),
        points,
        0.7,
        edge_evaluation="appell",
    )
    np.testing.assert_array_equal(
        tetrahedron_action_many(geometry, polynomial, points, 0.7), expected
    )
    assert tetrahedron_action(geometry, polynomial, points[0], 0.7) == expected[0]


@pytest.mark.verification
def test_tetrahedron_action_validates_targets_and_polynomial_dimension() -> None:
    geometry = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    polynomial = AffinePolynomial(0.0, np.ones(3))
    with pytest.raises(ValueError, match="length 3"):
        tetrahedron_action(geometry, polynomial, [0.2, 0.3], 0.3)
    with pytest.raises(ValueError, match="shape"):
        tetrahedron_action_many(geometry, polynomial, [0.2, 0.3, 0.4], 0.3)
    with pytest.raises(ValueError, match="finite"):
        tetrahedron_action_many(geometry, polynomial, [[np.nan, 0.3, 0.4]], 0.3)

    two_dimensional = AffinePolynomial(0.0, np.ones(2))
    with pytest.raises(ValueError, match="three-dimensional"):
        tetrahedron_action(geometry, two_dimensional, [1.2, 0.3, 0.4], 0.3)
    with pytest.raises(ValueError, match="three-dimensional"):
        tetrahedron_action_many(geometry, two_dimensional, [[1.2, 0.3, 0.4]], 0.3)


# A tetrahedron with the face (0,0,0), (1,0,1), (0,1,1) in the plane z = x + y.
# The point (1.5, 0.5, 2) lies in that plane but outside the face, so the
# action is smooth along the normal line through it, plane included.
_TILTED_VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.2, 0.3, 1.8]]
)
_TILTED_POLYNOMIAL = QuadraticPolynomial(
    0.7,
    np.array([0.2, -0.3, 0.4]),
    np.array([[0.5, 0.1, -0.2], [0.1, -0.4, 0.3], [-0.2, 0.3, 0.2]]),
)
_PLANE_POINT = np.array([1.5, 0.5, 2.0])
_PLANE_NORMAL = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
_PLANE_OFFSETS = np.array(
    [0.0, *(sign * 10.0**-power for power in range(2, 13) for sign in (1.0, -1.0))]
)


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
@pytest.mark.parametrize("order", [0.25, 0.5, 0.75])
def test_tetrahedron_action_is_smooth_through_a_face_supporting_plane(
    order: float,
    edge_evaluation: str,
) -> None:
    # Each edge of the face carried the constant h^(2 - 2e) times its angle
    # at the projected target; outside the face the angles sum to zero, and
    # the rounding of the cancelled constants grew like h^(-1-2s), to a
    # relative error of 5e3 at h = 1e-12 and s = 3/4.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    points = _PLANE_POINT + _PLANE_OFFSETS[:, None] * _PLANE_NORMAL
    actual = _tetrahedron_piece_action_many_unchecked(
        SimplexPiece(geometry, _TILTED_POLYNOMIAL),
        points,
        order,
        edge_evaluation=edge_evaluation,
    )
    expected = [
        outside_tetrahedron_volume_oracle(
            _TILTED_VERTICES, _TILTED_POLYNOMIAL, point, order
        )
        for point in points
    ]
    np.testing.assert_allclose(actual, expected, rtol=1.0e-10, atol=0.0)


@pytest.mark.verification
def test_public_actions_agree_on_a_batch_across_a_face_supporting_plane() -> None:
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    points = np.array(
        [
            [1.1, 0.6, 2.4],
            _PLANE_POINT,
            _PLANE_POINT + 1.0e-11 * _PLANE_NORMAL,
            _PLANE_POINT - 1.0e-9 * _PLANE_NORMAL,
            [1.2, 0.3, 0.4],
        ]
    )
    for order in (0.25, 0.5, 0.75):
        batch = tetrahedron_action_many(geometry, _TILTED_POLYNOMIAL, points, order)
        scalar = [
            tetrahedron_action(geometry, _TILTED_POLYNOMIAL, point, order)
            for point in points
        ]
        np.testing.assert_allclose(batch, scalar, rtol=1.0e-13, atol=0.0)
        expected = [
            outside_tetrahedron_volume_oracle(
                _TILTED_VERTICES, _TILTED_POLYNOMIAL, point, order
            )
            for point in points
        ]
        np.testing.assert_allclose(batch, expected, rtol=1.0e-10, atol=0.0)


@pytest.mark.verification
@pytest.mark.parametrize(
    ("rotation_seed", "shift", "scale"),
    [
        (None, (1.0e3, -2.0e3, 5.0e2), 1.0),
        (7, (0.0, 0.0, 0.0), 1.0),
        (None, (0.0, 0.0, 0.0), 1.0e-3),
        (None, (0.0, 0.0, 0.0), 1.0e3),
        (11, (-7.0, 3.0, 11.0), 37.0),
    ],
)
@pytest.mark.parametrize("degree", [0, 1, 2])
def test_near_plane_action_is_invariant_under_rigid_motion_and_scaling(
    rotation_seed: int | None,
    shift: tuple[float, float, float],
    scale: float,
    degree: int,
) -> None:
    # The criteria of the evaluation are angles and exponents only, so a
    # moved, turned or rescaled problem behaves like the original one.
    if rotation_seed is None:
        rotation = np.eye(3)
    else:
        q, _ = np.linalg.qr(np.random.default_rng(rotation_seed).normal(size=(3, 3)))
        rotation = q * np.sign(np.linalg.det(q))
    offset = np.asarray(shift)
    vertices = scale * _TILTED_VERTICES @ rotation.T + offset
    # P_moved(y) = P(x) with x = R^T (y - shift) / scale.
    linear = rotation / scale
    origin = -rotation.T @ offset / scale
    hessian = _TILTED_POLYNOMIAL.hessian if degree == 2 else np.zeros((3, 3))
    gradient = _TILTED_POLYNOMIAL.gradient if degree >= 1 else np.zeros(3)
    constant = (
        _TILTED_POLYNOMIAL.constant
        + gradient @ origin
        + 0.5 * origin @ hessian @ origin
    )
    moved_gradient = linear @ (gradient + hessian @ origin)
    polynomial: AffinePolynomial | QuadraticPolynomial = (
        QuadraticPolynomial(constant, moved_gradient, linear @ hessian @ linear.T)
        if degree == 2
        else AffinePolynomial(constant, moved_gradient)
    )
    geometry = TetrahedronGeometry.from_vertices(vertices)
    offsets = np.array([0.0, 1.0e-12, -1.0e-12, 1.0e-8, -1.0e-6])
    points = (
        scale * (_PLANE_POINT + offsets[:, None] * _PLANE_NORMAL) @ rotation.T + offset
    )
    for order in (0.25, 0.75):
        actual = tetrahedron_action_many(geometry, polynomial, points, order)
        expected = [
            outside_tetrahedron_volume_oracle(vertices, polynomial, point, order)
            for point in points
        ]
        np.testing.assert_allclose(actual, expected, rtol=1.0e-9, atol=0.0)


@pytest.mark.verification
def test_projected_turns_are_exact_off_the_face_boundary() -> None:
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    projections = np.array(
        [
            [2.0, 3.0, 0.0],
            [0.5, -1.0e-15, 0.0],
            [0.25, 0.25, 0.0],
            [0.5, 1.0e-15, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    turns = _projected_turns(_edge_geometry(face, normal, projections))
    # Outside and inside the face the angle is a whole turn, exactly; on an
    # edge it is half a turn and at a vertex the angle of that vertex.
    assert turns[0] == 0.0
    assert turns[1] == 0.0
    assert abs(turns[2]) == 2.0 * np.pi
    assert abs(turns[3]) == 2.0 * np.pi
    assert abs(turns[4]) == pytest.approx(np.pi, abs=1.0e-14)
    assert abs(turns[5]) == pytest.approx(0.5 * np.pi, abs=1.0e-14)


def _tilted_face_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The face in z = x + y, its outward normal, an edge midpoint, and the
    unit vector from that midpoint toward the face centroid."""
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    index = int(
        np.argmin([np.max(np.abs(f[:, 2] - f[:, 0] - f[:, 1])) for f in geometry.faces])
    )
    face, normal = geometry.faces[index], geometry.face_normals[index]
    midpoint = 0.5 * (face[0] + face[1])
    inward = face.mean(axis=0) - midpoint
    return face, normal, midpoint, inward / np.linalg.norm(inward)


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
def test_tetrahedron_action_near_an_edge_and_a_vertex(edge_evaluation: str) -> None:
    # Within 1e-7 of an edge or a vertex, a projected target lies close to an
    # edge line of the neighbouring faces; the adaptive edge rule failed there
    # with relative errors of order one.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    face, normal, midpoint, inward = _tilted_face_frame()
    outward = midpoint - _TILTED_VERTICES.mean(axis=0)
    outward /= np.linalg.norm(outward)
    corner = face[0] - _TILTED_VERTICES.mean(axis=0)
    corner /= np.linalg.norm(corner)
    points = np.array(
        [
            midpoint + 1.0e-7 * outward,
            midpoint - 1.0e-7 * outward,
            face[0] + 1.0e-7 * corner,
            face[0] - 1.0e-7 * corner,
        ]
    )
    polynomials = (AffinePolynomial(0.7, np.zeros(3)), _TILTED_POLYNOMIAL)
    for polynomial in polynomials:
        for order in (0.25, 0.5, 0.75):
            actual = _tetrahedron_piece_action_many_unchecked(
                SimplexPiece(geometry, polynomial),
                points,
                order,
                edge_evaluation=edge_evaluation,
            )
            expected = [
                tetrahedron_face_formula_oracle(
                    _TILTED_VERTICES, polynomial, point, order
                )
                for point in points
            ]
            np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=0.0)


@pytest.mark.verification
def test_tetrahedron_action_crossing_over_a_face_edge() -> None:
    # At a fixed height above the face plane the projected target crosses an
    # edge of the face; the action is smooth along this line.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    _, normal, midpoint, inward = _tilted_face_frame()
    offsets = np.array([-1.0e-6, -1.0e-12, 0.0, 1.0e-12, 1.0e-6])
    points = midpoint + offsets[:, None] * inward + 1.0e-6 * normal
    for order in (0.25, 0.75):
        actual = tetrahedron_action_many(geometry, _TILTED_POLYNOMIAL, points, order)
        expected = [
            tetrahedron_face_formula_oracle(
                _TILTED_VERTICES, _TILTED_POLYNOMIAL, point, order
            )
            for point in points
        ]
        np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=0.0)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.1, 0.25, 0.4])
def test_zero_trace_action_on_a_support_face_matches_the_ray_formula(
    order: float,
) -> None:
    # A source that vanishes on a face has a finite action on that face for
    # s < 1/2. The face moment of the target's own face is integrable there;
    # a fixed face rule gave relative errors of order one.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    face, normal, midpoint, inward = _tilted_face_frame()
    plane = np.array([-1.0, -1.0, 1.0])
    other = np.array([0.2, -0.3, 0.0])
    zero_trace = QuadraticPolynomial(
        0.0, 0.7 * plane, np.outer(plane, other) + np.outer(other, plane)
    )
    assert np.allclose([zero_trace(vertex) for vertex in face], 0.0)
    points = [
        face.mean(axis=0),
        midpoint + 1.0e-4 * inward,
        face[0] + 0.15 * (face[1] - face[0]) + 0.6 * (face[2] - face[0]),
    ]
    for point in points:
        assert geometry.classify(point) == "face"
        expected = tetrahedron_face_formula_oracle(
            _TILTED_VERTICES, zero_trace, point, order
        )
        actual = tetrahedron_action(geometry, zero_trace, point, order)
        assert actual == pytest.approx(expected, rel=1.0e-10)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.25, 0.5, 0.75])
def test_tetrahedron_action_on_the_lines_of_its_edges(order: float) -> None:
    # A target on the line of an edge, beyond either end, lies in the planes
    # of both faces at that edge; the face distance and the distance to the
    # edge line are zero together, and the tangential term returned NaN.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    points = [[2.0, 0.0, 2.0], [0.0, 2.0, 2.0], [-1.0, 0.0, -1.0]]
    for first in range(4):
        for second in range(first + 1, 4):
            start, end = _TILTED_VERTICES[first], _TILTED_VERTICES[second]
            points += [start + (start - end), end + (end - start)]
    batch = tetrahedron_action_many(geometry, _TILTED_POLYNOMIAL, points, order)
    expected = [
        outside_tetrahedron_volume_oracle(
            _TILTED_VERTICES, _TILTED_POLYNOMIAL, point, order
        )
        for point in points
    ]
    # The face sum amplifies the error of the Appell values (tolerance
    # 2e-13) about 1e3-fold here: measured 3e-11 on macOS and 4e-10 on Linux.
    np.testing.assert_allclose(batch, expected, rtol=1.0e-9, atol=0.0)
    scalar = [
        tetrahedron_action(geometry, _TILTED_POLYNOMIAL, point, order)
        for point in points
    ]
    np.testing.assert_allclose(scalar, expected, rtol=1.0e-9, atol=0.0)


def _support_targets() -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
    """A face, an edge and a vertex point, each with the outward normals of
    the faces through it. The edge point is not exactly on the edge line in
    binary."""
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    targets = {
        "face": _TILTED_VERTICES[:3].mean(axis=0),
        "edge": _TILTED_VERTICES[1] + (_TILTED_VERTICES[3] - _TILTED_VERTICES[1]) / 3,
        "vertex": _TILTED_VERTICES[0],
    }
    result = {}
    for name, point in targets.items():
        assert geometry.classify(point) == name
        normals = [
            normal
            for face, normal in zip(geometry.faces, geometry.face_normals, strict=True)
            if abs(np.dot(face[0] - point, normal)) <= geometry.tolerance
        ]
        result[name] = (point, normals)
    return result


def _centred(
    point: np.ndarray, gradient: np.ndarray, hessian: np.ndarray
) -> QuadraticPolynomial:
    """``P(y) = gradient . (y - x) + (y - x) . hessian (y - x) / 2``."""
    return QuadraticPolynomial(
        0.5 * point @ hessian @ point - gradient @ point,
        gradient - hessian @ point,
        hessian,
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.5, 0.75, 0.95])
def test_finite_support_actions_for_orders_from_one_half(order: float) -> None:
    # Near a support point x the integrand is P(y)|y-x|^(-3-2s) over the
    # tangent cone of the tetrahedron. With P(x) = 0 the linear part gives
    # grad P(x) . c_K int r^(-2s) dr, c_K the first moment of the cone's
    # directions, and the quadratic part is integrable. The action is finite
    # when grad P(x) . c_K = 0: for a source vanishing to second order, and
    # for gradients that balance over the faces through x.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    targets = _support_targets()
    plane = np.array([-1.0, -1.0, 1.0])
    hessian = np.array([[0.5, 0.1, -0.2], [0.1, -0.4, 0.3], [-0.2, 0.3, 0.2]])
    face_point, (face_normal,) = targets["face"]
    edge_point, edge_normals = targets["edge"]
    vertex_point, vertex_normals = targets["vertex"]
    cone = sum(
        abs(
            float(
                _projected_turns(
                    _edge_geometry(face, normal, vertex_point[None, :], 1.0e-12)
                )[0]
            )
        )
        * normal
        for face, normal in zip(geometry.faces, geometry.face_normals, strict=True)
        if any(np.array_equal(normal, other) for other in vertex_normals)
    )
    cases = [
        # The reported case: (z - x - y)^2 inside the face z = x + y.
        (
            QuadraticPolynomial(0.0, np.zeros(3), 2.0 * np.outer(plane, plane)),
            face_point,
        ),
        (_centred(face_point, np.zeros(3), hessian), face_point),
        (_centred(edge_point, np.zeros(3), hessian), edge_point),
        (_centred(vertex_point, np.zeros(3), hessian), vertex_point),
        # Gradients balanced over the faces through the target.
        (
            _centred(face_point, np.cross(face_normal, [0.3, -0.7, 0.2]), hessian),
            face_point,
        ),
        (_centred(edge_point, edge_normals[0] - edge_normals[1], hessian), edge_point),
        (
            _centred(vertex_point, np.cross(cone, [0.3, -0.7, 0.2]), hessian),
            vertex_point,
        ),
    ]
    outside = np.array([1.5, 0.5, 2.0])
    for polynomial, point in cases:
        expected = tetrahedron_face_formula_oracle(
            _TILTED_VERTICES, polynomial, point, order
        )
        actual = tetrahedron_action(geometry, polynomial, point, order)
        assert actual == pytest.approx(expected, rel=1.0e-10)
        batch = tetrahedron_action_many(geometry, polynomial, [outside, point], order)
        assert batch[1] == actual
        assert batch[0] == tetrahedron_action(geometry, polynomial, outside, order)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.5, 0.75, 0.95])
def test_divergent_support_actions_are_rejected(order: float) -> None:
    # A nonzero value, or a gradient with a component along the first moment
    # of the tangent cone, makes the action at a support point divergent.
    geometry = TetrahedronGeometry.from_vertices(_TILTED_VERTICES)
    targets = _support_targets()
    face_point, (face_normal,) = targets["face"]
    edge_point, edge_normals = targets["edge"]
    vertex_point, vertex_normals = targets["vertex"]
    cases = [
        (AffinePolynomial(1.0, np.zeros(3)), face_point),
        (AffinePolynomial(-face_normal @ face_point, face_normal), face_point),
        (AffinePolynomial(-face_normal @ vertex_point, face_normal), vertex_point),
        (
            AffinePolynomial(
                -(edge_normals[0] + edge_normals[1]) @ edge_point,
                edge_normals[0] + edge_normals[1],
            ),
            edge_point,
        ),
        (
            AffinePolynomial(-sum(vertex_normals) @ vertex_point, sum(vertex_normals)),
            vertex_point,
        ),
    ]
    for polynomial, point in cases:
        with pytest.raises(SingularPointError, match="divergent"):
            tetrahedron_action(geometry, polynomial, point, order)
        with pytest.raises(SingularPointError, match="divergent"):
            tetrahedron_action_many(geometry, polynomial, [point], order)
