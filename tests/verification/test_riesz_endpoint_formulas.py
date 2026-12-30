"""Endpoint formulas of any degree against independent references."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from tests.reference.riesz import (
    outside_tetrahedron_volume_oracle,
    outside_triangle_float_oracle,
)

from yonderdrake.riesz.geometry import TetrahedronGeometry, TriangleGeometry
from yonderdrake.riesz.polynomial import (
    AffinePolynomial,
    MonomialPolynomial,
    QuadraticPolynomial,
    homogeneous_exponents,
)
from yonderdrake.riesz.tetrahedron_action import (
    _dilogarithm,
    _tetrahedron_actions_many_unchecked,
    tetrahedron_action,
    tetrahedron_action_many,
)
from yonderdrake.riesz.triangle_action import (
    SimplexPiece,
    SingularPointError,
    _line_power_integral_many,
    _triangle_boundary_actions_many,
    piecewise_affine_action,
    triangle_action,
    triangle_action_many,
)

REFERENCES = json.loads(
    (Path(__file__).parent / "data" / "riesz_endpoint_references.json").read_text()
)


def _polynomial(terms: dict[str, str]) -> MonomialPolynomial:
    return MonomialPolynomial.from_terms(
        {
            tuple(int(power) for power in key.split(",")): float(value)
            for key, value in terms.items()
        }
    )


def _random_polynomial(dimension: int, degree: int, seed: int) -> MonomialPolynomial:
    exponents = [
        exponent
        for total in range(degree + 1)
        for exponent in homogeneous_exponents(dimension, total)
    ]
    coefficients = np.random.default_rng(seed).uniform(-1.0, 1.0, size=len(exponents))
    return MonomialPolynomial(np.array(exponents), coefficients)


# Targets outside the tetrahedron lose digits in the sum over the faces: the
# Appell values have relative tolerance 2e-13 and the sum amplifies their
# error, up to 1e3-fold here on macOS and ten times more on Linux. Edge
# quadrature, which the automatic route uses away from the edges, does not.
_STORED_TOLERANCES = {
    "appell": {"interior": 5.0e-12, "near_interior_face_1e-6": 1.0e-13},
    "automatic": {"interior": 5.0e-12, "near_interior_face_1e-6": 1.0e-13},
}
_STORED_EXTERIOR_TOLERANCE = {"appell": 5.0e-9, "automatic": 1.0e-10}


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
def test_tetrahedron_actions_match_the_stored_values(edge_evaluation: str) -> None:
    # Degrees 0, 1, 2, 3 and 5 at s = 1/4, 1/2 and 3/4: inside, outside, in
    # the plane of a face, on the line of an edge, and 1e-9 and 1e-6 from a
    # face plane.
    stored = REFERENCES["tetrahedron"]
    geometry = TetrahedronGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    assert len(stored["cases"]) == 87
    for case in stored["cases"]:
        actual = _tetrahedron_actions_many_unchecked(
            geometry,
            (_polynomial(case["polynomial"]),),
            np.array([case["target"]], dtype=np.float64),
            float(case["s"]),
            edge_evaluation=edge_evaluation,
        )[0, 0]
        tolerance = _STORED_TOLERANCES[edge_evaluation].get(
            case["kind"], _STORED_EXTERIOR_TOLERANCE[edge_evaluation]
        )
        assert actual == pytest.approx(float(case["value"]), rel=tolerance), case[
            "kind"
        ]


@pytest.mark.verification
def test_public_tetrahedron_action_matches_the_stored_values() -> None:
    stored = REFERENCES["tetrahedron"]
    geometry = TetrahedronGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    for case in stored["cases"]:
        polynomial = _polynomial(case["polynomial"])
        target = np.array(case["target"], dtype=np.float64)
        tolerance = _STORED_TOLERANCES["appell"].get(
            case["kind"], _STORED_EXTERIOR_TOLERANCE["appell"]
        )
        actual = tetrahedron_action(geometry, polynomial, target, float(case["s"]))
        assert actual == pytest.approx(float(case["value"]), rel=tolerance)
        batch = tetrahedron_action_many(
            geometry, polynomial, [target], float(case["s"])
        )
        assert batch[0] == actual


def _order_tolerance(degree: str, name: str, edge_evaluation: str) -> float:
    close = name.startswith(("near_interior_face", "above_face", "near_edge"))
    if close:
        return 5.0e-12
    if name == "interior":
        # At |s - 1/2| = 1e-3 the lower face moment divides a difference of
        # Appell and elementary values by 1 - 2s: measured 2e-11 on macOS.
        return 1.0e-9
    if name == "far_exterior":
        # Nine diameters away the faces cancel. For degree two this amplifies
        # the error of the Appell values (tolerance 2e-13) up to 3e8-fold, to
        # 6e-5: measured 4e-7 on macOS and 1.2e-5 on Linux.
        if edge_evaluation == "appell":
            return 2.0e-4 if degree == "2" else 1.0e-5
        return 1.0e-7
    # Measured 1e-9 with the Appell values of macOS and 1e-11 without them.
    return 5.0e-8 if edge_evaluation == "appell" else 1.0e-9


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
@pytest.mark.parametrize("degree", ["1", "2"])
def test_tetrahedron_actions_match_the_formula_through_half_order(
    degree: str,
    edge_evaluation: str,
) -> None:
    # Sixteen orders from 0.1 to 0.99, eight of them within 1e-2 of 1/2,
    # with 1/2 itself. Targets from 1e-9 to nine diameters from a face.
    stored = REFERENCES["tetrahedron_orders"]
    geometry = TetrahedronGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    polynomial = _polynomial(stored["polynomials"][degree])
    checked = 0
    for key, value in stored["values"].items():
        case_degree, name, order = key.split("|")
        if case_degree != degree:
            continue
        actual = _tetrahedron_actions_many_unchecked(
            geometry,
            (polynomial,),
            np.array([stored["targets"][name]], dtype=np.float64),
            float(order),
            edge_evaluation=edge_evaluation,
        )[0, 0]
        assert actual == pytest.approx(
            float(value), rel=_order_tolerance(degree, name, edge_evaluation)
        ), key
        checked += 1
    assert checked == 13 * 16


# Next to a vertex the action grows like distance^(-2s). Every edge and
# face quantity is taken from the vertex nearest to the target, so the
# relative error does not grow with it: measured 1e-14 from 1e-7 to 1e-11
# away. A source without monomials of degree zero and one keeps a constant
# term of size distance^2 only, so it tests the terms of degree two and
# higher: measured 2e-11 of a value of size 1e-4 to 1e-2.
_VERTEX_TOLERANCE = 1.0e-11
_FLAT_VERTEX_TOLERANCE = 1.0e-9
_TRIANGLE_VERTEX_TOLERANCE = 1.0e-12


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
@pytest.mark.parametrize("name", ["2", "2_flat", "3_flat", "4_flat"])
def test_tetrahedron_actions_next_to_a_vertex_match_the_formula(
    name: str,
    edge_evaluation: str,
) -> None:
    # Targets 1e-8 to 1e-11 from a vertex, inside and outside. On an edge
    # that ends at the vertex, sigma = H^2 + L^2 tau^2 at that end is then
    # below the rounding of sigma at the other end.
    stored = REFERENCES["tetrahedron_near_vertex"]
    polynomial = _polynomial(stored["polynomials"][name])
    names = list(stored["targets"])
    points = np.array([stored["targets"][key] for key in names], dtype=np.float64)
    checked = 0
    for tetrahedron, vertices in stored["tetrahedra"].items():
        geometry = TetrahedronGeometry.from_vertices(
            np.array(vertices, dtype=np.float64)
        )
        for order in stored["orders"]:
            with (
                warnings.catch_warnings(),
                np.errstate(divide="raise", over="raise", invalid="raise"),
            ):
                warnings.simplefilter("error")
                actual = _tetrahedron_actions_many_unchecked(
                    geometry,
                    (polynomial,),
                    points,
                    float(order),
                    edge_evaluation=edge_evaluation,
                )[0]
            for target, value in zip(names, actual, strict=True):
                key = f"{tetrahedron}|{name}|{target}|{order}"
                tolerance = (
                    _FLAT_VERTEX_TOLERANCE
                    if name.endswith("flat")
                    else _VERTEX_TOLERANCE
                )
                assert value == pytest.approx(
                    float(stored["values"][key]), rel=tolerance
                ), key
                checked += 1
    assert checked == 2 * 8 * 5


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.25, 0.5, 0.501, 0.75, 0.95])
def test_public_tetrahedron_action_is_finite_next_to_a_vertex(order: float) -> None:
    stored = REFERENCES["tetrahedron_near_vertex"]
    geometry = TetrahedronGeometry.from_vertices(
        np.array(stored["tetrahedra"]["corner"], dtype=np.float64)
    )
    # The polynomial "2" of the stored values.
    polynomial = QuadraticPolynomial(
        0.7, np.ones(3), np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    names = list(stored["targets"])
    points = np.array([stored["targets"][key] for key in names], dtype=np.float64)
    with (
        warnings.catch_warnings(),
        np.errstate(divide="raise", over="raise", invalid="raise"),
    ):
        warnings.simplefilter("error")
        batch = tetrahedron_action_many(geometry, polynomial, points, order)
        single = [
            tetrahedron_action(geometry, polynomial, point, order) for point in points
        ]
    for target, value, alone in zip(names, batch, single, strict=True):
        reference = float(stored["values"][f"corner|2|{target}|{order}"])
        assert value == pytest.approx(reference, rel=_VERTEX_TOLERANCE), target
        assert alone == pytest.approx(reference, rel=_VERTEX_TOLERANCE), target


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
def test_tetrahedron_actions_next_to_an_offset_vertex_match_the_formula(
    edge_evaluation: str,
) -> None:
    # A tilted tetrahedron with the vertex away from the origin: the offset
    # of the target from the vertex is far below the rounding of its
    # coordinates relative to the other vertices.
    stored = REFERENCES["tetrahedron_near_offset_vertex"]
    geometry = TetrahedronGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    assert len(stored["cases"]) == 72
    for case in stored["cases"]:
        with (
            warnings.catch_warnings(),
            np.errstate(divide="raise", over="raise", invalid="raise"),
        ):
            warnings.simplefilter("error")
            actual = _tetrahedron_actions_many_unchecked(
                geometry,
                (_polynomial(stored["polynomials"][str(case["degree"])]),),
                np.array([case["target"]], dtype=np.float64),
                float(case["s"]),
                edge_evaluation=edge_evaluation,
            )[0, 0]
        assert actual == pytest.approx(float(case["value"]), rel=_VERTEX_TOLERANCE), (
            case["kind"]
        )


@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2, 4])
def test_triangle_actions_next_to_a_vertex_match_the_formula(degree: int) -> None:
    # 1e-7 to 1e-11 from each vertex of a tilted triangle, inside and
    # outside. Each vertex is the right end of one edge and the left end of
    # another.
    stored = REFERENCES["triangle_near_vertex"]
    geometry = TriangleGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    polynomial = _polynomial(stored["polynomials"][str(degree)])
    checked = 0
    for case in stored["cases"]:
        if case["degree"] != degree:
            continue
        with (
            warnings.catch_warnings(),
            np.errstate(divide="raise", over="raise", invalid="raise"),
        ):
            warnings.simplefilter("error")
            actual = triangle_action(
                geometry,
                polynomial,
                np.array(case["target"], dtype=np.float64),
                float(case["s"]),
            )
        assert actual == pytest.approx(
            float(case["value"]), rel=_TRIANGLE_VERTEX_TOLERANCE
        ), case["kind"]
        checked += 1
    assert checked == 3 * 3 * 2 * 4


# A target nine diameters away sees the Taylor terms of degree m cancel
# like (distance / diameter)^m; on the line of an edge, about one diameter
# away, the same happens to a smaller extent.
_TRIANGLE_TOLERANCES = {
    "far_exterior": {"1": 1.0e-10, "2": 1.0e-8, "3": 1.0e-7, "5": 1.0e-5},
    "edge_line": {"1": 1.0e-11, "2": 1.0e-11, "3": 1.0e-10, "5": 1.0e-9},
}


@pytest.mark.verification
@pytest.mark.parametrize("degree", ["1", "2", "3", "5"])
def test_triangle_actions_match_the_formula_through_half_order(degree: str) -> None:
    # The orders of the tetrahedral test. Targets inside, outside, on the
    # line of an edge, and 1e-6 and 1e-9 from an edge and a vertex.
    stored = REFERENCES["triangle"]
    geometry = TriangleGeometry.from_vertices(
        np.array(stored["vertices"], dtype=np.float64)
    )
    polynomial = _polynomial(stored["polynomials"][degree])
    checked = 0
    for key, value in stored["values"].items():
        case_degree, name, order = key.split("|")
        if case_degree != degree:
            continue
        target = np.array(stored["targets"][name], dtype=np.float64)
        actual = triangle_action(geometry, polynomial, target, float(order))
        tolerance = _TRIANGLE_TOLERANCES.get(name, {}).get(degree, 1.0e-11)
        assert actual == pytest.approx(float(value), rel=tolerance), key
        assert triangle_action_many(geometry, polynomial, [target], float(order))[
            0
        ] == pytest.approx(actual, rel=1.0e-15)
        checked += 1
    assert checked == 8 * 16


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("degree", [3, 4, 6])
def test_high_degree_actions_match_direct_source_integrals(
    degree: int,
    order: float,
) -> None:
    # Outside the simplex the action is an ordinary integral of the source,
    # which the oracles integrate without any boundary reduction.
    triangle = TriangleGeometry.from_vertices([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    planar = _random_polynomial(2, degree, 3)
    for point in ([1.5, 0.9], [-0.3, 0.4], [0.7, -0.6]):
        expected = outside_triangle_float_oracle(triangle, planar, point, order)
        assert triangle_action(triangle, planar, point, order) == pytest.approx(
            expected, rel=2.0e-11
        )
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.2, 0.3, 1.8]]
    )
    tetrahedron = TetrahedronGeometry.from_vertices(vertices)
    spatial = _random_polynomial(3, degree, 5)
    points = np.array([[1.1, 0.6, 2.4], [1.5, 0.5, 2.0], [-0.4, 0.3, 0.2]])
    expected = [
        outside_tetrahedron_volume_oracle(vertices, spatial, point, order, nodes=64)
        for point in points
    ]
    np.testing.assert_allclose(
        tetrahedron_action_many(tetrahedron, spatial, points, order),
        expected,
        rtol=1.0e-8,
        atol=0.0,
    )
    np.testing.assert_allclose(
        _tetrahedron_actions_many_unchecked(
            tetrahedron, (spatial,), points, order, edge_evaluation="automatic"
        )[0],
        expected,
        rtol=5.0e-10,
        atol=0.0,
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.2, 0.5, 0.85])
@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_triangle_action_is_additive_over_a_split(degree: int, order: float) -> None:
    vertices = np.array([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    middle = 0.4 * vertices[1] + 0.6 * vertices[2]
    whole = TriangleGeometry.from_vertices(vertices)
    halves = (
        TriangleGeometry.from_vertices([vertices[0], vertices[1], middle]),
        TriangleGeometry.from_vertices([vertices[0], middle, vertices[2]]),
    )
    polynomial = _random_polynomial(2, degree, 17)
    # Inside each half, outside, and on the line of the cut beyond the triangle.
    points = np.array(
        [[0.7, 0.2], [0.4, 0.6], [1.6, 0.9], [-0.2, 0.3], 2.0 * middle - vertices[0]]
    )
    expected = triangle_action_many(whole, polynomial, points, order)
    actual = sum(
        triangle_action_many(half, polynomial, points, order) for half in halves
    )
    np.testing.assert_allclose(actual, expected, rtol=2.0e-11, atol=0.0)
    # On the cut itself the two halves diverge separately and their sum,
    # taken with one reference length, is the action of the whole triangle.
    on_cut = 0.3 * vertices[0] + 0.7 * middle
    pieces = tuple(SimplexPiece(half, polynomial) for half in halves)
    assert piecewise_affine_action(pieces, on_cut, order) == pytest.approx(
        triangle_action(whole, polynomial, on_cut, order), rel=2.0e-11
    )


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.2, 0.5, 0.85])
@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
def test_tetrahedron_action_is_additive_over_a_split(degree: int, order: float) -> None:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.2, 0.3, 1.8]]
    )
    middle = 0.45 * vertices[2] + 0.55 * vertices[3]
    whole = TetrahedronGeometry.from_vertices(vertices)
    halves = (
        TetrahedronGeometry.from_vertices(
            [vertices[0], vertices[1], vertices[2], middle]
        ),
        TetrahedronGeometry.from_vertices(
            [vertices[0], vertices[1], middle, vertices[3]]
        ),
    )
    polynomial = _random_polynomial(3, degree, 23)
    cut_centre = (vertices[0] + vertices[1] + middle) / 3.0
    # Inside each half, outside, and in the plane of the cut beyond the
    # tetrahedron.
    points = np.array(
        [
            0.25 * (vertices[0] + vertices[1] + vertices[2] + middle),
            0.25 * (vertices[0] + vertices[1] + middle + vertices[3]),
            [1.2, 0.3, 0.4],
            [-0.3, 0.4, 2.2],
            cut_centre + 2.5 * (middle - cut_centre),
        ]
    )
    expected = tetrahedron_action_many(whole, polynomial, points, order)
    actual = sum(
        tetrahedron_action_many(half, polynomial, points, order) for half in halves
    )
    np.testing.assert_allclose(actual, expected, rtol=2.0e-9, atol=0.0)
    pieces = tuple(SimplexPiece(half, polynomial) for half in halves)
    assert piecewise_affine_action(pieces, cut_centre, order) == pytest.approx(
        tetrahedron_action(whole, polynomial, cut_centre, order), rel=2.0e-9
    )


@pytest.mark.verification
@pytest.mark.parametrize("dimension", [2, 3])
def test_action_is_smooth_in_the_order_through_one_half(dimension: int) -> None:
    # At s = 1/2 the terms of degree one, the logarithms and, on
    # tetrahedra, the dilogarithms replace the powers used at every other
    # order. The action is analytic in s, so its value at 1/2 is the mean of
    # the values at 1/2 -+ step up to step^2 / 2 times its second derivative.
    # At distance h from the boundary the action grows like h^(-2s), with
    # second derivative (2 log h)^2: 760 for the closest target, h = 1e-6.
    if dimension == 2:
        geometry: TriangleGeometry | TetrahedronGeometry = (
            TriangleGeometry.from_vertices([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
        )
        points = np.array([[0.6, 0.35], [1.5, 0.9], [0.7, 1.0e-4], [2.5, 0.7]])
        many = triangle_action_many
        tolerance = 5.0e-12
    else:
        geometry = TetrahedronGeometry.from_vertices(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.1, 0.0], [0.3, 0.2, 0.9]]
        )
        points = np.array(
            [
                [0.35, 0.3, 0.2],
                [1.3, 0.6, 0.7],
                [1.4, 0.9, 0.0],
                [0.4, 0.3, 1.0e-6],
                [1.6, 0.0, 0.0],
            ]
        )
        many = tetrahedron_action_many
        tolerance = 2.0e-8
    for degree in (1, 2, 4):
        polynomial = _random_polynomial(dimension, degree, 29)
        centre = many(geometry, polynomial, points, 0.5)
        for step in (1.0e-3, 1.0e-5, 1.0e-7):
            below = many(geometry, polynomial, points, 0.5 - step)
            above = many(geometry, polynomial, points, 0.5 + step)
            np.testing.assert_allclose(
                0.5 * (below + above),
                centre,
                rtol=tolerance + 500.0 * step**2,
                atol=0.0,
            )


@pytest.mark.verification
def test_polynomials_of_mixed_form_share_the_boundary_integrals() -> None:
    rng = np.random.default_rng(31)
    symmetric = rng.normal(size=(3, 3))
    spatial = (
        AffinePolynomial(0.4, rng.normal(size=3)),
        _random_polynomial(3, 4, 37),
        QuadraticPolynomial(-0.2, rng.normal(size=3), symmetric + symmetric.T),
        MonomialPolynomial.from_terms({(0, 0, 0): 0.7}),
    )
    tetrahedron = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [0.2, 0.9, 0.1], [0.3, 0.2, 1.1]]
    )
    points = np.vstack([rng.uniform(-1.0, 2.0, size=(8, 3)), [[0.3, 0.3, 0.3]]])
    for edge_evaluation in ("appell", "automatic"):
        shared = _tetrahedron_actions_many_unchecked(
            tetrahedron, spatial, points, 0.6, edge_evaluation=edge_evaluation
        )
        for row, polynomial in zip(shared, spatial, strict=True):
            alone = _tetrahedron_actions_many_unchecked(
                tetrahedron, (polynomial,), points, 0.6, edge_evaluation=edge_evaluation
            )
            np.testing.assert_allclose(row, alone[0], rtol=1.0e-11, atol=1.0e-12)
    planar = (
        AffinePolynomial(0.4, rng.normal(size=2)),
        _random_polynomial(2, 5, 41),
        QuadraticPolynomial(
            -0.2, rng.normal(size=2), symmetric[:2, :2] + symmetric[:2, :2].T
        ),
    )
    triangle = TriangleGeometry.from_vertices([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    points = np.vstack([rng.uniform(-1.0, 2.0, size=(20, 2)), [[0.5, 0.3]]])
    shared = _triangle_boundary_actions_many(triangle, planar, points, 0.6)
    for row, polynomial in zip(shared, planar, strict=True):
        alone = _triangle_boundary_actions_many(triangle, (polynomial,), points, 0.6)
        np.testing.assert_allclose(row, alone[0], rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.5, 0.75])
def test_high_degree_support_actions_are_finite_or_rejected(order: float) -> None:
    # A source of any degree that vanishes to second order at a boundary
    # point has a finite action there for s >= 1/2; one with a nonzero value
    # or an unbalanced gradient does not. The action approaches its boundary
    # value like distance^(2-2s), times a logarithm at s = 1/2, so a hundred
    # times closer the gap shrinks by 100^(2s-2), or 1.44 times that.
    shrink = 1.6 * 100.0 ** (2.0 * order - 2.0)

    triangle = TriangleGeometry.from_vertices([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    on_edge = np.array([0.4, 0.0])
    # y^2 (1 + x + x y): vanishes to second order on the edge y = 0.
    flat = MonomialPolynomial.from_terms({(0, 2): 1.0, (1, 2): 1.0, (1, 3): 1.0})
    value = triangle_action(triangle, flat, on_edge, order)
    gaps = [
        abs(triangle_action(triangle, flat, on_edge + [0.0, distance], order) - value)
        for distance in (1.0e-5, 1.0e-7)
    ]
    assert 0.0 < gaps[1] < shrink * gaps[0] < 1.0e-2 * abs(value)
    for divergent in (
        MonomialPolynomial.from_terms({(0, 0): 1.0, (3, 1): 2.0}),
        MonomialPolynomial.from_terms({(0, 1): 1.0, (2, 2): 2.0}),
    ):
        with pytest.raises(SingularPointError, match="divergent"):
            triangle_action(triangle, divergent, on_edge, order)

    tetrahedron = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    on_face = np.array([0.3, 0.25, 0.0])
    flat = MonomialPolynomial.from_terms(
        {(0, 0, 2): 1.0, (1, 0, 2): 1.0, (1, 1, 3): 1.0}
    )
    value = tetrahedron_action(tetrahedron, flat, on_face, order)
    gaps = [
        abs(
            tetrahedron_action(tetrahedron, flat, on_face + [0.0, 0.0, distance], order)
            - value
        )
        for distance in (1.0e-5, 1.0e-7)
    ]
    assert 0.0 < gaps[1] < shrink * gaps[0] < 1.0e-2 * abs(value)
    for divergent in (
        MonomialPolynomial.from_terms({(0, 0, 0): 1.0, (3, 1, 0): 2.0}),
        MonomialPolynomial.from_terms({(0, 0, 1): 1.0, (2, 2, 0): 2.0}),
    ):
        with pytest.raises(SingularPointError, match="divergent"):
            tetrahedron_action(tetrahedron, divergent, on_face, order)


_UNIT_TRIANGLE = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
_UNIT_TETRAHEDRON = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]


@pytest.mark.verification
def test_dilogarithm_keeps_its_digits_around_the_zero_of_the_scipy_series() -> None:
    # SciPy's series divides by w^2 + 4 w + 1, which vanishes at sqrt(3) - 2.
    root = np.sqrt(3.0) - 2.0
    offsets = np.concatenate(([0.0], 10.0 ** np.arange(-16.0, 0.0)))
    near = np.concatenate([root + offsets * np.exp(1j * a) for a in (0.0, 1.0, 2.5)])
    radii, angles = np.meshgrid(np.linspace(0.0, 1.0, 11), np.linspace(-3.1, 3.1, 24))
    values = np.concatenate((near, (radii * np.exp(1j * angles)).ravel()))
    expected = [complex(mp.polylog(2, mp.mpc(value))) for value in values]
    np.testing.assert_allclose(_dilogarithm(values), expected, rtol=0.0, atol=1.0e-14)


@pytest.mark.verification
@pytest.mark.parametrize("edge_evaluation", ["appell", "automatic"])
def test_half_order_action_where_a_dilogarithm_argument_is_critical(
    edge_evaluation: str,
) -> None:
    # Targets in the plane through a vertex and normal to an edge, up to
    # rounding, at sqrt(2) times as far from the face as from the edge line.
    geometry = TetrahedronGeometry.from_vertices(_UNIT_TETRAHEDRON)
    polynomial = AffinePolynomial(1.0, np.ones(3))
    points = np.array(
        [
            [0.5, -0.5 + 1.0e-16, 0.0],
            [0.5, -0.5 + 1.0e-13, 0.0],
            [1.0e-16, 0.125, -np.sqrt(2.0) / 8.0],
            [1.0e-12, 0.125, -np.sqrt(2.0) / 8.0],
        ]
    )
    actual = _tetrahedron_actions_many_unchecked(
        geometry, (polynomial,), points, 0.5, edge_evaluation=edge_evaluation
    )[0]
    expected = [
        outside_tetrahedron_volume_oracle(
            geometry.vertices, polynomial, point, 0.5, nodes=60
        )
        for point in points
    ]
    # The 16-node edge rule of the automatic route has an error of 1e-11 here.
    np.testing.assert_allclose(actual, expected, rtol=1.0e-9, atol=0.0)


@pytest.mark.verification
@pytest.mark.parametrize("dimension", [2, 3])
def test_action_next_to_half_order_is_finite_and_continuous(dimension: int) -> None:
    # 0.7 - 0.2 is the largest float below 1/2.
    offsets = [0.7 - 0.2 - 0.5, *(-(10.0 ** np.arange(-15.0, -8.0)))]
    offsets += [-offset for offset in offsets]
    if dimension == 2:
        geometry: TriangleGeometry | TetrahedronGeometry = (
            TriangleGeometry.from_vertices(_UNIT_TRIANGLE)
        )
        points = np.array([[0.21, 0.21], [0.9, 0.7], [-0.3, 0.2]])
        many = triangle_action_many
    else:
        geometry = TetrahedronGeometry.from_vertices(_UNIT_TETRAHEDRON)
        points = np.array([[0.21, 0.21, 0.21], [0.6, 0.5, 0.4], [-0.3, 0.2, 0.1]])
        many = tetrahedron_action_many
    for degree in range(8):
        polynomial = _random_polynomial(dimension, degree, 31)
        centre = many(geometry, polynomial, points, 0.5)
        for offset in offsets:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                actual = many(geometry, polynomial, points, 0.5 + offset)
            # The action changes at a rate of order ten in s.
            np.testing.assert_allclose(
                actual, centre, rtol=1.0e-9 + 1.0e2 * abs(offset), atol=0.0
            )


@pytest.mark.verification
@pytest.mark.parametrize("offset", [1.0e-6, -1.0e-4, 1.0e-3, 1.9e-3, -2.1e-3, 1.0e-2])
def test_line_integral_on_both_sides_of_the_half_order_band(offset: float) -> None:
    left = np.array([-0.3, 0.2, -2.0, 1.0e-3, -1.0])
    right = np.array([0.6, 0.9, 5.0, 0.4, 1.0])
    distance = np.array([0.2, 0.05, 1.0e-3, 0.3, 1.0e-6])
    for base in (0.5, 1.5):
        exponent = base + offset
        actual = _line_power_integral_many(
            left, right, distance, exponent, tolerance=0.0
        )
        with mp.workdps(30):
            expected = [
                float(
                    mp.quad(
                        lambda u, d=d, exponent=exponent: (
                            (mp.mpf(d) * mp.cosh(u)) ** (1 - 2 * mp.mpf(exponent))
                        ),
                        mp.linspace(
                            mp.asinh(mp.mpf(a) / d), mp.asinh(mp.mpf(b) / d), 9
                        ),
                    )
                )
                for a, b, d in zip(left, right, distance, strict=True)
            ]
        np.testing.assert_allclose(actual, expected, rtol=2.0e-11, atol=0.0)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.05, 0.5, 0.75, 0.999])
def test_actions_far_from_the_simplex_match_direct_integration(order: float) -> None:
    # The boundary formula grows with the distance and cancels; away from the
    # simplex the action is integrated over it.
    triangle = TriangleGeometry.from_vertices([[0.1, -0.2], [1.3, 0.25], [0.35, 1.1]])
    tetrahedron = TetrahedronGeometry.from_vertices(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.1, 0.0], [0.3, 0.2, 0.9]]
    )
    directions = np.array([[1.0, 1.0, 1.0], [-1.0, 0.3, 0.1], [0.0, 0.0, -1.0]])
    for degree in (0, 1, 2, 6, 9):
        planar = _random_polynomial(2, degree, 37)
        points = np.array([[2.9, 2.6], [20.0, 20.0], [-1.0e3, 1.0e2], [1.0e6, 0.0]])
        np.testing.assert_allclose(
            triangle_action_many(triangle, planar, points, order),
            [
                outside_triangle_float_oracle(triangle, planar, point, order)
                for point in points
            ],
            rtol=1.0e-11,
            atol=0.0,
        )
        solid = _random_polynomial(3, degree, 41)
        points = np.concatenate([distance * directions for distance in (3.0, 1.0e2)])
        expected = [
            outside_tetrahedron_volume_oracle(
                tetrahedron.vertices, solid, point, order, nodes=32
            )
            for point in points
        ]
        actual = tetrahedron_action_many(tetrahedron, solid, points, order)
        np.testing.assert_allclose(actual, expected, rtol=1.0e-11, atol=0.0)
        assert tetrahedron_action(
            tetrahedron, solid, points[0], order
        ) == pytest.approx(actual[0], rel=1.0e-14)
        assert piecewise_affine_action(
            (SimplexPiece(tetrahedron, solid),), points[0], order
        ) == pytest.approx(actual[0], rel=1.0e-14)


@pytest.mark.verification
@pytest.mark.parametrize("order", [0.05, 0.5, 0.75, 0.999])
def test_actions_within_one_diameter_keep_their_digits(order: float) -> None:
    # The boundary formula is off by up to 1e-7 here, for degree 6 and s
    # close to one on a tetrahedron.
    triangle = TriangleGeometry.from_vertices(_UNIT_TRIANGLE)
    tetrahedron = TetrahedronGeometry.from_vertices(_UNIT_TETRAHEDRON)
    # The first ray leaves from a vertex, the second from the opposite face.
    for degree in (0, 2, 4, 6):
        for separation in (0.41, 0.6, 0.99):
            reach = separation * np.sqrt(2.0)
            planar = _random_polynomial(2, degree, 53)
            points = np.array([[-reach, 0.0], [0.5 + reach / np.sqrt(2.0)] * 2])
            np.testing.assert_allclose(
                triangle_action_many(triangle, planar, points, order),
                [
                    outside_triangle_float_oracle(triangle, planar, point, order)
                    for point in points
                ],
                rtol=1.0e-11,
                atol=0.0,
            )
            solid = _random_polynomial(3, degree, 59)
            points = np.array(
                [[-reach, 0.0, 0.0], [1.0 / 3.0 + reach / np.sqrt(3.0)] * 3]
            )
            np.testing.assert_allclose(
                tetrahedron_action_many(tetrahedron, solid, points, order),
                [
                    outside_tetrahedron_volume_oracle(
                        tetrahedron.vertices, solid, point, order, nodes=36
                    )
                    for point in points
                ],
                rtol=1.0e-11,
                atol=0.0,
            )


@pytest.mark.verification
def test_actions_agree_across_the_change_to_quadrature() -> None:
    triangle = TriangleGeometry.from_vertices(_UNIT_TRIANGLE)
    tetrahedron = TetrahedronGeometry.from_vertices(_UNIT_TETRAHEDRON)
    reach = 0.4 * np.sqrt(2.0) * (1.0 + np.array([-1.0e-9, 1.0e-9]))
    for degree in (1, 2, 4):
        for order in (0.3, 0.5, 0.75):
            near, far = triangle_action_many(
                triangle,
                _random_polynomial(2, degree, 43),
                np.column_stack((-reach, np.zeros(2))),
                order,
            )
            assert near == pytest.approx(far, rel=2.0e-8)
            near, far = tetrahedron_action_many(
                tetrahedron,
                _random_polynomial(3, degree, 47),
                np.column_stack((-reach, np.zeros((2, 2)))),
                order,
            )
            assert near == pytest.approx(far, rel=2.0e-7)


@pytest.mark.verification
@pytest.mark.parametrize("dimension", [2, 3])
def test_support_checks_do_not_depend_on_scale_or_distant_values(
    dimension: int,
) -> None:
    corners = np.array(_UNIT_TRIANGLE if dimension == 2 else _UNIT_TETRAHEDRON)
    origin = np.zeros(dimension)
    rest = (0,) * (dimension - 1)
    build = MonomialPolynomial.from_terms

    def action(scale: float, terms: dict[tuple[int, ...], float]) -> float:
        if dimension == 2:
            triangle = TriangleGeometry.from_vertices(scale * corners)
            return triangle_action(triangle, build(terms), origin, 0.75)
        tetrahedron = TetrahedronGeometry.from_vertices(scale * corners)
        return tetrahedron_action(tetrahedron, build(terms), origin, 0.75)

    for scale in (1.0e-6, 1.0, 1.0e2, 1.0e4, 1.0e8):
        for power in (2, 6):
            # The trace is one, or zero with slope one.
            for low in (0, 1):
                with pytest.raises(SingularPointError, match="divergent"):
                    action(scale, {(low, *rest): 1.0, (power, *rest): 1.0})
            # A flat source is finite, and homogeneous in the scale.
            assert action(scale, {(power, *rest): 1.0}) == pytest.approx(
                scale ** (power - 1.5) * action(1.0, {(power, *rest): 1.0}),
                rel=1.0e-11,
            )
    for amplitude in (1.0e-9, 1.0e-13, 1.0e-20):
        with pytest.raises(SingularPointError, match="divergent"):
            action(1.0, {(0, *rest): amplitude})


@pytest.mark.verification
def test_support_checks_allow_the_rounding_of_shifted_and_assembled_sources() -> None:
    # x^2 about the vertex (300, 700), written about the origin.
    shift = np.array([300.0, 700.0])
    triangle = TriangleGeometry.from_vertices(np.array(_UNIT_TRIANGLE) + shift)
    shifted = MonomialPolynomial.from_terms(
        {(2, 0): 1.0, (1, 0): -600.0, (0, 0): 90000.0}
    )
    local = triangle_action(
        TriangleGeometry.from_vertices(_UNIT_TRIANGLE),
        MonomialPolynomial.from_terms({(2, 0): 1.0}),
        [0.0, 0.0],
        0.75,
    )
    assert triangle_action(triangle, shifted, shift, 0.75) == pytest.approx(
        local, rel=1.0e-9
    )
    # x^2 on four triangles around the origin, whose nodal coefficients leave
    # a constant and a slope of the size of the machine precision.
    corners = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    pieces = tuple(
        SimplexPiece(
            TriangleGeometry.from_vertices([[0.0, 0.0], corners[k], corners[k - 3]]),
            MonomialPolynomial.from_terms(
                {(2, 0): 1.0, (0, 0): 1.0e-16 * k, (0, 1): -1.0e-16 * k}
            ),
        )
        for k in range(4)
    )
    exact = tuple(
        SimplexPiece(piece.geometry, MonomialPolynomial.from_terms({(2, 0): 1.0}))
        for piece in pieces
    )
    assert piecewise_affine_action(pieces, [0.0, 0.0], 0.75) == pytest.approx(
        piecewise_affine_action(exact, [0.0, 0.0], 0.75), rel=1.0e-12
    )
