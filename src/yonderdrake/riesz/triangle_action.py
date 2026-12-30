"""Boundary-reduced action for triangle-supported polynomials.

For a target ``z`` away from the boundary and the homogeneous Taylor terms
``Q_m`` of the polynomial at ``z``, the divergence theorem reduces the
action to the edges. On an edge with tangent ``t``, outward normal ``n`` and
signed distance ``h``, the term of degree ``m`` is ``h`` times a combination
of the edge moments ``X_j = int x^j (h^2 + x^2)^(-1-s) dx`` with the
coefficients of ``Q_m(h n + x t)``. The moments do not depend on the
polynomial, so all polynomials on one triangle share them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from math import gamma, isfinite, pi
from typing import Literal

import numpy as np
from scipy.special import hyp2f1

from yonderdrake.riesz.geometry import SimplexGeometry, TriangleGeometry
from yonderdrake.riesz.polynomial import (
    AffinePolynomial,
    MonomialPolynomial,
    QuadraticPolynomial,
    SimplexPolynomial,
    combine_polynomials,
    frame_substitutions,
    polynomial_values,
    rounding_scale,
    taylor_terms,
)

__all__ = [
    "AffinePolynomial",
    "MonomialPolynomial",
    "QuadraticPolynomial",
    "SimplexPiece",
    "SimplexPolynomial",
    "SingularPointError",
    "combine_polynomials",
    "line_power_integral",
    "piecewise_affine_action",
    "riesz_normalization",
    "riesz_normalization_2d",
    "triangle_action",
    "triangle_action_many",
    "triangle_affine_action",
    "triangle_affine_action_many",
    "triangle_quadratic_action",
]

_SUPPORT_CLASSES = frozenset({"face", "edge", "vertex"})
_CLOSURE_CLASSES = _SUPPORT_CLASSES | {"inside"}
# A sum of angles within this fraction of a full angle counts as full.
_FULL_ANGLE_TOLERANCE = 1.0e-9


class SingularPointError(ValueError):
    """The pointwise action diverges at a target on the boundary of a source."""


@dataclass(frozen=True)
class SimplexPiece:
    geometry: SimplexGeometry
    polynomial: SimplexPolynomial


def riesz_normalization_2d(order: float) -> float:
    """Return the Fourier-multiplier normalization ``C_(2,s)``."""
    return riesz_normalization(2, order)


def riesz_normalization(dimension: int, order: float) -> float:
    """Return the Fourier-multiplier normalization ``C_(d,s)``."""
    if dimension not in {2, 3}:
        raise ValueError("dimension must be 2 or 3")
    order = _validate_order(order)
    return float(
        2.0 ** (2.0 * order)
        * order
        * gamma(0.5 * dimension + order)
        / (pi ** (0.5 * dimension) * gamma(1.0 - order))
    )


def _validate_order(order: float) -> float:
    order = float(order)
    if not isfinite(order) or not 0.0 < order < 1.0:
        raise ValueError("order must satisfy 0 < order < 1")
    return order


def line_power_integral(
    left: float,
    right: float,
    distance: float,
    exponent: float,
    *,
    tolerance: float = 1.0e-14,
) -> float:
    r"""Evaluate ``integral_left^right (distance^2+z^2)^(-exponent) dz``."""
    return float(
        _line_power_integral_many(
            np.asarray([left], dtype=np.float64),
            np.asarray([right], dtype=np.float64),
            np.asarray([distance], dtype=np.float64),
            float(exponent),
            tolerance=tolerance,
        )[0]
    )


# Within this distance of the exponent 1/2 the powers of the line integral
# nearly cancel and it loses digits in proportion to the inverse distance;
# the stretched rule is used instead. At the edge of the band the other
# formulas still have a relative error of about 1e-12.
_HALF_BAND = 2.0e-3
# Panels of the stretched rule. Its integrand has singularities at
# u = +- i pi / 2 and decays like exp(-2 u).
_STRETCHED_PANELS = (0.0, 1.5, 4.0, 9.0, 22.0)
_STRETCHED_RULE_COUNT = 10
# Below this power the difference of two powers is taken relative to one.
_SMALL_POWER = 1.0e-2


@cache
def _legendre(count: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(count)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _stretched_line_power_integral(
    left: np.ndarray,
    right: np.ndarray,
    distance: np.ndarray,
    exponent: float,
) -> np.ndarray:
    r"""Line integral for an exponent close to 1/2, ``left <= right``.

    With ``x = d sinh u`` and ``epsilon = exponent - 1/2``,

    .. math::
        \int (d^2 + x^2)^{-e} dx = d^{1-2e} \int \cosh^{-2\epsilon} u \, du .

    The integral of ``(exp|u| / 2)^(-2 epsilon)`` is taken in closed form,
    and the rest by Gauss-Legendre panels in ``u``.
    """
    epsilon = exponent - 0.5
    lower = np.arcsinh(left / distance)
    upper = np.arcsinh(right / distance)
    near = np.minimum(np.abs(lower), np.abs(upper))
    far = np.maximum(np.abs(lower), np.abs(upper))
    nodes, weights = _legendre(_STRETCHED_RULE_COUNT)

    def correction(stretch: np.ndarray) -> np.ndarray:
        total = np.zeros(stretch.shape, dtype=np.float64)
        for start, stop in zip(
            _STRETCHED_PANELS[:-1], _STRETCHED_PANELS[1:], strict=True
        ):
            width = 0.5 * (np.clip(stretch, start, stop) - start)
            points = start + width[:, None] * (1.0 + nodes[None, :])
            values = np.exp(-2.0 * epsilon * points) * np.expm1(
                -2.0 * epsilon * np.log1p(np.exp(-2.0 * points))
            )
            total += width * (values @ weights)
        return total

    # The correction is odd in u.
    rest = np.sign(upper) * correction(np.abs(upper)) - np.sign(lower) * correction(
        np.abs(lower)
    )
    # 4^epsilon times the integral of exp(-2 epsilon |u|).
    closed = np.where(
        lower * upper > 0.0,
        np.exp(-2.0 * epsilon * near)
        * -np.expm1(-2.0 * epsilon * (far - near))
        / (2.0 * epsilon),
        -(np.expm1(-2.0 * epsilon * near) + np.expm1(-2.0 * epsilon * far))
        / (2.0 * epsilon),
    )
    return distance ** (-2.0 * epsilon) * 4.0**epsilon * (closed + rest)


def _line_power_integral_many(
    left: np.ndarray,
    right: np.ndarray,
    distance: np.ndarray,
    exponent: float,
    *,
    tolerance: float,
) -> np.ndarray:
    """Vectorized equivalent of :func:`line_power_integral`."""
    left_values = np.asarray(left, dtype=np.float64).copy()
    right_values = np.asarray(right, dtype=np.float64).copy()
    distances = np.abs(np.asarray(distance, dtype=np.float64))
    if not (left_values.shape == right_values.shape == distances.shape):
        raise ValueError("line-integral arrays must have matching shapes")
    signs = np.ones(left_values.shape, dtype=np.float64)
    reversed_limits = right_values < left_values
    if bool(np.any(reversed_limits)):
        temporary = left_values[reversed_limits].copy()
        left_values[reversed_limits] = right_values[reversed_limits]
        right_values[reversed_limits] = temporary
        signs[reversed_limits] = -1.0

    result = np.empty(left_values.shape, dtype=np.float64)
    regular = distances > tolerance
    if bool(np.any(regular)):
        regular_indices = np.flatnonzero(regular)
        regular_left = left_values[regular]
        regular_right = right_values[regular]
        regular_distance = distances[regular]
        if abs(exponent - 0.5) <= 8.0 * np.finfo(np.float64).eps:
            result[regular] = np.arcsinh(regular_right / regular_distance) - np.arcsinh(
                regular_left / regular_distance
            )
        elif abs(exponent - 0.5) <= _HALF_BAND:
            result[regular] = _stretched_line_power_integral(
                regular_left, regular_right, regular_distance, exponent
            )
        else:
            same_side = regular_left * regular_right > 0.0
            away_from_origin = np.minimum(
                np.abs(regular_left),
                np.abs(regular_right),
            )
            reciprocal = same_side & (regular_distance < 0.25 * away_from_origin)
            if bool(np.any(reciprocal)):
                power = 1.0 - 2.0 * exponent
                reciprocal_left = regular_left[reciprocal]
                reciprocal_right = regular_right[reciprocal]
                reciprocal_distance = regular_distance[reciprocal]

                def reciprocal_primitive(values: np.ndarray) -> np.ndarray:
                    radii = np.abs(values)
                    transformed = hyp2f1(
                        exponent,
                        exponent - 0.5,
                        exponent + 0.5,
                        -((reciprocal_distance / radii) ** 2),
                    )
                    return np.sign(values) * radii**power * transformed / power

                result[regular_indices[reciprocal]] = reciprocal_primitive(
                    reciprocal_right
                ) - reciprocal_primitive(reciprocal_left)
            direct = ~reciprocal
            if bool(np.any(direct)):
                direct_left = regular_left[direct]
                direct_right = regular_right[direct]
                direct_distance = regular_distance[direct]
                scale = direct_distance ** (-2.0 * exponent)

                def primitive(values: np.ndarray) -> np.ndarray:
                    ratios = values / direct_distance
                    return (
                        values
                        * scale
                        * hyp2f1(
                            0.5,
                            exponent,
                            1.5,
                            -(ratios * ratios),
                        )
                    )

                result[regular_indices[direct]] = primitive(direct_right) - primitive(
                    direct_left
                )

    zero_distance = ~regular
    if bool(np.any(zero_distance)):
        zero_indices = np.flatnonzero(zero_distance)
        zero_left = left_values[zero_distance]
        zero_right = right_values[zero_distance]
        crosses_origin = (zero_left <= 0.0) & (zero_right >= 0.0)
        power = 1.0 - 2.0 * exponent
        divergent = crosses_origin & (power <= 0.0)
        result[zero_indices[divergent]] = np.inf
        finite = ~divergent
        if bool(np.any(finite)):
            finite_left = zero_left[finite]
            finite_right = zero_right[finite]

            def zero_distance_primitive(values: np.ndarray) -> np.ndarray:
                primitive_values = np.zeros_like(values)
                nonzero = values != 0.0
                if abs(power) <= 8.0 * np.finfo(np.float64).eps:
                    primitive_values[nonzero] = np.sign(values[nonzero]) * np.log(
                        np.abs(values[nonzero])
                    )
                else:
                    primitive_values[nonzero] = (
                        np.sign(values[nonzero])
                        * np.abs(values[nonzero]) ** power
                        / power
                    )
                return primitive_values

            values = zero_distance_primitive(finite_right) - zero_distance_primitive(
                finite_left
            )
            # On one side of the origin, close to power zero, the two powers
            # nearly cancel; their difference is taken relative to one end.
            one_side = finite_left * finite_right > 0.0
            if abs(power) <= _SMALL_POWER and bool(np.any(one_side)):
                near = np.minimum(np.abs(finite_left), np.abs(finite_right))[one_side]
                far = np.maximum(np.abs(finite_left), np.abs(finite_right))[one_side]
                if abs(power) <= 8.0 * np.finfo(np.float64).eps:
                    values[one_side] = np.log(far / near)
                else:
                    values[one_side] = (
                        near**power * np.expm1(power * np.log(far / near)) / power
                    )
            result[zero_indices[finite]] = values
    return signs * result


def _line_first_moment_many(
    left: np.ndarray,
    right: np.ndarray,
    distance: np.ndarray,
    exponent: float,
) -> np.ndarray:
    """Evaluate the first-moment line integral over matching arrays."""
    power = 1.0 - exponent
    squared_distance = np.asarray(distance, dtype=np.float64) ** 2
    left_squared = squared_distance + np.asarray(left, dtype=np.float64) ** 2
    right_squared = squared_distance + np.asarray(right, dtype=np.float64) ** 2
    if abs(power) <= 8.0 * np.finfo(np.float64).eps:
        return 0.5 * (np.log(right_squared) - np.log(left_squared))
    return (right_squared**power - left_squared**power) / (2.0 * power)


# The recurrence for the edge moments loses digits like (h / x)^2 for
# small |x| / |h|; below this ratio a Gauss-Legendre rule is used, which
# converges there because the integrand is analytic within |h| of the edge.
_MOMENT_RECURRENCE_RATIO = 1.0
_MOMENT_RULE_COUNT = 24


def _line_moments_many(
    left: np.ndarray,
    right: np.ndarray,
    distance: np.ndarray,
    order: float,
    moments: list[np.ndarray],
    count: int,
) -> list[np.ndarray]:
    r"""Extend ``X_j = int x^j (h^2 + x^2)^(-1-s) dx`` to all ``j < count``.

    ``moments`` holds ``X_0``, ``X_1`` and ``X_2``, and ``h`` is
    ``distance``, nonzero. For ``j >= 3``

    .. math::
        (j - 1 - 2s) X_j = [x^{j-1} (h^2 + x^2)^{-s}] - (j - 1) h^2 X_{j-2} .
    """
    result = list(moments)
    if count <= len(result):
        return result[:count]
    squared_distance = distance**2
    smooth = np.maximum(np.abs(left), np.abs(right)) <= (
        _MOMENT_RECURRENCE_RATIO * np.abs(distance)
    )
    nodes, weights = _legendre(_MOMENT_RULE_COUNT)
    width = 0.5 * (right[smooth] - left[smooth])
    abscissae = 0.5 * (right[smooth] + left[smooth])[:, None] + width[:, None] * nodes
    kernel = (
        (squared_distance[smooth, None] + abscissae**2) ** (-1.0 - order)
        * weights
        * width[:, None]
    )
    rough = ~smooth
    left_power = (squared_distance[rough] + left[rough] ** 2) ** (-order)
    right_power = (squared_distance[rough] + right[rough] ** 2) ** (-order)
    for moment in range(len(result), count):
        values = np.empty(left.shape, dtype=np.float64)
        values[smooth] = np.sum(abscissae**moment * kernel, axis=1)
        boundary = (
            right[rough] ** (moment - 1) * right_power
            - left[rough] ** (moment - 1) * left_power
        )
        values[rough] = (
            boundary
            - (moment - 1) * squared_distance[rough] * result[moment - 2][rough]
        ) / (moment - 1.0 - 2.0 * order)
        result.append(values)
    return result


def _support_line_power_integral(
    left: np.ndarray,
    right: np.ndarray,
    exponent: float,
    reference_length: float,
) -> np.ndarray:
    """Finite part of ``integral_left^right |z|^(-2 exponent) dz``.

    For ``2 exponent >= 1`` the integral diverges when the interval holds
    the origin. Cutting out ``|z| < eps`` leaves a divergent part
    ``-eps^p / p`` (``log eps`` at ``p = 0``) for each side, with
    ``p = 1 - 2 exponent``; the finite part replaces ``eps`` by
    ``reference_length``. An interval on one side of the origin gets its
    ordinary value.
    """
    power = 1.0 - 2.0 * exponent

    def primitive(values: np.ndarray) -> np.ndarray:
        result = np.zeros_like(values)
        nonzero = values != 0.0
        logarithm = np.log(np.abs(values[nonzero]) / reference_length)
        if power == 0.0:
            result[nonzero] = np.sign(values[nonzero]) * logarithm
        else:
            result[nonzero] = (
                np.sign(values[nonzero])
                * reference_length**power
                * np.expm1(power * logarithm)
                / power
            )
        return result

    return primitive(np.asarray(right)) - primitive(np.asarray(left))


def _piece_boundary_action_many(
    piece: SimplexPiece,
    points: np.ndarray,
    order: float,
    *,
    support: np.ndarray | None = None,
    reference_length: float | None = None,
) -> np.ndarray:
    """Evaluate one triangle-supported polynomial at many target points.

    ``support`` marks targets on an edge or a vertex of the triangle. Their
    distances to an edge line, and on that line to an end of the edge, are
    taken as zero within the tolerance of the geometry. For ``s >= 1/2`` the
    edge integrals through such a target diverge; it gets their finite parts
    against ``reference_length`` (default: the diameter), which cancel
    exactly where the pointwise action is finite (see
    :func:`_check_support_point`). Pieces summed at one target need the same
    ``reference_length``.
    """
    geometry = piece.geometry
    if not isinstance(geometry, TriangleGeometry):
        raise TypeError("triangle boundary action requires TriangleGeometry")
    return _triangle_boundary_actions_many(
        geometry,
        (piece.polynomial,),
        points,
        order,
        support=support,
        reference_length=reference_length,
    )[0]


def _triangle_boundary_actions_many(
    geometry: TriangleGeometry,
    polynomials: tuple[SimplexPolynomial, ...],
    points: np.ndarray,
    order: float,
    *,
    support: np.ndarray | None = None,
    reference_length: float | None = None,
) -> np.ndarray:
    r"""Evaluate several polynomials on one triangle, one row each.

    The result is the action divided by ``C_{2,s} / (2s)``:

    .. math::
        \sum_E \Bigl\{ P h X_0 + (n \cdot \nabla P) \int_E |y - z|^{-2s} dl
        - 2s h \sum_{j} q_j X_j \Bigr\},

    where ``q_j`` is the coefficient of ``x^j`` in
    ``sum_{m >= 2} Q_m(h n + x t) / (m - 2s)``. The terms of degree zero and
    one are regular at ``s = 1/2``. The edge integrals depend on the
    triangle and the targets only, so they are computed once for all
    polynomials (see :func:`_piece_boundary_action_many`).
    """
    degree = max(polynomial.degree for polynomial in polynomials)
    taylor = taylor_terms(polynomials, points)
    values_at_points = taylor[0][:, :, 0]
    gradients = taylor[1] if degree >= 1 else None
    total = np.zeros((len(polynomials), points.shape[0]), dtype=np.float64)
    vertex_offsets = [vertex[None, :] - points for vertex in geometry.vertices]
    for index, (tangent, normal) in enumerate(
        zip(geometry.tangents, geometry.outward_normals, strict=True)
    ):
        # Each end of the edge from its own vertex, and the distance to the
        # line from the nearer one: a target next to a vertex keeps the
        # relative accuracy of its small offset from that vertex.
        relative_left = vertex_offsets[index]
        relative_right = vertex_offsets[(index + 1) % len(vertex_offsets)]
        left = relative_left @ tangent
        right = relative_right @ tangent
        distance = np.where(
            -left <= right, relative_left @ normal, relative_right @ normal
        )
        away_from_edge = np.abs(distance) > geometry.tolerance
        on_support_line = (
            ~away_from_edge if support is None else ~away_from_edge & support
        )
        if support is not None:
            for end in (left, right):
                end[on_support_line & (np.abs(end) <= geometry.tolerance)] = 0.0
        high = np.zeros(points.shape[0], dtype=np.float64)
        if bool(np.any(away_from_edge)):
            high[away_from_edge] = _line_power_integral_many(
                left[away_from_edge],
                right[away_from_edge],
                distance[away_from_edge],
                1.0 + order,
                tolerance=geometry.tolerance,
            )
            total[:, away_from_edge] += (
                values_at_points[:, away_from_edge]
                * (distance[away_from_edge] * high[away_from_edge])[None, :]
            )
        low = _line_power_integral_many(
            left,
            right,
            distance,
            order,
            tolerance=geometry.tolerance,
        )
        if support is not None and order >= 0.5 and bool(np.any(on_support_line)):
            low[on_support_line] = _support_line_power_integral(
                left[on_support_line],
                right[on_support_line],
                order,
                geometry.diameter if reference_length is None else reference_length,
            )
        if gradients is not None:
            total += (gradients @ normal) * low[None, :]
        if degree < 2 or not bool(np.any(away_from_edge)):
            continue
        near_distance = distance[away_from_edge]
        near_left = left[away_from_edge]
        near_right = right[away_from_edge]
        moments = _line_moments_many(
            near_left,
            near_right,
            near_distance,
            order,
            [
                high[away_from_edge],
                _line_first_moment_many(
                    near_left, near_right, near_distance, 1.0 + order
                ),
                low[away_from_edge] - near_distance**2 * high[away_from_edge],
            ],
            degree + 1,
        )
        # Column a of a rotated Taylor term multiplies x^(m-a) h^a. Only the
        # terms of degree two and higher are needed in the frame of the edge.
        substitutions = frame_substitutions(np.column_stack((tangent, normal)), degree)
        rotated = {
            total_degree: taylor[total_degree] @ substitutions[total_degree].T
            for total_degree in range(2, degree + 1)
        }
        higher = np.zeros((len(polynomials), near_distance.size), dtype=np.float64)
        for tangential in range(degree + 1):
            for normal_power in range(max(0, 2 - tangential), degree - tangential + 1):
                total_degree = tangential + normal_power
                coefficient = rotated[total_degree][:, :, normal_power]
                if coefficient.shape[1] != 1:
                    coefficient = coefficient[:, away_from_edge]
                higher += (
                    coefficient
                    * (
                        near_distance**normal_power
                        * moments[tangential]
                        / (total_degree - 2.0 * order)
                    )[None, :]
                )
        total[:, away_from_edge] -= 2.0 * order * near_distance[None, :] * higher
    return total


def triangle_action(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
) -> float:
    """Fractional Laplacian of a polynomial on a triangle at one point.

    Boundary formulas give the action near the triangle, and Gauss quadrature
    over the triangle beyond 0.4 diameters from it.

    Parameters
    ----------
    geometry : TriangleGeometry
        The triangle.
    polynomial : MonomialPolynomial, AffinePolynomial or QuadraticPolynomial
        The polynomial, of any degree, in the physical coordinates. It is
        extended by zero outside the triangle.
    point : array_like
        The target, two coordinates.
    order : float
        The order :math:`s`, with :math:`0 < s < 1`.

    Returns
    -------
    float
        The value of the action.

    Raises
    ------
    SingularPointError
        If a target lies on the boundary and the action diverges there.
    """
    x = np.asarray(point, dtype=np.float64)
    if x.shape != (2,):
        raise ValueError("point must be a vector of length 2")
    return float(triangle_action_many(geometry, polynomial, x[None, :], order)[0])


def triangle_action_many(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    points: object,
    order: float,
) -> np.ndarray:
    """Fractional Laplacian of a polynomial on a triangle at many points.

    Boundary formulas give the action near the triangle, and Gauss quadrature
    over the triangle beyond 0.4 diameters from it.

    Parameters
    ----------
    geometry : TriangleGeometry
        The triangle.
    polynomial : MonomialPolynomial, AffinePolynomial or QuadraticPolynomial
        The polynomial, of any degree, in the physical coordinates. It is
        extended by zero outside the triangle.
    points : array_like
        The targets, with shape ``(num_points, 2)``.
    order : float
        The order :math:`s`, with :math:`0 < s < 1`.

    Returns
    -------
    numpy.ndarray
        One value for each target.

    Raises
    ------
    SingularPointError
        If a target lies on the boundary and the action diverges there.
    """
    targets = np.asarray(points, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("points must have shape (num_points, 2)")
    if polynomial.dimension != 2:
        raise ValueError("triangle polynomial must be two-dimensional")
    return _triangle_polynomial_action_many(
        geometry,
        polynomial,
        targets,
        order,
    )


def triangle_affine_action(
    geometry: TriangleGeometry,
    polynomial: AffinePolynomial,
    point: object,
    order: float,
) -> float:
    """:func:`triangle_action` for an affine polynomial."""
    return triangle_action(geometry, polynomial, point, order)


def triangle_affine_action_many(
    geometry: TriangleGeometry,
    polynomial: AffinePolynomial,
    points: object,
    order: float,
) -> np.ndarray:
    """:func:`triangle_action_many` for an affine polynomial."""
    return triangle_action_many(geometry, polynomial, points, order)


def triangle_quadratic_action(
    geometry: TriangleGeometry,
    polynomial: QuadraticPolynomial,
    point: object,
    order: float,
) -> float:
    """:func:`triangle_action` for a quadratic polynomial."""
    return triangle_action(geometry, polynomial, point, order)


def _triangle_polynomial_action_many(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    targets: np.ndarray,
    order: float,
) -> np.ndarray:
    """Evaluate a triangle polynomial after pointwise singularity checks."""
    order = _validate_order(order)
    if not np.all(np.isfinite(targets)):
        raise ValueError("points must contain only finite values")
    piece = SimplexPiece(geometry, polynomial)
    support = np.zeros(targets.shape[0], dtype=bool)
    far = np.zeros(targets.shape[0], dtype=bool)
    for index, point in enumerate(targets):
        classification = geometry.classify(point)
        far[index] = _uses_quadrature(geometry, point, classification)
        if classification in _SUPPORT_CLASSES:
            support[index] = True
            _check_support_point((piece,), (classification,), point, order)
    result = np.empty(targets.shape[0], dtype=np.float64)
    result[far] = _far_action_many(piece, targets[far], order)
    result[~far] = (
        riesz_normalization_2d(order)
        / (2.0 * order)
        * _piece_boundary_action_many(
            piece,
            targets[~far],
            order,
            support=support[~far] if bool(np.any(support)) else None,
        )
    )
    return result


# The standalone functions integrate over the simplex at targets further away
# than this many diameters, where the boundary formula starts to cancel.
_QUADRATURE_SEPARATION = 0.4
# Gauss points per direction, before the ones that the degree of the polynomial
# adds: for all these targets, and for those at least one diameter away. Both
# integrate the kernel to about 1e-14.
_MIDDLE_RULE_COUNT = 24
_FAR_RULE_COUNT = 12
_FAR_BATCH_SIZE = 64


def _uses_quadrature(
    geometry: SimplexGeometry,
    point: np.ndarray,
    classification: str,
) -> bool:
    """Return whether the standalone functions integrate over the simplex."""
    return classification == "outside_far" or (
        classification == "outside_near"
        and geometry.exterior_distance(point)
        > _QUADRATURE_SEPARATION * geometry.diameter
    )


@cache
def _far_rule(dimension: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed Gauss rule: barycentric nodes and weights that sum to one."""
    nodes, weights = _legendre(count)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    barycentric = np.ones((1, 1), dtype=np.float64)
    total = np.ones(1, dtype=np.float64)
    for level in range(1, dimension + 1):
        # Each step splits the last coordinate of the lower simplex.
        last = barycentric[:, -1:]
        barycentric = np.concatenate(
            [
                np.column_stack((barycentric[:, :-1], last * (1.0 - node), last * node))
                for node in nodes
            ]
        )
        jacobian = nodes ** (dimension - level)
        total = np.concatenate(
            [total * factor for factor in weights * jacobian * (dimension - level + 1)]
        )
    barycentric.setflags(write=False)
    total.setflags(write=False)
    return barycentric, total


def _far_action_many(
    piece: SimplexPiece,
    points: np.ndarray,
    order: float,
) -> np.ndarray:
    """Action at targets away from the simplex, by Gauss quadrature.

    The integrand is smooth there, while the terms of the boundary formula
    grow like a power of the distance and cancel.
    """
    result = np.empty(points.shape[0], dtype=np.float64)
    if points.shape[0] == 0:
        return result
    geometry, polynomial = piece.geometry, piece.polynomial
    dimension = geometry.dimension
    # No point of the simplex is further than one diameter from its centroid,
    # so these targets are at least one diameter away from all of it.
    offsets = np.linalg.norm(points - np.mean(geometry.vertices, axis=0), axis=1)
    distant = offsets >= 2.0 * geometry.diameter
    for selected, count in (
        (np.flatnonzero(distant), _FAR_RULE_COUNT),
        (np.flatnonzero(~distant), _MIDDLE_RULE_COUNT),
    ):
        if selected.size == 0:
            continue
        barycentric, weights = _far_rule(
            dimension, count + (polynomial.degree + 1) // 2
        )
        sources = barycentric @ geometry.vertices
        weighted = geometry.measure * weights * polynomial_values(polynomial, sources)
        for start in range(0, selected.size, _FAR_BATCH_SIZE):
            batch = selected[start : start + _FAR_BATCH_SIZE]
            differences = points[batch][:, None, :] - sources[None, :, :]
            squared = np.einsum("ijk,ijk->ij", differences, differences)
            result[batch] = squared ** (-0.5 * dimension - order) @ weighted
    return -riesz_normalization(dimension, order) * result


# Relative rounding error allowed in the value of a given polynomial at a
# point, and in one that was assembled from the data of several cells.
_VALUE_ROUNDING = 32.0 * np.finfo(np.float64).eps
_ASSEMBLED_ROUNDING = 256.0 * np.finfo(np.float64).eps


def _support_tolerances(
    piece: SimplexPiece,
    point: np.ndarray,
    *,
    assembled: bool,
) -> tuple[float, float]:
    """Return the errors of the value and the gradient of a piece at a point.

    They hold the rounding of the terms of the polynomial at the point, and
    its change over the distance within which a point counts as lying on the
    support. Neither depends on the size of the polynomial elsewhere on the
    simplex. The coefficients of an ``assembled`` polynomial have rounding
    errors of the size of the polynomial on the simplex, which are added.
    """
    geometry, polynomial = piece.geometry, piece.polynomial
    taylor = taylor_terms((polynomial,), point[None, :])
    slope = float(np.sum(np.abs(taylor[1]))) if polynomial.degree >= 1 else 0.0
    curvature = (
        2.0 * float(np.sum(np.abs(taylor[2]))) if polynomial.degree >= 2 else 0.0
    )
    value_scale, gradient_scale = rounding_scale(polynomial, point)
    value = _VALUE_ROUNDING * value_scale + geometry.tolerance * slope
    gradient = (
        _VALUE_ROUNDING * gradient_scale
        + geometry.tolerance / geometry.diameter * slope
        + geometry.tolerance * curvature
    )
    if assembled:
        size = max(rounding_scale(polynomial, v)[0] for v in geometry.vertices)
        value += _ASSEMBLED_ROUNDING * size
        gradient += _ASSEMBLED_ROUNDING * size / geometry.diameter
    return value, gradient


def _check_support_point(
    pieces: tuple[SimplexPiece, ...],
    classifications: tuple[str, ...],
    point: np.ndarray,
    order: float,
) -> None:
    """Raise unless the summed action of the pieces is finite at a point.

    The pieces are those whose closure holds the point, at least one of
    them on its boundary, and they must not overlap. Near the point the
    integrand is ``p_i(y) |y - x|^(-d-2s)`` over the tangent cone ``K_i`` of
    each piece and zero outside them. A constant term that differs between
    the cones, or from zero where they leave a gap, diverges. The linear
    terms contribute ``sum_i grad p_i(x) . c_i int r^(-2s) dr``, with
    ``c_i`` the first moment of the directions in ``K_i``; for
    ``s >= 1/2`` this diverges unless the sum vanishes, which the cone
    fluxes measure. The terms of degree two and higher are integrable.
    """
    values = []
    covered = 0.0
    flux = 0.0
    trace_tolerance = 0.0
    flux_tolerance = 0.0
    for piece, classification in zip(pieces, classifications, strict=True):
        geometry = piece.geometry
        polynomial = piece.polynomial
        value_error, gradient_error = _support_tolerances(
            piece, point, assembled=len(pieces) > 1
        )
        trace_tolerance = max(trace_tolerance, value_error)
        # The flux tolerance of one simplex is its largest cone weight
        # (two in 2D, 2 pi in 3D) times the error of the gradient.
        weight = 2.0 if geometry.dimension == 2 else 2.0 * pi
        flux_tolerance = max(flux_tolerance, weight * gradient_error)
        values.append(polynomial(point))
        fraction, piece_flux = _support_cone(
            geometry,
            classification,
            point,
            polynomial.gradient_at(point),
        )
        covered += fraction
        flux += piece_flux
    if covered > 1.0 + _FULL_ANGLE_TOLERANCE:
        raise ValueError("source pieces overlap at this point")
    level = values[0] if covered >= 1.0 - _FULL_ANGLE_TOLERANCE else 0.0
    divergent = max(abs(value - level) for value in values) > trace_tolerance
    if order >= 0.5 and not divergent:
        divergent = abs(flux) > len(pieces) * flux_tolerance
    if divergent:
        raise SingularPointError(
            "the source has a divergent pointwise action at this support point"
        )


def _support_cone(
    geometry: SimplexGeometry,
    classification: str,
    point: np.ndarray,
    gradient: np.ndarray,
) -> tuple[float, float]:
    """Return the share of a full angle a simplex fills at a point, and its flux."""
    if classification == "inside":
        return 1.0, 0.0
    if isinstance(geometry, TriangleGeometry):
        return (
            _support_angle_fraction(geometry, point),
            _support_cone_flux(geometry, point, gradient),
        )
    from yonderdrake.riesz.tetrahedron_action import (
        _support_angle_fraction as solid_angle_fraction,
    )
    from yonderdrake.riesz.tetrahedron_action import (
        _support_cone_flux as face_cone_flux,
    )

    return (
        solid_angle_fraction(geometry, point),
        face_cone_flux(geometry, point, gradient),
    )


def _support_angle_fraction(geometry: TriangleGeometry, point: np.ndarray) -> float:
    """Return the share of a full turn the triangle fills at a boundary point."""
    distances = np.linalg.norm(geometry.vertices - point[None, :], axis=1)
    corner = int(np.argmin(distances))
    if distances[corner] > geometry.tolerance:
        return 0.5
    leaving = geometry.tangents[corner]
    returning = -geometry.tangents[corner - 1]
    cross = leaving[0] * returning[1] - leaving[1] * returning[0]
    return float(np.arctan2(abs(cross), np.dot(leaving, returning))) / (2.0 * pi)


def _support_cone_flux(
    geometry: TriangleGeometry,
    point: np.ndarray,
    gradient: np.ndarray,
) -> float:
    """Return ``sum m_e gradient . n_e`` over the edges through a point.

    ``m_e`` counts the half-lines of edge ``e`` that leave the point: two for
    a point inside the edge, one at its end. The tangent cone then has first
    moment ``c_K = -sum m_e n_e``, and the action at the point is finite for
    ``s >= 1/2`` only when ``gradient . c_K`` vanishes.
    """
    flux = 0.0
    for vertex, length, tangent, normal in zip(
        geometry.vertices,
        geometry.lengths,
        geometry.tangents,
        geometry.outward_normals,
        strict=True,
    ):
        relative = vertex - point
        if abs(float(relative @ normal)) > geometry.tolerance:
            continue
        left = float(relative @ tangent)
        half_lines = int(left < -geometry.tolerance) + int(
            left + length > geometry.tolerance
        )
        flux += half_lines * float(gradient @ normal)
    return flux


def piecewise_affine_action(
    pieces: Iterable[SimplexPiece],
    point: object,
    order: float,
) -> float:
    """Sum the actions of the cells of one piecewise polynomial at a point.

    The pieces must not overlap. At a point on the boundary of some of them
    the action is finite only when the summed source, extended by zero, is
    continuous there and, for ``s >= 1/2``, the gradients balance over the
    tangent cones of the pieces (see :func:`_check_support_point`); otherwise
    the call raises :class:`SingularPointError`. The pieces through the point
    take their finite parts against one reference length, so that the parts
    cancel in the sum.
    """
    order = _validate_order(order)
    piece_tuple = tuple(pieces)
    if not piece_tuple:
        return 0.0
    x = np.asarray(point, dtype=np.float64)
    dimension = int(piece_tuple[0].geometry.dimension)
    if x.shape != (dimension,) or not np.all(np.isfinite(x)):
        raise ValueError(f"point must be a finite vector of length {dimension}")
    scale = riesz_normalization(dimension, order) / (2.0 * order)
    total = 0.0
    near = []
    for piece in piece_tuple:
        classification = piece.geometry.classify(x)
        if _uses_quadrature(piece.geometry, x, classification):
            total += float(_far_action_many(piece, x[None, :], order)[0])
        else:
            near.append((piece, classification))
    piece_tuple = tuple(piece for piece, _ in near)
    classifications = tuple(classification for _, classification in near)
    on_support = tuple(
        classification in _SUPPORT_CLASSES for classification in classifications
    )
    if not any(on_support):
        return total + float(
            _scaled_piecewise_affine_action_many(
                piece_tuple,
                x[None, :],
                order,
                scale,
            )[0]
        )
    closure = tuple(
        index
        for index, classification in enumerate(classifications)
        if classification in _CLOSURE_CLASSES
    )
    _check_support_point(
        tuple(piece_tuple[index] for index in closure),
        tuple(classifications[index] for index in closure),
        x,
        order,
    )
    reference_length = max(
        piece.geometry.diameter
        for piece, support in zip(piece_tuple, on_support, strict=True)
        if support
    )
    for piece, support in zip(piece_tuple, on_support, strict=True):
        if dimension == 3:
            from yonderdrake.riesz.tetrahedron_action import (
                _tetrahedron_piece_action_many_unchecked,
            )

            total += float(
                _tetrahedron_piece_action_many_unchecked(
                    piece,
                    x[None, :],
                    order,
                    face_tolerance=piece.geometry.tolerance if support else 0.0,
                    finite_part_scale=reference_length**2 if support else None,
                )[0]
            )
        else:
            total += scale * float(
                _piece_boundary_action_many(
                    piece,
                    x[None, :],
                    order,
                    support=np.array([True]) if support else None,
                    reference_length=reference_length,
                )[0]
            )
    return total


def _scaled_piecewise_affine_action_many(
    pieces: tuple[SimplexPiece, ...],
    points: np.ndarray,
    order: float,
    scale: float,
    *,
    tetrahedron_edge_evaluation: Literal["automatic", "appell"] = "appell",
) -> np.ndarray:
    """Evaluate a piecewise polynomial on a batch of interior targets."""
    if not pieces:
        return np.zeros(points.shape[0], dtype=np.float64)
    return _scaled_piecewise_affine_action_each(
        pieces,
        points,
        order,
        scale,
        tetrahedron_edge_evaluation=tetrahedron_edge_evaluation,
    ).sum(axis=0)


def _scaled_piecewise_affine_action_each(
    pieces: tuple[SimplexPiece, ...],
    points: np.ndarray,
    order: float,
    scale: float,
    *,
    tetrahedron_edge_evaluation: Literal["automatic", "appell"] = "appell",
) -> np.ndarray:
    """Evaluate every piece separately, one row of targets per piece."""
    result = np.zeros((len(pieces), points.shape[0]), dtype=np.float64)
    # Consecutive pieces on one cell share its boundary integrals.
    start = 0
    while start < len(pieces):
        stop = start + 1
        geometry = pieces[start].geometry
        while stop < len(pieces) and pieces[stop].geometry is geometry:
            stop += 1
        polynomials = tuple(piece.polynomial for piece in pieces[start:stop])
        if isinstance(geometry, TriangleGeometry):
            result[start:stop] = scale * _triangle_boundary_actions_many(
                geometry, polynomials, points, order
            )
        else:
            from yonderdrake.riesz.tetrahedron_action import (
                _tetrahedron_actions_many_unchecked,
            )

            result[start:stop] = _tetrahedron_actions_many_unchecked(
                geometry,
                polynomials,
                points,
                order,
                edge_evaluation=tetrahedron_edge_evaluation,
            )
        start = stop
    return result
