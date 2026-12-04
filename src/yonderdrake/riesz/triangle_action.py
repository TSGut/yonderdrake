"""Exact boundary formula for triangle-supported quadratic polynomials."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import gamma, isfinite, pi
from typing import Literal

import numpy as np
from scipy.special import hyp2f1

from yonderdrake.riesz.geometry import SimplexGeometry, TriangleGeometry

_SUPPORT_CLASSES = frozenset({"face", "edge", "vertex"})
_CLOSURE_CLASSES = _SUPPORT_CLASSES | {"inside"}
# A sum of angles within this fraction of a full angle counts as full.
_FULL_ANGLE_TOLERANCE = 1.0e-9


class SingularPointError(ValueError):
    """The classical pointwise action diverges at this support interface."""


@dataclass(frozen=True)
class AffinePolynomial:
    """The physical polynomial ``constant + gradient dot x``."""

    constant: float
    gradient: np.ndarray

    def __post_init__(self) -> None:
        gradient = np.asarray(self.gradient, dtype=np.float64)
        if gradient.shape not in {(2,), (3,)} or not np.all(np.isfinite(gradient)):
            raise ValueError("gradient must be a finite vector of length 2 or 3")
        if not isfinite(float(self.constant)):
            raise ValueError("constant must be finite")
        gradient = gradient.copy()
        gradient.setflags(write=False)
        object.__setattr__(self, "constant", float(self.constant))
        object.__setattr__(self, "gradient", gradient)

    def __call__(self, point: object) -> float:
        return float(self.constant + np.dot(self.gradient, point))

    def gradient_at(self, point: object) -> np.ndarray:
        return self.gradient


@dataclass(frozen=True)
class QuadraticPolynomial:
    """The physical polynomial ``c + g.x + x.H.x/2``."""

    constant: float
    gradient: np.ndarray
    hessian: np.ndarray

    def __post_init__(self) -> None:
        gradient = np.asarray(self.gradient, dtype=np.float64)
        hessian = np.asarray(self.hessian, dtype=np.float64)
        if gradient.shape not in {(2,), (3,)} or not np.all(np.isfinite(gradient)):
            raise ValueError("gradient must be a finite vector of length 2 or 3")
        dimension = gradient.size
        if hessian.shape != (dimension, dimension) or not np.all(np.isfinite(hessian)):
            raise ValueError(
                "hessian must be a finite square matrix matching the gradient"
            )
        if not np.allclose(hessian, hessian.T, rtol=0.0, atol=1.0e-14):
            raise ValueError("hessian must be symmetric")
        if not isfinite(float(self.constant)):
            raise ValueError("constant must be finite")
        gradient = gradient.copy()
        hessian = 0.5 * (hessian + hessian.T)
        gradient.setflags(write=False)
        hessian.setflags(write=False)
        object.__setattr__(self, "constant", float(self.constant))
        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "hessian", hessian)

    def __call__(self, point: object) -> float:
        x = np.asarray(point, dtype=np.float64)
        return float(
            self.constant + np.dot(self.gradient, x) + 0.5 * np.dot(x, self.hessian @ x)
        )

    def gradient_at(self, point: object) -> np.ndarray:
        return self.gradient + self.hessian @ np.asarray(point, dtype=np.float64)


SimplexPolynomial = AffinePolynomial | QuadraticPolynomial


@dataclass(frozen=True)
class SimplexPiece:
    geometry: SimplexGeometry
    polynomial: SimplexPolynomial


def combine_polynomials(
    polynomials: Iterable[SimplexPolynomial],
    coefficients: Iterable[float],
) -> SimplexPolynomial:
    """Form a local polynomial from nodal coefficients."""
    polynomial_values = tuple(polynomials)
    coefficient_values = tuple(float(value) for value in coefficients)
    if len(polynomial_values) != len(coefficient_values):
        raise ValueError("polynomials and coefficients must have equal length")
    constant = sum(
        value * polynomial.constant
        for value, polynomial in zip(
            coefficient_values,
            polynomial_values,
            strict=True,
        )
    )
    dimension = polynomial_values[0].gradient.size if polynomial_values else 2
    if any(polynomial.gradient.size != dimension for polynomial in polynomial_values):
        raise ValueError("all polynomials must have the same spatial dimension")
    gradient = sum(
        (
            value * polynomial.gradient
            for value, polynomial in zip(
                coefficient_values,
                polynomial_values,
                strict=True,
            )
        ),
        np.zeros(dimension),
    )
    if all(
        isinstance(polynomial, AffinePolynomial) for polynomial in polynomial_values
    ):
        return AffinePolynomial(constant, gradient)
    hessian = sum(
        (
            value
            * (
                polynomial.hessian
                if isinstance(polynomial, QuadraticPolynomial)
                else np.zeros((dimension, dimension))
            )
            for value, polynomial in zip(
                coefficient_values,
                polynomial_values,
                strict=True,
            )
        ),
        np.zeros((dimension, dimension)),
    )
    return QuadraticPolynomial(constant, gradient, hessian)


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

            result[zero_indices[finite]] = zero_distance_primitive(
                finite_right
            ) - zero_distance_primitive(finite_left)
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
    """Evaluate several polynomials on one triangle, one row each.

    The edge integrals depend on the triangle and the targets only, and the
    action is linear in the polynomial, so they are computed once for all
    polynomials (see :func:`_piece_boundary_action_many`).
    """
    count = len(polynomials)
    values_at_points = np.empty((count, points.shape[0]), dtype=np.float64)
    gradients = np.empty((count, points.shape[0], 2), dtype=np.float64)
    for index, polynomial in enumerate(polynomials):
        values_at_points[index] = polynomial.constant + points @ polynomial.gradient
        if isinstance(polynomial, QuadraticPolynomial):
            values_at_points[index] += 0.5 * np.einsum(
                "ij,jk,ik->i",
                points,
                polynomial.hessian,
                points,
            )
            gradients[index] = polynomial.gradient[None, :]
            gradients[index] += points @ polynomial.hessian
        else:
            gradients[index] = polynomial.gradient[None, :]
    quadratics = [
        (index, polynomial)
        for index, polynomial in enumerate(polynomials)
        if isinstance(polynomial, QuadraticPolynomial)
    ]
    total = np.zeros((count, points.shape[0]), dtype=np.float64)
    for vertex, length, tangent, normal in zip(
        geometry.vertices,
        geometry.lengths,
        geometry.tangents,
        geometry.outward_normals,
        strict=True,
    ):
        relative_left = vertex[None, :] - points
        left = relative_left @ tangent
        right = left + length
        distance = relative_left @ normal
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
        total += (gradients @ normal) * low[None, :]
        if quadratics and bool(np.any(away_from_edge)):
            near_distance = distance[away_from_edge]
            first = _line_first_moment_many(
                left[away_from_edge],
                right[away_from_edge],
                near_distance,
                1.0 + order,
            )
            second = low[away_from_edge] - near_distance**2 * high[away_from_edge]
            for index, polynomial in quadratics:
                tangent_hessian = polynomial.hessian @ tangent
                normal_hessian = polynomial.hessian @ normal
                quadratic = (
                    float(np.dot(tangent, tangent_hessian)) * second
                    + 2.0
                    * near_distance
                    * float(np.dot(tangent, normal_hessian))
                    * first
                    + near_distance**2
                    * float(np.dot(normal, normal_hessian))
                    * high[away_from_edge]
                )
                total[index, away_from_edge] -= (
                    order * near_distance * quadratic / (2.0 * (1.0 - order))
                )
    return total


def triangle_affine_action(
    geometry: TriangleGeometry,
    polynomial: AffinePolynomial,
    point: object,
    order: float,
) -> float:
    """Fractional Laplacian of one zero-extended triangle polynomial."""
    x = np.asarray(point, dtype=np.float64)
    if x.shape != (2,):
        raise ValueError("point must be a vector of length 2")
    return float(
        triangle_affine_action_many(
            geometry,
            polynomial,
            x[None, :],
            order,
        )[0]
    )


def triangle_affine_action_many(
    geometry: TriangleGeometry,
    polynomial: AffinePolynomial,
    points: object,
    order: float,
) -> np.ndarray:
    """Evaluate the triangle action over a batch of target points."""
    targets = np.asarray(points, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("points must have shape (num_points, 2)")
    return _triangle_polynomial_action_many(
        geometry,
        polynomial,
        targets,
        order,
    )


def triangle_quadratic_action(
    geometry: TriangleGeometry,
    polynomial: QuadraticPolynomial,
    point: object,
    order: float,
) -> float:
    """Fractional Laplacian of one zero-extended triangle quadratic."""
    x = np.asarray(point, dtype=np.float64)
    if x.shape != (2,):
        raise ValueError("point must be a vector of length 2")
    return float(
        _triangle_polynomial_action_many(
            geometry,
            polynomial,
            x[None, :],
            order,
        )[0]
    )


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
    for index, point in enumerate(targets):
        classification = geometry.classify(point)
        if classification in _SUPPORT_CLASSES:
            support[index] = True
            _check_support_point((piece,), (classification,), point, order)
    raw = _piece_boundary_action_many(
        piece,
        targets,
        order,
        support=support if bool(np.any(support)) else None,
    )
    return riesz_normalization_2d(order) * raw / (2.0 * order)


def _trace_scale(geometry: SimplexGeometry, polynomial: SimplexPolynomial) -> float:
    """Return the size of a polynomial over its simplex."""
    scale = max(
        1.0,
        abs(polynomial.constant),
        float(np.linalg.norm(polynomial.gradient)) * geometry.diameter,
    )
    if isinstance(polynomial, QuadraticPolynomial):
        scale = max(
            scale,
            float(np.linalg.norm(polynomial.hessian)) * geometry.diameter**2,
        )
    return scale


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
    fluxes measure. The quadratic terms are integrable.
    """
    values = []
    covered = 0.0
    flux = 0.0
    trace_tolerance = 0.0
    flux_tolerance = 0.0
    for piece, classification in zip(pieces, classifications, strict=True):
        geometry = piece.geometry
        polynomial = piece.polynomial
        trace_scale = _trace_scale(geometry, polynomial)
        trace_tolerance = max(trace_tolerance, geometry.tolerance * trace_scale)
        # The flux tolerance of one simplex is its largest cone weight
        # (two in 2D, 2 pi in 3D) times the relative tolerance and gradient
        # scale.
        weight = 2.0 if geometry.dimension == 2 else 2.0 * pi
        flux_tolerance = max(
            flux_tolerance,
            weight * geometry.tolerance * trace_scale / geometry.diameter**2,
        )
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
    classifications = tuple(piece.geometry.classify(x) for piece in piece_tuple)
    on_support = tuple(
        classification in _SUPPORT_CLASSES for classification in classifications
    )
    if not any(on_support):
        return float(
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
    total = 0.0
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
