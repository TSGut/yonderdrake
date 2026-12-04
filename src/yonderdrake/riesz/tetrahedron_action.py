"""Boundary-reduced action for tetrahedron-supported quadratic polynomials."""

from __future__ import annotations

from functools import cache
from math import atan2, pi
from typing import Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import hyp2f1

from yonderdrake.riesz._appell_f1 import appell_f1_a_plus_one
from yonderdrake.riesz.geometry import TetrahedronGeometry
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    _check_support_point,
    _validate_order,
    riesz_normalization,
)

_EdgeEvaluation = Literal["automatic", "quadrature", "appell"]
# Distance from [0, 1] to the nearest complex edge singularity, measured in
# unit-edge coordinates, below which the 16-node rule is not used.
_AUTOMATIC_EDGE_SEPARATION = 0.4
# Below this |1 - exponent| the radial primitives are taken relative to a
# reference power of the face size, so that their factor 1 / (1 - exponent)
# does not amplify rounding.
_SHIFTED_EXPONENT_GAP = 0.25
# Largest difference, in radians, between a sum of edge angles and a whole
# number of turns that is read as that number of turns.
_TURN_TOLERANCE = 1.0e-9


def _validate_edge_evaluation(edge_evaluation: str) -> _EdgeEvaluation:
    if edge_evaluation not in {"automatic", "quadrature", "appell"}:
        raise ValueError(
            "edge_evaluation must be 'automatic', 'quadrature', or 'appell'"
        )
    return cast(_EdgeEvaluation, edge_evaluation)


@cache
def _unit_legendre(count: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = leggauss(count)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _radial_moment(
    squared_radius: np.ndarray,
    distance: float | np.ndarray,
    exponent: float,
    moment: int,
) -> np.ndarray:
    """Integrate ``rho**moment / (h**2 + a*rho**2)**exponent``."""
    distance_array = np.abs(np.asarray(distance, dtype=np.float64))
    if distance_array.ndim and squared_radius.ndim > distance_array.ndim:
        distance_array = distance_array[..., None]
    if bool(np.any(distance_array == 0.0)):
        if not bool(np.all(distance_array == 0.0)):
            raise ValueError("radial moments cannot mix zero and nonzero distances")
        power = moment + 1.0 - 2.0 * exponent
        if power <= 0.0:
            return np.full_like(squared_radius, np.inf)
        return squared_radius ** (-exponent) / power
    parameter = -(squared_radius / distance_array**2)
    return (
        distance_array ** (-2.0 * exponent)
        * hyp2f1(
            exponent,
            0.5 * (moment + 1.0),
            0.5 * (moment + 3.0),
            parameter,
        )
        / (moment + 1.0)
    )


def _shifted_power(
    squared_base: float | np.ndarray,
    exponent: float,
    squared_shift: float | np.ndarray | None,
) -> np.ndarray:
    """Return ``(b**delta - S**(2 delta)) / (2 delta)`` with ``delta = 1 - exponent``.

    ``b`` is ``squared_base``. Without ``squared_shift`` the reference
    power is zero, which needs ``delta != 0``.
    """
    delta = 1.0 - exponent
    base = np.asarray(squared_base, dtype=np.float64)
    if squared_shift is None:
        return base**delta / (2.0 * delta)
    logarithm = np.log(base / squared_shift)
    if delta == 0.0:
        return 0.5 * logarithm
    return (
        np.asarray(squared_shift) ** delta * np.expm1(delta * logarithm) / (2.0 * delta)
    )


def _relative_power(
    squared_base: float | np.ndarray,
    increment: float | np.ndarray,
    exponent: float,
) -> np.ndarray:
    """Return ``((b + q)**delta - b**delta) / (2 delta)`` without cancellation."""
    delta = 1.0 - exponent
    base = np.asarray(squared_base, dtype=np.float64)
    logarithm = np.log1p(np.asarray(increment, dtype=np.float64) / base)
    if delta == 0.0:
        return 0.5 * logarithm
    return base**delta * np.expm1(delta * logarithm) / (2.0 * delta)


def _radial_shift(
    squared_face_distances: np.ndarray,
    face_scale: float,
    exponent: float,
) -> np.ndarray | None:
    """Reference squared length of the radial primitives, or ``None``."""
    if abs(1.0 - exponent) >= _SHIFTED_EXPONENT_GAP:
        return None
    return squared_face_distances + face_scale


def _edge_reference(
    squared_face_distance: float | np.ndarray,
    squared_distance_to_line: float | np.ndarray,
    lower: float | np.ndarray,
    upper: float | np.ndarray,
    edge_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``h^2 + rho^2`` and ``d^2 - rho^2`` of the edge integrand.

    The edge integrand ``((h^2 + r^2)^delta - (h^2 + rho^2)^delta) /
    (2 delta r^2)``, ``r^2 = d^2 + (L tau)^2``, takes the constant
    ``(h^2 + rho^2)^delta / (2 delta)`` times the edge angle in closed form.
    With ``rho = 0`` the integrand is smooth but the constant grows like
    ``h^(2 delta)``. ``rho`` equal to the distance ``m`` from the projected
    target to the segment keeps the constant on the scale of the integrand
    over the segment, and the pole at ``r = 0`` at least ``m`` away from it.
    ``rho = 0`` where ``m <= h`` and ``rho = m`` otherwise keep both within a
    factor ``2^|delta|`` of the best.
    """
    h2 = np.asarray(squared_face_distance, dtype=np.float64)
    d2 = np.asarray(squared_distance_to_line, dtype=np.float64)
    gap = np.maximum(np.maximum(np.asarray(lower), -np.asarray(upper)), 0.0)
    nearest2 = d2 + (edge_length * gap) ** 2
    at_projection = nearest2 <= h2
    return (
        np.where(at_projection, h2, h2 + nearest2),
        np.where(at_projection, d2, d2 - nearest2),
    )


def _adaptive_edge_moment(
    lower: float,
    upper: float,
    squared_distance_to_line: float,
    squared_face_distance: float,
    edge_length: float,
    exponent: float,
) -> float:
    """Integrate the bounded part of the first radial moment along an edge.

    The integrand is that of :func:`_edge_reference`. It varies on the scale
    ``w = sqrt(h^2 + d^2)`` around the foot of the perpendicular and decays
    like a power of ``tau`` beyond it. The substitution
    ``L tau = w sinh(u)`` gives both features unit size in ``u``; a target
    close to the line of the edge would otherwise make them far narrower than
    the edge.
    """
    base, offset = (
        float(value)
        for value in _edge_reference(
            squared_face_distance, squared_distance_to_line, lower, upper, edge_length
        )
    )
    scale = float(np.sqrt(squared_face_distance + squared_distance_to_line))

    def integrand(stretch: float) -> float:
        increment = (scale * np.sinh(stretch)) ** 2
        squared_radius = squared_distance_to_line + increment
        jacobian = scale * np.cosh(stretch) / edge_length
        if squared_radius == 0.0:
            return float(0.5 * base ** (-exponent) * jacobian)
        return float(
            _relative_power(base, offset + increment, exponent)
            / squared_radius
            * jacobian
        )

    lower_stretch = float(np.arcsinh(edge_length * lower / scale))
    upper_stretch = float(np.arcsinh(edge_length * upper / scale))
    value, _ = quad(
        integrand,
        lower_stretch,
        upper_stretch,
        epsabs=0.0,
        epsrel=2.0e-13,
        limit=200,
        points=[0.0] if lower_stretch < 0.0 < upper_stretch else None,
    )
    return float(value)


def _edge_moment_many(
    lower: np.ndarray,
    upper: np.ndarray,
    squared_distance_to_line: np.ndarray,
    squared_face_distance: np.ndarray,
    signed_jacobians: np.ndarray,
    angles: np.ndarray,
    edge_length: float,
    exponent: float,
    squared_shift: np.ndarray | None,
) -> np.ndarray:
    r"""Return the contribution of one edge to a first face moment.

    The contribution is ``J * integral g(|u(t)|^2) dt`` with the signed
    Jacobian ``J`` and
    ``g(r^2) = ((h^2 + r^2)^delta - S^(2 delta)) / (2 delta r^2)``. The face
    moment is the sum of the three contributions minus the reference
    constant times the angle that the face subtends at the projected target
    (:func:`_projected_turns`). The singular constant ``h^(2 delta)`` of the
    radial primitive never enters an edge term.
    """
    result = np.zeros(lower.shape, dtype=np.float64)
    active = signed_jacobians != 0.0
    delta = 1.0 - exponent
    line_scale = edge_length**2
    regular = (
        active
        & (squared_distance_to_line > 1.0e-14 * line_scale)
        & (abs(delta) > 1.0e-5)
    )
    if bool(np.any(regular)):
        indices = np.flatnonzero(regular)
        d2 = squared_distance_to_line[regular]
        h2 = squared_face_distance[regular]
        h2_plus_d2 = h2 + d2
        endpoint_d2 = np.tile(d2, 2)
        endpoint_h2_plus_d2 = np.tile(h2_plus_d2, 2)
        endpoint_shift = (
            None if squared_shift is None else np.tile(squared_shift[regular], 2)
        )

        def primitive_parts(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tau_squared_edge = (edge_length * tau) ** 2
            first = (
                tau
                * endpoint_h2_plus_d2**delta
                * np.asarray(
                    appell_f1_a_plus_one(
                        0.5,
                        1.0,
                        exponent - 1.0,
                        -tau_squared_edge / endpoint_d2,
                        -tau_squared_edge / endpoint_h2_plus_d2,
                    )
                )
                / endpoint_d2
            )
            if endpoint_shift is None:
                return first, np.zeros_like(first)
            second = (
                tau
                * endpoint_shift**delta
                * hyp2f1(0.5, 1.0, 1.5, -tau_squared_edge / endpoint_d2)
                / endpoint_d2
            )
            return first, second

        endpoint_count = indices.size
        first, second = primitive_parts(
            np.concatenate((upper[regular], lower[regular]))
        )
        numerator = (first[:endpoint_count] - first[endpoint_count:]) - (
            second[:endpoint_count] - second[endpoint_count:]
        )
        # Cancellation between the endpoint values, or between the two
        # primitives, sends the target to the adaptive rule.
        scale = (
            np.abs(first[:endpoint_count])
            + np.abs(first[endpoint_count:])
            + np.abs(second[:endpoint_count])
            + np.abs(second[endpoint_count:])
        )
        stable = np.isfinite(numerator) & (
            np.abs(numerator) > 1.0e-3 * np.maximum(scale, np.finfo(np.float64).tiny)
        )
        result[indices[stable]] = (
            signed_jacobians[indices[stable]] * numerator[stable] / (2.0 * delta)
        )
        regular[indices[~stable]] = False

    for index in np.flatnonzero(active & ~regular):
        d2 = float(squared_distance_to_line[index])
        h2 = float(squared_face_distance[index])
        shift = None if squared_shift is None else float(squared_shift[index])
        base, _ = _edge_reference(
            h2, d2, float(lower[index]), float(upper[index]), edge_length
        )
        result[index] = float(signed_jacobians[index]) * _adaptive_edge_moment(
            float(lower[index]),
            float(upper[index]),
            d2,
            h2,
            edge_length,
            exponent,
        ) + float(_shifted_power(base, exponent, shift)) * float(angles[index])
    return result


def _adaptive_shifted_edge_power_integral(
    lower: float,
    upper: float,
    squared_base: float,
    squared_scale: float,
    edge_length: float,
    delta: float,
) -> float:
    """Integrate a constant-shifted radial power, continuously through zero.

    As in :func:`_adaptive_edge_moment`, ``L tau = b sinh(u)`` with
    ``b^2 = squared_base`` turns the narrow logarithmic peak of a target close
    to the line of the edge into a smooth integrand in ``u``.
    """
    scale_power = squared_scale**delta

    def power(squared_radius: float) -> float:
        logarithm = np.log(squared_radius / squared_scale)
        if delta == 0.0:
            return float(0.5 * logarithm)
        return float(scale_power * np.expm1(delta * logarithm) / (2.0 * delta))

    if squared_base == 0.0:
        value, _ = quad(
            lambda tau: power((edge_length * tau) ** 2),
            lower,
            upper,
            epsabs=1.0e-14,
            epsrel=2.0e-13,
            limit=200,
            points=[0.0] if lower < 0.0 < upper else None,
        )
        return float(value)
    base = float(np.sqrt(squared_base))

    def integrand(stretch: float) -> float:
        return power(squared_base * np.cosh(stretch) ** 2) * float(
            base * np.cosh(stretch) / edge_length
        )

    lower_stretch = float(np.arcsinh(edge_length * lower / base))
    upper_stretch = float(np.arcsinh(edge_length * upper / base))
    value, _ = quad(
        integrand,
        lower_stretch,
        upper_stretch,
        epsabs=1.0e-14,
        epsrel=2.0e-13,
        limit=200,
        points=[0.0] if lower_stretch < 0.0 < upper_stretch else None,
    )
    return float(value)


def _shifted_edge_power_integral_many(
    lower: np.ndarray,
    upper: np.ndarray,
    squared_base: np.ndarray,
    squared_scale: np.ndarray,
    edge_length: float,
    exponent: float,
) -> np.ndarray:
    """Integrate the divergence-field factor for a linear numerator."""
    delta = 1.0 - exponent
    if abs(delta) <= 1.0e-5:
        return np.asarray(
            [
                _adaptive_shifted_edge_power_integral(
                    float(left),
                    float(right),
                    float(base),
                    float(scale),
                    edge_length,
                    delta,
                )
                for left, right, base, scale in zip(
                    lower,
                    upper,
                    squared_base,
                    squared_scale,
                    strict=True,
                )
            ],
            dtype=np.float64,
        )

    # A target in the planes of two faces, on the line of their common edge,
    # has a zero base. The primitive of (L tau)^(2 delta) is then
    # L^(2 delta) sign(tau) |tau|^(2 delta + 1) / (2 delta + 1); here
    # delta = 1/2 - s, so 2 delta + 1 = 2 - 2s is positive and the primitive
    # is continuous through tau = 0.
    on_line = squared_base == 0.0

    def primitive(tau: np.ndarray) -> np.ndarray:
        powered = np.empty_like(tau)
        base = squared_base[~on_line]
        powered[~on_line] = (
            tau[~on_line]
            * base**delta
            * hyp2f1(0.5, -delta, 1.5, -((edge_length * tau[~on_line]) ** 2) / base)
        )
        powered[on_line] = (
            edge_length ** (2.0 * delta)
            * np.sign(tau[on_line])
            * np.abs(tau[on_line]) ** (2.0 * delta + 1.0)
            / (2.0 * delta + 1.0)
        )
        shifted = tau * squared_scale**delta
        return (powered - shifted) / (2.0 * delta)

    return primitive(upper) - primitive(lower)


def _automatic_appell_mask(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Select targets whose projected edge integrals need closed primitives."""
    signed_distances = (face[0] - points) @ normal
    projections = points + signed_distances[:, None] * normal[None, :]
    minimum_separation_squared = np.full(points.shape[0], np.inf)
    for left, right in zip(face, np.roll(face, -1, axis=0), strict=True):
        edge = right - left
        squared_length = float(np.dot(edge, edge))
        left_relative = left[None, :] - projections
        edge_parameter = -(left_relative @ edge) / squared_length
        closest = left_relative + edge_parameter[:, None] * edge[None, :]
        squared_distance_to_line = np.maximum(
            np.einsum("ij,ij->i", closest, closest),
            0.0,
        )
        interval_distance = np.maximum.reduce(
            (-edge_parameter, edge_parameter - 1.0, np.zeros_like(edge_parameter))
        )
        separation_squared = (
            signed_distances**2 + squared_distance_to_line
        ) / squared_length + interval_distance**2
        minimum_separation_squared = np.minimum(
            minimum_separation_squared,
            separation_squared,
        )
    return minimum_separation_squared < _AUTOMATIC_EDGE_SEPARATION**2


def _edge_geometry(
    face: np.ndarray,
    normal: np.ndarray,
    projections: np.ndarray,
    tolerance: float = 0.0,
) -> list[dict[str, np.ndarray | float]]:
    """Per-edge data of the projected targets, shared by both edge rules.

    A target within ``tolerance`` of the line of an edge is taken on that
    line, and one on the line within ``tolerance`` of an end of the edge at
    that end, as the face distance is for a target on the support.
    """
    edges: list[dict[str, np.ndarray | float]] = []
    for left, right in zip(face, np.roll(face, -1, axis=0), strict=True):
        edge = right - left
        edge_length = float(np.linalg.norm(edge))
        left_relative = left[None, :] - projections
        right_relative = right[None, :] - projections
        edge_parameter = -(left_relative @ edge) / edge_length**2
        signed_jacobians = np.einsum(
            "ij,j->i",
            np.cross(left_relative, edge[None, :]),
            normal,
        )
        if tolerance > 0.0:
            on_line = np.abs(signed_jacobians) <= tolerance * edge_length
            signed_jacobians[on_line] = 0.0
            for end in (0.0, 1.0):
                at_end = on_line & (
                    np.abs(edge_parameter - end) * edge_length <= tolerance
                )
                edge_parameter[at_end] = end
        # The angle that the edge subtends at the projected target. An edge
        # whose line holds the target has a zero Jacobian and contributes
        # nothing, as in the edge integrals.
        angles = np.where(
            signed_jacobians == 0.0,
            0.0,
            np.arctan2(
                signed_jacobians,
                np.einsum("ij,ij->i", left_relative, right_relative),
            ),
        )
        edges.append(
            {
                "left": left,
                "edge": edge,
                "edge_length": edge_length,
                "left_relative": left_relative,
                "edge_parameter": edge_parameter,
                "lower": -edge_parameter,
                "upper": 1.0 - edge_parameter,
                # From the Jacobian, so that a zero distance and a zero
                # Jacobian always occur together.
                "squared_distance_to_line": (signed_jacobians / edge_length) ** 2,
                "signed_jacobians": signed_jacobians,
                "angles": angles,
            }
        )
    return edges


def _projected_turns(edges: list[dict[str, np.ndarray | float]]) -> np.ndarray:
    """Return the signed angle that the face subtends at each projected target.

    The angle is a whole number of turns, zero or one, unless the target
    lies on the boundary of the face. A sum of edge angles within
    ``_TURN_TOLERANCE`` of a whole number of turns is replaced by that exact
    value, so that the singular constant of the radial primitives cancels
    exactly for a target outside the face.
    """
    total = sum(np.asarray(edge["angles"]) for edge in edges)
    turns = np.round(total / (2.0 * np.pi))
    whole = np.abs(total - 2.0 * np.pi * turns) <= _TURN_TOLERANCE
    return np.where(whole, 2.0 * np.pi * turns, total)


def _reduced_face_moments(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
    low_exponent: float,
    high_exponent: float,
    hessian: np.ndarray | None,
    *,
    tangent_count: int | None,
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face moments reduced to the edges of the face.

    ``tangent_count`` selects Gauss-Legendre quadrature along the edges;
    ``None`` selects the closed Appell and Gauss primitives.

    The first radial moment ``(1/r^2) int_0^r rho (h^2 + rho^2)^(-e) d rho``
    contains the constant ``-h^(2 delta) / (2 delta r^2)``, ``delta = 1 - e``.
    Over the three edges that constant integrates to ``h^(2 delta)`` times
    the angle that the face subtends at the projected target: zero outside
    the face and one turn inside it. Near the plane of the face
    (``h -> 0``) the constant is far larger than the moment, so it is taken
    out of every edge term and added once with the exact angle.

    In the plane of the face (``h = 0``) the high moment is returned as zero:
    the action multiplies it by ``h``. A target on the face itself then has
    the exact low moment when it is finite, ``e < 1``. For ``e >= 1`` it
    diverges like ``h^(2 delta)`` (``log h`` at ``e = 1``) times the angle;
    with ``finite_part_scale`` set, such a target gets the finite part
    instead, with ``h^2`` replaced by ``finite_part_scale`` in that term. The
    divergent parts of the faces through a support point cancel in the action
    exactly when its pointwise value is finite, and a common scale makes the
    finite parts cancel with them.
    """
    signed_distances = (face[0] - points) @ normal
    # A target on the support up to the tolerance of its classification is
    # evaluated in the plane of the face, where the action takes its limit.
    signed_distances[np.abs(signed_distances) <= face_tolerance] = 0.0
    coplanar = signed_distances == 0.0
    # Quadrature evaluates the second radial moment, which treats the face
    # plane separately; it takes the coplanar and other targets apart.
    if tangent_count is not None and bool(np.any(coplanar) and np.any(~coplanar)):
        low_total = np.zeros(points.shape[0], dtype=np.float64)
        high_total = np.zeros(points.shape[0], dtype=np.float64)
        hessian_total = np.zeros(points.shape[0], dtype=np.float64)
        for selected in (coplanar, ~coplanar):
            low, high, hessian_values = _reduced_face_moments(
                face,
                normal,
                points[selected],
                low_exponent,
                high_exponent,
                hessian,
                tangent_count=tangent_count,
                face_tolerance=face_tolerance,
                finite_part_scale=finite_part_scale,
            )
            low_total[selected] = low
            high_total[selected] = high
            hessian_total[selected] = hessian_values
        return low_total, high_total, hessian_total
    projections = points + signed_distances[:, None] * normal[None, :]
    edges = _edge_geometry(face, normal, projections, face_tolerance)
    turns = _projected_turns(edges)

    squared_face_distances = signed_distances**2
    face_scale = max(float(edge["edge_length"]) ** 2 for edge in edges)
    low_shift = _radial_shift(squared_face_distances, face_scale, low_exponent)
    high_shift = _radial_shift(squared_face_distances, face_scale, high_exponent)
    low_total = np.zeros(points.shape[0], dtype=np.float64)
    high_total = np.zeros(points.shape[0], dtype=np.float64)
    hessian_total = np.zeros(points.shape[0], dtype=np.float64)
    tangential_hessian_total = np.zeros(points.shape[0], dtype=np.float64)
    hessian_normal = hessian @ normal if hessian is not None else None
    quadratic_constants = (
        signed_distances * float(np.dot(normal, hessian_normal))
        if hessian_normal is not None
        else None
    )

    for edge in edges:
        edge_length = float(edge["edge_length"])
        lower = np.asarray(edge["lower"])
        upper = np.asarray(edge["upper"])
        squared_distance_to_line = np.asarray(edge["squared_distance_to_line"])
        signed_jacobians = np.asarray(edge["signed_jacobians"])
        angles = np.asarray(edge["angles"])
        if tangent_count is None:
            low_total += _edge_moment_many(
                lower,
                upper,
                squared_distance_to_line,
                squared_face_distances,
                signed_jacobians,
                angles,
                edge_length,
                low_exponent,
                low_shift,
            )
            high_total += _edge_moment_many(
                lower,
                upper,
                squared_distance_to_line,
                squared_face_distances,
                signed_jacobians,
                angles,
                edge_length,
                high_exponent,
                high_shift,
            )
            if hessian_normal is not None:
                tangent = np.asarray(edge["edge"]) / edge_length
                conormal = np.cross(tangent, normal)
                tangential_hessian_total += (
                    edge_length
                    * float(np.dot(hessian_normal, conormal))
                    * _shifted_edge_power_integral_many(
                        lower,
                        upper,
                        squared_face_distances + squared_distance_to_line,
                        squared_face_distances + face_scale,
                        edge_length,
                        low_exponent,
                    )
                )
            continue

        active = signed_jacobians != 0.0
        if not bool(np.any(active)):
            continue
        nodes, weights = _unit_legendre(tangent_count)
        offsets = nodes[None, :] - np.asarray(edge["edge_parameter"])[:, None]
        increments = (edge_length * offsets[active]) ** 2
        line_d2 = squared_distance_to_line[active]
        h2 = squared_face_distances[active]
        squared_radius = line_d2[:, None] + increments
        reference, offset = _edge_reference(
            h2, line_d2, lower[active], upper[active], edge_length
        )
        relative = offset[:, None] + increments
        jacobians = signed_jacobians[active]
        edge_angles = angles[active]
        # The bounded part of each radial moment, and its constant in closed
        # form with the edge angle (see _edge_reference).
        low_smooth = (
            _relative_power(reference[:, None], relative, low_exponent) / squared_radius
        )
        high_smooth = (
            _relative_power(reference[:, None], relative, high_exponent)
            / squared_radius
        )
        low_foot = _shifted_power(
            reference,
            low_exponent,
            None if low_shift is None else low_shift[active],
        )
        high_foot = _shifted_power(
            reference,
            high_exponent,
            None if high_shift is None else high_shift[active],
        )
        low_total[active] += jacobians * (low_smooth @ weights) + low_foot * edge_angles
        high_total[active] += (
            jacobians * (high_smooth @ weights) + high_foot * edge_angles
        )
        if hessian_normal is not None:
            assert quadratic_constants is not None
            vectors = (
                np.asarray(edge["left_relative"])[active][:, None, :]
                + nodes[None, :, None] * np.asarray(edge["edge"])[None, None, :]
            )
            quadratic_linear = np.einsum("ijk,k->ij", vectors, hessian_normal)
            second_radial = _radial_moment(
                np.einsum("ijk,ijk->ij", vectors, vectors),
                signed_distances[active],
                low_exponent,
                2,
            )
            constants = quadratic_constants[active]
            hessian_total[active] += (
                jacobians
                * (
                    (constants[:, None] * low_smooth + quadratic_linear * second_radial)
                    @ weights
                )
                + constants * low_foot * edge_angles
            )

    # The reference constant enters once, with the exact angle; outside the
    # face the angle is zero and the constant, infinite on the plane, drops.
    enclosed = turns != 0.0
    if bool(np.any(enclosed)):
        low_bases = squared_face_distances[enclosed]
        if finite_part_scale is not None and low_exponent >= 1.0:
            low_bases = np.where(coplanar[enclosed], finite_part_scale, low_bases)
        # On the face itself the constants are infinite where the moment
        # diverges; the high one is replaced by zero below.
        with np.errstate(divide="ignore", invalid="ignore"):
            low_constant = _shifted_power(
                low_bases,
                low_exponent,
                None if low_shift is None else low_shift[enclosed],
            )
            high_constant = _shifted_power(
                squared_face_distances[enclosed],
                high_exponent,
                None if high_shift is None else high_shift[enclosed],
            )
        low_total[enclosed] -= low_constant * turns[enclosed]
        high_total[enclosed] -= high_constant * turns[enclosed]
        if tangent_count is not None and quadratic_constants is not None:
            hessian_total[enclosed] -= np.where(
                quadratic_constants[enclosed] == 0.0,
                0.0,
                quadratic_constants[enclosed] * low_constant * turns[enclosed],
            )
    high_total[coplanar] = 0.0
    if tangent_count is None and hessian_normal is not None:
        normal_component = float(np.dot(normal, hessian_normal))
        hessian_total = (
            signed_distances * normal_component * low_total + tangential_hessian_total
        )
    return low_total, high_total, hessian_total


def _face_moments_appell_many(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
    low_exponent: float,
    high_exponent: float,
    hessian: np.ndarray | None,
    *,
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face moments reduced analytically to Appell and Gauss functions."""
    return _reduced_face_moments(
        face,
        normal,
        points,
        low_exponent,
        high_exponent,
        hessian,
        tangent_count=None,
        face_tolerance=face_tolerance,
        finite_part_scale=finite_part_scale,
    )


def _face_moments_many(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
    low_exponent: float,
    high_exponent: float,
    hessian: np.ndarray | None,
    *,
    tangent_count: int = 16,
    edge_evaluation: _EdgeEvaluation = "appell",
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized face moments for interior or exterior target points."""
    edge_evaluation = _validate_edge_evaluation(edge_evaluation)
    if edge_evaluation == "automatic":
        appell = _automatic_appell_mask(face, normal, points)
        if bool(np.all(appell)):
            return _face_moments_appell_many(
                face,
                normal,
                points,
                low_exponent,
                high_exponent,
                hessian,
                face_tolerance=face_tolerance,
                finite_part_scale=finite_part_scale,
            )
        if not bool(np.any(appell)):
            return _face_moments_many(
                face,
                normal,
                points,
                low_exponent,
                high_exponent,
                hessian,
                tangent_count=tangent_count,
                edge_evaluation="quadrature",
                face_tolerance=face_tolerance,
                finite_part_scale=finite_part_scale,
            )
        low_total = np.empty(points.shape[0], dtype=np.float64)
        high_total = np.empty(points.shape[0], dtype=np.float64)
        hessian_total = np.empty(points.shape[0], dtype=np.float64)
        selections: tuple[tuple[np.ndarray, _EdgeEvaluation], ...] = (
            (appell, "appell"),
            (~appell, "quadrature"),
        )
        for selected, method in selections:
            low, high, hessian_values = _face_moments_many(
                face,
                normal,
                points[selected],
                low_exponent,
                high_exponent,
                hessian,
                tangent_count=tangent_count,
                edge_evaluation=method,
                face_tolerance=face_tolerance,
                finite_part_scale=finite_part_scale,
            )
            low_total[selected] = low
            high_total[selected] = high
            hessian_total[selected] = hessian_values
        return low_total, high_total, hessian_total
    if edge_evaluation == "appell":
        return _face_moments_appell_many(
            face,
            normal,
            points,
            low_exponent,
            high_exponent,
            hessian,
            face_tolerance=face_tolerance,
            finite_part_scale=finite_part_scale,
        )
    return _reduced_face_moments(
        face,
        normal,
        points,
        low_exponent,
        high_exponent,
        hessian,
        tangent_count=tangent_count,
        face_tolerance=face_tolerance,
        finite_part_scale=finite_part_scale,
    )


def _tetrahedron_piece_action_many_unchecked(
    piece: SimplexPiece,
    points: np.ndarray,
    order: float,
    *,
    edge_evaluation: _EdgeEvaluation = "appell",
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> np.ndarray:
    geometry = piece.geometry
    if not isinstance(geometry, TetrahedronGeometry):
        raise TypeError("tetrahedron action requires TetrahedronGeometry")
    polynomial = piece.polynomial
    values_at_points = polynomial.constant + points @ polynomial.gradient
    if isinstance(polynomial, QuadraticPolynomial):
        values_at_points = values_at_points + 0.5 * np.einsum(
            "ij,jk,ik->i",
            points,
            polynomial.hessian,
            points,
        )
        gradients = polynomial.gradient[None, :] + points @ polynomial.hessian
        hessian = polynomial.hessian
    else:
        gradients = np.broadcast_to(polynomial.gradient, points.shape)
        hessian = None
    beta = 1.0 + 2.0 * order
    low_exponent = 0.5 * beta
    high_exponent = 0.5 * (3.0 + 2.0 * order)
    high_boundary = np.zeros(points.shape[0], dtype=np.float64)
    gradient_boundary = np.zeros(points.shape[0], dtype=np.float64)
    hessian_boundary = np.zeros(points.shape[0], dtype=np.float64)
    trace_boundary = np.zeros(points.shape[0], dtype=np.float64)
    for face, normal in zip(
        geometry.faces,
        geometry.face_normals,
        strict=True,
    ):
        signed_distances = (face[0] - points) @ normal
        signed_distances[np.abs(signed_distances) <= face_tolerance] = 0.0
        low, high, hessian_moment = _face_moments_many(
            face,
            normal,
            points,
            low_exponent,
            high_exponent,
            hessian,
            edge_evaluation=edge_evaluation,
            face_tolerance=face_tolerance,
            finite_part_scale=finite_part_scale,
        )
        high_boundary += signed_distances * high
        gradient_boundary += (gradients @ normal) * low
        trace_boundary += signed_distances * low
        hessian_boundary += hessian_moment

    result = values_at_points * high_boundary / (2.0 * order) + gradient_boundary / beta
    if hessian is not None:
        result += hessian_boundary / (2.0 * beta)
        result -= (
            float(np.trace(hessian)) * trace_boundary / (4.0 * beta * (1.0 - order))
        )
    return riesz_normalization(3, order) * result


def _tetrahedron_actions_many_unchecked(
    geometry: TetrahedronGeometry,
    polynomials: tuple[AffinePolynomial | QuadraticPolynomial, ...],
    points: np.ndarray,
    order: float,
    *,
    edge_evaluation: _EdgeEvaluation = "appell",
) -> np.ndarray:
    """Evaluate several polynomials on one tetrahedron, one row each.

    For affine polynomials the face moments depend on the tetrahedron and
    the targets only, and the action is linear in the polynomial, so they
    are computed once. A quadratic needs its own Hessian moments and is
    evaluated alone.
    """
    if any(isinstance(polynomial, QuadraticPolynomial) for polynomial in polynomials):
        return np.array(
            [
                _tetrahedron_piece_action_many_unchecked(
                    SimplexPiece(geometry, polynomial),
                    points,
                    order,
                    edge_evaluation=edge_evaluation,
                )
                for polynomial in polynomials
            ]
        )
    constants = np.array([polynomial.constant for polynomial in polynomials])
    gradients = np.array([polynomial.gradient for polynomial in polynomials])
    values_at_points = constants[:, None] + gradients @ points.T
    beta = 1.0 + 2.0 * order
    low_exponent = 0.5 * beta
    high_exponent = 0.5 * (3.0 + 2.0 * order)
    high_boundary = np.zeros(points.shape[0], dtype=np.float64)
    gradient_boundary = np.zeros((len(polynomials), points.shape[0]))
    for face, normal in zip(geometry.faces, geometry.face_normals, strict=True):
        signed_distances = (face[0] - points) @ normal
        low, high, _ = _face_moments_many(
            face,
            normal,
            points,
            low_exponent,
            high_exponent,
            None,
            edge_evaluation=edge_evaluation,
        )
        high_boundary += signed_distances * high
        gradient_boundary += (gradients @ normal)[:, None] * low[None, :]
    result = values_at_points * high_boundary[None, :] / (2.0 * order)
    result += gradient_boundary / beta
    return riesz_normalization(3, order) * result


def _tetrahedron_piece_action(
    piece: SimplexPiece,
    point: np.ndarray,
    order: float,
    *,
    edge_evaluation: _EdgeEvaluation = "appell",
) -> float:
    geometry = piece.geometry
    if not isinstance(geometry, TetrahedronGeometry):
        raise TypeError("tetrahedron action requires TetrahedronGeometry")
    classification = geometry.classify(point)
    on_support = classification in {"face", "edge", "vertex"}
    if on_support:
        _check_support_point((piece,), (classification,), point, order)

    return float(
        _tetrahedron_piece_action_many_unchecked(
            piece,
            point[None, :],
            order,
            edge_evaluation=edge_evaluation,
            face_tolerance=geometry.tolerance if on_support else 0.0,
            finite_part_scale=geometry.diameter**2 if on_support else None,
        )[0]
    )


def _support_angle_fraction(geometry: TetrahedronGeometry, point: np.ndarray) -> float:
    """Return the share of the full solid angle the tetrahedron fills at a point.

    The point lies on the boundary: on one face (half), on an edge (twice
    the dihedral angle over a full one), or at a vertex (the spherical
    excess of the three dihedral angles).
    """
    barycentric = geometry.barycentric_coordinates(point)
    # Face i lies opposite vertex i, where its barycentric coordinate vanishes.
    through = np.flatnonzero(
        np.abs(barycentric) <= geometry.tolerance / geometry.diameter
    )
    normals = geometry.face_normals[through]
    if normals.shape[0] <= 1:
        return 0.5
    dihedrals = [
        pi
        - atan2(
            float(np.linalg.norm(np.cross(normals[left], normals[right]))),
            float(np.dot(normals[left], normals[right])),
        )
        for left in range(normals.shape[0])
        for right in range(left + 1, normals.shape[0])
    ]
    if len(dihedrals) == 1:
        return 2.0 * dihedrals[0] / (4.0 * pi)
    return (sum(dihedrals) - pi) / (4.0 * pi)


def _support_cone_flux(
    geometry: TetrahedronGeometry,
    point: np.ndarray,
    gradient: np.ndarray,
) -> float:
    """Return the sum of ``angle * gradient . normal`` over the faces at a point.

    The faces are those whose plane holds the point up to the tolerance of
    the geometry, and the angle is the one the face subtends at the point:
    a full turn inside the face, half a turn on an edge, the corner angle at a
    vertex.
    """
    flux = 0.0
    for face, normal in zip(geometry.faces, geometry.face_normals, strict=True):
        height = float(np.dot(face[0] - point, normal))
        if abs(height) > geometry.tolerance:
            continue
        projection = (point + height * normal)[None, :]
        edges = _edge_geometry(face, normal, projection, geometry.tolerance)
        angle = float(_projected_turns(edges)[0])
        flux += abs(angle) * float(np.dot(gradient, normal))
    return flux


def tetrahedron_action(
    geometry: TetrahedronGeometry,
    polynomial: AffinePolynomial | QuadraticPolynomial,
    point: object,
    order: float,
) -> float:
    """Fractional Laplacian of one zero-extended tetrahedron polynomial."""
    order = _validate_order(order)
    x = np.asarray(point, dtype=np.float64)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise ValueError("point must be a finite vector of length 3")
    if polynomial.gradient.shape != (3,):
        raise ValueError("tetrahedron polynomial must be three-dimensional")
    return _tetrahedron_piece_action(
        SimplexPiece(geometry, polynomial),
        x,
        order,
    )


def tetrahedron_action_many(
    geometry: TetrahedronGeometry,
    polynomial: AffinePolynomial | QuadraticPolynomial,
    points: object,
    order: float,
) -> np.ndarray:
    """Evaluate a tetrahedron-supported polynomial over target points."""
    targets = np.asarray(points, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 3 or not np.all(np.isfinite(targets)):
        raise ValueError("points must be a finite array with shape (num_points, 3)")
    if polynomial.gradient.shape != (3,):
        raise ValueError("tetrahedron polynomial must be three-dimensional")
    for point in targets:
        classification = geometry.classify(point)
        if classification in {"face", "edge", "vertex"}:
            return np.fromiter(
                (
                    tetrahedron_action(
                        geometry,
                        polynomial,
                        item,
                        order,
                    )
                    for item in targets
                ),
                dtype=np.float64,
                count=targets.shape[0],
            )
    return _tetrahedron_piece_action_many_unchecked(
        SimplexPiece(geometry, polynomial),
        targets,
        _validate_order(order),
    )
