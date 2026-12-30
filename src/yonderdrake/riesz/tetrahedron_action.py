"""Boundary-reduced action for tetrahedron-supported polynomials.

For a target ``z`` away from the boundary and the homogeneous Taylor terms
``Q_m`` of the polynomial at ``z``, the action is a sum over the faces. On a
face with outward normal ``n`` and signed distance ``h``, the tangential
part of each ``Q_m(h n + u)`` splits into a multiple of ``|u|^j`` and a rest
with zero mean on circles. The radial parts need the face moments
``I_e = int_F (h^2 + |u|^2)^(-e) dA``, ``e = 3/2 + s - i``; the rest is the
divergence of a field whose flux through an edge is a polynomial in the edge
parameter against ``(H^2 + L^2 tau^2)^(-1/2 - s)``. None of these integrals
depends on the polynomial, so all polynomials on one tetrahedron share them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import atan2, comb, pi
from typing import Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import hyp2f1, spence

from yonderdrake.riesz._appell_f1 import appell_f1_a_plus_one
from yonderdrake.riesz.geometry import TetrahedronGeometry
from yonderdrake.riesz.polynomial import (
    SimplexPolynomial,
    exponent_index,
    frame_substitutions,
    taylor_terms,
)
from yonderdrake.riesz.triangle_action import (
    SimplexPiece,
    _check_support_point,
    _far_action_many,
    _line_power_integral_many,
    _uses_quadrature,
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
    total: float | np.ndarray | None = None,
) -> np.ndarray:
    """Return ``((b + q)**delta - b**delta) / (2 delta)`` without cancellation.

    ``q`` carries the accuracy while it is small against ``b``. Where
    ``b + q`` is small against ``b`` the quotient ``q / b`` rounds towards
    ``-1`` and loses it; a caller that can reach such values passes ``b + q``,
    computed without that cancellation, as ``total``.
    """
    delta = 1.0 - exponent
    base = np.asarray(squared_base, dtype=np.float64)
    ratio = np.asarray(increment, dtype=np.float64) / base
    if total is None:
        logarithm = np.log1p(ratio)
    else:
        cancelling = ratio < -0.5
        logarithm = np.log1p(np.where(cancelling, 0.0, ratio))
        logarithm = np.where(
            cancelling, np.log(np.where(cancelling, total / base, 1.0)), logarithm
        )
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


def _dilogarithm(values: np.ndarray) -> np.ndarray:
    """Return ``Li_2`` on the closed unit disc.

    ``scipy.special.spence(z)`` is ``Li_2(1 - z)``. For complex arguments
    its series divides by ``w^2 + 4 w + 1``, ``w = 1 - z``, and loses digits
    around the zero ``w = sqrt(3) - 2``. There the duplication formula
    ``Li_2(w) = Li_2(w^2) / 2 - Li_2(-w)`` leads to arguments away from it.
    """
    result = np.asarray(spence(1.0 - values))
    unstable = np.abs(values * values + 4.0 * values + 1.0) < 0.5
    if bool(np.any(unstable)):
        near = values[unstable]
        result[unstable] = 0.5 * spence(1.0 - near * near) - spence(1.0 + near)
    return result


def _edge_moments_many(
    lower: np.ndarray,
    upper: np.ndarray,
    squared_distance_to_line: np.ndarray,
    squared_face_distance: np.ndarray,
    signed_jacobians: np.ndarray,
    angles: np.ndarray,
    edge_length: float,
    order: float,
    low_shift: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the contributions of one edge to the two first face moments.

    For each of ``e = 1/2 + s`` and ``e = 3/2 + s`` the contribution is
    ``J * integral g(|u(t)|^2) dt`` with the signed Jacobian ``J`` and
    ``g(r^2) = ((h^2 + r^2)^delta - S^(2 delta)) / (2 delta r^2)``,
    ``delta = 1 - e``. The face moment is the sum of the three contributions
    minus the reference constant times the angle that the face subtends at
    the projected target (:func:`_projected_turns`). The singular constant
    ``h^(2 delta)`` of the radial primitive never enters an edge term. Only
    ``e = 1/2 + s`` has a reference ``S``, given by ``low_shift``.

    With ``sigma = H^2 + L^2 tau^2`` and ``rho^2 = d^2 + L^2 tau^2``, the
    primitives are

    .. math::
        K_0 = \int \sigma^{-1/2-s} \rho^{-2} \, d\tau, \qquad
        K_1 = \int \sigma^{1/2-s} \rho^{-2} \, d\tau = h^2 K_0 + M_0, \qquad
        M_0 = \int \sigma^{-1/2-s} \, d\tau,

    so each edge endpoint needs one Appell function, for ``K_0``, and one
    Gauss function, for ``M_0``. At ``s = 1/2`` the lower moment is

    .. math::
        \tfrac12 \int \log(\sigma / S^2) \rho^{-2} \, d\tau
        = \frac{1}{2 L d} \Bigl[ 2 \theta \log\frac{H + d}{S}
        + \operatorname{Im}\bigl\{ \operatorname{Li}_2(-e^{2 i \theta})
        - \operatorname{Li}_2(-\eta e^{2 i \theta}) \bigr\} \Bigr],

    with ``theta = arctan(L tau / d)`` and ``eta = (H - d) / (H + d)``.
    """
    low_exponent = 0.5 + order
    high_exponent = 1.5 + order
    low_delta = 1.0 - low_exponent
    high_delta = 1.0 - high_exponent
    low = np.zeros(lower.shape, dtype=np.float64)
    high = np.zeros(lower.shape, dtype=np.float64)
    active = signed_jacobians != 0.0
    closed = active & (squared_distance_to_line > 1.0e-14 * edge_length**2)
    low_closed = closed.copy()
    high_closed = closed.copy()
    tiny = np.finfo(np.float64).tiny
    if bool(np.any(closed)):
        indices = np.flatnonzero(closed)
        count = indices.size
        d2 = squared_distance_to_line[closed]
        h2 = squared_face_distance[closed]
        endpoint_d2 = np.tile(d2, 2)
        endpoint_base = np.tile(h2 + d2, 2)
        tau = np.concatenate((upper[closed], lower[closed]))
        tau_squared_edge = (edge_length * tau) ** 2
        appell = (
            tau
            * endpoint_base**high_delta
            * np.asarray(
                appell_f1_a_plus_one(
                    0.5,
                    1.0,
                    high_exponent - 1.0,
                    -tau_squared_edge / endpoint_d2,
                    -tau_squared_edge / endpoint_base,
                )
            )
            / endpoint_d2
        )

        def settle(
            values: np.ndarray,
            scale: np.ndarray,
            mask: np.ndarray,
            result: np.ndarray,
        ) -> None:
            # Cancellation between the endpoint values, or between the
            # parts of a primitive, sends the target to the adaptive rule.
            stable = np.isfinite(values) & (
                np.abs(values) > 1.0e-3 * np.maximum(scale, tiny)
            )
            result[indices[stable]] = values[stable]
            mask[indices[~stable]] = False

        numerator = appell[:count] - appell[count:]
        settle(
            signed_jacobians[closed] * numerator / (2.0 * high_delta),
            np.abs(signed_jacobians[closed])
            * (np.abs(appell[:count]) + np.abs(appell[count:]))
            / abs(2.0 * high_delta),
            high_closed,
            high,
        )
        if low_delta == 0.0:
            assert low_shift is not None
            distance = np.sqrt(d2)
            base = np.sqrt(h2 + d2)
            ratio = np.tile((base - distance) / (base + distance), 2)
            rotation = np.exp(2j * np.arctan(edge_length * tau / np.tile(distance, 2)))
            dilogarithms = (
                _dilogarithm(-rotation) - _dilogarithm(-ratio * rotation)
            ).imag
            logarithm = angles[closed] * np.log(
                (base + distance) / np.sqrt(low_shift[closed])
            )
            oscillation = (
                0.5
                * np.sign(signed_jacobians[closed])
                * (dilogarithms[:count] - dilogarithms[count:])
            )
            settle(
                logarithm + oscillation,
                np.abs(logarithm)
                + 0.5 * (np.abs(dilogarithms[:count]) + np.abs(dilogarithms[count:])),
                low_closed,
                low,
            )
        elif abs(low_delta) > 1.0e-5:
            gauss = (
                tau
                * endpoint_base**high_delta
                * hyp2f1(0.5, low_exponent, 1.5, -tau_squared_edge / endpoint_base)
            )
            first = np.tile(h2, 2) * appell + gauss
            if low_shift is None:
                second = np.zeros_like(first)
            else:
                second = (
                    tau
                    * np.tile(low_shift[closed], 2) ** low_delta
                    * hyp2f1(0.5, 1.0, 1.5, -tau_squared_edge / endpoint_d2)
                    / endpoint_d2
                )
            numerator = (first[:count] - first[count:]) - (
                second[:count] - second[count:]
            )
            settle(
                signed_jacobians[closed] * numerator / (2.0 * low_delta),
                np.abs(signed_jacobians[closed])
                * (
                    np.abs(first[:count])
                    + np.abs(first[count:])
                    + np.abs(second[:count])
                    + np.abs(second[count:])
                )
                / abs(2.0 * low_delta),
                low_closed,
                low,
            )
        else:
            low_closed[:] = False

    for result, mask, exponent, shifts in (
        (low, low_closed, low_exponent, low_shift),
        (high, high_closed, high_exponent, None),
    ):
        for index in np.flatnonzero(active & ~mask):
            d2 = float(squared_distance_to_line[index])
            h2 = float(squared_face_distance[index])
            shift = None if shifts is None else float(shifts[index])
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
    return low, high


# The recurrence for the line moments loses digits like (H / (L tau))^2 for
# small L tau / H; below this ratio a Gauss-Legendre rule is used, which
# converges there because the integrand is analytic within H / L of the edge.
_LINE_RECURRENCE_RATIO = 1.0
_LINE_RULE_COUNT = 24
# Largest order for which M_1 is taken from M_0 (see _edge_power_integrals).
_POWER_RECURRENCE_ORDER = 0.75


def _edge_line_moments(
    lower: np.ndarray,
    upper: np.ndarray,
    squared_base: np.ndarray,
    edge_length: float,
    order: float,
    count: int,
) -> np.ndarray:
    r"""Return ``N_k = int tau^k (H^2 + L^2 tau^2)^(-1/2-s) d tau``, ``k < count``.

    ``H^2`` is ``squared_base`` and the integral runs over
    ``[lower, upper]``. ``N_0`` is a Gauss function, ``N_1`` is elementary,
    and for ``k >= 2``

    .. math::
        L^2 (k - 2s) N_k = [\tau^{k-1} \sigma^{1/2-s}] - (k - 1) H^2 N_{k-2},
        \qquad \sigma = H^2 + L^2 \tau^2 .
    """
    result = np.empty((count, lower.size), dtype=np.float64)
    if count == 0 or lower.size == 0:
        return result
    base = np.sqrt(squared_base)
    result[0] = (
        _line_power_integral_many(
            edge_length * lower,
            edge_length * upper,
            base,
            0.5 + order,
            tolerance=0.0,
        )
        / edge_length
    )
    if count == 1:
        return result
    lower_sigma = squared_base + (edge_length * lower) ** 2
    upper_sigma = squared_base + (edge_length * upper) ** 2
    # The difference of the two values of sigma, free of the common H^2. An
    # end of the edge next to the target makes its sigma far smaller than the
    # other one; the logarithm of their ratio is then taken directly.
    increment = edge_length**2 * (upper - lower) * (upper + lower)
    result[1] = (
        _relative_power(lower_sigma, increment, 0.5 + order, total=upper_sigma)
        / edge_length**2
    )
    if count == 2:
        return result
    smooth = edge_length * np.maximum(np.abs(lower), np.abs(upper)) <= (
        _LINE_RECURRENCE_RATIO * base
    )
    if bool(np.any(smooth)):
        nodes, weights = _unit_legendre(_LINE_RULE_COUNT)
        tau = lower[smooth, None] + (upper[smooth] - lower[smooth])[:, None] * nodes
        kernel = (
            (squared_base[smooth, None] + (edge_length * tau) ** 2) ** (-0.5 - order)
            * weights
            * (upper[smooth] - lower[smooth])[:, None]
        )
        for moment in range(2, count):
            result[moment, smooth] = np.sum(tau**moment * kernel, axis=1)
    rough = ~smooth
    if bool(np.any(rough)):
        lower_power = lower_sigma[rough] ** (0.5 - order)
        upper_power = upper_sigma[rough] ** (0.5 - order)
        for moment in range(2, count):
            boundary = (
                upper[rough] ** (moment - 1) * upper_power
                - lower[rough] ** (moment - 1) * lower_power
            )
            result[moment, rough] = (
                boundary
                - (moment - 1) * squared_base[rough] * result[moment - 2, rough]
            ) / (edge_length**2 * (moment - 2.0 * order))
    return result


def _edge_power_integrals(
    lower: np.ndarray,
    upper: np.ndarray,
    squared_base: np.ndarray,
    edge_length: float,
    order: float,
    count: int,
) -> np.ndarray:
    r"""Return ``M_i = int (H^2 + L^2 tau^2)^(i-1/2-s) d tau``, ``1 <= i <= count``.

    .. math::
        (2i + 2 - 2s) M_{i+1} = [\tau \sigma^{i+1/2-s}] + (2i + 1 - 2s) H^2 M_i,
        \qquad \sigma = H^2 + L^2 \tau^2 .

    Both terms are positive for ``i >= 1``. For ``i = 0`` they are up to
    ``s = 1/2``, and above it their cancellation grows like
    ``1 / (2 - 2s)``; for larger orders ``M_1`` is taken from its own Gauss
    function, which in turn fails for ``s`` just below 1/2.
    """
    result = np.empty((count, lower.size), dtype=np.float64)
    if count == 0 or lower.size == 0:
        return result
    lower_sigma = squared_base + (edge_length * lower) ** 2
    upper_sigma = squared_base + (edge_length * upper) ** 2
    if order <= _POWER_RECURRENCE_ORDER:
        previous = (
            _line_power_integral_many(
                edge_length * lower,
                edge_length * upper,
                np.sqrt(squared_base),
                0.5 + order,
                tolerance=0.0,
            )
            / edge_length
        )
        first = 0
    else:
        power = 0.5 - order

        def primitive(tau: np.ndarray) -> np.ndarray:
            return (
                tau
                * squared_base**power
                * hyp2f1(0.5, -power, 1.5, -((edge_length * tau) ** 2) / squared_base)
            )

        previous = primitive(upper) - primitive(lower)
        result[0] = previous
        first = 1
    for index in range(first, count):
        exponent = index + 0.5 - order
        boundary = upper * upper_sigma**exponent - lower * lower_sigma**exponent
        previous = (
            boundary + (2.0 * index + 1.0 - 2.0 * order) * squared_base * previous
        ) / (2.0 * index + 2.0 - 2.0 * order)
        result[index] = previous
    return result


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
    *,
    vertex_offsets: np.ndarray | None = None,
) -> list[dict[str, np.ndarray | float]]:
    """Per-edge data of the projected targets, shared by both edge rules.

    A target within ``tolerance`` of the line of an edge is taken on that
    line, and one on the line within ``tolerance`` of an end of the edge at
    that end, as the face distance is for a target on the support.

    ``vertex_offsets[k]`` holds the face vertex ``k`` minus the projected
    targets, for a caller that has them more accurately than the difference
    of the rounded ``projections``. Every quantity of an edge is taken from
    its end nearer to the target, so that a target next to a vertex keeps the
    relative accuracy of its small offset from that vertex.
    """
    if vertex_offsets is None:
        vertex_offsets = face[:, None, :] - projections[None, :, :]
    edges: list[dict[str, np.ndarray | float]] = []
    for index, (left, right) in enumerate(
        zip(face, np.roll(face, -1, axis=0), strict=True)
    ):
        edge = right - left
        edge_length = float(np.linalg.norm(edge))
        left_relative = vertex_offsets[index]
        right_relative = vertex_offsets[(index + 1) % len(face)]
        lower = (left_relative @ edge) / edge_length**2
        upper = (right_relative @ edge) / edge_length**2
        nearer_left = -lower <= upper
        edge_parameter = np.where(nearer_left, -lower, 1.0 - upper)
        signed_jacobians = np.einsum(
            "ij,j->i",
            np.cross(
                np.where(nearer_left[:, None], left_relative, right_relative),
                edge[None, :],
            ),
            normal,
        )
        if tolerance > 0.0:
            on_line = np.abs(signed_jacobians) <= tolerance * edge_length
            signed_jacobians[on_line] = 0.0
            at_left = on_line & (np.abs(lower) * edge_length <= tolerance)
            at_right = on_line & (np.abs(upper) * edge_length <= tolerance)
            lower[at_left] = 0.0
            upper[at_left] = 1.0
            edge_parameter[at_left] = 0.0
            lower[at_right] = -1.0
            upper[at_right] = 0.0
            edge_parameter[at_right] = 1.0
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
                "lower": lower,
                "upper": upper,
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


@dataclass(frozen=True)
class _FaceIntegrals:
    """Integrals over one face that do not depend on the polynomial.

    ``moments[i]`` is ``I_e`` with ``e = 3/2 + s - i``. ``lines[edge, k]`` is
    ``N_k`` on that edge, and ``offsets[edge]`` is the signed distance from
    the projected target to the line of the edge, over the edge length.
    All have one entry per target as their last axis.
    """

    signed_distances: np.ndarray
    moments: np.ndarray
    lines: np.ndarray
    offsets: np.ndarray


def _reduced_face_integrals(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
    order: float,
    *,
    moment_count: int = 2,
    line_count: int = 0,
    tangent_count: int | None,
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> _FaceIntegrals:
    r"""Face moments and line moments, reduced to the edges of the face.

    ``tangent_count`` selects Gauss-Legendre quadrature along the edges;
    ``None`` selects the closed Appell and Gauss primitives.

    The first radial moment ``(1/r^2) int_0^r rho (h^2 + rho^2)^(-e) d rho``
    contains the constant ``-h^(2 delta) / (2 delta r^2)``, ``delta = 1 - e``.
    Over the three edges that constant integrates to ``h^(2 delta)`` times
    the angle that the face subtends at the projected target: zero outside
    the face and one turn inside it. Near the plane of the face
    (``h -> 0``) the constant is far larger than the moment, so it is taken
    out of every edge term and added once with the exact angle. This is done
    for ``e = 3/2 + s`` and ``e = 1/2 + s``. The moments with smaller ``e``
    follow from

    .. math::
        (2i - 1 - 2s) I_{3/2+s-i} = (2i - 3 - 2s) h^2 I_{5/2+s-i}
        + \sum_{E} J_E \int_E (H^2 + L^2 \tau^2)^{i-3/2-s} \, d\tau,
        \qquad i \ge 2,

    with ``J_E`` the signed Jacobian of the edge.

    In the plane of the face (``h = 0``) every moment but ``I_{1/2+s}`` is
    returned as zero, and so are the line moments: the action multiplies
    them by ``h``. A target on the face itself then has the exact
    ``I_{1/2+s}`` when it is finite, ``s < 1/2``. For ``s >= 1/2`` it
    diverges like ``h^(1-2s)`` (``log h`` at ``s = 1/2``) times the angle;
    with ``finite_part_scale`` set, such a target gets the finite part
    instead, with ``h^2`` replaced by ``finite_part_scale`` in that term. The
    divergent parts of the faces through a support point cancel in the action
    exactly when its pointwise value is finite, and a common scale makes the
    finite parts cancel with them.
    """
    low_exponent = 0.5 + order
    high_exponent = 1.5 + order
    # The face distance from the vertex nearest to the target, and the
    # vertices relative to the projected target without passing through its
    # rounded position: next to a vertex both keep the relative accuracy of
    # the small offset of the target from that vertex.
    vertex_offsets = face[:, None, :] - points[None, :, :]
    nearest = np.argmin(
        np.einsum("kij,kij->ki", vertex_offsets, vertex_offsets), axis=0
    )
    signed_distances = (
        np.take_along_axis(vertex_offsets, nearest[None, :, None], axis=0)[0] @ normal
    )
    # A target on the support up to the tolerance of its classification is
    # evaluated in the plane of the face, where the action takes its limit.
    signed_distances[np.abs(signed_distances) <= face_tolerance] = 0.0
    coplanar = signed_distances == 0.0
    off_plane = ~coplanar
    offset_to_plane = signed_distances[:, None] * normal[None, :]
    projections = points + offset_to_plane
    edges = _edge_geometry(
        face,
        normal,
        projections,
        face_tolerance,
        vertex_offsets=vertex_offsets - offset_to_plane[None, :, :],
    )
    turns = _projected_turns(edges)

    squared_face_distances = signed_distances**2
    face_scale = max(float(edge["edge_length"]) ** 2 for edge in edges)
    low_shift = _radial_shift(squared_face_distances, face_scale, low_exponent)
    high_shift = _radial_shift(squared_face_distances, face_scale, high_exponent)
    low_total = np.zeros(points.shape[0], dtype=np.float64)
    high_total = np.zeros(points.shape[0], dtype=np.float64)
    power_count = max(moment_count - 2, 0)
    power_totals = np.zeros((power_count, points.shape[0]), dtype=np.float64)
    lines = np.zeros((len(edges), line_count, points.shape[0]), dtype=np.float64)
    offsets = np.empty((len(edges), points.shape[0]), dtype=np.float64)
    needs_lines = bool(line_count or power_count) and bool(np.any(off_plane))

    for edge_index, edge in enumerate(edges):
        edge_length = float(edge["edge_length"])
        lower = np.asarray(edge["lower"])
        upper = np.asarray(edge["upper"])
        squared_distance_to_line = np.asarray(edge["squared_distance_to_line"])
        signed_jacobians = np.asarray(edge["signed_jacobians"])
        angles = np.asarray(edge["angles"])
        offsets[edge_index] = signed_jacobians / edge_length**2
        squared_base = squared_face_distances + squared_distance_to_line
        if tangent_count is None:
            edge_low, edge_high = _edge_moments_many(
                lower,
                upper,
                squared_distance_to_line,
                squared_face_distances,
                signed_jacobians,
                angles,
                edge_length,
                order,
                low_shift,
            )
            low_total += edge_low
            high_total += edge_high
            if needs_lines:
                lines[edge_index][:, off_plane] = _edge_line_moments(
                    lower[off_plane],
                    upper[off_plane],
                    squared_base[off_plane],
                    edge_length,
                    order,
                    line_count,
                )
                power_totals[:, off_plane] += signed_jacobians[
                    off_plane
                ] * _edge_power_integrals(
                    lower[off_plane],
                    upper[off_plane],
                    squared_base[off_plane],
                    edge_length,
                    order,
                    power_count,
                )
            continue

        nodes, weights = _unit_legendre(tangent_count)
        offsets_to_foot = nodes[None, :] - np.asarray(edge["edge_parameter"])[:, None]
        if needs_lines:
            line_sigma = (
                squared_base[off_plane, None]
                + (edge_length * offsets_to_foot[off_plane]) ** 2
            )
            kernel = line_sigma ** (-0.5 - order) * weights
            for moment in range(line_count):
                lines[edge_index, moment, off_plane] = np.sum(
                    offsets_to_foot[off_plane] ** moment * kernel, axis=1
                )
            for index in range(power_count):
                power_totals[index, off_plane] += signed_jacobians[off_plane] * (
                    line_sigma ** (index + 0.5 - order) @ weights
                )
        active = signed_jacobians != 0.0
        if not bool(np.any(active)):
            continue
        increments = (edge_length * offsets_to_foot[active]) ** 2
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
    high_total[coplanar] = 0.0

    moments = np.zeros((max(moment_count, 2), points.shape[0]), dtype=np.float64)
    moments[0] = high_total
    moments[1] = low_total
    for index in range(2, moment_count):
        moments[index, off_plane] = (
            (2.0 * index - 3.0 - 2.0 * order)
            * squared_face_distances[off_plane]
            * moments[index - 1, off_plane]
            + power_totals[index - 2, off_plane]
        ) / (2.0 * index - 1.0 - 2.0 * order)
    return _FaceIntegrals(signed_distances, moments, lines, offsets)


def _face_integrals_many(
    face: np.ndarray,
    normal: np.ndarray,
    points: np.ndarray,
    order: float,
    *,
    moment_count: int = 2,
    line_count: int = 0,
    tangent_count: int = 16,
    edge_evaluation: _EdgeEvaluation = "appell",
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> _FaceIntegrals:
    """Vectorized face integrals for interior or exterior target points."""
    edge_evaluation = _validate_edge_evaluation(edge_evaluation)

    def reduced(selected: np.ndarray | slice, count: int | None) -> _FaceIntegrals:
        return _reduced_face_integrals(
            face,
            normal,
            points[selected],
            order,
            moment_count=moment_count,
            line_count=line_count,
            tangent_count=count,
            face_tolerance=face_tolerance,
            finite_part_scale=finite_part_scale,
        )

    if edge_evaluation == "appell":
        return reduced(slice(None), None)
    if edge_evaluation == "quadrature":
        return reduced(slice(None), tangent_count)
    appell = _automatic_appell_mask(face, normal, points)
    if bool(np.all(appell)):
        return reduced(slice(None), None)
    if not bool(np.any(appell)):
        return reduced(slice(None), tangent_count)
    near = reduced(appell, None)
    far = reduced(~appell, tangent_count)
    merged = []
    for near_values, far_values in (
        (near.signed_distances, far.signed_distances),
        (near.moments, far.moments),
        (near.lines, far.lines),
        (near.offsets, far.offsets),
    ):
        values = np.empty((*near_values.shape[:-1], points.shape[0]), dtype=np.float64)
        values[..., appell] = near_values
        values[..., ~appell] = far_values
        merged.append(values)
    return _FaceIntegrals(*merged)


@cache
def _complex_conversion(degree: int) -> np.ndarray:
    """Matrix from the monomials ``x^a y^(j-a)`` to ``w^r conj(w)^(j-r)``.

    ``w = x + i y``. Row ``r`` and column ``a`` hold the coefficient of
    ``w^r conj(w)^(j-r)`` in ``x^a y^(j-a)``, with ``j = degree``.
    """
    matrix = np.zeros((degree + 1, degree + 1), dtype=np.complex128)
    for first in range(degree + 1):
        second = degree - first
        scale = 0.5**first * (0.5 / 1j) ** second
        for from_first in range(first + 1):
            for from_second in range(second + 1):
                matrix[from_first + from_second, first] += (
                    scale
                    * comb(first, from_first)
                    * comb(second, from_second)
                    * (-1.0) ** (second - from_second)
                )
    matrix.setflags(write=False)
    return matrix


@cache
def _edge_expansion(degree: int) -> np.ndarray:
    """Coefficients of ``(tau - i beta)^r (tau + i beta)^(j-r)``.

    Entry ``[r, k]`` multiplies ``tau^k beta^(j-k)``, with ``j = degree``.
    """
    matrix = np.zeros((degree + 1, degree + 1), dtype=np.complex128)
    for positive in range(degree + 1):
        negative = degree - positive
        for from_positive in range(positive + 1):
            for from_negative in range(negative + 1):
                matrix[positive, from_positive + from_negative] += (
                    comb(positive, from_positive)
                    * comb(negative, from_negative)
                    * (-1j) ** (positive - from_positive)
                    * 1j ** (negative - from_negative)
                )
    matrix.setflags(write=False)
    return matrix


def _face_frame(face: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Orthonormal frame of a face: two tangents and the normal, as columns."""
    first = face[1] - face[0]
    first = first / np.linalg.norm(first)
    return np.column_stack((first, np.cross(normal, first), normal))


def _weighted_tangential_parts(
    taylor: list[np.ndarray],
    frame: np.ndarray,
    signed_distances: np.ndarray,
    order: float,
) -> list[np.ndarray]:
    r"""Tangential parts of the Taylor terms of degree two and higher.

    Entry ``j`` holds the coefficients of
    ``sum_{m >= 2} q_{m,j}(u) / (m - 2s)`` in the monomials ``x^a y^(j-a)``
    of the tangential coordinates of the frame, where ``q_{m,j}`` is the
    part of ``Q_m(h n + u)`` of degree ``j`` in ``u``.
    """
    degree = len(taylor) - 1
    substitutions = frame_substitutions(frame, degree)
    rotated = {
        total: taylor[total] @ substitutions[total].T for total in range(2, degree + 1)
    }
    parts = []
    for tangential in range(degree + 1):
        shape = (*np.broadcast_shapes(taylor[0].shape[:2], (1, signed_distances.size)),)
        part = np.zeros((*shape, tangential + 1), dtype=np.float64)
        for normal_power in range(max(0, 2 - tangential), degree - tangential + 1):
            total = tangential + normal_power
            index = exponent_index(3, total)
            columns = [
                index[(first, tangential - first, normal_power)]
                for first in range(tangential + 1)
            ]
            weight = signed_distances**normal_power / (total - 2.0 * order)
            part += rotated[total][:, :, columns] * weight[None, :, None]
        parts.append(part)
    return parts


def _tetrahedron_actions_many_unchecked(
    geometry: TetrahedronGeometry,
    polynomials: tuple[SimplexPolynomial, ...],
    points: np.ndarray,
    order: float,
    *,
    edge_evaluation: _EdgeEvaluation = "appell",
    face_tolerance: float = 0.0,
    finite_part_scale: float | None = None,
) -> np.ndarray:
    r"""Evaluate several polynomials on one tetrahedron, one row each.

    With ``Q_m`` the Taylor terms at the target and ``I_e``, ``N_k`` the
    integrals of :class:`_FaceIntegrals`,

    .. math::
        (-\Delta)^s (P 1_T) = C_{3,s} \sum_F \Bigl\{
        \frac{P h I_{3/2+s}}{2s} + \frac{(n \cdot \nabla P) I_{1/2+s}}{1+2s}
        - h \Bigl[ \sum_{j\ \mathrm{even}} c_j R_j
        - \frac{1}{1+2s} \sum_{E} \sum_{k \ge 1} k \varphi_k N_{k-1} \Bigr]
        \Bigr\}.

    Here ``c_j`` is the mean over the unit circle of the tangential part of
    degree ``j`` of ``sum_{m >= 2} Q_m(h n + u) / (m - 2s)``,
    ``R_j = int_F |u|^j (h^2 + |u|^2)^(-3/2-s) dA`` is a combination of the
    ``I_e``, and ``varphi_k`` are the coefficients in the edge parameter of
    the angular potential of the rest. The terms of degree zero and one are
    regular at ``s = 1/2``. The integrals depend on the tetrahedron and the
    targets only, so they are computed once for all polynomials.
    """
    degree = max(polynomial.degree for polynomial in polynomials)
    taylor = taylor_terms(polynomials, points)
    values_at_points = taylor[0][:, :, 0]
    gradients = taylor[1] if degree >= 1 else None
    beta = 1.0 + 2.0 * order
    moment_count = max(degree // 2 + 1, 2)
    line_count = degree if degree >= 2 else 0
    result = np.zeros((len(polynomials), points.shape[0]), dtype=np.float64)
    high_boundary = np.zeros(points.shape[0], dtype=np.float64)
    for face, normal in zip(geometry.faces, geometry.face_normals, strict=True):
        integrals = _face_integrals_many(
            face,
            normal,
            points,
            order,
            moment_count=moment_count,
            line_count=line_count,
            edge_evaluation=edge_evaluation,
            face_tolerance=face_tolerance,
            finite_part_scale=finite_part_scale,
        )
        signed_distances = integrals.signed_distances
        high_boundary += signed_distances * integrals.moments[0]
        if gradients is not None:
            result += (gradients @ normal) * integrals.moments[1][None, :] / beta
        if degree < 2:
            continue
        off_plane = signed_distances != 0.0
        if not bool(np.any(off_plane)):
            continue
        frame = _face_frame(face, normal)
        parts = _weighted_tangential_parts(taylor, frame, signed_distances, order)
        squared_distances = signed_distances**2
        higher = np.zeros_like(result)
        for tangential in range(0, degree + 1, 2):
            half = tangential // 2
            mean = (parts[tangential] @ _complex_conversion(tangential)[half]).real
            radial = np.zeros(points.shape[0], dtype=np.float64)
            # In the plane of the face these terms vanish with h, whatever
            # the moments are there.
            radial[off_plane] = sum(
                comb(half, index)
                * (-squared_distances[off_plane]) ** (half - index)
                * integrals.moments[index, off_plane]
                for index in range(half + 1)
            )
            higher += mean * radial[None, :]
        angular = np.zeros_like(result)
        for edge_index, (left, right) in enumerate(
            zip(face, np.roll(face, -1, axis=0), strict=True)
        ):
            edge = (right - left) @ frame[:, :2]
            edge_length = float(np.hypot(edge[0], edge[1]))
            direction = complex(edge[0], edge[1]) / edge_length
            offset = integrals.offsets[edge_index]
            for tangential in range(1, degree + 1):
                upper = range(tangential // 2 + 1, tangential + 1)
                conversion = _complex_conversion(tangential)
                expansion = _edge_expansion(tangential)
                for power in range(1, tangential + 1):
                    # Coefficient of tau^power in the angular potential along
                    # the edge, as a real functional of the tangential part.
                    functional = 2.0 * sum(
                        conversion[positive]
                        * edge_length**tangential
                        * direction ** (2 * positive - tangential)
                        * expansion[positive, power]
                        / (1j * (2 * positive - tangential))
                        for positive in upper
                    )
                    angular += (
                        power
                        * (parts[tangential] @ functional.real)
                        * (
                            offset ** (tangential - power)
                            * integrals.lines[edge_index, power - 1]
                        )[None, :]
                    )
        result -= signed_distances[None, :] * (higher - angular / beta)
    result += values_at_points * high_boundary[None, :] / (2.0 * order)
    return riesz_normalization(3, order) * result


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
    return _tetrahedron_actions_many_unchecked(
        geometry,
        (piece.polynomial,),
        points,
        order,
        edge_evaluation=edge_evaluation,
        face_tolerance=face_tolerance,
        finite_part_scale=finite_part_scale,
    )[0]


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
    if _uses_quadrature(geometry, point, classification):
        return float(_far_action_many(piece, point[None, :], order)[0])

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
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
) -> float:
    """Fractional Laplacian of a polynomial on a tetrahedron at one point.

    Boundary formulas give the action near the tetrahedron, and Gauss quadrature
    over the tetrahedron beyond 0.4 diameters from it.

    Parameters
    ----------
    geometry : TetrahedronGeometry
        The tetrahedron.
    polynomial : MonomialPolynomial, AffinePolynomial or QuadraticPolynomial
        The polynomial, of any degree, in the physical coordinates. It is
        extended by zero outside the tetrahedron.
    point : array_like
        The target, three coordinates.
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
    order = _validate_order(order)
    x = np.asarray(point, dtype=np.float64)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise ValueError("point must be a finite vector of length 3")
    if polynomial.dimension != 3:
        raise ValueError("tetrahedron polynomial must be three-dimensional")
    return _tetrahedron_piece_action(
        SimplexPiece(geometry, polynomial),
        x,
        order,
    )


def tetrahedron_action_many(
    geometry: TetrahedronGeometry,
    polynomial: SimplexPolynomial,
    points: object,
    order: float,
) -> np.ndarray:
    """Fractional Laplacian of a polynomial on a tetrahedron at many points.

    Boundary formulas give the action near the tetrahedron, and Gauss quadrature
    over the tetrahedron beyond 0.4 diameters from it.

    Parameters
    ----------
    geometry : TetrahedronGeometry
        The tetrahedron.
    polynomial : MonomialPolynomial, AffinePolynomial or QuadraticPolynomial
        The polynomial, of any degree, in the physical coordinates. It is
        extended by zero outside the tetrahedron.
    points : array_like
        The targets, with shape ``(num_points, 3)``.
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
    if targets.ndim != 2 or targets.shape[1] != 3 or not np.all(np.isfinite(targets)):
        raise ValueError("points must be a finite array with shape (num_points, 3)")
    if polynomial.dimension != 3:
        raise ValueError("tetrahedron polynomial must be three-dimensional")
    order = _validate_order(order)
    piece = SimplexPiece(geometry, polynomial)
    classifications = [geometry.classify(point) for point in targets]
    support = np.array([c in {"face", "edge", "vertex"} for c in classifications], bool)
    far = np.array(
        [
            _uses_quadrature(geometry, point, classification)
            for point, classification in zip(targets, classifications, strict=True)
        ],
        bool,
    )
    regular = ~(support | far)
    result = np.empty(targets.shape[0], dtype=np.float64)
    result[support] = [
        _tetrahedron_piece_action(piece, point, order) for point in targets[support]
    ]
    result[far] = _far_action_many(piece, targets[far], order)
    result[regular] = _tetrahedron_piece_action_many_unchecked(
        piece, targets[regular], order
    )
    return result
