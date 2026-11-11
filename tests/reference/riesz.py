"""Independent high-precision source-integral oracles for Riesz actions."""

from __future__ import annotations

import mpmath as mp
import numpy as np
from scipy.integrate import dblquad

from yonderdrake.riesz.geometry import TriangleGeometry
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    SimplexPolynomial,
)


def riesz_normalization(dimension: int, order: float, *, dps: int = 60) -> mp.mpf:
    r"""Return ``C(d, s)`` for the integral fractional Laplacian in mpmath.

    This is the constant that makes the singular integral agree with the
    Fourier multiplier ``|xi|^(2s)``,

    .. math::
        C(d, s) = \frac{2^{2s} s\,\Gamma(d/2 + s)}{\pi^{d/2}\,\Gamma(1 - s)},

    written here from the literature rather than imported from the package so
    the oracles in this module do not share the implementation's constant.
    """
    mp.mp.dps = dps
    s = mp.mpf(order)
    half_dimension = mp.mpf(dimension) / 2
    return (
        mp.power(2, 2 * s)
        * s
        * mp.gamma(half_dimension + s)
        / (mp.power(mp.pi, half_dimension) * mp.gamma(1 - s))
    )


def outside_triangle_oracle(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
    *,
    dps: int = 60,
) -> mp.mpf:
    """Directly integrate the source triangle for a point outside it."""
    mp.mp.dps = dps
    vertices = [[mp.mpf(value) for value in row] for row in geometry.vertices]
    x = [mp.mpf(value) for value in np.asarray(point)]
    gradient = [mp.mpf(value) for value in polynomial.gradient]
    hessian = (
        [[mp.mpf(value) for value in row] for row in polynomial.hessian]
        if isinstance(polynomial, QuadraticPolynomial)
        else [[mp.mpf("0"), mp.mpf("0")], [mp.mpf("0"), mp.mpf("0")]]
    )
    constant = mp.mpf(polynomial.constant)
    first = [vertices[1][index] - vertices[0][index] for index in range(2)]
    second = [vertices[2][index] - vertices[0][index] for index in range(2)]
    jacobian = mp.mpf(2) * mp.mpf(geometry.area)

    def outer(u: mp.mpf) -> mp.mpf:
        def inner(v: mp.mpf) -> mp.mpf:
            y = [
                vertices[0][index] + u * first[index] + v * second[index]
                for index in range(2)
            ]
            value = constant + sum(
                gradient[index] * y[index] for index in range(2)
            )
            value += mp.mpf("0.5") * sum(
                y[row] * hessian[row][column] * y[column]
                for row in range(2)
                for column in range(2)
            )
            radius_squared = sum((y[index] - x[index]) ** 2 for index in range(2))
            return value * radius_squared ** (-1 - order)

        return mp.quad(inner, [0, 1 - u])

    integral = jacobian * mp.quad(outer, [0, 1])
    return -riesz_normalization(2, order, dps=dps) * integral


def outside_triangle_float_oracle(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
) -> float:
    """The source integral of :func:`outside_triangle_oracle` in float64.

    Same integrand and same reference-triangle parametrization, integrated by
    adaptive scipy quadrature: about 1e-13 relative accuracy at a few
    milliseconds per point, which keeps assembly-level oracles cheap.
    """
    x = np.asarray(point, dtype=np.float64)
    vertices = geometry.vertices
    first = vertices[1] - vertices[0]
    second = vertices[2] - vertices[0]

    def integrand(v: float, u: float) -> float:
        y = vertices[0] + u * first + v * second
        return float(polynomial(y)) * float(np.dot(y - x, y - x)) ** (-1.0 - order)

    integral, _ = dblquad(
        integrand,
        0.0,
        1.0,
        0.0,
        lambda u: 1.0 - u,
        epsabs=1.0e-13,
        epsrel=1.0e-12,
    )
    return -float(riesz_normalization(2, order)) * 2.0 * geometry.area * integral


def piecewise_action_oracle(
    pieces: tuple[SimplexPiece, ...],
    point: object,
    order: float,
) -> float:
    """Sum the independent oracles over the pieces of a piecewise polynomial.

    The point must be strictly inside or outside every piece; the piece that
    contains it uses the mpmath polar PV oracle and every other piece the
    float64 source integral.
    """
    total = 0.0
    for piece in pieces:
        if piece.geometry.classify(point) == "inside":
            total += float(
                inside_triangle_polar_oracle(
                    piece.geometry,
                    piece.polynomial,
                    point,
                    order,
                    dps=15,
                )
            )
        else:
            total += outside_triangle_float_oracle(
                piece.geometry,
                piece.polynomial,
                point,
                order,
            )
    return total


def inside_triangle_polar_oracle(
    geometry: TriangleGeometry,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
    *,
    dps: int = 60,
) -> mp.mpf:
    """Evaluate the PV integral by independent polar ray integration."""
    if geometry.classify(point) != "inside":
        raise ValueError("polar oracle requires a strictly interior point")
    mp.mp.dps = dps
    x = np.asarray(point, dtype=np.float64)
    vertex_angles = sorted(
        float(np.arctan2(*(vertex - x)[::-1])) for vertex in geometry.vertices
    )
    base = vertex_angles[0]
    cuts = vertex_angles + [base + 2.0 * np.pi]
    normals = [
        [mp.mpf(value) for value in row] for row in geometry.outward_normals
    ]
    vertices = [[mp.mpf(value) for value in row] for row in geometry.vertices]
    x_mp = [mp.mpf(value) for value in x]
    point_gradient = (
        polynomial.gradient
        if isinstance(polynomial, AffinePolynomial)
        else polynomial.gradient_at(x)
    )
    gradient = [mp.mpf(value) for value in point_gradient]
    hessian = (
        [[mp.mpf(value) for value in row] for row in polynomial.hessian]
        if isinstance(polynomial, QuadraticPolynomial)
        else [[mp.mpf("0"), mp.mpf("0")], [mp.mpf("0"), mp.mpf("0")]]
    )
    value_at_point = mp.mpf(polynomial(x))
    s = mp.mpf(order)

    def integrand(theta: mp.mpf) -> mp.mpf:
        direction = [mp.cos(theta), mp.sin(theta)]
        radii = []
        for vertex, normal in zip(vertices, normals, strict=True):
            denominator = sum(
                direction[index] * normal[index] for index in range(2)
            )
            if denominator > 0:
                numerator = -sum(
                    (x_mp[index] - vertex[index]) * normal[index]
                    for index in range(2)
                )
                radii.append(numerator / denominator)
        radius = min(value for value in radii if value > 0)
        directional_gradient = sum(
            gradient[index] * direction[index] for index in range(2)
        )
        if abs(order - 0.5) < 1.0e-15:
            linear = -directional_gradient * mp.log(radius)
        else:
            linear = (
                -directional_gradient
                * radius ** (1 - 2 * s)
                / (1 - 2 * s)
            )
        exterior = value_at_point * radius ** (-2 * s) / (2 * s)
        directional_hessian = sum(
            direction[row] * hessian[row][column] * direction[column]
            for row in range(2)
            for column in range(2)
        )
        quadratic = (
            -directional_hessian
            * radius ** (2 - 2 * s)
            / (4 * (1 - s))
        )
        return linear + quadratic + exterior

    integral = mp.mpf("0")
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        integral += mp.quad(integrand, [left, right])
    return riesz_normalization(2, order, dps=dps) * integral
