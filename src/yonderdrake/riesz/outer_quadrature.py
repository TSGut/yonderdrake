"""Target quadrature on affine triangles and tetrahedra."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil, isfinite

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi


@dataclass(frozen=True)
class SimplexQuadrature:
    """Reference-simplex barycentric nodes and weights."""

    degree: int
    barycentric: np.ndarray
    weights: np.ndarray
    rule: str = "ordinary"
    singular_exponent: float | None = None

    @property
    def num_points(self) -> int:
        return int(self.weights.size)

    @property
    def dimension(self) -> int:
        return int(self.barycentric.shape[1] - 1)

    def for_cell(self, exterior_facets: tuple[int, ...]) -> SimplexQuadrature:
        """Return the rule for a cell whose listed local facets are exterior."""
        return self


@dataclass(frozen=True)
class FacetFittedQuadrature(SimplexQuadrature):
    """A sector rule refitted per cell to the facets on the domain boundary.

    The fields of the base class describe the interior-cell rule. ``factory``
    builds the rule for one sorted tuple of exterior local facet indices and
    its results are cached, so a mesh needs at most one rule per pattern.
    """

    factory: Callable[[tuple[int, ...]], SimplexQuadrature] | None = None
    cache: dict[tuple[int, ...], SimplexQuadrature] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )

    @classmethod
    def build(
        cls,
        factory: Callable[[tuple[int, ...]], SimplexQuadrature],
    ) -> FacetFittedQuadrature:
        interior = factory(())
        return cls(
            degree=interior.degree,
            barycentric=interior.barycentric,
            weights=interior.weights,
            rule=interior.rule,
            singular_exponent=interior.singular_exponent,
            factory=factory,
        )

    def for_cell(self, exterior_facets: tuple[int, ...]) -> SimplexQuadrature:
        key = tuple(sorted({int(facet) for facet in exterior_facets}))
        if not key or self.factory is None:
            return self
        rule = self.cache.get(key)
        if rule is None:
            rule = self.factory(key)
            self.cache[key] = rule
        return rule


def triangle_quadrature(degree: int) -> SimplexQuadrature:
    """Return an interior tensor-Gauss/Duffy rule of the requested degree."""
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
        raise ValueError("quadrature_degree must be a positive integer")
    count = max(1, ceil((degree + 2) / 2))
    nodes, weights = leggauss(count)
    unit_nodes = 0.5 * (nodes + 1.0)
    unit_weights = 0.5 * weights
    barycentric = []
    output_weights = []
    for first, first_weight in zip(unit_nodes, unit_weights, strict=True):
        for second, second_weight in zip(unit_nodes, unit_weights, strict=True):
            barycentric.append(
                [1.0 - first - (1.0 - first) * second, first, (1.0 - first) * second]
            )
            output_weights.append(first_weight * second_weight * (1.0 - first))
    barycentric_array = np.asarray(barycentric, dtype=np.float64)
    weight_array = np.asarray(output_weights, dtype=np.float64)
    barycentric_array.setflags(write=False)
    weight_array.setflags(write=False)
    return SimplexQuadrature(
        degree=degree,
        barycentric=barycentric_array,
        weights=weight_array,
    )


def _sector_exponent(order: float, *, zero_trace: bool, exterior: bool) -> float:
    """Return the distance exponent fitted on one facet sector.

    Without a zero trace and below order one half the target integrand jumps
    at the domain boundary and behaves like ``distance**(-2s)`` on the
    exterior facets. Across every other facet the kinks of the piecewise
    polynomial give ``distance**(1-2s)``, which is singular only above order
    one half; below it the sector keeps a plain Gauss rule, because fitting
    the positive cusp exponent measured worse on assembled operators.
    """
    if exterior and not zero_trace and order < 0.5:
        return -2.0 * order
    return min(0.0, 1.0 - 2.0 * order)


def _check_target_rule_arguments(
    degree: int,
    order: float,
    exterior_facets: tuple[int, ...],
    facet_count: int,
) -> float:
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
        raise ValueError("quadrature_degree must be a positive integer")
    order = float(order)
    if not isfinite(order) or not 0.0 < order < 1.0:
        raise ValueError("order must satisfy 0 < order < 1")
    if any(facet not in range(facet_count) for facet in exterior_facets):
        raise ValueError(f"exterior_facets must index the {facet_count} facets")
    return order


def edge_triangle_quadrature(
    degree: int,
    order: float,
    *,
    zero_trace: bool,
    exterior_facets: tuple[int, ...] = (),
) -> SimplexQuadrature:
    """Return an edge-fitted Duffy-Jacobi target rule.

    The triangle is split into three centroid-to-edge sectors. Each sector
    carries a Gauss-Jacobi rule in the distance to its edge, fitted to the
    exponent that edge produces: ``exterior_facets`` lists the local indices
    (opposite vertex) of the edges on the domain boundary. The weights are
    exact for ``distance**exponent`` times a polynomial in every sector and
    are not rescaled, so a plain-Gauss sector integrates polynomials exactly.
    """
    order = _check_target_rule_arguments(degree, order, exterior_facets, 3)
    count = max(1, ceil((degree + 2) / 2))
    tangent_nodes, tangent_weights = leggauss(count)
    tangent_nodes = 0.5 * (tangent_nodes + 1.0)
    tangent_weights = 0.5 * tangent_weights

    barycentric = []
    weights = []
    exponents = []
    for opposite in range(3):
        exponent = _sector_exponent(
            order,
            zero_trace=zero_trace,
            exterior=opposite in exterior_facets,
        )
        exponents.append(exponent)
        radial_nodes, radial_weights = roots_jacobi(count, 1.0, exponent)
        radial_nodes = 0.5 * (radial_nodes + 1.0)
        radial_weights = radial_weights / 2.0 ** (exponent + 2.0)
        left = (opposite + 1) % 3
        right = (opposite + 2) % 3
        for radial, radial_weight in zip(
            radial_nodes,
            radial_weights,
            strict=True,
        ):
            for tangent, tangent_weight in zip(
                tangent_nodes,
                tangent_weights,
                strict=True,
            ):
                point = np.full(3, radial / 3.0)
                point[left] += (1.0 - radial) * (1.0 - tangent)
                point[right] += (1.0 - radial) * tangent
                barycentric.append(point)
                weights.append(
                    radial_weight * tangent_weight * radial ** (-exponent) / 3.0
                )

    barycentric_array = np.asarray(barycentric, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    barycentric_array.setflags(write=False)
    weight_array.setflags(write=False)
    return SimplexQuadrature(
        degree=degree,
        barycentric=barycentric_array,
        weights=weight_array,
        rule="boundary",
        singular_exponent=min(exponents),
    )


def tetrahedron_quadrature(degree: int) -> SimplexQuadrature:
    """Return an interior tensor-Gauss/Duffy tetrahedron rule."""
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
        raise ValueError("quadrature_degree must be a positive integer")
    count = max(1, ceil((degree + 3) / 2))
    nodes, weights = leggauss(count)
    unit_nodes = 0.5 * (nodes + 1.0)
    unit_weights = 0.5 * weights
    barycentric = []
    output_weights = []
    for first, first_weight in zip(unit_nodes, unit_weights, strict=True):
        for second, second_weight in zip(unit_nodes, unit_weights, strict=True):
            for third, third_weight in zip(
                unit_nodes,
                unit_weights,
                strict=True,
            ):
                barycentric.append(
                    [
                        1.0 - first,
                        first * (1.0 - second),
                        first * second * (1.0 - third),
                        first * second * third,
                    ]
                )
                output_weights.append(
                    first_weight * second_weight * third_weight * first**2 * second
                )
    barycentric_array = np.asarray(barycentric, dtype=np.float64)
    weight_array = np.asarray(output_weights, dtype=np.float64)
    barycentric_array.setflags(write=False)
    weight_array.setflags(write=False)
    return SimplexQuadrature(
        degree=degree,
        barycentric=barycentric_array,
        weights=weight_array,
    )


def face_tetrahedron_quadrature(
    degree: int,
    order: float,
    *,
    zero_trace: bool,
    exterior_facets: tuple[int, ...] = (),
) -> SimplexQuadrature:
    """Return a face-fitted Duffy-Jacobi tetrahedron target rule.

    Four centroid-to-face sectors, each fitted to the exponent of its face as
    in :func:`edge_triangle_quadrature`; ``exterior_facets`` lists the local
    indices (opposite vertex) of the faces on the domain boundary.
    """
    order = _check_target_rule_arguments(degree, order, exterior_facets, 4)
    count = max(1, ceil((degree + 3) / 2))
    face_rule = triangle_quadrature(degree)
    barycentric = []
    output_weights = []
    exponents = []
    for opposite in range(4):
        exponent = _sector_exponent(
            order,
            zero_trace=zero_trace,
            exterior=opposite in exterior_facets,
        )
        exponents.append(exponent)
        radial_nodes, radial_weights = roots_jacobi(count, 2.0, exponent)
        radial_nodes = 0.5 * (radial_nodes + 1.0)
        radial_weights = radial_weights / 2.0 ** (exponent + 3.0)
        face_indices = [index for index in range(4) if index != opposite]
        for radial, radial_weight in zip(
            radial_nodes,
            radial_weights,
            strict=True,
        ):
            for face_point, face_weight in zip(
                face_rule.barycentric,
                face_rule.weights,
                strict=True,
            ):
                point = np.full(4, radial / 4.0)
                point[face_indices] += (1.0 - radial) * face_point
                barycentric.append(point)
                # Each of the four centroid-to-face sub-tetrahedra has a
                # quarter of the reference volume.
                output_weights.append(
                    radial_weight * face_weight * radial ** (-exponent) / 4.0
                )

    barycentric_array = np.asarray(barycentric, dtype=np.float64)
    weight_array = np.asarray(output_weights, dtype=np.float64)
    barycentric_array.setflags(write=False)
    weight_array.setflags(write=False)
    return SimplexQuadrature(
        degree=degree,
        barycentric=barycentric_array,
        weights=weight_array,
        rule="boundary",
        singular_exponent=min(exponents),
    )
