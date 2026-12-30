"""Independent high-precision source-integral oracles for Riesz actions."""

from __future__ import annotations

import mpmath as mp
import numpy as np
from scipy.integrate import dblquad

from yonderdrake.riesz.geometry import TriangleGeometry
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    MonomialPolynomial,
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
            value = constant + sum(gradient[index] * y[index] for index in range(2))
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


def outside_tetrahedron_volume_oracle(
    vertices: object,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
    *,
    nodes: int = 48,
) -> float:
    """The source integral of a tetrahedron polynomial at an exterior point.

    ``-C(3, s) integral_T P(y) |x - y|^(-3-2s) dy`` with tensor
    Gauss-Legendre after the Duffy map ``(a, (1-a) b, (1-a)(1-b) c)`` of the
    reference tetrahedron. The integrand is smooth for a target away from
    the tetrahedron, so the rule converges spectrally; it does not use the
    boundary reduction of the package.
    """
    corners = np.asarray(vertices, dtype=np.float64)
    x = np.asarray(point, dtype=np.float64)
    abscissae, weights = np.polynomial.legendre.leggauss(nodes)
    abscissae = 0.5 * (abscissae + 1.0)
    weights = 0.5 * weights
    a, b, c = np.meshgrid(abscissae, abscissae, abscissae, indexing="ij")
    reference = np.stack(
        (a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c), axis=-1
    ).reshape(-1, 3)
    edges = corners[1:] - corners[0]
    sources = corners[0] + reference @ edges
    tensor_weights = (
        weights[:, None, None]
        * weights[None, :, None]
        * weights[None, None, :]
        * (1.0 - a) ** 2
        * (1.0 - b)
    ).ravel() * abs(float(np.linalg.det(edges.T)))
    if isinstance(polynomial, MonomialPolynomial):
        values = (
            np.prod(sources[:, None, :] ** polynomial.exponents[None, :, :], axis=2)
            @ polynomial.coefficients
        )
    else:
        values = polynomial.constant + sources @ polynomial.gradient
        if isinstance(polynomial, QuadraticPolynomial):
            values = values + 0.5 * np.einsum(
                "ni,ij,nj->n", sources, polynomial.hessian, sources
            )
    distances = np.linalg.norm(sources - x, axis=1)
    integral = float(np.dot(tensor_weights * values, distances ** (-3.0 - 2.0 * order)))
    return -float(riesz_normalization(3, order)) * integral


def _point_triangle_distance(point: np.ndarray, triangle: np.ndarray) -> float:
    """Distance from a point to a closed triangle in 3D."""
    first, second, third = triangle
    normal = np.cross(second - first, third - first)
    normal = normal / np.linalg.norm(normal)
    projection = point - np.dot(point - first, normal) * normal
    inside = all(
        np.dot(np.cross(end - start, projection - start), normal) >= 0.0
        for start, end in ((first, second), (second, third), (third, first))
    )
    if inside:
        return float(abs(np.dot(point - first, normal)))
    distances = []
    for start, end in ((first, second), (second, third), (third, first)):
        edge = end - start
        parameter = float(
            np.clip(np.dot(point - start, edge) / np.dot(edge, edge), 0, 1)
        )
        distances.append(float(np.linalg.norm(point - start - parameter * edge)))
    return min(distances)


def tetrahedron_face_formula_oracle(
    vertices: object,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
    *,
    nodes: int = 12,
    grade: float = 0.35,
) -> float:
    r"""The action of a tetrahedron polynomial from the ray formula.

    For a target inside or outside the tetrahedron,

    .. math::
        (-\Delta)^s(P 1_T)(x) = -C(3, s) \sum_F \sum_{m=0}^{2}
        \frac{h_F}{m - 2s} \int_F q_m(y - x) |y - x|^{-3-2s} \, dS(y),

    with ``h_F = (y - x) . n_F`` and ``q_m`` the degree-``m`` Taylor terms of
    ``P`` about ``x``; at ``s = 1/2`` the ``m = 1`` term is
    ``h_F int_F q_1 |y - x|^{-4} log|y - x| dS``. It follows from writing each
    homogeneous term as a divergence along rays from ``x``, and does not use
    the edge reduction of the package. Each face integral uses Gauss-Duffy
    rules on a subdivision graded toward the target: a triangle is split while
    its diameter exceeds ``grade`` times its distance from the target. A face
    whose plane holds the target contributes nothing.
    """
    corners = np.asarray(vertices, dtype=np.float64)
    x = np.asarray(point, dtype=np.float64)
    hessian = (
        polynomial.hessian
        if isinstance(polynomial, QuadraticPolynomial)
        else np.zeros((3, 3))
    )
    gradient = polynomial.gradient + hessian @ x
    value = float(polynomial(x))
    abscissae, weights = np.polynomial.legendre.leggauss(nodes)
    abscissae = 0.5 * (abscissae + 1.0)
    weights = 0.5 * weights
    first, second = np.meshgrid(abscissae, abscissae, indexing="ij")
    tensor_weights = (weights[:, None] * weights[None, :] * (1.0 - first)).ravel()
    first, second = first.ravel(), second.ravel()
    totals = np.zeros(3)
    logarithmic = 0.0
    for omitted in range(4):
        face = corners[[index for index in range(4) if index != omitted]]
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal = normal / np.linalg.norm(normal)
        if np.dot(corners[omitted] - face[0], normal) > 0.0:
            normal = -normal
        height = float(np.dot(face[0] - x, normal))
        face_size = max(
            np.linalg.norm(face[i] - face[j]) for i, j in ((0, 1), (1, 2), (0, 2))
        )
        # A target in the plane of the face up to rounding: its terms vanish
        # in the limit (the trace is zero there, or the target is outside the
        # face where h_F times a bounded integral goes to zero).
        if abs(height) <= 64.0 * np.finfo(np.float64).eps * face_size:
            continue
        stack = [(face, 0)]
        while stack:
            triangle, depth = stack.pop()
            if depth > 80:
                raise RuntimeError("face-formula oracle: target too close to a face")
            diameter = max(
                np.linalg.norm(triangle[i] - triangle[j])
                for i, j in ((0, 1), (1, 2), (0, 2))
            )
            if diameter > grade * _point_triangle_distance(x, triangle):
                a, b, c = triangle
                ab, bc, ac = (a + b) / 2, (b + c) / 2, (a + c) / 2
                stack += [
                    (np.array(child), depth + 1)
                    for child in ((a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac))
                ]
                continue
            sources = (
                triangle[0]
                + first[:, None] * (triangle[1] - triangle[0])
                + ((1.0 - first) * second)[:, None] * (triangle[2] - triangle[0])
            )
            area = np.linalg.norm(
                np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            )
            offsets = sources - x
            distances = np.linalg.norm(offsets, axis=1)
            kernel = height * area * tensor_weights * distances ** (-3.0 - 2.0 * order)
            linear = offsets @ gradient
            totals += (
                value * kernel.sum(),
                (kernel * linear).sum(),
                (
                    kernel * 0.5 * np.einsum("ni,ij,nj->n", offsets, hessian, offsets)
                ).sum(),
            )
            if order == 0.5:
                logarithmic += (kernel * linear * np.log(distances)).sum()
    normalization = -float(riesz_normalization(3, order))
    if order == 0.5:
        return normalization * (-totals[0] + logarithmic + totals[2])
    return normalization * sum(totals[m] / (m - 2.0 * order) for m in range(3))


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
    normals = [[mp.mpf(value) for value in row] for row in geometry.outward_normals]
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
            denominator = sum(direction[index] * normal[index] for index in range(2))
            if denominator > 0:
                numerator = -sum(
                    (x_mp[index] - vertex[index]) * normal[index] for index in range(2)
                )
                radii.append(numerator / denominator)
        radius = min(value for value in radii if value > 0)
        directional_gradient = sum(
            gradient[index] * direction[index] for index in range(2)
        )
        if abs(order - 0.5) < 1.0e-15:
            linear = -directional_gradient * mp.log(radius)
        else:
            linear = -directional_gradient * radius ** (1 - 2 * s) / (1 - 2 * s)
        exterior = value_at_point * radius ** (-2 * s) / (2 * s)
        directional_hessian = sum(
            direction[row] * hessian[row][column] * direction[column]
            for row in range(2)
            for column in range(2)
        )
        quadratic = -directional_hessian * radius ** (2 - 2 * s) / (4 * (1 - s))
        return linear + quadratic + exterior

    integral = mp.mpf("0")
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        integral += mp.quad(integrand, [left, right])
    return riesz_normalization(2, order, dps=dps) * integral


def support_triangle_polar_oracle(
    vertices: object,
    polynomial: SimplexPolynomial,
    point: object,
    order: float,
    *,
    dps: int = 30,
) -> mp.mpf:
    r"""The action of a triangle polynomial at a point of its boundary.

    The point must lie on an edge or at a vertex, and ``P`` must vanish
    there. Along each ray ``x + r w`` into the triangle, up to the far
    boundary at ``r = R(w)``,

    .. math::
        (-\Delta)^s(P 1_T)(x) = -C(2, s) \int_K \sum_{m=1}^{2}
        q_m(w) \frac{R(w)^{m-2s}}{m-2s} \, dw,

    with ``q_m`` the degree-``m`` Taylor terms of ``P`` about ``x`` and
    ``log R`` in place of ``R^0/0`` at ``m = 2s``. For ``s >= 1/2`` the
    ``m = 1`` term is the finite part of a divergent radial integral; it is
    the principal value when ``int_K q_1(w) dw = 0``. The cone ``K`` is found
    from the vertices directly, and the angle integral uses mpmath.
    """
    mp.mp.dps = dps
    corners = np.asarray(vertices, dtype=np.float64)
    x = np.asarray(point, dtype=np.float64)
    size = max(
        np.linalg.norm(corners[i] - corners[j]) for i, j in ((0, 1), (1, 2), (0, 2))
    )
    tolerance = 1.0e-12 * size
    centroid = corners.mean(axis=0)
    lines = []
    for index in range(3):
        start, end = corners[index], corners[(index + 1) % 3]
        tangent = (end - start) / np.linalg.norm(end - start)
        normal = np.array([tangent[1], -tangent[0]])
        if np.dot(centroid - start, normal) > 0.0:
            normal = -normal
        lines.append((start, end, normal))
    gradient = polynomial.gradient
    hessian = np.zeros((2, 2))
    if isinstance(polynomial, QuadraticPolynomial):
        hessian = polynomial.hessian
        gradient = gradient + hessian @ x
    if abs(float(polynomial(x))) > 1.0e-12 * (1.0 + np.linalg.norm(gradient) * size):
        raise ValueError("the polynomial must vanish at the support point")
    # Directions of the cone: from the target toward the far vertices, and
    # along the edges through the target.
    through = [
        (start, end)
        for start, end, normal in lines
        if abs(np.dot(start - x, normal)) <= tolerance
    ]
    if not through:
        raise ValueError("the point must lie on the boundary of the triangle")
    directions = [
        vertex - x for vertex in corners if np.linalg.norm(vertex - x) > tolerance
    ]
    angles = sorted(float(np.arctan2(d[1], d[0])) for d in directions)
    if len(through) == 1:
        start, end = through[0]
        along = (end - start) / np.linalg.norm(end - start)
        first = float(np.arctan2(along[1], along[0]))
        lower, upper = first, first + np.pi
        offset = centroid - x
        inside = along[0] * offset[1] - along[1] * offset[0] > 0.0
        if not inside:
            lower, upper = first - np.pi, first
    else:
        # At a vertex the cone spans the angle between the two edges.
        lower, upper = angles[0], angles[-1]
        if upper - lower > np.pi:
            lower, upper = upper, lower + 2.0 * np.pi
    cuts = [lower]
    for angle in angles:
        for shift in (-2.0 * np.pi, 0.0, 2.0 * np.pi):
            candidate = angle + shift
            if lower + 1.0e-12 < candidate < upper - 1.0e-12:
                cuts.append(candidate)
    cuts = sorted(cuts) + [upper]
    lines_mp = [
        ([mp.mpf(v) for v in start], [mp.mpf(v) for v in normal])
        for start, _, normal in lines
        if abs(np.dot(start - x, normal)) > tolerance
    ]
    x_mp = [mp.mpf(v) for v in x]
    gradient_mp = [mp.mpf(v) for v in gradient]
    hessian_mp = [[mp.mpf(v) for v in row] for row in hessian]
    s = mp.mpf(order)

    def integrand(theta: mp.mpf) -> mp.mpf:
        direction = [mp.cos(theta), mp.sin(theta)]
        radius = min(
            sum((start[i] - x_mp[i]) * normal[i] for i in range(2))
            / sum(direction[i] * normal[i] for i in range(2))
            for start, normal in lines_mp
            if sum(direction[i] * normal[i] for i in range(2)) > 0
        )
        linear = sum(gradient_mp[i] * direction[i] for i in range(2))
        quadratic = (
            sum(
                direction[i] * hessian_mp[i][j] * direction[j]
                for i in range(2)
                for j in range(2)
            )
            / 2
        )
        if order == 0.5:
            first = linear * mp.log(radius)
        else:
            first = linear * radius ** (1 - 2 * s) / (1 - 2 * s)
        return first + quadratic * radius ** (2 - 2 * s) / (2 - 2 * s)

    integral = mp.fsum(
        mp.quad(integrand, [a, b]) for a, b in zip(cuts[:-1], cuts[1:], strict=True)
    )
    return -riesz_normalization(2, order, dps=dps) * integral


def _graded_triangle_rule(
    vertices: np.ndarray,
    points: int,
    grading: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a rule on a triangle graded toward its edges and vertices.

    Each centroid-to-edge sector maps ``(u, v)`` in the unit square to the
    point at relative distance ``rho = u^grading`` from the edge and at the
    edge parameter ``tau = v^3 (10 - 15 v + 6 v^2)``, whose derivative
    vanishes to second order at both ends. Both maps are polynomial, so
    Gauss-Legendre in ``u`` and ``v`` stays exact for polynomials of
    moderate degree and resolves the ``dist^a`` cusps of the energy
    integrand at the edges and vertices.
    """
    nodes, weights = np.polynomial.legendre.leggauss(points)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    rho = nodes**grading
    rho_weight = weights * grading * nodes ** (grading - 1)
    tau = nodes**3 * (10.0 - 15.0 * nodes + 6.0 * nodes**2)
    tau_weight = weights * 30.0 * nodes**2 * (1.0 - nodes) ** 2
    centroid = vertices.mean(axis=0)
    rule_points = []
    rule_weights = []
    for opposite in range(3):
        start = vertices[(opposite + 1) % 3]
        end = vertices[(opposite + 2) % 3]
        edge = end - start
        offset = centroid - start
        twice_area = abs(edge[0] * offset[1] - edge[1] * offset[0])
        for r, rw in zip(rho, rho_weight, strict=True):
            for t, tw in zip(tau, tau_weight, strict=True):
                rule_points.append((1.0 - r) * (start + t * edge) + r * centroid)
                rule_weights.append(rw * tw * twice_area * (1.0 - r))
    return np.asarray(rule_points), np.asarray(rule_weights)


def regional_energy_matrix_p1(
    vertices: object,
    cells: object,
    order: float,
    *,
    outer_points: int = 16,
    angular_points: int = 48,
    grading: int = 3,
) -> np.ndarray:
    """Return the regional energy matrix of CG1 on a 2D mesh, independently.

    ``a(phi_i, phi_j) = C/2 sum_(K, K') int_K int_K' (phi_i(x) - phi_i(y))
    (phi_j(x) - phi_j(y)) |x - y|^(-2-2s) dy dx`` over ordered cell pairs.
    For fixed ``x`` the inner integral is taken in polar coordinates around
    ``x``: along each ray ``phi(x) - phi(y)`` is ``alpha - r beta``, and the
    radial integrals of ``r^(k-1-2s)``, ``k = 0, 1, 2``, are exact. The angle
    is integrated by Gauss-Legendre between the directions to the vertices
    of ``K'``, and ``x`` by a rule graded toward the edges of ``K``. None of
    this shares code with the operator.
    """
    points = np.asarray(vertices, dtype=np.float64)
    cell_array = np.asarray(cells, dtype=np.int64)
    s = float(order)
    constant = float(riesz_normalization(2, s))
    size = points.shape[0]
    # Affine basis per cell: phi_local(x) = a + g . x.
    bases = []
    for cell in cell_array:
        matrix = np.column_stack((np.ones(3), points[cell]))
        coefficients = np.linalg.solve(matrix, np.eye(3))
        bases.append((coefficients[0], coefficients[1:].T))
    theta_nodes, theta_weights = np.polynomial.legendre.leggauss(angular_points)

    def moments(r1: np.ndarray, r2: np.ndarray) -> tuple[np.ndarray, ...]:
        def power(values: np.ndarray, exponent: float) -> np.ndarray:
            safe = np.where(values > 0.0, values, 1.0)
            return np.where(values > 0.0, safe**exponent, 0.0)

        m2 = (power(r2, 2.0 - 2.0 * s) - power(r1, 2.0 - 2.0 * s)) / (2.0 - 2.0 * s)
        if s == 0.5:
            with np.errstate(divide="ignore"):
                m1 = np.where(r1 > 0.0, np.log(r2 / np.where(r1 > 0, r1, 1.0)), 0.0)
        else:
            m1 = (power(r2, 1.0 - 2.0 * s) - power(r1, 1.0 - 2.0 * s)) / (1.0 - 2.0 * s)
        with np.errstate(divide="ignore"):
            m0 = np.where(
                r1 > 0.0,
                (np.where(r1 > 0, r1, 1.0) ** (-2.0 * s) - r2 ** (-2.0 * s))
                / (2.0 * s),
                0.0,
            )
        return m0, m1, m2

    def ray_interval(
        x: np.ndarray, directions: np.ndarray, triangle: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        lower = np.zeros(directions.shape[0])
        upper = np.full(directions.shape[0], np.inf)
        orientation = np.sign(
            (triangle[1] - triangle[0])[0] * (triangle[2] - triangle[0])[1]
            - (triangle[1] - triangle[0])[1] * (triangle[2] - triangle[0])[0]
        )
        for edge in range(3):
            start = triangle[edge]
            end = triangle[(edge + 1) % 3]
            tangent = end - start
            normal = orientation * np.array([tangent[1], -tangent[0]])
            slack = float(normal @ (start - x))
            rate = directions @ normal
            with np.errstate(divide="ignore", invalid="ignore"):
                bound = slack / rate
            upper = np.where(rate > 0.0, np.minimum(upper, bound), upper)
            lower = np.where(rate < 0.0, np.maximum(lower, bound), lower)
        return lower, np.maximum(upper, lower)

    result = np.zeros((size, size))
    for target_index, target in enumerate(cell_array):
        target_vertices = points[target]
        outer, outer_weights = _graded_triangle_rule(
            target_vertices, outer_points, grading
        )
        target_constant, target_gradient = bases[target_index]
        for source_index, source in enumerate(cell_array):
            source_vertices = points[source]
            source_constant, source_gradient = bases[source_index]
            dofs = sorted(set(target.tolist()) | set(source.tolist()))
            position = {dof: index for index, dof in enumerate(dofs)}
            block = np.zeros((len(dofs), len(dofs)))
            target_map = np.zeros((len(dofs), 3))
            source_map = np.zeros((len(dofs), 3))
            for local, dof in enumerate(target):
                target_map[position[int(dof)], local] = 1.0
            for local, dof in enumerate(source):
                source_map[position[int(dof)], local] = 1.0
            source_gradients = source_map @ source_gradient
            for x, weight in zip(outer, outer_weights, strict=True):
                alpha = target_map @ (target_constant + target_gradient @ x)
                alpha -= source_map @ (source_constant + source_gradient @ x)
                relative = source_vertices - x
                angles = np.arctan2(relative[:, 1], relative[:, 0])
                if source_index == target_index:
                    cuts = np.sort(angles)
                    cuts = np.append(cuts, cuts[0] + 2.0 * np.pi)
                else:
                    reference = np.arctan2(*(relative.mean(axis=0)[::-1]))
                    shifted = np.sort(
                        (angles - reference + np.pi) % (2.0 * np.pi) - np.pi
                    )
                    cuts = shifted + reference
                inner = np.zeros_like(block)
                for left, right in zip(cuts[:-1], cuts[1:], strict=True):
                    half = 0.5 * (right - left)
                    theta = left + half * (theta_nodes + 1.0)
                    angle_weights = half * theta_weights
                    directions = np.column_stack((np.cos(theta), np.sin(theta)))
                    r1, r2 = ray_interval(x, directions, source_vertices)
                    m0, m1, m2 = moments(r1, r2)
                    beta = source_gradients @ directions.T
                    inner += np.outer(alpha, alpha) * float(angle_weights @ m0)
                    cross = beta @ (angle_weights * m1)
                    inner -= np.outer(alpha, cross) + np.outer(cross, alpha)
                    inner += (beta * (angle_weights * m2)) @ beta.T
                block += weight * inner
            result[np.ix_(dofs, dofs)] += 0.5 * constant * block
    return result


def regional_polar_oracle(
    polygon: object,
    gradient: object,
    hessian: object,
    point: object,
    order: float,
    *,
    dps: int = 30,
) -> float:
    """Return ``L_Omega u(x)`` for a quadratic ``u`` on a convex polygon.

    With ``u(x) - u(y) = -g . (y - x) - (y - x) . H (y - x) / 2`` and polar
    coordinates around the interior point ``x``, the principal value is
    ``C int [-g . w R^(1-2s)/(1-2s) - w.H.w R^(2-2s)/(2(2-2s))] d theta``,
    ``R(theta)`` the distance to the boundary along the ray (``log R`` for
    the first term at ``s = 1/2``). The divergent parts of the first term
    integrate ``w`` over the full circle and cancel.
    """
    mp.mp.dps = dps
    vertices = [[mp.mpf(float(v)) for v in vertex] for vertex in np.asarray(polygon)]
    g = [mp.mpf(float(v)) for v in np.asarray(gradient)]
    h = [[mp.mpf(float(v)) for v in row] for row in np.asarray(hessian)]
    x = [mp.mpf(float(v)) for v in np.asarray(point)]
    s = mp.mpf(order)
    count = len(vertices)

    def distance(theta: mp.mpf) -> mp.mpf:
        direction = (mp.cos(theta), mp.sin(theta))
        best = mp.inf
        for index in range(count):
            a = vertices[index]
            b = vertices[(index + 1) % count]
            edge = (b[0] - a[0], b[1] - a[1])
            denominator = direction[0] * edge[1] - direction[1] * edge[0]
            if denominator == 0:
                continue
            offset = (a[0] - x[0], a[1] - x[1])
            r = (offset[0] * edge[1] - offset[1] * edge[0]) / denominator
            t = (offset[0] * direction[1] - offset[1] * direction[0]) / denominator
            if r > 0 and -(mp.mpf(10) ** (-dps + 5)) <= t <= 1 + mp.mpf(10) ** (
                -dps + 5
            ):
                best = min(best, r)
        return best

    def integrand(theta: mp.mpf) -> mp.mpf:
        c, d = mp.cos(theta), mp.sin(theta)
        radius = distance(theta)
        linear = g[0] * c + g[1] * d
        quadratic = c * (h[0][0] * c + h[0][1] * d) + d * (h[1][0] * c + h[1][1] * d)
        if s == mp.mpf(1) / 2:
            first = mp.log(radius)
        else:
            first = radius ** (1 - 2 * s) / (1 - 2 * s)
        return -linear * first - quadratic * radius ** (2 - 2 * s) / (2 * (2 - 2 * s))

    cuts = sorted(
        float(mp.atan2(vertex[1] - x[1], vertex[0] - x[0])) for vertex in vertices
    )
    cuts = [mp.mpf(cut) for cut in cuts] + [mp.mpf(cuts[0]) + 2 * mp.pi]
    total = mp.mpf(0)
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        total += mp.quad(integrand, [left, right])
    return float(riesz_normalization(2, order, dps=dps) * total)
