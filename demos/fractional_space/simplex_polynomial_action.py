"""Pointwise action on polynomials supported on one simplex, without Firedrake."""

# [docs-begin action]
import numpy as np

from yonderdrake.riesz.geometry import TetrahedronGeometry, TriangleGeometry
from yonderdrake.riesz.polynomial import MonomialPolynomial
from yonderdrake.riesz.tetrahedron_action import tetrahedron_action
from yonderdrake.riesz.triangle_action import triangle_action_many

# P(x, y) = 1 + x^3 - 2 x y^4, one exponent tuple for each term.
triangle = TriangleGeometry.from_vertices([[0, 0], [1, 0], [0, 1]])
planar = MonomialPolynomial.from_terms({(0, 0): 1.0, (3, 0): 1.0, (1, 4): -2.0})
targets = np.array([[0.2, 0.3], [0.9, 0.7]])
print(triangle_action_many(triangle, planar, targets, 0.75))

# P(x, y, z) = x^2 y z^3
tetrahedron = TetrahedronGeometry.from_vertices(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
)
solid = MonomialPolynomial.from_terms({(2, 1, 3): 1.0})
print(tetrahedron_action(tetrahedron, solid, [0.2, 0.2, 0.2], 0.5))
# [docs-end action]
