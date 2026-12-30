"""Polynomials on a simplex and their Taylor terms at target points."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from math import comb, isfinite

import numpy as np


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

    @property
    def dimension(self) -> int:
        return int(self.gradient.size)

    @property
    def degree(self) -> int:
        return 1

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

    @property
    def dimension(self) -> int:
        return int(self.gradient.size)

    @property
    def degree(self) -> int:
        return 2

    def __call__(self, point: object) -> float:
        x = np.asarray(point, dtype=np.float64)
        return float(
            self.constant + np.dot(self.gradient, x) + 0.5 * np.dot(x, self.hessian @ x)
        )

    def gradient_at(self, point: object) -> np.ndarray:
        return self.gradient + self.hessian @ np.asarray(point, dtype=np.float64)


@dataclass(frozen=True)
class MonomialPolynomial:
    """The physical polynomial ``sum_k coefficients[k] * x**exponents[k]``.

    ``exponents`` has one row of nonnegative integers per monomial and two
    or three columns; ``x**e`` is the product of ``x[i]**e[i]``. Any total
    degree is allowed. Repeated rows are added together.
    """

    exponents: np.ndarray
    coefficients: np.ndarray

    def __post_init__(self) -> None:
        raw_exponents = np.asarray(self.exponents)
        coefficients = np.asarray(self.coefficients, dtype=np.float64)
        if raw_exponents.ndim != 2 or raw_exponents.shape[1] not in {2, 3}:
            raise ValueError(
                "exponents must have shape (num_terms, 2) or (num_terms, 3)"
            )
        if raw_exponents.shape[0] == 0:
            raise ValueError("a polynomial needs at least one monomial")
        exponents = raw_exponents.astype(np.int64)
        if not np.array_equal(exponents, raw_exponents) or bool(np.any(exponents < 0)):
            raise ValueError("exponents must be nonnegative integers")
        if coefficients.shape != (exponents.shape[0],) or not np.all(
            np.isfinite(coefficients)
        ):
            raise ValueError("coefficients must be finite, one for each monomial")
        merged: dict[tuple[int, ...], float] = {}
        for exponent, coefficient in zip(exponents, coefficients, strict=True):
            key = tuple(int(value) for value in exponent)
            merged[key] = merged.get(key, 0.0) + float(coefficient)
        keys = sorted(merged)
        exponents = np.array(keys, dtype=np.int64)
        coefficients = np.array([merged[key] for key in keys], dtype=np.float64)
        exponents.setflags(write=False)
        coefficients.setflags(write=False)
        object.__setattr__(self, "exponents", exponents)
        object.__setattr__(self, "coefficients", coefficients)

    @classmethod
    def from_terms(cls, terms: Mapping[tuple[int, ...], float]) -> MonomialPolynomial:
        """Build the polynomial from a mapping of its terms.

        Parameters
        ----------
        terms : mapping
            The coefficient of each monomial, with the tuple of its exponents
            as the key: ``{(2, 1): 3.0}`` is :math:`3 x^2 y`.
        """
        if not terms:
            raise ValueError("a polynomial needs at least one monomial")
        return cls(np.array(list(terms)), np.array(list(terms.values())))

    @property
    def dimension(self) -> int:
        return int(self.exponents.shape[1])

    @property
    def degree(self) -> int:
        return int(self.exponents.sum(axis=1).max())

    def __call__(self, point: object) -> float:
        x = np.asarray(point, dtype=np.float64)
        return float(self.coefficients @ np.prod(x[None, :] ** self.exponents, axis=1))

    def gradient_at(self, point: object) -> np.ndarray:
        x = np.asarray(point, dtype=np.float64)
        gradient = np.zeros(self.dimension, dtype=np.float64)
        for axis in range(self.dimension):
            lowered = self.exponents.copy()
            lowered[:, axis] = np.maximum(lowered[:, axis] - 1, 0)
            gradient[axis] = (self.coefficients * self.exponents[:, axis]) @ np.prod(
                x[None, :] ** lowered, axis=1
            )
        return gradient


SimplexPolynomial = AffinePolynomial | QuadraticPolynomial | MonomialPolynomial


def as_monomial_polynomial(polynomial: SimplexPolynomial) -> MonomialPolynomial:
    """Return the same polynomial in the monomial form."""
    if isinstance(polynomial, MonomialPolynomial):
        return polynomial
    dimension = polynomial.dimension
    terms: dict[tuple[int, ...], float] = {(0,) * dimension: polynomial.constant}
    for axis in range(dimension):
        key = tuple(int(axis == other) for other in range(dimension))
        terms[key] = float(polynomial.gradient[axis])
    if isinstance(polynomial, QuadraticPolynomial):
        for left in range(dimension):
            for right in range(left, dimension):
                key = tuple(
                    int(left == other) + int(right == other)
                    for other in range(dimension)
                )
                scale = 0.5 if left == right else 1.0
                terms[key] = scale * float(polynomial.hessian[left, right])
    return MonomialPolynomial.from_terms(terms)


def combine_polynomials(
    polynomials: Iterable[SimplexPolynomial],
    coefficients: Iterable[float],
) -> SimplexPolynomial:
    """Form a local polynomial from nodal coefficients."""
    polynomial_values = tuple(polynomials)
    coefficient_values = tuple(float(value) for value in coefficients)
    if len(polynomial_values) != len(coefficient_values):
        raise ValueError("polynomials and coefficients must have equal length")
    dimension = polynomial_values[0].dimension if polynomial_values else 2
    if any(polynomial.dimension != dimension for polynomial in polynomial_values):
        raise ValueError("all polynomials must have the same spatial dimension")
    plain = [
        polynomial
        for polynomial in polynomial_values
        if not isinstance(polynomial, MonomialPolynomial)
    ]
    if len(plain) != len(polynomial_values):
        terms: dict[tuple[int, ...], float] = {(0,) * dimension: 0.0}
        for value, polynomial in zip(
            coefficient_values, polynomial_values, strict=True
        ):
            monomial = as_monomial_polynomial(polynomial)
            for exponent, coefficient in zip(
                monomial.exponents, monomial.coefficients, strict=True
            ):
                key = tuple(int(power) for power in exponent)
                terms[key] = terms.get(key, 0.0) + value * float(coefficient)
        return MonomialPolynomial.from_terms(terms)
    constant = 0.0
    gradient = np.zeros(dimension)
    hessian = np.zeros((dimension, dimension))
    for value, polynomial in zip(coefficient_values, plain, strict=True):
        constant += value * polynomial.constant
        gradient = gradient + value * polynomial.gradient
        if isinstance(polynomial, QuadraticPolynomial):
            hessian = hessian + value * polynomial.hessian
    if all(isinstance(polynomial, AffinePolynomial) for polynomial in plain):
        return AffinePolynomial(constant, gradient)
    return QuadraticPolynomial(constant, gradient, hessian)


def polynomial_values(polynomial: SimplexPolynomial, points: np.ndarray) -> np.ndarray:
    """Evaluate a polynomial at many points."""
    monomials = as_monomial_polynomial(polynomial)
    result = np.zeros(points.shape[0], dtype=np.float64)
    for exponent, coefficient in zip(
        monomials.exponents, monomials.coefficients, strict=True
    ):
        result += coefficient * np.prod(points**exponent, axis=1)
    return result


def rounding_scale(
    polynomial: SimplexPolynomial, point: np.ndarray
) -> tuple[float, float]:
    """Return the sums of the absolute terms of the value and of the gradient.

    Times the machine precision they bound the rounding errors of the two at
    ``point``.
    """
    monomials = as_monomial_polynomial(polynomial)
    absolute = MonomialPolynomial(monomials.exponents, np.abs(monomials.coefficients))
    where = np.abs(np.asarray(point, dtype=np.float64))
    return absolute(where), float(np.sum(absolute.gradient_at(where)))


@cache
def homogeneous_exponents(dimension: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Exponents of the monomials of one total degree, in a fixed order."""
    if dimension == 1:
        return ((degree,),)
    return tuple(
        (first, *rest)
        for first in range(degree, -1, -1)
        for rest in homogeneous_exponents(dimension - 1, degree - first)
    )


@cache
def _exponent_index(dimension: int, degree: int) -> dict[tuple[int, ...], int]:
    return {
        exponent: index
        for index, exponent in enumerate(homogeneous_exponents(dimension, degree))
    }


def taylor_terms(
    polynomials: tuple[SimplexPolynomial, ...],
    points: np.ndarray,
) -> list[np.ndarray]:
    """Homogeneous Taylor terms of several polynomials at many points.

    Entry ``m`` holds the coefficients of the degree-``m`` terms
    ``Q_m(w) = sum_a T[a] w**a`` of ``P(x + w)``, in the monomial order of
    :func:`homogeneous_exponents`. Its shape is ``(len(polynomials),
    num_points, num_monomials)``, with ``num_points`` replaced by one where
    the coefficients do not depend on the point.
    """
    dimension = int(points.shape[1])
    degree = max(polynomial.degree for polynomial in polynomials)
    count = len(polynomials)
    terms = [
        np.zeros(
            (count, points.shape[0], len(homogeneous_exponents(dimension, order))),
            dtype=np.float64,
        )
        for order in range(min(degree, 1) + 1)
    ]
    terms += [
        np.zeros((count, 1, len(homogeneous_exponents(dimension, order))))
        for order in range(2, degree + 1)
    ]
    general: list[tuple[int, MonomialPolynomial]] = []
    for index, polynomial in enumerate(polynomials):
        if isinstance(polynomial, MonomialPolynomial):
            general.append((index, polynomial))
            continue
        terms[0][index, :, 0] = polynomial.constant + points @ polynomial.gradient
        gradient_order = [
            exponent.index(1) for exponent in homogeneous_exponents(dimension, 1)
        ]
        if isinstance(polynomial, QuadraticPolynomial):
            terms[0][index, :, 0] += 0.5 * np.einsum(
                "ij,jk,ik->i", points, polynomial.hessian, points
            )
            gradients = polynomial.gradient[None, :] + points @ polynomial.hessian
            terms[1][index] = (
                gradients
                if gradient_order == list(range(dimension))
                else gradients[:, gradient_order]
            )
            for position, exponent in enumerate(homogeneous_exponents(dimension, 2)):
                axes = [
                    axis for axis, power in enumerate(exponent) for _ in range(power)
                ]
                scale = 0.5 if axes[0] == axes[1] else 1.0
                terms[2][index, 0, position] = (
                    scale * polynomial.hessian[axes[0], axes[1]]
                )
        else:
            terms[1][index] = polynomial.gradient[gradient_order][None, :]
    if general:
        # The higher terms of a general polynomial depend on the point.
        for order in range(2, degree + 1):
            if terms[order].shape[1] == 1 and points.shape[0] != 1:
                terms[order] = np.repeat(terms[order], points.shape[0], axis=1)
        powers = points[:, :, None] ** np.arange(degree + 1)[None, None, :]
        for index, polynomial in general:
            for exponent, coefficient in zip(
                polynomial.exponents, polynomial.coefficients, strict=True
            ):
                _add_shifted_monomial(
                    terms, index, tuple(int(v) for v in exponent), coefficient, powers
                )
    return terms


def _add_shifted_monomial(
    terms: list[np.ndarray],
    index: int,
    exponent: tuple[int, ...],
    coefficient: float,
    powers: np.ndarray,
) -> None:
    """Add the Taylor terms of ``coefficient * x**exponent`` to ``terms``."""
    dimension = len(exponent)
    ranges = [range(power + 1) for power in exponent]
    lowered_all = np.array(np.meshgrid(*ranges, indexing="ij")).reshape(dimension, -1).T
    for lowered in lowered_all:
        weight = coefficient
        value = np.ones(powers.shape[0], dtype=np.float64)
        for axis in range(dimension):
            weight *= comb(exponent[axis], int(lowered[axis]))
            value = value * powers[:, axis, exponent[axis] - int(lowered[axis])]
        key = tuple(int(v) for v in lowered)
        order = sum(key)
        terms[order][index, :, _exponent_index(dimension, order)[key]] += weight * value


def frame_substitutions(frame: np.ndarray, degree: int) -> list[np.ndarray]:
    """Matrices taking Taylor coefficients into a rotated frame, by degree.

    The columns of ``frame`` are the new unit axes. With ``w = frame @ v``,
    a homogeneous polynomial of degree ``m`` with coefficients ``c`` in ``w``
    has coefficients ``matrices[m] @ c`` in ``v``.
    """
    dimension = int(frame.shape[0])
    matrices = [np.ones((1, 1), dtype=np.float64)]
    for order in range(1, degree + 1):
        exponents = homogeneous_exponents(dimension, order)
        lower_exponents = homogeneous_exponents(dimension, order - 1)
        lower_index = _exponent_index(dimension, order - 1)
        index = _exponent_index(dimension, order)
        previous = matrices[-1]
        matrix = np.zeros((len(exponents), len(exponents)), dtype=np.float64)
        for column, exponent in enumerate(exponents):
            # w**exponent is one factor w[axis] times a monomial of lower degree.
            axis = next(a for a, power in enumerate(exponent) if power)
            lowered = tuple(power - int(a == axis) for a, power in enumerate(exponent))
            lower_column = previous[:, lower_index[lowered]]
            for row, lower_exponent in enumerate(lower_exponents):
                value = lower_column[row]
                if value == 0.0:
                    continue
                for new_axis in range(dimension):
                    raised = tuple(
                        power + int(a == new_axis)
                        for a, power in enumerate(lower_exponent)
                    )
                    matrix[index[raised], column] += value * frame[axis, new_axis]
        matrices.append(matrix)
    return matrices


def exponent_index(dimension: int, degree: int) -> dict[tuple[int, ...], int]:
    """Position of each exponent in :func:`homogeneous_exponents`."""
    return _exponent_index(dimension, degree)
