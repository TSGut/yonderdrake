"""Tests for simplex polynomials and their Taylor terms."""

from __future__ import annotations

import numpy as np
import pytest

from yonderdrake.riesz.polynomial import (
    AffinePolynomial,
    MonomialPolynomial,
    QuadraticPolynomial,
    as_monomial_polynomial,
    combine_polynomials,
    frame_substitutions,
    homogeneous_exponents,
    polynomial_values,
    rounding_scale,
    taylor_terms,
)


def _polynomials(dimension: int) -> tuple[object, ...]:
    rng = np.random.default_rng(dimension)
    exponents = [
        exponent
        for degree in range(5)
        for exponent in homogeneous_exponents(dimension, degree)
    ]
    symmetric = rng.normal(size=(dimension, dimension))
    return (
        MonomialPolynomial(np.array(exponents), rng.normal(size=len(exponents))),
        QuadraticPolynomial(0.3, rng.normal(size=dimension), symmetric + symmetric.T),
        AffinePolynomial(-0.7, rng.normal(size=dimension)),
    )


def _evaluate(coefficients: np.ndarray, vector: np.ndarray, degree: int) -> float:
    monomials = [
        np.prod(vector ** np.array(exponent))
        for exponent in homogeneous_exponents(vector.size, degree)
    ]
    return float(coefficients @ np.array(monomials))


@pytest.mark.unit
def test_monomial_polynomial_validates_and_merges_terms() -> None:
    polynomial = MonomialPolynomial([[1, 0], [0, 2], [1, 0]], [0.5, -2.0, 0.25])
    assert polynomial.dimension == 2
    assert polynomial.degree == 2
    assert polynomial([2.0, 3.0]) == pytest.approx(0.75 * 2.0 - 2.0 * 9.0)
    np.testing.assert_allclose(polynomial.gradient_at([2.0, 3.0]), [0.75, -12.0])
    assert MonomialPolynomial.from_terms({(0, 0, 3): 2.0}).degree == 3
    with pytest.raises(ValueError, match="shape"):
        MonomialPolynomial([[1, 0, 0, 0]], [1.0])
    with pytest.raises(ValueError, match="at least one"):
        MonomialPolynomial(np.empty((0, 2)), [])
    with pytest.raises(ValueError, match="at least one"):
        MonomialPolynomial.from_terms({})
    with pytest.raises(ValueError, match="nonnegative integers"):
        MonomialPolynomial([[1.5, 0]], [1.0])
    with pytest.raises(ValueError, match="nonnegative integers"):
        MonomialPolynomial([[-1, 0]], [1.0])
    with pytest.raises(ValueError, match="finite"):
        MonomialPolynomial([[1, 0]], [np.inf])
    with pytest.raises(ValueError, match="finite"):
        MonomialPolynomial([[1, 0], [0, 1]], [1.0])


@pytest.mark.unit
@pytest.mark.parametrize("dimension", [2, 3])
def test_taylor_terms_and_frames_reproduce_the_polynomial(dimension: int) -> None:
    rng = np.random.default_rng(7)
    polynomials = _polynomials(dimension)
    points = rng.normal(size=(4, dimension))
    terms = taylor_terms(polynomials, points)
    assert len(terms) == 5
    frame, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    substitutions = frame_substitutions(frame, 4)
    offset = 0.3 * rng.normal(size=dimension)
    for index, polynomial in enumerate(polynomials):
        for position, point in enumerate(points):
            direct = 0.0
            rotated = 0.0
            for degree, values in enumerate(terms):
                coefficients = np.broadcast_to(
                    values, (len(polynomials), points.shape[0], values.shape[2])
                )[index, position]
                direct += _evaluate(coefficients, offset, degree)
                rotated += _evaluate(
                    substitutions[degree] @ coefficients, frame.T @ offset, degree
                )
            expected = polynomial(point + offset)
            assert direct == pytest.approx(expected, rel=1.0e-12, abs=1.0e-12)
            assert rotated == pytest.approx(expected, rel=1.0e-12, abs=1.0e-12)


@pytest.mark.unit
def test_taylor_terms_of_plain_polynomials_stop_at_their_degree() -> None:
    points = np.array([[0.2, 0.3, 0.4], [1.0, -2.0, 0.5]])
    affine = AffinePolynomial(0.5, np.array([1.0, -2.0, 0.25]))
    terms = taylor_terms((affine,), points)
    assert len(terms) == 2
    np.testing.assert_allclose(terms[0][0, :, 0], [affine(point) for point in points])
    np.testing.assert_allclose(terms[1][0], np.tile(affine.gradient, (2, 1)))
    constant = MonomialPolynomial.from_terms({(0, 0, 0): -0.5})
    assert len(taylor_terms((constant,), points)) == 1


@pytest.mark.unit
@pytest.mark.parametrize("dimension", [2, 3])
def test_combinations_and_conversions_agree_pointwise(dimension: int) -> None:
    general, quadratic, affine = _polynomials(dimension)
    point = np.linspace(0.2, 0.7, dimension)
    assert as_monomial_polynomial(general) is general
    for polynomial in (quadratic, affine):
        converted = as_monomial_polynomial(polynomial)
        assert converted(point) == pytest.approx(polynomial(point), rel=1.0e-13)
        np.testing.assert_allclose(
            converted.gradient_at(point), polynomial.gradient_at(point), rtol=1.0e-13
        )
    weights = (0.5, -1.0, 2.0)
    combined = combine_polynomials((general, quadratic, affine), weights)
    assert isinstance(combined, MonomialPolynomial)
    expected = sum(
        weight * polynomial(point)
        for weight, polynomial in zip(
            weights, (general, quadratic, affine), strict=True
        )
    )
    assert combined(point) == pytest.approx(expected, rel=1.0e-12)
    assert isinstance(
        combine_polynomials((quadratic, affine), (1.0, 2.0)), QuadraticPolynomial
    )
    assert isinstance(
        combine_polynomials((affine, affine), (1.0, 2.0)), AffinePolynomial
    )
    with pytest.raises(ValueError, match="equal length"):
        combine_polynomials((affine,), (1.0, 2.0))
    with pytest.raises(ValueError, match="same spatial dimension"):
        combine_polynomials(
            (affine, AffinePolynomial(0.0, np.ones(5 - dimension))), (1.0, 2.0)
        )


@pytest.mark.unit
def test_rounding_scale_sums_the_absolute_terms_at_the_point() -> None:
    polynomial = MonomialPolynomial([[0, 0], [1, 1], [3, 0]], [2.0, -1.0, 0.5])
    # 2 + |x y| + |x|^3 / 2, and |y| + 3 x^2 / 2 + |x| for its gradient.
    assert rounding_scale(polynomial, np.array([-2.0, 3.0])) == pytest.approx(
        (12.0, 11.0)
    )
    # The size of the polynomial away from the point does not enter.
    assert rounding_scale(polynomial, np.zeros(2)) == (2.0, 0.0)
    affine = AffinePolynomial(0.0, np.array([3.0, -4.0]))
    assert rounding_scale(affine, np.array([1.0, 1.0])) == (7.0, 7.0)


@pytest.mark.unit
@pytest.mark.parametrize("dimension", [2, 3])
def test_polynomial_values_match_the_pointwise_calls(dimension: int) -> None:
    points = np.random.default_rng(3).normal(size=(5, dimension))
    for polynomial in _polynomials(dimension):
        np.testing.assert_allclose(
            polynomial_values(polynomial, points),
            [polynomial(point) for point in points],
            rtol=1.0e-13,
        )
