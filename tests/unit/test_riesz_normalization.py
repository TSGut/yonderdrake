"""Pins the Riesz normalization constant ``C(d, s)`` to literature values."""

from __future__ import annotations

from math import pi

import pytest
from tests.reference.riesz import riesz_normalization as reference_normalization

from yonderdrake.riesz.triangle_action import (
    riesz_normalization,
    riesz_normalization_2d,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dimension", "order", "expected"),
    [
        # Order one half reduces to elementary constants.
        (2, 0.5, 1.0 / (2.0 * pi)),
        (3, 0.5, 1.0 / pi**2),
        # Digits from the mpmath closed form at 30 decimal places.
        (2, 0.3, 0.100072892064877836372471425990),
        (3, 0.75, 0.119050567376701818348306196752),
    ],
)
def test_normalization_matches_hard_coded_values(
    dimension: int,
    order: float,
    expected: float,
) -> None:
    assert riesz_normalization(dimension, order) == pytest.approx(
        expected, rel=4.0e-16
    )


@pytest.mark.unit
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("order", [0.05, 0.25, 0.5, 0.75, 0.95])
def test_normalization_matches_independent_closed_form(
    dimension: int,
    order: float,
) -> None:
    expected = float(reference_normalization(dimension, order))
    assert riesz_normalization(dimension, order) == pytest.approx(
        expected, rel=4.0e-16
    )
    if dimension == 2:
        assert riesz_normalization_2d(order) == riesz_normalization(2, order)


@pytest.mark.unit
def test_normalization_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="dimension must be 2 or 3"):
        riesz_normalization(1, 0.5)
    for order in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            riesz_normalization(2, order)
