"""Tests for the validation helpers shared by every time-memory stepper."""

from __future__ import annotations

from math import gamma

import pytest

from yonderdrake.time._stepper_lifecycle import (
    read_marker_parameter,
    riemann_liouville_trace_scale,
)


@pytest.mark.unit
def test_riemann_liouville_trace_scale_matches_closed_form() -> None:
    assert riemann_liouville_trace_scale(2.0, 0.5) == pytest.approx(
        2.0**-0.5 / gamma(0.5)
    )
    for elapsed in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must exceed its lower limit"):
            riemann_liouville_trace_scale(elapsed, 0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("operand", "kind", "error", "message"),
    [
        ("x", "caputo", TypeError, "alpha must be a real scalar"),
        ("x", "exponential_memory", TypeError, "decay_rate must be a real scalar"),
        (0.0, "caputo", ValueError, "0 < alpha < 1"),
        (1.0, "riemann_liouville", ValueError, "0 < alpha < 1"),
        (float("nan"), "caputo", ValueError, "0 < alpha < 1"),
        (0.0, "exponential_memory", ValueError, "finite and positive"),
        (float("inf"), "exponential_memory", ValueError, "finite and positive"),
    ],
)
def test_read_marker_parameter_validates_by_kind(
    operand: object,
    kind: str,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        read_marker_parameter(operand, kind)


@pytest.mark.unit
def test_read_marker_parameter_accepts_valid_values() -> None:
    assert read_marker_parameter("0.25", "caputo") == 0.25
    assert read_marker_parameter(3, "exponential_memory") == 3.0
