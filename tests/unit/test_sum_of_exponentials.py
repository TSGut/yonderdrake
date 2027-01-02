"""Tests for the tolerance-driven Jiang sum of exponentials."""

from __future__ import annotations

from math import gamma

import mpmath as mp
import numpy as np
import pytest
from scipy.special import roots_legendre

from yonderdrake import SumOfExponentials
from yonderdrake.time.coefficients import (
    gauss_jacobi,
    recurrence_coefficients,
    validate_recurrence_interval,
)
from yonderdrake.time.representations import (
    validate_checkpoint_representation,
)


def _jiang_power_weights(spectrum, alpha: float) -> np.ndarray:
    return spectrum.weights * spectrum.rates * gamma(1.0 - alpha) / alpha


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_sum_of_exponentials_meets_its_kernel_target(alpha: float) -> None:
    target_error = 1.0e-6
    representation = SumOfExponentials(
        target_error=target_error,
        t_final=1.0,
        min_step=1.0e-2,
    )
    spectrum = representation.spectrum(alpha)
    times = np.geomspace(1.0e-2, 1.0, 4097)
    observed = np.exp(-np.outer(times, spectrum.rates)) @ (
        _jiang_power_weights(spectrum, alpha)
    )
    error = np.max(np.abs(np.power(times, -1.0 - alpha) - observed))

    assert error <= target_error
    assert spectrum.metadata["achieved_kernel_error"] <= target_error
    assert spectrum.metadata["target_achievable"] is True
    assert spectrum.rates.size == spectrum.metadata["num_modes"]
    assert np.all(spectrum.rates > 0.0)
    assert np.all(spectrum.weights > 0.0)
    assert not hasattr(representation, "num_modes")


@pytest.mark.unit
def test_sum_of_exponentials_derives_more_modes_for_a_tighter_target() -> None:
    loose = SumOfExponentials(
        target_error=1.0e-3,
        t_final=1.0,
        min_step=1.0e-2,
    ).spectrum(0.6)
    tight = SumOfExponentials(
        target_error=1.0e-7,
        t_final=1.0,
        min_step=1.0e-2,
    ).spectrum(0.6)
    assert tight.rates.size > loose.rates.size
    assert (
        tight.metadata["achieved_kernel_error"]
        < loose.metadata["achieved_kernel_error"]
    )


def _jiang_dimensionless_errors(
    alpha: float,
    quadrature_order: int,
    dyadic_intervals: int,
    time_ratio: float,
) -> tuple[float, float]:
    """Worst dimensionless kernel errors of one Jiang rule on the source samples."""
    beta = 1.0 + alpha
    nodes, weights = gauss_jacobi(quadrature_order, 0.0, alpha - 1.0)
    rates = [(nodes + 1.0) / 2.0]
    power_weights = [weights * rates[0] / (2.0**alpha * gamma(beta))]
    legendre_nodes, legendre_weights = roots_legendre(quadrature_order)
    for interval in range(dyadic_intervals):
        left = 2.0**interval
        interval_rates = 1.5 * left + 0.5 * left * legendre_nodes
        rates.append(interval_rates)
        power_weights.append(
            0.5 * left * legendre_weights * interval_rates**alpha / gamma(beta)
        )
    all_rates = np.concatenate(rates)
    all_power_weights = np.concatenate(power_weights)
    caputo_weights = alpha * all_power_weights / (all_rates * gamma(1.0 - alpha))
    times = np.geomspace(time_ratio, 1.0, 2049)
    exponentials = np.exp(-np.outer(times, all_rates))
    power_error = np.max(np.abs(times ** (-beta) - exponentials @ all_power_weights))
    caputo_error = np.max(
        np.abs(times ** (-alpha) / gamma(1.0 - alpha) - exponentials @ caputo_weights)
    )
    return float(power_error), float(caputo_error)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("alpha", "target_error", "t_final", "min_step"),
    [
        (0.2, 1.0e-3, 1.0, 1.0e-2),
        (0.2, 1.0e-6, 1.0, 1.0e-2),
        (0.5, 1.0e-6, 1.0, 1.0e-2),
        (0.5, 1.0e-6, 2.0, 2.0e-2),
        (0.8, 1.0e-3, 1.0, 1.0e-2),
        (0.8, 1.0e-6, 2.0, 2.0e-2),
    ],
)
def test_accepted_quadrature_order_is_the_smallest_that_meets_the_target(
    alpha: float,
    target_error: float,
    t_final: float,
    min_step: float,
) -> None:
    spectrum = SumOfExponentials(
        target_error=target_error,
        t_final=t_final,
        min_step=min_step,
    ).spectrum(alpha)
    order = int(spectrum.metadata["quadrature_order"])
    intervals = int(spectrum.metadata["dyadic_intervals"])
    assert spectrum.metadata["num_modes"] == order * (1 + intervals)
    assert spectrum.metadata["achieved_kernel_error"] <= target_error
    assert spectrum.metadata["achieved_caputo_kernel_error"] <= target_error
    # The orders are searched in steps of two from four; the accepted one
    # must be minimal, so the next smaller rule misses the acceptance
    # criterion (half the dimensionless target) on at least one kernel.
    assert order >= 4
    if order == 4:
        return
    power_error, caputo_error = _jiang_dimensionless_errors(
        alpha,
        order - 2,
        intervals,
        min_step / t_final,
    )
    power_target = target_error * t_final ** (1.0 + alpha)
    caputo_target = target_error * t_final**alpha
    assert power_error > power_target / 2.0 or caputo_error > caputo_target / 2.0


def _relaxation(step_size: float) -> float:
    alpha = 0.6
    spectrum = SumOfExponentials(
        target_error=1.0e-8,
        t_final=1.0,
        min_step=0.025,
    ).spectrum(alpha)
    decay, interpolation, implicit = recurrence_coefficients(
        spectrum,
        step_size,
    )
    modes = np.zeros(spectrum.rates.size)
    value = 1.0
    for _ in range(round(1.0 / step_size)):
        history = np.dot(spectrum.weights * decay, modes)
        updated = (implicit * value - history) / (implicit + 1.0)
        modes = decay * modes + interpolation * (updated - value)
        value = updated
    return value


@pytest.mark.unit
def test_sum_of_exponentials_mittag_leffler_error_refines_in_time() -> None:
    with mp.workdps(50):
        exact = float(
            mp.nsum(
                lambda index: (-1) ** index / mp.gamma(0.6 * index + 1.0),
                [0, mp.inf],
            )
        )
    coarse_error = abs(_relaxation(0.1) - exact)
    medium_error = abs(_relaxation(0.05) - exact)
    fine_error = abs(_relaxation(0.025) - exact)
    assert medium_error < coarse_error
    assert fine_error < medium_error
    assert fine_error < 3.0e-3


@pytest.mark.unit
def test_sum_of_exponentials_power_identity_has_l1_accuracy() -> None:
    alpha = 0.6
    step_size = 0.01
    spectrum = SumOfExponentials(
        target_error=1.0e-6,
        t_final=1.0,
        min_step=step_size,
    ).spectrum(alpha)
    decay, interpolation, implicit = recurrence_coefficients(
        spectrum,
        step_size,
    )
    modes = np.zeros(spectrum.rates.size)
    previous = 0.0
    maximum_error = 0.0
    for step in range(1, 101):
        time = step * step_size
        value = time * time
        observed = np.dot(spectrum.weights * decay, modes) + implicit * (
            value - previous
        )
        exact = 2.0 * time ** (2.0 - alpha) / gamma(3.0 - alpha)
        maximum_error = max(maximum_error, abs(observed - exact))
        modes = decay * modes + interpolation * (value - previous)
        previous = value
    assert maximum_error < 9.0e-4


@pytest.mark.unit
def test_sum_of_exponentials_interval_guards_and_checkpoint_metadata() -> None:
    representation = SumOfExponentials(
        target_error=1.0e-4,
        t_final=0.5,
        min_step=0.05,
    )
    spectrum = representation.spectrum(0.4)
    recurrence_coefficients(spectrum, 0.05, final_time=0.5)
    with pytest.raises(ValueError, match="below.*min_step"):
        recurrence_coefficients(spectrum, 0.025)
    with pytest.raises(ValueError, match="exceeds.*t_final"):
        recurrence_coefficients(spectrum, 0.05, final_time=0.55)
    metadata = representation.describe(0.4)
    validate_checkpoint_representation(metadata, representation, 0.4)
    changed = dict(metadata)
    changed["t_final"] = 0.6
    with pytest.raises(ValueError, match="does not match"):
        validate_checkpoint_representation(changed, representation, 0.4)


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments,error",
    [
        ({"target_error": 0.0, "t_final": 1.0, "min_step": 0.1}, "positive"),
        ({"target_error": 1.0e-4, "t_final": 0.0, "min_step": 0.1}, "positive"),
        ({"target_error": 1.0e-4, "t_final": 1.0, "min_step": 0.0}, "positive"),
        (
            {"target_error": 1.0e-4, "t_final": 0.1, "min_step": 0.2},
            "must not exceed",
        ),
    ],
)
def test_sum_of_exponentials_validates_its_interval(arguments, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        SumOfExponentials(**arguments)


@pytest.mark.unit
@pytest.mark.parametrize("min_step", [1.0e-20, 1.0e-300])
def test_sum_of_exponentials_rejects_an_interval_without_finite_rates(
    min_step: float,
) -> None:
    representation = SumOfExponentials(
        target_error=1.0e-6,
        t_final=1.0,
        min_step=min_step,
    )
    with pytest.raises(ValueError, match="nonfinite exponential rates"):
        representation.spectrum(0.5)


@pytest.mark.unit
@pytest.mark.parametrize("steps", [1002, 50_000, 1_000_000])
def test_sum_of_exponentials_accepts_an_end_time_summed_step_by_step(
    steps: int,
) -> None:
    # A caller that advances the time with t + dt rounds once per step. For
    # these step counts the sum passes t_final by more than 64 rounding units.
    step = 1.0 / steps
    end = 0.0
    for _ in range(steps):
        end += step
    assert end > 1.0 + 64.0 * np.finfo(np.float64).eps
    spectrum = SumOfExponentials(
        target_error=1.0e-5,
        t_final=1.0,
        min_step=step,
    ).spectrum(0.5)
    validate_recurrence_interval(spectrum, step, final_time=end)
    with pytest.raises(ValueError, match="exceeds.*t_final"):
        validate_recurrence_interval(spectrum, step, final_time=1.0 + step)
