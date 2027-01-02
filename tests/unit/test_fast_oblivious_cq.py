"""Coefficient and storage tests for fast-oblivious convolution quadrature."""

from __future__ import annotations

from math import exp, lgamma

import numpy as np
import pytest

from yonderdrake import FastObliviousCQ
from yonderdrake.time.fast_cq import _FastCQHistory
from yonderdrake.time.representations import (
    ComplexContourSpectrum,
    validate_checkpoint_representation,
)


def _bdf1_weight(alpha: float, step_size: float, age: int) -> float:
    return step_size ** (-alpha) * exp(
        lgamma(age + 1.0 - alpha) - lgamma(1.0 - alpha) - lgamma(age + 1.0)
    )


def _served_ages(representation: FastObliviousCQ, steps: int) -> dict[int, set[int]]:
    """Replay the dyadic walk of ``past_action`` and record each level's ages."""
    served: dict[int, set[int]] = {}
    for step in range(1, steps + 1):
        end = max(0, step - representation.direct_steps)
        while end:
            aligned_size = end & -end
            age = step - end
            age_size = 1 << (max(age // 2, 1).bit_length() - 1)
            size = min(aligned_size, age_size)
            level = size.bit_length() - 1
            # The block holds resolvent powers age + 1 through age + size.
            served.setdefault(level, set()).update(range(age + 1, age + size + 1))
            end -= size
    return served


@pytest.mark.unit
@pytest.mark.parametrize("direct_steps", [6, 20, 37])
def test_contour_ages_bracket_the_dyadic_walk(direct_steps: int) -> None:
    representation = FastObliviousCQ(num_levels=9, direct_steps=direct_steps)
    served = _served_ages(representation, 2**8 + direct_steps)
    assert set(served) >= set(range(6))
    for level, ages in served.items():
        youngest, oldest = representation.contour_ages(level)
        assert youngest <= min(ages)
        assert max(ages) <= oldest
    # The two bounds are attained, not merely safe.
    assert min(served[0]) == representation.contour_ages(0)[0]
    assert max(served[5]) == representation.contour_ages(5)[1]


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
@pytest.mark.parametrize(
    ("target_error", "direct_steps"),
    [(1.0e-3, 20), (1.0e-6, 6), (1.0e-6, 20), (1.0e-6, 64), (1.0e-8, 20)],
)
def test_talbot_contour_meets_target_on_every_level(
    alpha: float,
    target_error: float,
    direct_steps: int,
) -> None:
    step_size = 0.01
    representation = FastObliviousCQ(
        target_error=target_error,
        num_levels=11,
        direct_steps=direct_steps,
    )
    for level in range(representation.num_levels):
        youngest, oldest = representation.contour_ages(level)
        spectrum = representation.contour_spectrum(alpha, step_size, level)
        assert spectrum.metadata["youngest_age"] == youngest
        assert spectrum.metadata["oldest_age"] == oldest
        resolvent = 1.0 / (1.0 - step_size * spectrum.rates)
        exponents = np.unique(np.round(np.geomspace(youngest, oldest, 24)).astype(int))
        for exponent in exponents:
            observed = float(
                np.sum(spectrum.weights * np.power(resolvent, exponent)).real
            )
            expected = _bdf1_weight(alpha, step_size, int(exponent) - 1)
            assert observed == pytest.approx(expected, rel=target_error)


@pytest.mark.unit
def test_every_allowed_level_has_a_finite_contour() -> None:
    representation = FastObliviousCQ(num_levels=60)
    for level in range(representation.num_levels):
        spectrum = representation.contour_spectrum(0.9, 2.0**-17, level)
        assert np.all(np.abs(spectrum.rates) > 0.0)
    _FastCQHistory(representation, 0.9, 2.0**-17, 1)


@pytest.mark.unit
def test_complex_contour_contract_preserves_conjugate_pairs() -> None:
    representation = FastObliviousCQ(num_levels=2)
    spectrum = representation.contour_spectrum(0.4, 0.1, 1)
    assert isinstance(spectrum, ComplexContourSpectrum)
    np.testing.assert_allclose(spectrum.rates, np.conjugate(spectrum.rates[::-1]))
    np.testing.assert_allclose(
        spectrum.weights,
        np.conjugate(spectrum.weights[::-1]),
    )
    with pytest.raises(ValueError, match="conjugate"):
        ComplexContourSpectrum([1j, 1.0, 2j], [1.0, 1.0, 1.0], {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rates", "weights", "message"),
    [
        ([[1.0]], [1.0], "one-dimensional"),
        ([1.0], [1.0, 2.0], "equal-sized"),
        ([], [], "odd number"),
        ([1.0, 2.0], [1.0, 2.0], "odd number"),
        ([complex(np.inf), 1.0, complex(np.inf)], [1.0, 1.0, 1.0], "finite"),
        ([1.0, 1.0, 1.0], [1j, 1.0, 2j], "weights"),
    ],
)
def test_complex_contour_contract_rejects_invalid_spectra(
    rates: object,
    weights: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ComplexContourSpectrum(rates, weights, {})


@pytest.mark.unit
def test_dyadic_history_matches_direct_bdf1_convolution() -> None:
    alpha = 0.5
    step_size = 0.01
    representation = FastObliviousCQ(
        num_levels=10,
        nodes_per_level=15,
        direct_steps=20,
    )
    history = _FastCQHistory(representation, alpha, step_size, 3)
    random = np.random.default_rng(1847)
    increments: list[np.ndarray] = []
    maximum_error = 0.0
    for step in range(1, 301):
        observed = np.empty(3)
        history.past_action(step, observed)
        expected = np.zeros(3)
        coefficient = 1.0
        for age, values in enumerate(reversed(increments), start=1):
            coefficient *= (age - alpha) / age
            expected += step_size ** (-alpha) * coefficient * values
        maximum_error = max(
            maximum_error,
            np.linalg.norm(observed - expected) / max(np.linalg.norm(expected), 1.0),
        )
        increment = random.normal(size=3)
        increments.append(increment)
        history.append(increment)
    assert maximum_error < 8.0e-7


@pytest.mark.unit
def test_fast_history_storage_grows_logarithmically_and_restores() -> None:
    representation = FastObliviousCQ(
        num_levels=12,
        nodes_per_level=10,
        direct_steps=10,
    )
    history = _FastCQHistory(representation, 0.4, 0.01, 2)
    storage = {}
    for step in range(1, 513):
        history.append(np.asarray([step, -step], dtype=np.float64))
        if step in {128, 512}:
            storage[step] = history.field_storage()
    assert storage[512] < 1.35 * storage[128]

    restored = _FastCQHistory(representation, 0.4, 0.01, 2)
    restored.restore(history.state())
    observed = np.empty(2)
    expected = np.empty(2)
    history.past_action(513, expected)
    restored.past_action(513, observed)
    np.testing.assert_allclose(observed, expected)


@pytest.mark.unit
def test_fast_history_rejects_invalid_actions_and_capacity() -> None:
    representation = FastObliviousCQ(
        num_levels=2,
        nodes_per_level=4,
        direct_steps=6,
    )
    history = _FastCQHistory(representation, 0.4, 0.1, 2)
    with pytest.raises(ValueError, match="increment"):
        history.append(np.ones(3))
    with pytest.raises(RuntimeError, match="inconsistent"):
        history.past_action(2, np.empty(2))
    with pytest.raises(ValueError, match="output"):
        history.past_action(1, np.empty(3))

    for _ in range(representation.max_steps):
        history.append(np.ones(2))
    with pytest.raises(RuntimeError, match="max_steps"):
        history.append(np.ones(2))

    history.levels[0].completed.clear()
    with pytest.raises(RuntimeError, match="unavailable"):
        history._block(history.levels[0], 1)


@pytest.mark.unit
def test_fast_history_rejects_corrupt_checkpoint_state() -> None:
    representation = FastObliviousCQ(
        num_levels=3,
        nodes_per_level=4,
        direct_steps=6,
    )
    source = _FastCQHistory(representation, 0.4, 0.1, 2)
    for step in range(7):
        source.append(np.asarray([step, -step], dtype=np.float64))
    state = source.state()

    invalid_top_levels = dict(state)
    invalid_top_levels["levels"] = []
    target = _FastCQHistory(representation, 0.4, 0.1, 2)
    with pytest.raises(ValueError, match="history is invalid"):
        target.restore(invalid_top_levels)

    invalid_recent = dict(state)
    invalid_recent["recent"] = [{"index": 1, "values": [np.nan, 0.0]}]
    with pytest.raises(ValueError, match="field is invalid"):
        target.restore(invalid_recent)

    invalid_contour = source.state()
    invalid_contour["levels"][0]["real"] = [[0.0]]
    with pytest.raises(ValueError, match="contour field"):
        target.restore(invalid_contour)

    nonfinite_contour = source.state()
    nonfinite_contour["levels"][0]["imaginary"][0][0] = np.nan
    with pytest.raises(ValueError, match="contour field"):
        target.restore(nonfinite_contour)

    invalid_block = source.state()
    invalid_block["levels"][0]["completed"][0]["real"] = [[0.0]]
    with pytest.raises(ValueError, match="contour field"):
        target.restore(invalid_block)


@pytest.mark.unit
def test_fast_cq_configuration_and_checkpoint_metadata() -> None:
    representation = FastObliviousCQ(
        target_error=1.0e-6,
        num_levels=8,
    )
    assert representation.nodes_per_level == 16
    assert representation.max_steps == 255
    metadata = representation.describe(0.6)
    validate_checkpoint_representation(metadata, representation, 0.6)
    # A checkpoint written by an earlier contour must not restore silently.
    stale = {
        key: value for key, value in metadata.items() if not key.startswith("contour_")
    }
    with pytest.raises(ValueError, match="incomplete"):
        validate_checkpoint_representation(stale, representation, 0.6)


@pytest.mark.unit
def test_fast_cq_default_nodes_track_target_and_direct_steps() -> None:
    # The defaults are proven adequate by the contour test above; here only
    # the direction of the sizing matters: tighter targets and shorter
    # direct ranges (tail truncation at the youngest age) need more nodes.
    loose = FastObliviousCQ(target_error=1.0e-2).nodes_per_level
    tight = FastObliviousCQ(target_error=1.0e-8).nodes_per_level
    assert 4 <= loose < tight <= 64
    short = FastObliviousCQ(target_error=1.0e-6, direct_steps=6).nodes_per_level
    long = FastObliviousCQ(target_error=1.0e-6, direct_steps=64).nodes_per_level
    assert long < short
    assert FastObliviousCQ(target_error=1.0e-8, direct_steps=6).nodes_per_level > short


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parameters", "error", "message"),
    [
        ({"target_error": 1.0}, ValueError, "target_error"),
        ({"target_error": 1.0e-9}, ValueError, "float64"),
        ({"target_error": np.nan}, ValueError, "target_error"),
        ({"num_levels": 0}, ValueError, "num_levels"),
        ({"num_levels": True}, TypeError, "num_levels"),
        ({"num_levels": 61}, ValueError, "num_levels"),
        ({"nodes_per_level": 2}, ValueError, "nodes_per_level"),
        ({"nodes_per_level": True}, TypeError, "nodes_per_level"),
        ({"nodes_per_level": 65}, ValueError, "nodes_per_level"),
        ({"direct_steps": 1}, ValueError, "direct_steps"),
        ({"direct_steps": True}, TypeError, "direct_steps"),
        ({"direct_steps": 4097}, ValueError, "direct_steps"),
        ({"contour": "circle"}, ValueError, "contour"),
    ],
)
def test_fast_cq_configuration_rejects_invalid_values(
    parameters: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        FastObliviousCQ(**parameters)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("step_size", "level", "error", "message"),
    [
        (0.0, 0, ValueError, "step_size"),
        (0.1, True, TypeError, "level"),
        (0.1, -1, ValueError, "dyadic range"),
        (0.1, 2, ValueError, "dyadic range"),
    ],
)
def test_fast_cq_contour_rejects_invalid_location(
    step_size: float,
    level: object,
    error: type[Exception],
    message: str,
) -> None:
    representation = FastObliviousCQ(num_levels=2)
    with pytest.raises(error, match=message):
        representation.contour_spectrum(0.5, step_size, level)  # type: ignore[arg-type]
