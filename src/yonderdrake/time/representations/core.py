"""Core full-history and Gauss-Jacobi time-memory representations."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, expm1, isfinite, log2, log10, pi, sin, sqrt
from types import MappingProxyType
from typing import Any

import numpy as np

from yonderdrake.time.coefficients import FloatArray, gauss_jacobi

_JACOBI_RECOMMENDED_MAX_MODES = 256  # Accuracy-saturation advisory.
_JACOBI_RESOURCE_MAX_MODES = 16_384  # Resource guard for O(n²)-work rules.
_STARTING_CONDITION_ADVISORY = 1.0e8  # Float64 accuracy-saturation advisory.

# The Jacobi exponents satisfy alpha + beta = power - 2, so a power of exactly
# one lands on the degenerate alpha + beta = -1 recurrence.
_CAYLEY_DEGENERATE_POWER = 1.0
_JACOBI_DEGENERACY_TOLERANCE = 64.0 * np.finfo(np.float64).eps
# Selection from a declared range never returns an exponent narrower than
# Diethelm's published two: it is already best for narrow spans and keeps the
# automatic path clear of the degenerate power. Beyond twelve
# the rate span exceeds what float64 exponentials resolve.
_CAYLEY_POWER_MIN = 2.0
_CAYLEY_POWER_MAX = 12.0
# Least squares over decades in [2, 16], mode counts in [16, 256], and orders
# in [0.2, 0.8]. The best exponent follows the width of the requested rate
# window and barely moves with the order, so the declared time range alone
# determines it.
_CAYLEY_POWER_FIT = (0.211, 0.4215, 0.2020)


class ModeCountAdvisoryWarning(UserWarning):
    """Warn that ``num_modes`` exceeds the recommended maximum of a representation.

    The representation is still constructed. :ref:`mode-count-limits` lists the
    recommended maximum and the ceiling of each representation.
    """


class StartingCorrectionAdvisoryWarning(UserWarning):
    """Warn that the starting weights of :class:`~yonderdrake.LubichCQ` are inaccurate.

    The stepper emits the warning when the condition number of the linear
    system for the starting weights exceeds :math:`10^8`. Lower
    ``num_corrections`` to remove it.
    """


def _validate_mode_count(
    num_modes: int,
    *,
    minimum: int,
    recommended_maximum: int,
    resource_maximum: int,
    representation: str,
    reason: str,
) -> bool:
    if isinstance(num_modes, bool) or not isinstance(num_modes, int):
        raise TypeError("num_modes must be an integer")
    if num_modes < minimum:
        qualifier = "positive" if minimum == 1 else f"at least {minimum}"
        raise ValueError(f"num_modes must be {qualifier}")
    if num_modes > resource_maximum:
        raise ValueError(
            f"num_modes exceeds the resource ceiling of {resource_maximum}"
        )
    recommended = num_modes <= recommended_maximum
    if not recommended:
        warnings.warn(
            f"{representation} num_modes={num_modes} exceeds the recommended "
            f"maximum {recommended_maximum}; {reason}.",
            ModeCountAdvisoryWarning,
            stacklevel=3,
        )
    return recommended


@dataclass(frozen=True, slots=True)
class FullHistory:
    """Select the L1 method on the stored solution history.

    The method integrates the piecewise-linear history of ``u`` against the
    kernel (:ref:`direct-time-methods`). It accepts a variable timestep and has
    no parameter to tune. The stepper stores one field for each accepted step.

    Notes
    -----
    :func:`~yonderdrake.TimeMemoryStepper` rejects a ``formulation`` and an
    :func:`~yonderdrake.ExponentialMemory` marker with this method.
    """

    def describe(self, alpha: float | None = None) -> dict[str, str]:
        """Return the settings of the method as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            Accepted for a uniform signature. The method ignores it.

        Returns
        -------
        dict
            The settings. The stepper stores this dictionary in a checkpoint and
            compares it with its own representation on restore.
        """
        return {
            "representation": "FullHistory",
            "interpolant": "linear",
        }


@dataclass(frozen=True, slots=True)
class LubichCQ:
    r"""Select Lubich convolution quadrature with a BDF1 or BDF2 symbol.

    The method requires a uniform timestep and stores one field for each
    accepted step (:ref:`direct-time-methods`).

    Parameters
    ----------
    order : {'bdf2', 'bdf1'}, default 'bdf2'
        The backward difference symbol. The comparison ignores letter case.
        BDF2 is second-order accurate on smooth solutions, and BDF1 is
        first-order accurate.
    num_corrections : int, optional
        The number of starting weights, from 0 through 16. The weights make the
        method exact for the powers :math:`t^{\alpha}, t^{2\alpha}, \ldots`. The
        default is 1 for BDF1 and 2 for BDF2.

    Raises
    ------
    TypeError
        If ``num_corrections`` is not an integer.
    ValueError
        If ``order`` is neither ``'bdf1'`` nor ``'bdf2'``, or if
        ``num_corrections`` lies outside 0 through 16.

    Warns
    -----
    StartingCorrectionAdvisoryWarning
        At the first step, if the linear system for the starting weights has a
        condition number above :math:`10^8`.

    Notes
    -----
    :func:`~yonderdrake.TimeMemoryStepper` rejects a ``formulation`` and an
    :func:`~yonderdrake.ExponentialMemory` marker with this method. The stepper
    raises :class:`ValueError` when ``dt`` changes between steps.
    """

    order: str = "bdf2"
    num_corrections: int | None = None

    def __post_init__(self) -> None:
        normalized_order = str(self.order).lower()
        if normalized_order not in {"bdf1", "bdf2"}:
            raise ValueError("order must be 'bdf1' or 'bdf2'")
        object.__setattr__(self, "order", normalized_order)
        corrections = self.num_corrections
        if corrections is None:
            corrections = 1 if normalized_order == "bdf1" else 2
        if isinstance(corrections, bool) or not isinstance(corrections, int):
            raise TypeError("num_corrections must be an integer")
        if not 0 <= corrections <= 16:
            raise ValueError("num_corrections must lie between 0 and 16")
        object.__setattr__(self, "num_corrections", corrections)

    def _starting_system_condition(self, alpha: float) -> float:
        corrections = self.num_corrections
        assert corrections is not None
        if corrections == 0:
            return 1.0
        indices = np.arange(1, corrections + 1, dtype=np.float64)
        exponents = alpha * indices
        matrix = np.power(indices[None, :], exponents[:, None])
        condition = float(np.linalg.cond(matrix, p=np.inf))
        if not isfinite(condition):
            raise ValueError(
                "the requested Lubich starting-correction system is singular "
                f"for alpha={alpha} and num_corrections={corrections}"
            )
        return condition

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the method as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary also holds the
            starting exponents and the condition number of the starting system.

        Returns
        -------
        dict
            The settings. The stepper stores this dictionary in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`, or if the
            starting system is singular for this ``alpha``.
        """
        description: dict[str, Any] = {
            "representation": "LubichCQ",
            "reference": (
                "doi:10.1137/0517050; doi:10.1007/BF01398686; doi:10.1007/BF01462237"
            ),
            "order": self.order,
            "num_corrections": self.num_corrections,
            "step_grid": "uniform",
            "storage": "full-history",
        }
        if alpha is not None:
            order = _validate_alpha(alpha)
            corrections = self.num_corrections
            assert corrections is not None
            condition = self._starting_system_condition(order)
            description.update(
                {
                    "alpha": order,
                    "starting_exponents": tuple(
                        float((index + 1) * order) for index in range(corrections)
                    ),
                    "starting_system_condition": condition,
                    "starting_system_recommended": (
                        condition <= _STARTING_CONDITION_ADVISORY
                    ),
                }
            )
        return description


@dataclass(frozen=True, slots=True)
class AlikhanovL21Sigma:
    r"""Select Alikhanov's L2-1\ :math:`\sigma` formula.

    The method is second-order accurate on smooth solutions. It requires a
    uniform timestep and stores one field for each accepted step
    (:ref:`direct-time-methods`).

    Notes
    -----
    The stepper evaluates the residual at :math:`t + \sigma\,dt` with
    :math:`\sigma = 1 - \alpha/2`. It replaces ``u`` outside the marker by
    :math:`\sigma u^{n+1} + (1 - \sigma) u^n`.

    :func:`~yonderdrake.TimeMemoryStepper` raises :class:`NotImplementedError`
    for a :func:`~yonderdrake.RiemannLiouvilleDerivative` marker and for
    markers with different orders. It also rejects a ``formulation`` and an
    :func:`~yonderdrake.ExponentialMemory` marker. The stepper raises
    :class:`ValueError` when ``dt`` changes between steps.
    """

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the method as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary also holds
            :math:`\sigma = 1 - \alpha/2`.

        Returns
        -------
        dict
            The settings. The stepper stores this dictionary in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`.
        """
        description: dict[str, Any] = {
            "representation": "AlikhanovL21Sigma",
            "reference": "doi:10.1016/j.jcp.2014.09.031",
            "step_grid": "uniform",
            "evaluation": "t_n_plus_sigma",
            "storage": "full-history",
        }
        if alpha is not None:
            order = _validate_alpha(alpha)
            description.update(
                {
                    "alpha": order,
                    "sigma": 1.0 - 0.5 * order,
                }
            )
        return description


def _immutable_complex_array(values: Any) -> np.ndarray:
    result = np.array(values, dtype=np.complex128, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ComplexContourSpectrum:
    """Hold the complex nodes and weights of one contour of the fast method.

    :meth:`FastObliviousCQ.contour_spectrum
    <yonderdrake.FastObliviousCQ.contour_spectrum>` returns this object. The
    arrays are read-only.

    Parameters
    ----------
    rates : numpy.ndarray
        The contour nodes, a one-dimensional complex array of odd length. The
        node at position ``k`` from the end is the conjugate of node ``k``.
    weights : numpy.ndarray
        The quadrature weights, with the shape and the conjugate symmetry of
        ``rates``.
    metadata : mapping
        The settings that produced the contour. The object stores a read-only
        copy.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and equal-sized, have an even or
        zero length, contain a nonfinite value, or lack the conjugate symmetry.
    """

    rates: np.ndarray
    weights: np.ndarray
    metadata: MappingProxyType[str, Any]

    def __post_init__(self) -> None:
        rates = _immutable_complex_array(self.rates)
        weights = _immutable_complex_array(self.weights)
        if rates.ndim != 1 or weights.ndim != 1 or rates.shape != weights.shape:
            raise ValueError(
                "rates and weights must be one-dimensional and equal-sized"
            )
        if rates.size == 0 or rates.size % 2 == 0:
            raise ValueError("a contour spectrum must have an odd number of nodes")
        if not np.all(np.isfinite(rates)) or not np.all(np.isfinite(weights)):
            raise ValueError("contour rates and weights must be finite")
        if not np.allclose(rates, np.conjugate(rates[::-1]), rtol=2e-14, atol=0.0):
            raise ValueError("contour rates must occur in conjugate pairs")
        if not np.allclose(
            weights,
            np.conjugate(weights[::-1]),
            rtol=2e-14,
            atol=0.0,
        ):
            raise ValueError("contour weights must occur in conjugate pairs")
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


# Talbot contour sizing for the BDF1 resolvent powers (1 - h lambda)^(-n).
# The contour crosses the real axis at mu with (1 - h mu)^(-oldest) = e^8:
# a larger growth lets float64 cancellation dominate on the far levels, a
# smaller one needs more nodes for the same accuracy. The crossing also stays
# below 0.3 / h, clear of the resolvent pole at 1 / h, and the youngest
# contour age fixes the nodes needed to truncate the contour tails.
_TALBOT_GROWTH = 8.0
_TALBOT_POLE_FRACTION = 0.3
_TALBOT_NU = 0.5
_TALBOT_MIN_TARGET_ERROR = 1.0e-8


@dataclass(frozen=True, slots=True)
class FastObliviousCQ:
    r"""Select fast and oblivious BDF1 convolution quadrature.

    The method applies the most recent increments exactly and compresses older
    increments on Talbot contours over dyadic blocks
    (:ref:`direct-time-methods`). The stepper stores a number of fields that
    grows with the logarithm of the step count. The method is first-order
    accurate and requires a uniform timestep.

    Parameters
    ----------
    target_error : float, default 1.0e-6
        The bound on the relative error of every contour weight, for
        :math:`\alpha \le 0.9`. The value lies in :math:`[10^{-8}, 1)`. It
        selects the default of ``nodes_per_level``.
    num_levels : int, default 16
        The number of dyadic levels, from 1 through 60. A run takes at most
        ``2**num_levels - 1`` steps (:attr:`max_steps`).
    nodes_per_level : int, optional
        The contour has ``2 * nodes_per_level + 1`` nodes at each level. The
        value lies between 4 and 64. The default follows from ``target_error``
        and ``direct_steps``.
    direct_steps : int, default 20
        The number of recent increments that the method applies exactly, from
        6 through 4096.
    contour : {'talbot'}, default 'talbot'
        The contour family. The comparison ignores letter case.

    Raises
    ------
    TypeError
        If ``num_levels``, ``direct_steps`` or ``nodes_per_level`` is not an
        integer.
    ValueError
        If ``target_error``, ``num_levels``, ``direct_steps`` or
        ``nodes_per_level`` lies outside its range, or if ``contour`` is not
        ``'talbot'``.

    Notes
    -----
    :func:`~yonderdrake.TimeMemoryStepper` rejects a ``formulation`` and an
    :func:`~yonderdrake.ExponentialMemory` marker with this method. The stepper
    raises :class:`ValueError` when ``dt`` changes between steps. It raises
    :class:`RuntimeError` at the step after :attr:`max_steps`.
    """

    target_error: float = 1.0e-6
    num_levels: int = 16
    nodes_per_level: int | None = None
    direct_steps: int = 20
    contour: str = "talbot"

    def __post_init__(self) -> None:
        target = float(self.target_error)
        if not isfinite(target) or not _TALBOT_MIN_TARGET_ERROR <= target < 1.0:
            raise ValueError(
                "target_error must lie between 1e-8 and 1; smaller relative "
                "contour weight errors are below float64 precision on the far "
                "dyadic levels"
            )
        object.__setattr__(self, "target_error", target)
        if isinstance(self.num_levels, bool) or not isinstance(self.num_levels, int):
            raise TypeError("num_levels must be an integer")
        if not 1 <= self.num_levels <= 60:
            raise ValueError("num_levels must lie between 1 and 60")
        if isinstance(self.direct_steps, bool) or not isinstance(
            self.direct_steps,
            int,
        ):
            raise TypeError("direct_steps must be an integer")
        if not 6 <= self.direct_steps <= 4096:
            raise ValueError("direct_steps must lie between 6 and 4096")
        nodes = self.nodes_per_level
        if nodes is None:
            nodes = self._default_nodes(target)
        if isinstance(nodes, bool) or not isinstance(nodes, int):
            raise TypeError("nodes_per_level must be an integer")
        if not 4 <= nodes <= 64:
            raise ValueError("nodes_per_level must lie between 4 and 64")
        object.__setattr__(self, "nodes_per_level", nodes)
        contour = str(self.contour).lower()
        if contour != "talbot":
            raise ValueError("contour must be 'talbot'")
        object.__setattr__(self, "contour", contour)

    def _default_nodes(self, target: float) -> int:
        """Smallest measured node count that meets ``target`` on every level."""
        # Trapezoid discretisation error of the sized contour, measured over
        # all dyadic levels and alpha up to 0.9.
        nodes = max(13, ceil(2.0 * -log10(target) + 4.0))
        # The contour tails are cut at |theta| = pi * nodes / (nodes + 1),
        # where the resolvent power has decayed to about
        # (1 + 0.3 (nodes + 1))^(-(youngest + 1)) relative to the integrand
        # peak; ask for a tenth of the target there. The strictest case,
        # ``direct_steps=6`` at ``1e-8``, needs 41 nodes.
        youngest = self.direct_steps + 1
        decay = float((10.0 / target) ** (1.0 / (youngest + 1.0))) - 1.0
        return max(nodes, ceil(decay / _TALBOT_POLE_FRACTION - 1.0))

    @property
    def max_steps(self) -> int:
        """The largest number of steps of one run, ``2**num_levels - 1``."""
        return int(2**self.num_levels - 1)

    def contour_ages(self, level: int) -> tuple[int, int]:
        """Return the range of increment ages that one dyadic level serves.

        An increment has age ``k`` at a step when the stepper accepted it ``k``
        steps earlier. The contour of a level is sized for this range of ages.

        Parameters
        ----------
        level : int
            The dyadic level, from 0 through ``num_levels - 1``. A block of this
            level holds ``2**level`` increments.

        Returns
        -------
        tuple of int
            The youngest and the oldest age, in steps.

        Raises
        ------
        TypeError
            If ``level`` is not an integer.
        ValueError
            If ``level`` lies outside 0 through ``num_levels - 1``.
        """
        if isinstance(level, bool) or not isinstance(level, int):
            raise TypeError("level must be an integer")
        if not 0 <= level < self.num_levels:
            raise ValueError("level lies outside the configured dyadic range")
        size = 2**level
        youngest = max(self.direct_steps, 2 * size) + 1
        oldest = max(6 * size, self.direct_steps + 2 * size) - 1
        return youngest, oldest

    def contour_spectrum(
        self,
        alpha: float,
        step_size: float,
        level: int,
    ) -> ComplexContourSpectrum:
        r"""Return the Talbot contour of one dyadic level.

        Parameters
        ----------
        alpha : float
            The order :math:`\alpha`, with :math:`0 < \alpha < 1`.
        step_size : float
            The uniform timestep, finite and positive.
        level : int
            The dyadic level, from 0 through ``num_levels - 1``.

        Returns
        -------
        ~yonderdrake.time.representations.core.ComplexContourSpectrum
            The contour nodes, the weights, and the metadata.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number, or if ``level`` is not an integer.
        ValueError
            If ``alpha`` lies outside :math:`(0, 1)`, if ``step_size`` is not
            finite and positive, or if ``level`` lies outside its range.
        """
        order = _validate_alpha(alpha)
        step = float(step_size)
        if not isfinite(step) or step <= 0.0:
            raise ValueError("step_size must be finite and positive")
        youngest, oldest = self.contour_ages(level)
        nodes = self.nodes_per_level
        assert nodes is not None
        indices = np.arange(-nodes, nodes + 1, dtype=np.float64)
        theta = indices * np.pi / (nodes + 1.0)
        near_zero = np.abs(theta) < 1.0e-7
        theta_cotangent = np.empty_like(theta)
        derivative = np.empty_like(theta)
        theta_cotangent[near_zero] = 1.0 - theta[near_zero] ** 2 / 3.0
        derivative[near_zero] = -2.0 * theta[near_zero] / 3.0
        regular = ~near_zero
        theta_cotangent[regular] = theta[regular] / np.tan(theta[regular])
        derivative[regular] = (
            1.0 / np.tan(theta[regular]) - theta[regular] / np.sin(theta[regular]) ** 2
        )
        # expm1 keeps the crossing positive on the farthest levels, where
        # 1 - exp(-growth / oldest) rounds to zero.
        crossing = min(
            -expm1(-_TALBOT_GROWTH / oldest),
            _TALBOT_POLE_FRACTION,
        )
        mu = crossing / step
        nu = _TALBOT_NU
        rates = mu * (theta_cotangent + 1j * nu * theta)
        contour_derivative = mu * (derivative + 1j * nu)
        quadrature_weights = -0.5j / (nodes + 1.0) * contour_derivative
        parameters = {"mu": mu, "nu": nu, "sigma": 0.0}
        transfer = np.power(rates, order - 1.0)
        weights = quadrature_weights * transfer
        metadata = MappingProxyType(
            {
                "representation": "FastObliviousCQ",
                "reference": "doi:10.1137/050623139",
                "alpha": order,
                "step_size": step,
                "level": level,
                "youngest_age": youngest,
                "oldest_age": oldest,
                "contour": self.contour,
                "nodes_per_level": nodes,
                **parameters,
            }
        )
        return ComplexContourSpectrum(rates, weights, metadata)

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the method as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary also holds it.

        Returns
        -------
        dict
            The settings. The stepper stores this dictionary in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`.
        """
        description: dict[str, Any] = {
            "representation": "FastObliviousCQ",
            "reference": "doi:10.1137/050623139",
            "order": "bdf1",
            "target_error": self.target_error,
            "num_levels": self.num_levels,
            "nodes_per_level": self.nodes_per_level,
            "direct_steps": self.direct_steps,
            "contour": self.contour,
            # The contour states stored in a checkpoint only match a stepper
            # that rebuilds the same contour nodes.
            "contour_growth": _TALBOT_GROWTH,
            "contour_nu": _TALBOT_NU,
            "contour_pole_fraction": _TALBOT_POLE_FRACTION,
            "history_splitting": "dyadic",
            "max_steps": self.max_steps,
            "work": "O(N log N)",
            "storage": "O(log N)",
        }
        if alpha is not None:
            description["alpha"] = _validate_alpha(alpha)
        return description


def _immutable_float_array(values: Any) -> FloatArray:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class DiffusiveSpectrum:
    r"""Hold the rates and weights of the memory modes of one order.

    The ``spectrum`` method of every positive-rate representation returns this
    object. The arrays are read-only.

    Parameters
    ----------
    rates : numpy.ndarray
        The decay rates :math:`\lambda_j`, a one-dimensional array of finite
        positive values.
    weights : numpy.ndarray
        The weights :math:`w_j`, finite and positive, with the shape of
        ``rates``.
    metadata : mapping
        The settings that produced the modes, such as ``'num_modes'`` and
        ``'quadrature_nodes'``. The object stores a read-only copy.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and equal-sized, are empty, or
        contain a value that is not finite and positive.

    Notes
    -----
    :ref:`diffusive-representations` defines the modes.
    """

    rates: FloatArray
    weights: FloatArray
    metadata: MappingProxyType[str, Any]

    def __post_init__(self) -> None:
        rates = _immutable_float_array(self.rates)
        weights = _immutable_float_array(self.weights)
        if rates.ndim != 1 or weights.ndim != 1 or rates.shape != weights.shape:
            raise ValueError(
                "rates and weights must be one-dimensional and equal-sized"
            )
        if rates.size == 0:
            raise ValueError("a spectrum must contain at least one mode")
        if not np.all(np.isfinite(rates)) or not np.all(rates > 0.0):
            raise ValueError("all rates must be finite and positive")
        if not np.all(np.isfinite(weights)) or not np.all(weights > 0.0):
            raise ValueError("all weights must be finite and positive")
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class OscillatorSpectrum:
    """Hold the frequencies and weights of the modes of ``SineDiffusive``.

    :meth:`SineDiffusive.spectrum <yonderdrake.SineDiffusive.spectrum>` returns
    this object. The arrays are read-only.

    Parameters
    ----------
    frequencies : numpy.ndarray
        The oscillator frequencies, a one-dimensional array of finite positive
        values.
    weights : numpy.ndarray
        The weights, finite and positive, with the shape of ``frequencies``.
    metadata : mapping
        The settings that produced the modes. The object stores a read-only
        copy.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and equal-sized, are empty, or
        contain a value that is not finite and positive.
    """

    frequencies: FloatArray
    weights: FloatArray
    metadata: MappingProxyType[str, Any]

    def __post_init__(self) -> None:
        frequencies = _immutable_float_array(self.frequencies)
        weights = _immutable_float_array(self.weights)
        if (
            frequencies.ndim != 1
            or weights.ndim != 1
            or frequencies.shape != weights.shape
        ):
            raise ValueError(
                "frequencies and weights must be one-dimensional and equal-sized"
            )
        if frequencies.size == 0:
            raise ValueError("a spectrum must contain at least one mode")
        if not np.all(np.isfinite(frequencies)) or not np.all(frequencies > 0.0):
            raise ValueError("all frequencies must be finite and positive")
        if not np.all(np.isfinite(weights)) or not np.all(weights > 0.0):
            raise ValueError("all weights must be finite and positive")
        object.__setattr__(self, "frequencies", frequencies)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


class _SingleExponential:
    """Exact one-mode representation of an exponential memory kernel."""

    num_modes = 1

    @staticmethod
    def spectrum(decay_rate: float) -> DiffusiveSpectrum:
        try:
            rate = float(decay_rate)
        except (TypeError, ValueError) as error:
            raise TypeError("decay_rate must be a real scalar") from error
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("decay_rate must be finite and positive")
        metadata = MappingProxyType(
            {
                "representation": "SingleExponential",
                "reference": "doi:10.12785/pfda/010201",
                "decay_rate": rate,
                "num_modes": 1,
                "quadrature": "none-exact",
                "quadrature_nodes": (rate,),
                "ordering": "increasing_rate",
            }
        )
        return DiffusiveSpectrum(
            np.asarray([rate], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            metadata,
        )

    def describe(self, decay_rate: float | None = None) -> dict[str, Any]:
        if decay_rate is None:
            return {
                "representation": "SingleExponential",
                "num_modes": 1,
                "reference": "doi:10.12785/pfda/010201",
                "status": "exact-exponential-memory",
            }
        return dict(self.spectrum(decay_rate).metadata)


def _positive_finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if not isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _cayley_power_for_range(
    t_final: float,
    min_step: float,
    num_modes: int,
) -> float:
    """Choose the Cayley exponent spanning ``[min_step, t_final]``."""
    decades = log10(t_final / min_step)
    intercept, per_decade, per_octave = _CAYLEY_POWER_FIT
    power = intercept + per_decade * decades + per_octave * log2(num_modes)
    return min(max(power, _CAYLEY_POWER_MIN), _CAYLEY_POWER_MAX)


def _validate_alpha(alpha: float) -> float:
    try:
        value = float(alpha)
    except (TypeError, ValueError) as error:
        raise TypeError("alpha must be a real scalar") from error
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    return value


def validate_checkpoint_representation(
    metadata: Any,
    representation: Any,
    alpha: float,
    *,
    expected: Mapping[str, Any] | None = None,
) -> None:
    """Validate that checkpoint modes use the stepper's exact spectrum.

    ``expected`` supplies ``representation.describe(alpha)`` when the caller
    already holds it; the diffusive representations rebuild their spectrum
    inside ``describe``.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint representation metadata is missing")
    if expected is None:
        expected = representation.describe(alpha)
    for field, expected_value in expected.items():
        if field not in metadata:
            raise ValueError("checkpoint representation metadata is incomplete")
        observed_value = metadata[field]
        if isinstance(expected_value, tuple):
            # Checkpoint files store sequences such as quadrature nodes or
            # starting exponents as JSON lists, so compare them by value.
            try:
                observed_value = tuple(float(value) for value in observed_value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "checkpoint representation metadata is incomplete"
                ) from error
            expected_value = tuple(float(value) for value in expected_value)
        if observed_value != expected_value:
            raise ValueError("checkpoint representation does not match the stepper")


class _JacobiRepresentation:
    _name: str
    _reference: str

    def __init__(self, num_modes: int, *, rate_scale: float = 1.0) -> None:
        self._mode_count_recommended = _validate_mode_count(
            num_modes,
            minimum=1,
            recommended_maximum=_JACOBI_RECOMMENDED_MAX_MODES,
            resource_maximum=_JACOBI_RESOURCE_MAX_MODES,
            representation=self._name,
            reason="float64 quadrature accuracy usually saturates first",
        )
        self.num_modes = num_modes
        self._rate_scale = _positive_finite(rate_scale, "rate_scale")

    def _jacobi_exponents(self, alpha: float) -> tuple[float, float]:
        raise NotImplementedError

    def _native_coefficients(
        self,
        alpha: float,
        nodes: FloatArray,
        quadrature_weights: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        raise NotImplementedError

    def spectrum(self, alpha: float) -> DiffusiveSpectrum:
        r"""Return the rates and weights of the memory modes for one order.

        Parameters
        ----------
        alpha : float
            The order :math:`\alpha`, with :math:`0 < \alpha < 1`.

        Returns
        -------
        ~yonderdrake.time.representations.core.DiffusiveSpectrum
            The rates in increasing order, the weights, and the metadata.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number.
        ValueError
            If ``alpha`` lies outside :math:`(0, 1)`.
        """
        order = _validate_alpha(alpha)
        jacobi_alpha, jacobi_beta = self._jacobi_exponents(order)
        nodes, quadrature_weights = gauss_jacobi(
            self.num_modes,
            jacobi_alpha,
            jacobi_beta,
        )
        rates, weights = self._native_coefficients(
            order,
            nodes,
            quadrature_weights,
        )
        rates = self._rate_scale * rates
        weights = self._rate_scale**order * weights
        permutation = np.argsort(rates, kind="stable")
        rates = rates[permutation]
        weights = weights[permutation]
        ordered_nodes = nodes[permutation]
        metadata = MappingProxyType(
            {
                "representation": self._name,
                "reference": self._reference,
                "alpha": order,
                "num_modes": self.num_modes,
                "mode_count_recommended": self._mode_count_recommended,
                "rate_scale": self._rate_scale,
                "quadrature": "Gauss-Jacobi",
                "jacobi_alpha": jacobi_alpha,
                "jacobi_beta": jacobi_beta,
                "quadrature_nodes": tuple(float(node) for node in ordered_nodes),
                "ordering": "increasing_rate",
            }
        )
        return DiffusiveSpectrum(rates, weights, metadata)

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the representation as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary is the metadata of
            ``spectrum(alpha)``, which includes the quadrature nodes.

        Returns
        -------
        dict
            The settings. The stepper stores ``describe(alpha)`` in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`.
        """
        if alpha is None:
            return {
                "representation": self._name,
                "num_modes": self.num_modes,
                "mode_count_recommended": self._mode_count_recommended,
                "rate_scale": self._rate_scale,
                "reference": self._reference,
                "configurable_parameters": ("rate_scale",),
            }
        return dict(self.spectrum(alpha).metadata)


class Cayley(_JacobiRepresentation):
    """Select Gauss-Jacobi memory modes after a Cayley map of chosen exponent.

    The rates are :math:`((1 - x)/(1 + x))^p` at the Gauss-Jacobi nodes
    :math:`x`. The exponent :math:`p` sets the number of decades of rate that
    the modes span (:ref:`diffusive-representations`). Give either ``power`` or
    the pair ``t_final`` and ``min_step``.

    Parameters
    ----------
    num_modes : int
        The number of memory modes, from 1 through 16,384.
    power : float, optional
        The exponent :math:`p`, finite and positive, and different from 1.
    t_final : float, optional
        The length of the time interval of the run. With ``min_step``, it
        selects the exponent and the default of ``rate_scale``.
    min_step : float, optional
        The smallest timestep of the run, smaller than ``t_final``.
    rate_scale : float, optional
        A positive factor that multiplies every rate. The weights change with
        it, so the modes approximate the same kernel on a shifted rate range.
        With ``t_final`` and ``min_step``, the default is the inverse of their
        geometric mean, which fits the rates to the declared times in every
        unit of time. With ``power``, the default is 1; for a run far shorter
        or longer than one time unit, pass the inverse of its length
        (:ref:`time-units`).

    Attributes
    ----------
    num_modes : int
        The number of memory modes.

    Raises
    ------
    TypeError
        If ``num_modes`` is not an integer, or if ``rate_scale``, ``power``,
        ``t_final`` or ``min_step`` is not a real number.
    ValueError
        If ``num_modes`` is below 1 or above 16,384, or if
        ``rate_scale`` is not finite and positive.
    ValueError
        If ``power`` is given together with ``t_final`` or ``min_step``, or if
        none of the three is given.
    ValueError
        If only one of ``t_final`` and ``min_step`` is given, if either is not
        finite and positive, or if ``min_step`` is not smaller than ``t_final``.
    ValueError
        If ``power`` is not finite and positive, or if ``power`` equals 1.

    Warns
    -----
    ModeCountAdvisoryWarning
        If ``num_modes`` exceeds 256.

    Notes
    -----
    With ``t_final`` and ``min_step``, the exponent grows with the number of
    decades between the two values and with ``num_modes``. It lies between 2
    and 12. :attr:`power` reports it.

    :class:`~yonderdrake.Diethelm2008` is ``Cayley(n, power=2)`` and
    :class:`~yonderdrake.BirkSong` is ``Cayley(n, power=4)``.
    """

    _name = "Cayley"
    _reference = "doi:10.1007/s11075-008-9193-8, doi:10.1007/s00466-010-0510-4"

    def __init__(
        self,
        num_modes: int,
        *,
        power: float | None = None,
        t_final: float | None = None,
        min_step: float | None = None,
        rate_scale: float | None = None,
    ) -> None:
        declared_range = t_final is not None or min_step is not None
        if power is not None and declared_range:
            raise ValueError("give either power or the t_final and min_step pair")
        if power is None and not declared_range:
            raise ValueError("Cayley requires power, or t_final together with min_step")
        super().__init__(
            num_modes, rate_scale=1.0 if rate_scale is None else rate_scale
        )
        if declared_range:
            if t_final is None or min_step is None:
                raise ValueError("t_final and min_step must be given together")
            final = _positive_finite(t_final, "t_final")
            step = _positive_finite(min_step, "min_step")
            if step >= final:
                raise ValueError("min_step must be smaller than t_final")
            self._power = _cayley_power_for_range(final, step, self.num_modes)
            if rate_scale is None:
                # The map is symmetric about the rate one, and the times of
                # the run ask for the rates from 1 / t_final to 1 / min_step.
                # Their geometric mean puts the two windows on each other,
                # whatever the unit of time.
                self._rate_scale = 1.0 / (sqrt(step) * sqrt(final))
        else:
            chosen = _positive_finite(power, "power")
            if chosen == _CAYLEY_DEGENERATE_POWER:
                raise ValueError(
                    "power=1 places the Jacobi exponents on the degenerate "
                    "alpha + beta = -1 recurrence; every other positive "
                    "power is supported"
                )
            self._power = chosen

    @property
    def power(self) -> float:
        """The exponent :math:`p` of the Cayley map."""
        return self._power

    def _jacobi_exponents(self, alpha: float) -> tuple[float, float]:
        return (
            self._power * alpha - 1.0,
            self._power * (1.0 - alpha) - 1.0,
        )

    def _native_coefficients(
        self,
        alpha: float,
        nodes: FloatArray,
        quadrature_weights: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        denominator = 1.0 + nodes
        rates = np.power((1.0 - nodes) / denominator, self._power)
        weights = (
            (2.0 * self._power * sin(pi * alpha) / pi)
            * quadrature_weights
            / np.power(denominator, self._power)
        )
        return rates, weights

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the representation as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary is the metadata of
            ``spectrum(alpha)``, which includes the quadrature nodes.

        Returns
        -------
        dict
            The settings. The stepper stores ``describe(alpha)`` in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`.
        """
        described = super().describe(alpha)
        described["power"] = self._power
        if alpha is None:
            described["configurable_parameters"] = ("power", "rate_scale")
        return described


class Jacobi(_JacobiRepresentation):
    r"""Select Gauss-Jacobi memory modes with two map exponents.

    The rates are :math:`(1 - x)^{\sigma}/(1 + x)^{\rho}` at the Gauss-Jacobi
    nodes :math:`x`. A larger ``sigma`` extends the low-rate end, and a larger
    ``rho`` extends the high-rate end (:ref:`diffusive-representations`). The
    class has no automatic choice of the exponents.

    Parameters
    ----------
    num_modes : int
        The number of memory modes, from 1 through 16,384.
    sigma : float
        The exponent :math:`\sigma`, finite and positive.
    rho : float
        The exponent :math:`\rho`, finite and positive.
    rate_scale : float, default 1.0
        A positive factor that multiplies every rate. The weights change with
        it, so the modes approximate the same kernel on a shifted rate range.
        For a run far shorter or longer than one time unit, pass the inverse
        of its length (:ref:`time-units`).

    Attributes
    ----------
    num_modes : int
        The number of memory modes.

    Raises
    ------
    TypeError
        If ``num_modes`` is not an integer, or if ``rate_scale``, ``sigma`` or
        ``rho`` is not a real number.
    ValueError
        If ``num_modes`` is below 1 or above 16,384, or if ``rate_scale``,
        ``sigma`` or ``rho`` is not finite and positive.

    Warns
    -----
    ModeCountAdvisoryWarning
        If ``num_modes`` exceeds 256.

    Notes
    -----
    ``Jacobi(n, sigma=p, rho=p)`` gives the modes of ``Cayley(n, power=p)``.
    """

    _name = "Jacobi"
    _reference = "doi:10.1109/ICFDA58234.2023.10153228"

    def __init__(
        self,
        num_modes: int,
        *,
        sigma: float,
        rho: float,
        rate_scale: float = 1.0,
    ) -> None:
        super().__init__(num_modes, rate_scale=rate_scale)
        self._sigma = _positive_finite(sigma, "sigma")
        self._rho = _positive_finite(rho, "rho")

    @property
    def sigma(self) -> float:
        r"""The exponent :math:`\sigma` of the low-rate end of the map."""
        return self._sigma

    @property
    def rho(self) -> float:
        r"""The exponent :math:`\rho` of the high-rate end of the map."""
        return self._rho

    def _jacobi_exponents(self, alpha: float) -> tuple[float, float]:
        return (
            self._sigma * alpha - 1.0,
            self._rho * (1.0 - alpha) - 1.0,
        )

    def _native_coefficients(
        self,
        alpha: float,
        nodes: FloatArray,
        quadrature_weights: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        one_minus = 1.0 - nodes
        one_plus = 1.0 + nodes
        rates = np.power(one_minus, self._sigma) / np.power(
            one_plus,
            self._rho,
        )
        weights = (
            (sin(pi * alpha) / pi)
            * quadrature_weights
            * np.power(one_plus, -self._rho)
            * (self._sigma * one_plus + self._rho * one_minus)
        )
        return rates, weights

    def spectrum(self, alpha: float) -> DiffusiveSpectrum:
        r"""Return the rates and weights of the memory modes for one order.

        Parameters
        ----------
        alpha : float
            The order :math:`\alpha`, with :math:`0 < \alpha < 1`.

        Returns
        -------
        ~yonderdrake.time.representations.core.DiffusiveSpectrum
            The rates in increasing order, the weights, and the metadata.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number.
        ValueError
            If ``alpha`` lies outside :math:`(0, 1)`.
        ValueError
            If :math:`\sigma\alpha + \rho(1 - \alpha) = 1`, where the Gauss-Jacobi
            recurrence degenerates.
        """
        order = _validate_alpha(alpha)
        exponent_sum = self._sigma * order + self._rho * (1.0 - order)
        if abs(exponent_sum - 1.0) <= _JACOBI_DEGENERACY_TOLERANCE:
            raise ValueError(
                f"Jacobi(sigma={self._sigma}, rho={self._rho}) is "
                f"degenerate at alpha={order}"
            )
        return super().spectrum(order)

    def describe(self, alpha: float | None = None) -> dict[str, Any]:
        r"""Return the settings of the representation as a dictionary.

        Parameters
        ----------
        alpha : float, optional
            An order :math:`\alpha`. When given, the dictionary is the metadata of
            ``spectrum(alpha)``, which includes the quadrature nodes.

        Returns
        -------
        dict
            The settings. The stepper stores ``describe(alpha)`` in a checkpoint and
            compares it with its own representation on restore.

        Raises
        ------
        TypeError
            If ``alpha`` is given and is not a real number.
        ValueError
            If ``alpha`` is given and lies outside :math:`(0, 1)`.
        ValueError
            If ``alpha`` is given and :math:`\sigma\alpha + \rho(1 - \alpha) = 1`.
        """
        described = super().describe(alpha)
        described["rho"] = self._rho
        described["sigma"] = self._sigma
        if alpha is None:
            described["configurable_parameters"] = (
                "sigma",
                "rho",
                "rate_scale",
            )
        return described


class Diethelm2008(_JacobiRepresentation):
    """Select the Gauss-Jacobi memory modes of Diethelm (2008).

    The class is :class:`~yonderdrake.Cayley` with ``power=2``
    (:ref:`convenience-constructors`). It fits a narrow range of rates.

    Parameters
    ----------
    num_modes : int
        The number of memory modes, from 1 through 16,384.
    rate_scale : float, default 1.0
        A positive factor that multiplies every rate. The weights change with
        it, so the modes approximate the same kernel on a shifted rate range.
        For a run far shorter or longer than one time unit, pass the inverse
        of its length (:ref:`time-units`).

    Attributes
    ----------
    num_modes : int
        The number of memory modes.

    Raises
    ------
    TypeError
        If ``num_modes`` is not an integer, or if ``rate_scale`` is not a real
        number.
    ValueError
        If ``num_modes`` is below 1 or above 16,384, or if
        ``rate_scale`` is not finite and positive.

    Warns
    -----
    ModeCountAdvisoryWarning
        If ``num_modes`` exceeds 256.
    """

    _name = "Diethelm2008"
    _reference = "doi:10.1007/s11075-008-9193-8"

    def _jacobi_exponents(self, alpha: float) -> tuple[float, float]:
        transformed_order = 2.0 * alpha - 1.0
        return transformed_order, -transformed_order

    def _native_coefficients(
        self,
        alpha: float,
        nodes: FloatArray,
        quadrature_weights: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        denominator = 1.0 + nodes
        ratio = (1.0 - nodes) / denominator
        rates = np.square(ratio)
        weights = (
            (4.0 * sin(pi * alpha) / pi) * quadrature_weights / np.square(denominator)
        )
        return rates, weights


class BirkSong(_JacobiRepresentation):
    """Select the Gauss-Jacobi memory modes of Birk and Song (2010).

    The class is :class:`~yonderdrake.Cayley` with ``power=4``
    (:ref:`convenience-constructors`). :ref:`choosing-a-method` recommends it
    as the default representation.

    Parameters
    ----------
    num_modes : int
        The number of memory modes, from 1 through 16,384. The stepper stores
        one field for each memory mode of each marker.
    rate_scale : float, default 1.0
        A positive factor that multiplies every rate. The weights change with
        it, so the modes approximate the same kernel on a shifted rate range.
        For a run far shorter or longer than one time unit, pass the inverse
        of its length (:ref:`time-units`).

    Attributes
    ----------
    num_modes : int
        The number of memory modes.

    Raises
    ------
    TypeError
        If ``num_modes`` is not an integer, or if ``rate_scale`` is not a real
        number.
    ValueError
        If ``num_modes`` is below 1 or above 16,384, or if
        ``rate_scale`` is not finite and positive.

    Warns
    -----
    ModeCountAdvisoryWarning
        If ``num_modes`` exceeds 256.
    """

    _name = "BirkSong"
    _reference = "doi:10.1007/s00466-010-0510-4"

    def _jacobi_exponents(self, alpha: float) -> tuple[float, float]:
        transformed_order = 2.0 * alpha - 1.0
        return 2.0 * transformed_order + 1.0, 1.0 - 2.0 * transformed_order

    def _native_coefficients(
        self,
        alpha: float,
        nodes: FloatArray,
        quadrature_weights: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        denominator = 1.0 + nodes
        ratio = (1.0 - nodes) / denominator
        rates = np.power(ratio, 4)
        weights = (
            (8.0 * sin(pi * alpha) / pi) * quadrature_weights / np.power(denominator, 4)
        )
        return rates, weights
