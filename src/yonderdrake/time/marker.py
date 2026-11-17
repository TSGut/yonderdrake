"""Lazy public constructors for method-neutral time-memory UFL markers."""

from __future__ import annotations

from math import isfinite
from typing import Any


def CaputoDerivative(u: Any, alpha: Any) -> Any:
    r"""Mark the Caputo derivative of ``u`` of order ``alpha`` in a residual.

    The marker is a UFL operator with the shape of ``u``. It selects no
    discretization. :func:`~yonderdrake.TimeMemoryStepper` replaces it with
    the approximation of the representation. :ref:`time-derivatives` defines
    the derivative.

    Parameters
    ----------
    u : firedrake.Function
        The field that the stepper advances. The marker must wrap this field
        itself, and spatial operators go around the marker
        (:ref:`markers-wrap-the-stepped-field`).
    alpha : float or firedrake.Constant
        The order :math:`\alpha`, with :math:`0 < \alpha < 1`. The stepper
        reads the value at construction and rejects a later change.

    Returns
    -------
    ufl.core.operator.Operator
        The marker, for use in the residual ``F`` of
        :func:`~yonderdrake.TimeMemoryStepper`.

    Raises
    ------
    ValueError
        If ``alpha`` has a nonscalar UFL shape.

    Notes
    -----
    The checks that the marker wraps ``u`` and that :math:`0 < \alpha < 1`
    run when the stepper is constructed.
    """
    from yonderdrake.time._ufl_marker import CaputoDerivativeMarker

    return CaputoDerivativeMarker(u, alpha)


def RiemannLiouvilleDerivative(u: Any, alpha: Any) -> Any:
    r"""Mark the left Riemann-Liouville derivative of ``u`` of order ``alpha``.

    The stepper approximates the Caputo part with the representation and adds
    the initial-trace term :math:`u(t_0)(t-t_0)^{-\alpha}/\Gamma(1-\alpha)`
    in closed form (:ref:`riemann-liouville-initial-trace`).

    Parameters
    ----------
    u : firedrake.Function
        The field that the stepper advances. The marker must wrap this field
        itself (:ref:`markers-wrap-the-stepped-field`).
    alpha : float or firedrake.Constant
        The order :math:`\alpha`, with :math:`0 < \alpha < 1`. The stepper
        reads the value at construction and rejects a later change.

    Returns
    -------
    ufl.core.operator.Operator
        The marker, for use in the residual ``F`` of
        :func:`~yonderdrake.TimeMemoryStepper`.

    Raises
    ------
    ValueError
        If ``alpha`` has a nonscalar UFL shape.

    Notes
    -----
    Construction of the stepper records the lower limit :math:`t_0` and the
    trace :math:`u(t_0)` from the values of ``t`` and ``u`` at that moment.
    ``reset(u0, t0=...)`` on the stepper replaces both.
    :class:`~yonderdrake.AlikhanovL21Sigma` rejects this marker.
    """
    from yonderdrake.time._ufl_marker import RiemannLiouvilleDerivativeMarker

    return RiemannLiouvilleDerivativeMarker(u, alpha)


def ExponentialMemory(u: Any, decay_rate: Any) -> Any:
    r"""Mark the exponential memory of ``u`` with rate ``decay_rate``.

    The marker stands for
    :math:`\int_{t_0}^{t} e^{-\lambda(t-\tau)} u'(\tau)\,d\tau` with
    :math:`\lambda` equal to ``decay_rate`` (:ref:`exponential-memory`). The
    stepper stores one field for each marker and needs no representation for
    it.

    Parameters
    ----------
    u : firedrake.Function
        The field that the stepper advances. The marker must wrap this field
        itself (:ref:`markers-wrap-the-stepped-field`).
    decay_rate : float or firedrake.Constant
        The rate :math:`\lambda`, finite and positive. The stepper reads the
        value at construction and rejects a later change.

    Returns
    -------
    ufl.core.operator.Operator
        The marker, for use in the residual ``F`` of
        :func:`~yonderdrake.TimeMemoryStepper`.

    Raises
    ------
    ValueError
        If ``decay_rate`` has a nonscalar UFL shape.

    Notes
    -----
    The operator is zero at :math:`t = t_0`. If it is the leading time
    operator of the equation, the rest of the residual must vanish for the
    initial data. The stepper emits
    :class:`~yonderdrake.ExponentialMemoryCompatibilityWarning` as a reminder.

    The direct methods and :class:`~yonderdrake.SineDiffusive` reject a
    residual that contains this marker (:ref:`supported-combinations`).
    """
    from yonderdrake.time._ufl_marker import ExponentialMemoryMarker

    return ExponentialMemoryMarker(u, decay_rate)


def CaputoFabrizioOperator(
    u: Any,
    alpha: Any,
    *,
    normalization: Any = 1.0,
) -> Any:
    r"""Return the Caputo-Fabrizio operator as a rescaled exponential memory.

    The result is
    :math:`\frac{B}{1-\alpha}\,\mathcal{E}_{\alpha/(1-\alpha)}u` with
    :math:`B` equal to ``normalization``, where :math:`\mathcal{E}_\lambda`
    is the operator of :func:`~yonderdrake.ExponentialMemory`
    (:ref:`exponential-memory`). The kernel is bounded and does not follow a
    power law.

    Parameters
    ----------
    u : firedrake.Function
        The field that the stepper advances.
    alpha : float
        The parameter :math:`\alpha`, with :math:`0 < \alpha < 1`.
    normalization : float, default 1.0
        The constant :math:`B(\alpha)`, finite and positive.

    Returns
    -------
    ufl.core.expr.Expr
        A scalar multiple of an :func:`~yonderdrake.ExponentialMemory`
        marker, for use in the residual ``F`` of
        :func:`~yonderdrake.TimeMemoryStepper`.

    Raises
    ------
    TypeError
        If ``alpha`` or ``normalization`` does not convert to ``float``.
    ValueError
        If ``alpha`` is outside the open interval :math:`(0, 1)`, or if
        ``normalization`` is not finite and positive.
    """
    try:
        order = float(alpha)
    except (TypeError, ValueError) as error:
        raise TypeError("alpha must be a real scalar") from error
    if not 0.0 < order < 1.0:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    try:
        scale = float(normalization)
    except (TypeError, ValueError) as error:
        raise TypeError("normalization must be a real scalar") from error
    if not isfinite(scale) or scale <= 0.0:
        raise ValueError("normalization must be finite and positive")
    return (scale / (1.0 - order)) * ExponentialMemory(
        u,
        order / (1.0 - order),
    )
