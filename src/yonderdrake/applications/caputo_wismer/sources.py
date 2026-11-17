"""Time-dependent sources for Caputo-Wismer propagation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

SourceRegion = Literal["volume", "boundary"]


@dataclass(frozen=True, slots=True, kw_only=True)
class CaputoWismerSource:
    """Describe a source as a spatial profile times a time signal.

    Pass the object in ``sources`` to
    :class:`~yonderdrake.applications.CaputoWismerModel`. The classmethods
    :meth:`volume` and :meth:`boundary` set ``region``. The object stores each
    parameter as an attribute of the same name. Every parameter is
    keyword-only.

    Parameters
    ----------
    profile : ufl.core.expr.Expr
        The spatial profile.
    signal : numpy.ndarray
        One value for each time of the model, time zero included: an array of
        shape ``(num_steps + 1,)``.
    region : {'volume', 'boundary'}, default 'volume'
        ``'volume'`` integrates the profile over the domain. ``'boundary'``
        integrates it over the boundary.
    boundary_id : int or tuple of int, optional
        The marker of the part of the boundary that carries a boundary source.
        ``None`` selects the whole boundary.

    Notes
    -----
    The class checks no value.
    :class:`~yonderdrake.applications.CaputoWismerModel` checks the source.
    """

    profile: Any
    signal: Any
    region: SourceRegion = "volume"
    boundary_id: Any = None

    @classmethod
    def volume(cls, profile: Any, signal: Any) -> CaputoWismerSource:
        """Build a volume source.

        Parameters
        ----------
        profile : ufl.core.expr.Expr
            The spatial profile.
        signal : numpy.ndarray
            One value for each time of the model, an array of shape
            ``(num_steps + 1,)``.

        Returns
        -------
        ~yonderdrake.applications.CaputoWismerSource
            A source with ``region='volume'``.
        """
        return cls(profile=profile, signal=signal, region="volume")

    @classmethod
    def boundary(
        cls,
        profile: Any,
        signal: Any,
        *,
        boundary_id: Any = None,
    ) -> CaputoWismerSource:
        """Build a boundary source.

        The source supplies the data :math:`g` of the natural boundary condition or
        of a :class:`~yonderdrake.applications.CaputoWismerImpedanceBoundary`.

        Parameters
        ----------
        profile : ufl.core.expr.Expr
            The spatial profile.
        signal : numpy.ndarray
            One value for each time of the model, an array of shape
            ``(num_steps + 1,)``.
        boundary_id : int or tuple of int, optional
            The marker of the part of the boundary that carries the source.
            ``None`` selects the whole boundary.

        Returns
        -------
        ~yonderdrake.applications.CaputoWismerSource
            A source with ``region='boundary'``.
        """
        return cls(
            profile=profile,
            signal=signal,
            region="boundary",
            boundary_id=boundary_id,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CaputoWismerArraySource:
    """Describe a source that drives every sensor of an array with its own signal.

    The model injects the signals through
    :meth:`~yonderdrake.applications.SensorArray.adjoint_covector`. Pass the
    object in ``sources`` to
    :class:`~yonderdrake.applications.CaputoWismerModel`. The object stores
    each parameter as an attribute of the same name. Every parameter is
    keyword-only.

    Parameters
    ----------
    array : ~yonderdrake.applications.SensorArray
        The sensor array, on the space of the model.
    signals : numpy.ndarray
        The signals, an array of shape ``(num_steps + 1, num_sensors)`` with
        one row for each time of the model.

    Notes
    -----
    The class checks no value.
    :class:`~yonderdrake.applications.CaputoWismerModel` checks the source.
    """

    array: Any
    signals: Any


@dataclass(frozen=True, slots=True, kw_only=True)
class CaputoWismerImpedanceBoundary:
    r"""Describe a first-order impedance condition on the boundary.

    The condition is :math:`\rho^{-1}\partial_n p + \eta\,p_t = g` with the
    coefficient :math:`\eta`. The value :math:`\eta = 1/(\rho c)` absorbs a
    plane wave that leaves a homogeneous medium at normal incidence. The object
    stores each parameter as an attribute of the same name. Every parameter is
    keyword-only.

    Parameters
    ----------
    coefficient : float or ufl.core.expr.Expr
        The coefficient :math:`\eta`.
    boundary_id : int or tuple of int, optional
        The marker of the part of the boundary that carries the condition.
        ``None`` selects the whole boundary.

    Notes
    -----
    The class checks no value.
    """

    coefficient: Any
    boundary_id: Any = None


__all__ = [
    "CaputoWismerArraySource",
    "CaputoWismerImpedanceBoundary",
    "CaputoWismerSource",
    "SourceRegion",
]
