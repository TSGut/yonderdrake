"""Public choices for fractional time formulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Recurrence:
    """Select the eliminated recurrence for a positive-rate representation.

    The stepper updates each memory mode with an exact exponential formula and
    solves for ``u`` alone (:ref:`time-stepping`). It is the default formulation
    of every positive-rate representation and of a residual with only
    :func:`~yonderdrake.ExponentialMemory` markers.

    Parameters
    ----------
    interpolant : {'quadratic', 'linear'}, default 'quadratic'
        The interpolation of ``u`` in time that the mode update integrates
        exactly. ``'quadratic'`` stores one more field than ``'linear'``.
        :ref:`recurrence-convergence-orders` gives the convergence order of each.

    Raises
    ------
    ValueError
        If ``interpolant`` is neither ``'linear'`` nor ``'quadratic'``.
    """

    interpolant: str = "quadratic"

    def __post_init__(self) -> None:
        if self.interpolant not in {"linear", "quadratic"}:
            raise ValueError("interpolant must be 'linear' or 'quadratic'")

    def describe(self) -> dict[str, str]:
        """Return the settings of the formulation.

        Returns
        -------
        dict
            The keys ``'kind'`` and ``'interpolant'``. The stepper stores this
            dictionary in a checkpoint.
        """
        return {"kind": "recurrence", "interpolant": self.interpolant}


@dataclass(frozen=True, slots=True)
class Oscillator:
    """Select the two-field rotation of :class:`~yonderdrake.SineDiffusive`.

    The stepper stores a position field and a velocity field for each memory
    mode and rotates the pair exactly at each step
    (:ref:`sine-diffusive-oscillators`). The stepper selects this formulation
    when the representation is :class:`~yonderdrake.SineDiffusive`. Every other
    representation rejects it.
    """


@dataclass(frozen=True, slots=True)
class AuxiliaryODE:
    """Select the mixed problem that solves ``u`` and its memory modes together.

    The stepper solves one problem on :math:`V^{m+1}` for ``u`` and the
    :math:`m` memory modes, so PETSc sees each memory mode as a field
    (:ref:`time-stepping`). The ``appctx`` attribute of the stepper holds the
    field indices under the key ``'yonderdrake'``. Choose this formulation when
    a PETSc solver needs the memory modes as fields. It does not improve the
    accuracy of :class:`~yonderdrake.Recurrence`.

    Parameters
    ----------
    scheme : {'backward_euler', 'trapezoidal'}, default 'backward_euler'
        The time discretization of the memory-mode equations.

    Raises
    ------
    ValueError
        If ``scheme`` is neither ``'backward_euler'`` nor ``'trapezoidal'``.

    Notes
    -----
    :func:`~yonderdrake.TimeMemoryStepper` accepts this formulation for one
    marker on a scalar field, with a positive-rate representation.
    """

    scheme: str = "backward_euler"

    def __post_init__(self) -> None:
        if self.scheme not in {"backward_euler", "trapezoidal"}:
            raise ValueError("scheme must be 'backward_euler' or 'trapezoidal'")
