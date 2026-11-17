"""Shared lifecycle operations for time-memory steppers."""

from __future__ import annotations

from collections.abc import Iterable
from math import gamma, isclose, isfinite
from typing import Any

# Firedrake names continuous Lagrange "Q" on quadrilateral and hexahedral cells.
_CONTINUOUS_LAGRANGE = frozenset({"Lagrange", "Q"})


def riemann_liouville_trace_scale(elapsed: float, alpha: float) -> float:
    """Return the exact coefficient of ``u(t0)`` in the initialized derivative.

    For a function with classical trace ``u(t0)`` the left Riemann-Liouville
    derivative equals its Caputo derivative plus
    ``u(t0) (t - t0)^(-alpha) / Gamma(1 - alpha)``. Every stepper adds this
    term exactly, whichever discretization it uses for the Caputo part.
    """
    if not isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(
            "Riemann-Liouville evaluation time must exceed its lower limit"
        )
    return float(elapsed ** (-alpha) / gamma(1.0 - alpha))


def read_marker_parameter(operand: Any, operator_kind: str) -> float:
    """Read a marker's ``alpha`` or ``decay_rate`` operand as a validated float."""
    name = "decay_rate" if operator_kind == "exponential_memory" else "alpha"
    try:
        value = float(operand)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if operator_kind == "exponential_memory":
        if not isfinite(value) or value <= 0.0:
            raise ValueError("decay_rate must be finite and positive")
        return value
    if not isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    return value


class StepperLifecycle:
    """Argument validation and solver counters shared by every stepper."""

    _term_values: tuple[Any, ...]
    _term_values_current: bool

    def _create_term_values(self, fd: Any, space: Any, count: int) -> None:
        self._term_values = tuple(
            fd.Function(space, name=f"time_memory_term_value_{term:02d}")
            for term in range(count)
        )
        self._clear_term_values()

    def _clear_term_values(self, *, current: bool = True) -> None:
        """Zero the marker values; ``current=False`` marks them as unknown.

        A checkpoint does not hold the marker values, so a restore cannot
        recover them and ``term_values`` raises until the next accepted step.
        """
        for term_value in self._term_values:
            term_value.assign(0.0)
        self._term_values_current = current

    def _store_term_values(
        self,
        discrete_values: Iterable[Iterable[tuple[float, Any]]],
    ) -> None:
        """Keep the marker values of the step that was just accepted.

        ``discrete_values`` holds, for each marker, the ``(coefficient, field)``
        pairs whose weighted sum is the marker value. Call it after the solve
        and before the stored states move.
        """
        for term_value, pairs in zip(
            self._term_values,
            discrete_values,
            strict=True,
        ):
            with term_value.dat.vec_wo as target:
                target.set(0.0)
                for coefficient, field in pairs:
                    with field.dat.vec_ro as vector:
                        target.axpy(float(coefficient), vector)
        self._term_values_current = True

    @property
    def term_values(self) -> tuple[Any, ...]:
        """Copies of the value of each marker in the last accepted step.

        Each field is the discrete formula that replaced the marker in
        :attr:`transformed_residual`, evaluated with the accepted ``u``. The
        tuple has one field for each marker, in the order of ``parameters`` or
        ``alphas``. The fields are zero before the first step and after
        ``reset()``. With :class:`~yonderdrake.AlikhanovL21Sigma`, the value
        belongs to the time ``t + sigma dt`` of that step.

        Raises
        ------
        RuntimeError
            After ``restore_checkpoint()`` or ``load_checkpoint()``, until the
            next accepted step. A checkpoint does not hold these fields.
        """
        if not self._term_values_current:
            raise RuntimeError(
                "term_values is unknown after a checkpoint restore; it is "
                "available again after the next accepted step"
            )
        return tuple(term_value.copy(deepcopy=True) for term_value in self._term_values)

    def _read_step_size(self) -> float:
        try:
            step_size = float(self.dt)  # type: ignore[attr-defined]
        except (TypeError, ValueError) as error:
            raise TypeError("dt must be a real scalar") from error
        if not isfinite(step_size) or step_size <= 0.0:
            raise ValueError("dt must be finite and positive")
        return step_size

    def _read_time(self) -> float:
        try:
            time = float(self.t)  # type: ignore[attr-defined]
        except (TypeError, ValueError) as error:
            raise TypeError("t must be a real scalar") from error
        if not isfinite(time):
            raise ValueError("t must be finite")
        return time

    def _require_expected_time(self, expected: float | None) -> float:
        """Read ``t`` and reject a caller that did not advance it after the last step.

        The residual is evaluated at ``t + dt`` and the memory state at
        ``expected``; a stale ``t`` silently shifts every time-dependent term.
        """
        current = self._read_time()
        if expected is not None and not isclose(
            current,
            expected,
            rel_tol=1.0e-13,
            abs_tol=1.0e-14,
        ):
            hint = (
                ""
                if hasattr(self.t, "assign")  # type: ignore[attr-defined]
                else "; a plain number cannot be advanced, pass t as a "
                "Firedrake Constant"
            )
            raise RuntimeError(
                "t must be advanced after each successful step: expected "
                f"t={expected!r} but found t={current!r}{hint}"
            )
        return current

    def _require_assignable_time(self, *names: str) -> None:
        """Reject plain-number ``t``/``dt`` before a restore or reset mutates state.

        Construction accepts anything ``float()`` reads, but writing a
        checkpoint time back needs ``Constant.assign``.
        """
        for name in names:
            if not hasattr(getattr(self, name), "assign"):
                raise TypeError(
                    f"{name} must be a Firedrake Constant to restore or reset "
                    "the stepper time"
                )

    def _reset_solver_counters(self) -> None:
        self._solve_count = 0
        self._failure_count = 0
        self._nonlinear_iterations = 0
        self._linear_iterations = 0

    def invalidate_jacobian(self) -> None:
        """Discard the nonlinear solver of the stepper.

        The next ``advance()`` builds a new
        :class:`~firedrake.variational_solver.NonlinearVariationalSolver`, which
        assembles the Jacobian again. The state and the counters stay unchanged.
        """
        self._rebuild_solver = True
