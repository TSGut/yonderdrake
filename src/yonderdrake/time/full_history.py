"""Direct full-history fractional time stepping."""

from __future__ import annotations

import warnings
from functools import cache, lru_cache
from math import fsum, gamma, isclose, isfinite
from typing import Any

import numpy as np
from scipy.linalg import qr, solve_triangular

from yonderdrake._firedrake import (
    hold_petsc_world_communicator,
    require_real_float64_petsc,
)
from yonderdrake.time._stepper_lifecycle import (
    _CONTINUOUS_LAGRANGE,
    StepperLifecycle,
    read_marker_parameter,
    riemann_liouville_trace_scale,
)
from yonderdrake.time.checkpointing import (
    inspect_checkpoint_file,
    load_checkpoint_file,
    save_checkpoint_file,
    stepper_metadata,
    validate_stepper_metadata,
)
from yonderdrake.time.representations import (
    AlikhanovL21Sigma,
    FullHistory,
    LubichCQ,
    StartingCorrectionAdvisoryWarning,
    validate_checkpoint_representation,
)
from yonderdrake.time.representations.core import _STARTING_CONDITION_ADVISORY


def _lubich_cq_weights(
    alpha: float,
    order: str,
    count: int,
    *,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Return the first ``count`` coefficients of the BDF symbol to ``alpha``.

    ``start`` continues a prefix computed earlier instead of restarting the
    recurrence from the first coefficient.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    symbol: tuple[float, ...]
    if order == "bdf1":
        symbol = (1.0, -1.0)
    elif order == "bdf2":
        symbol = (1.5, -2.0, 0.5)
    else:
        raise ValueError("order must be 'bdf1' or 'bdf2'")
    weights = np.empty(count, dtype=np.float64)
    known = 0
    if start is not None:
        known = min(int(start.size), count)
        weights[:known] = start[:known]
    if count == 0:
        return weights
    if known == 0:
        weights[0] = symbol[0] ** alpha
        known = 1
    # Miller's power-series recurrence avoids the cancellation of extracting
    # coefficients with an FFT on a circle.
    for index in range(known, count):
        numerator = 0.0
        for lag in range(1, min(index, len(symbol) - 1) + 1):
            numerator += (
                ((alpha + 1.0) * lag - index) * symbol[lag] * weights[index - lag]
            )
        weights[index] = numerator / (index * symbol[0])
    return weights


@cache
def _lubich_starting_factors(
    alpha: float,
    num_corrections: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Cache float64 QR factors for every active correction system."""
    factors = []
    condition = 1.0
    for active in range(1, num_corrections + 1):
        indices = np.arange(1, active + 1, dtype=np.float64)
        exponents = alpha * indices
        matrix = np.power(indices[None, :], exponents[:, None])
        condition = float(np.linalg.cond(matrix, p=np.inf))
        orthogonal, triangular = qr(
            matrix,
            mode="economic",
            check_finite=False,
        )
        transpose = np.asarray(orthogonal.T)
        transpose.setflags(write=False)
        triangular.setflags(write=False)
        factors.append((transpose, triangular))
    if condition > _STARTING_CONDITION_ADVISORY:
        warnings.warn(
            f"LubichCQ num_corrections={num_corrections} gives condition "
            f"{condition:.2e} at alpha={alpha}; float64 correction accuracy "
            "may be reduced.",
            StartingCorrectionAdvisoryWarning,
            stacklevel=3,
        )
    return tuple(factors)


def _lubich_starting_weights(
    alpha: float,
    cq_weights: np.ndarray,
    step: int,
    num_corrections: int,
) -> np.ndarray:
    """Solve Lubich's power-exact starting system at one time level."""
    active = min(step, num_corrections)
    if active == 0:
        return np.empty(0, dtype=np.float64)
    if cq_weights.shape != (step + 1,):
        raise ValueError("cq_weights must contain coefficients 0 through step")

    right = np.empty(active, dtype=np.float64)
    for row in range(active):
        exponent = (row + 1) * alpha
        exact = (
            gamma(exponent + 1.0)
            / gamma(exponent + 1.0 - alpha)
            * step ** (exponent - alpha)
        )
        uncorrected = fsum(
            float(cq_weights[step - sample]) * sample**exponent
            for sample in range(1, step + 1)
        )
        right[row] = exact - uncorrected
    transpose, triangular = _lubich_starting_factors(
        alpha,
        num_corrections,
    )[active - 1]
    result = solve_triangular(
        triangular,
        transpose @ right,
        check_finite=False,
    )
    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Lubich starting weights are not finite for "
            f"alpha={alpha}, step={step}, and num_corrections={num_corrections}"
        )
    return result


def _alikhanov_b_coefficient(alpha: float, lag: int) -> float:
    """Evaluate one L2-1-sigma quadratic correction without cancellation."""
    sigma = 1.0 - 0.5 * alpha
    center = lag + sigma - 0.5
    half_width = 0.5 / center
    first_power = 1.0 - alpha
    second_power = 2.0 - alpha
    first_binomial = 1.0
    second_binomial = 1.0
    power = 1.0
    scaled = 0.0
    for degree in range(1, 257):
        power *= half_width
        first_binomial *= (first_power - degree + 1.0) / degree
        second_binomial *= (second_power - degree + 1.0) / degree
        term = 0.0
        if degree > 1 and degree % 2 == 0:
            term -= first_binomial * power
        elif degree > 1:
            term += 2.0 * center / second_power * second_binomial * power
        scaled += term
        if degree > 12 and abs(term) <= 2.0e-17 * max(abs(scaled), 1.0):
            break
    return float(center**first_power * scaled)


_ALIKHANOV_BLOCK = 1024


class _AlikhanovCoefficients:
    """The L2-1-sigma coefficients ``a`` and ``b`` of one order, by lag.

    The coefficients depend on the lag only, so every step of a run reads the
    same table. The table grows by whole blocks of lags. An entry then comes
    from the same array operation whichever step asks for it first, and a
    restarted run reads the same bits as an uninterrupted one.
    """

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.a = np.empty(0, dtype=np.float64)
        self.b = np.empty(0, dtype=np.float64)

    def reserve(self, count: int) -> None:
        """Hold the coefficients of the lags 0 through ``count - 1``."""
        alpha = self.alpha
        sigma = 1.0 - 0.5 * alpha
        power = 1.0 - alpha
        a_blocks = [self.a]
        b_blocks = [self.b]
        for start in range(self.a.size, count, _ALIKHANOV_BLOCK):
            lags = np.arange(start, start + _ALIKHANOV_BLOCK, dtype=np.float64)
            # Lag zero has its own formula, so the first block starts at one.
            first = 1 if start == 0 else 0
            upper = lags[first:] + sigma
            lower = lags[first:] - 1.0 + sigma
            a = np.empty(_ALIKHANOV_BLOCK, dtype=np.float64)
            b = np.zeros(_ALIKHANOV_BLOCK, dtype=np.float64)
            if start == 0:
                a[0] = sigma**power
            a[first:] = np.power(upper, power) * (
                -np.expm1(power * np.log(lower / upper))
            )
            b[first:] = [
                _alikhanov_b_coefficient(alpha, lag)
                for lag in range(start + first, start + _ALIKHANOV_BLOCK)
            ]
            a_blocks.append(a)
            b_blocks.append(b)
        if len(a_blocks) > 1:
            self.a = np.concatenate(a_blocks)
            self.b = np.concatenate(b_blocks)


@lru_cache(maxsize=16)
def _alikhanov_coefficients(alpha: float) -> _AlikhanovCoefficients:
    return _AlikhanovCoefficients(alpha)


def _alikhanov_increment_weights(alpha: float, step: int) -> np.ndarray:
    """Return L2-1-sigma weights ordered from oldest to current increment."""
    if step < 1:
        raise ValueError("step must be positive")
    level = step - 1
    coefficients = _alikhanov_coefficients(float(alpha))
    coefficients.reserve(level + 1)
    a = coefficients.a
    b = coefficients.b
    if level == 0:
        return np.asarray([a[0]], dtype=np.float64)

    by_lag = np.empty(level + 1, dtype=np.float64)
    by_lag[0] = a[0] + b[1]
    if level > 1:
        by_lag[1:level] = a[1:level] + b[2 : level + 1] - b[1:level]
    by_lag[level] = a[level] - b[level]
    return by_lag[::-1]


def _uniform_width(times: list[float]) -> float | None:
    """Return the shared width of a uniform time grid, else ``None``."""
    widths = np.diff(np.asarray(times, dtype=np.float64))
    if widths.size == 0 or not np.allclose(
        widths,
        widths[0],
        rtol=1.0e-13,
        atol=1.0e-14,
    ):
        return None
    return float(widths[0])


class FullHistoryStepper(StepperLifecycle):
    """Advance ``u`` with the L1 method on the stored history.

    :func:`~yonderdrake.TimeMemoryStepper` returns this class for
    :class:`~yonderdrake.FullHistory`.
    Construct it with :func:`~yonderdrake.TimeMemoryStepper`, which documents
    the arguments. The stepper stores the increment of ``u`` of every accepted step.

    Attributes
    ----------
    F, representation, t, dt, u, bcs
        The arguments of :func:`~yonderdrake.TimeMemoryStepper`.
    formulation : None
        A direct method has no formulation.
    alphas : tuple of float
        The order of each marker.
    """

    def __init__(
        self,
        F: Any,
        representation: FullHistory | LubichCQ,
        t: Any,
        dt: Any,
        u: Any,
        *,
        formulation: Any = None,
        u0: Any = None,
        bcs: Any = None,
        solver_parameters: Any = None,
        appctx: Any = None,
    ) -> None:
        try:
            import firedrake as fd
        except ImportError as error:
            raise RuntimeError(
                "TimeMemoryStepper requires an active Firedrake environment"
            ) from error
        require_real_float64_petsc()
        from yonderdrake.time._ufl_marker import (
            RiemannLiouvilleDerivativeMarker,
            find_fractional_derivative_markers,
        )

        markers = find_fractional_derivative_markers(F)
        if not markers:
            raise ValueError(
                "the full-history stepper requires at least one "
                "fractional derivative marker"
            )
        if any(marker.field is not u for marker in markers):
            raise ValueError(
                "every fractional derivative marker must wrap the stepper solution u"
            )
        element = u.function_space().ufl_element()
        if element.family() not in _CONTINUOUS_LAGRANGE:
            raise NotImplementedError(
                f"{type(representation).__name__} stepping supports "
                "continuous Lagrange spaces only"
            )
        hold_petsc_world_communicator(u.function_space().mesh().comm)

        self._fd = fd
        self.F = F
        self.representation: Any = representation
        self.formulation = formulation
        self.t = t
        self.dt = dt
        self.u = u
        self.bcs = bcs
        self._solver_parameters = dict(solver_parameters or {})
        self._appctx = dict(appctx or {})
        self._markers = markers
        self._alpha_operands = tuple(marker.alpha for marker in markers)
        self._operator_kinds = tuple(
            (
                "riemann_liouville"
                if isinstance(marker, RiemannLiouvilleDerivativeMarker)
                else "caputo"
            )
            for marker in markers
        )
        self.alphas = self._read_alphas()
        self._space = u.function_space()

        if u0 is not None:
            self.u.assign(u0)
        self._previous = fd.Function(self._space, name="caputo_previous")
        self._previous.assign(self.u)
        self._initial = fd.Function(self._space, name="fractional_initial")
        self._initial.assign(self.u)
        self._committed_u = fd.Function(self._space, name="caputo_committed")
        self._history_terms = tuple(
            fd.Function(
                self._space,
                name=f"caputo_history_term_{term:02d}",
            )
            for term in range(len(markers))
        )
        for history_term in self._history_terms:
            history_term.assign(0.0)
        self._implicit_weights = tuple(fd.Constant(0.0) for _ in markers)
        self._initial_trace_terms = tuple(
            fd.Function(
                self._space,
                name=f"fractional_initial_trace_term_{term:02d}",
            )
            for term in range(len(markers))
        )
        for initial_trace_term in self._initial_trace_terms:
            initial_trace_term.assign(0.0)
        self._create_term_values(fd, self._space, len(markers))
        self._transformed_residual = self._build_transformed_residual()

        initial_time = self._read_time()
        self._times = [initial_time]
        self._local_shape = self.u.dat.data_ro.shape
        self._local_size = int(np.prod(self._local_shape, dtype=np.int64))
        self._history_values = np.empty(
            (0, self._local_size),
            dtype=np.float64,
        )
        self._history_count = 0
        self._solver: Any = None
        self._rebuild_solver = True
        self._last_step_size: float | None = None
        self._reset_solver_counters()

    def _marker_replacements(self) -> dict[Any, Any]:
        return {
            marker: (
                history_term
                + implicit_weight * (self.u - self._previous)
                + initial_trace_term
            )
            for marker, history_term, implicit_weight, initial_trace_term in zip(
                self._markers,
                self._history_terms,
                self._implicit_weights,
                self._initial_trace_terms,
                strict=True,
            )
        }

    def _accepted_marker_values(self) -> tuple[Any, ...]:
        """The terms of each marker formula, before ``_previous`` moves."""
        return tuple(
            (
                (1.0, history_term),
                (float(implicit_weight), self.u),
                (-float(implicit_weight), self._previous),
                (1.0, initial_trace_term),
            )
            for history_term, implicit_weight, initial_trace_term in zip(
                self._history_terms,
                self._implicit_weights,
                self._initial_trace_terms,
                strict=True,
            )
        )

    def _build_transformed_residual(self) -> Any:
        from yonderdrake.time._ufl_marker import (
            evaluate_form_at_end_time,
            replace_fractional_derivative_markers,
        )

        end_time_form = evaluate_form_at_end_time(self.F, self.t, self.dt)
        replacements = self._marker_replacements()
        return replace_fractional_derivative_markers(
            end_time_form,
            replacements.__getitem__,
        )

    def _ensure_history_capacity(self, required: int) -> None:
        current = self._history_values.shape[0]
        if current >= required:
            return
        capacity = max(required, 8 if current == 0 else 2 * current)
        expanded = np.empty((capacity, self._local_size), dtype=np.float64)
        if self._history_count:
            expanded[: self._history_count] = self._history_values[
                : self._history_count
            ]
        self._history_values = expanded

    def _assign_history_matvec(
        self,
        history_term: Any,
        weights: np.ndarray,
    ) -> None:
        if weights.shape != (self._history_count,):
            raise ValueError("history weights do not match the committed history")
        target = history_term.dat.data.reshape(-1)
        if self._history_count == 0:
            target.fill(0.0)
            return
        np.matmul(
            weights,
            self._history_values[: self._history_count],
            out=target,
        )

    def _read_alphas(self) -> tuple[float, ...]:
        return tuple(
            read_marker_parameter(operand, "caputo") for operand in self._alpha_operands
        )

    @staticmethod
    def _same_time(left: float, right: float) -> bool:
        return isclose(left, right, rel_tol=1.0e-13, abs_tol=1.0e-14)

    def _require_current_time(self) -> float:
        return self._require_expected_time(self._times[-1])

    def _build_solver(self) -> None:
        problem = self._fd.NonlinearVariationalProblem(
            self._transformed_residual,
            self.u,
            bcs=self.bcs,
        )
        self._solver = self._fd.NonlinearVariationalSolver(
            problem,
            solver_parameters=self._solver_parameters,
            appctx=self._appctx,
        )
        self._rebuild_solver = False

    def _prepare_step(self, current: float, step_size: float) -> float:
        target = current + step_size
        if not isfinite(target) or target <= current:
            raise ValueError("t + dt must be finite and greater than t")
        if len(self._times) != self._history_count + 1:
            raise RuntimeError("full-history state is inconsistent")

        starts = np.asarray(self._times[:-1], dtype=np.float64)
        ends = np.asarray(self._times[1:], dtype=np.float64)
        widths = ends - starts
        for kind, alpha, history_term, implicit_weight, initial_trace_term in zip(
            self._operator_kinds,
            self.alphas,
            self._history_terms,
            self._implicit_weights,
            self._initial_trace_terms,
            strict=True,
        ):
            power = 1.0 - alpha
            normalization = gamma(2.0 - alpha)
            if self._history_count:
                left_ages = target - starts
                right_ages = target - ends
                differences = np.power(left_ages, power) * (
                    -np.expm1(power * np.log(right_ages / left_ages))
                )
                weights = differences / (widths * normalization)
            else:
                weights = np.empty(0, dtype=np.float64)
            self._assign_history_matvec(history_term, weights)
            implicit_weight.assign(step_size ** (-alpha) / normalization)
            if kind == "riemann_liouville":
                initial_trace_term.assign(
                    riemann_liouville_trace_scale(target - self._times[0], alpha)
                    * self._initial
                )
        self._last_step_size = step_size
        return target

    def advance(self) -> None:
        """Solve for ``u`` at the end of the step and store its increment.

        The step starts at the current value of ``t`` and has the length of the
        current value of ``dt``. The method leaves ``t`` unchanged. Assign
        ``t + dt`` to ``t`` after the call.

        Raises
        ------
        RuntimeError
            If ``t`` differs from the time that the stepper expects. The expected
            time is the end of the last accepted step, or the initial time before
            the first step.
        RuntimeError
            If the ``alpha`` of a marker changed after construction.
        TypeError
            If ``dt`` is not a real number.
        ValueError
            If ``t`` is not finite, or if ``dt`` is not finite and positive.
        ValueError
            If ``t + dt`` is not a finite number above ``t``.
        ValueError
            For a method with a uniform timestep, if ``dt`` differs from the
            first step.

        Notes
        -----
        When the nonlinear solve fails, the method restores ``u`` and keeps the
        memory of the last accepted step. It then raises the exception of the
        solver again. ``solver_stats()['failures']`` counts these calls.
        """
        if self._read_alphas() != self.alphas:
            raise RuntimeError(
                "changing alpha after construction is unsupported; rebuild the stepper"
            )
        current = self._require_current_time()
        step_size = self._read_step_size()
        target = self._prepare_step(current, step_size)
        if self._rebuild_solver:
            self._build_solver()

        self._committed_u.assign(self.u)
        try:
            self._solver.solve()
        except Exception:
            self.u.assign(self._committed_u)
            self._failure_count += 1
            raise

        self._ensure_history_capacity(self._history_count + 1)
        self._history_values[self._history_count] = self.u.dat.data_ro.reshape(
            -1
        ) - self._previous.dat.data_ro.reshape(-1)
        self._history_count += 1
        self._times.append(target)
        self._store_term_values(self._accepted_marker_values())
        self._previous.assign(self.u)
        self._solve_count += 1
        self._nonlinear_iterations += self._solver.snes.getIterationNumber()
        self._linear_iterations += self._solver.snes.getLinearSolveIterations()

    @property
    def history(self) -> tuple[Any, ...]:
        """Copies of the stored increments of ``u``, one for each accepted step."""
        increments = []
        for index in range(self._history_count):
            increment = self._fd.Function(
                self._space,
                name=f"caputo_increment_{index:08d}",
            )
            increment.dat.data[:] = self._history_values[index].reshape(
                self._local_shape
            )
            increments.append(increment)
        return tuple(increments)

    @property
    def transformed_residual(self) -> Any:
        """The UFL residual in ``u`` that the stepper gives to Firedrake.

        Each marker is replaced by its discrete formula for the step.
        """
        return self._transformed_residual

    def solver_stats(self) -> dict[str, Any]:
        """Return the counters and the storage figures of the stepper.

        Returns
        -------
        dict
            A new dictionary with these keys:

            ``'solves'``
                The number of accepted steps.
            ``'failures'``
                The number of ``advance()`` calls whose nonlinear solve failed.
            ``'nonlinear_iterations'``, ``'linear_iterations'``
                The iteration totals of the accepted steps.
            ``'num_fractional_terms'``
                The number of markers in the residual.
            ``'history_steps'``
                The number of accepted steps in the stored history.
            ``'stored_history_fields'``
                The number of stored arrays that have the size of ``u``.
            ``'last_step_size'``
                The ``dt`` of the last step, or ``None`` before the first step.
        """
        return {
            "solves": self._solve_count,
            "failures": self._failure_count,
            "nonlinear_iterations": self._nonlinear_iterations,
            "linear_iterations": self._linear_iterations,
            "num_fractional_terms": len(self._markers),
            "history_steps": self._history_count,
            "stored_history_fields": self._history_count,
            "last_step_size": self._last_step_size,
        }

    def reset(self, u0: Any, t0: Any = None) -> None:
        """Start a new run from a new initial state.

        The method assigns ``u0`` to ``u`` and discards the stored history. The
        current time becomes the lower limit of every marker. The counters of
        :meth:`solver_stats` return to zero.

        Parameters
        ----------
        u0 : firedrake.Function or float
            The new initial state, a value that ``u.assign`` accepts.
        t0 : float, optional
            The new initial time. The method assigns it to ``t``. When omitted,
            the current value of ``t`` is the initial time.

        Raises
        ------
        TypeError
            If ``t0`` is given and ``t`` is not a :class:`~firedrake.constant.Constant`.
        """
        if t0 is not None:
            self._require_assignable_time("t")
        self.u.assign(u0)
        self._previous.assign(self.u)
        self._initial.assign(self.u)
        self._history_count = 0
        for history_term in self._history_terms:
            history_term.assign(0.0)
        for initial_trace_term in self._initial_trace_terms:
            initial_trace_term.assign(0.0)
        self._clear_term_values()
        if t0 is not None:
            self.t.assign(t0)
        self._times = [self._read_time()]
        self._last_step_size = None
        self._reset_solver_counters()

    def _formulation_metadata(self) -> dict[str, Any]:
        return {"kind": "recurrence", "interpolant": "linear"}

    def _checkpoint_metadata(self) -> dict[str, Any]:
        current = self._require_current_time()
        payload = stepper_metadata(
            kind="full_history",
            operator_kinds=self._operator_kinds,
            parameters=self.alphas,
            representations=[
                self.representation.describe(alpha) for alpha in self.alphas
            ],
            formulation=self._formulation_metadata(),
        )
        payload.update(
            {
                # A copy: the stepper appends to its own list in later steps.
                "times": list(self._times),
                "history_count": self._history_count,
                "time": current,
                "dt": float(self.dt),
                "stats": self.solver_stats(),
            }
        )
        return payload

    def checkpoint_state(self) -> dict[str, Any]:
        """Return the state of the stepper as a dictionary.

        The dictionary holds the settings of the stepper, ``t``, ``dt`` and the
        counters. It also holds the values of ``u`` and of the memory that this MPI
        rank owns. :meth:`restore_checkpoint` restores it. Use
        :meth:`save_checkpoint` to write a file (:doc:`/examples/checkpointing`).

        Returns
        -------
        dict
            A new dictionary of numbers, strings, lists and tuples.

        Raises
        ------
        RuntimeError
            If ``t`` differs from the time that the stepper expects. Assign
            ``t + dt`` to ``t`` after ``advance()`` before the call.
        """
        payload = self._checkpoint_metadata()
        payload.update(
            {
                "u": self.u.dat.data_ro.tolist(),
                "initial": self._initial.dat.data_ro.tolist(),
                "previous": self._previous.dat.data_ro.tolist(),
                "increments": [
                    self._history_values[index].reshape(self._local_shape).tolist()
                    for index in range(self._history_count)
                ],
            }
        )
        return payload

    def _checkpoint_file_fields(self) -> dict[str, Any]:
        fields = {
            "u": self.u,
            "initial": self._initial,
            "previous": self._previous,
        }
        for index, increment in enumerate(self.history):
            fields[f"increment_{index:08d}"] = increment
        return fields

    def save_checkpoint(self, checkpoint: Any, *, name: str = "state") -> None:
        """Save the state of the stepper in a Firedrake checkpoint file.

        The file stores ``u``, the memory, ``t``, ``dt``, the counters and the
        settings of the stepper (:doc:`/examples/checkpointing`). Call the method
        on all MPI ranks.

        Parameters
        ----------
        checkpoint : firedrake.CheckpointFile
            A file that is open for writing on the communicator of the mesh.
        name : str, default 'state'
            The name of the state in the file. It starts with a letter and holds
            letters, digits and underscores only.

        Raises
        ------
        ValueError
            If ``name`` is not a valid name, or if the file already holds a state
            with this name.
        RuntimeError
            If ``t`` differs from the time that the stepper expects. Assign
            ``t + dt`` to ``t`` after ``advance()`` before the call.
        """
        save_checkpoint_file(
            checkpoint,
            name=name,
            metadata=self._checkpoint_metadata(),
            fields=self._checkpoint_file_fields(),
        )

    def load_checkpoint(self, checkpoint: Any, *, name: str = "state") -> None:
        """Load a state that :meth:`save_checkpoint` wrote.

        Build the stepper on the mesh that ``checkpoint.load_mesh`` returns, with
        the residual and the settings of the saved stepper
        (:doc:`/examples/checkpointing`). The method assigns the stored time and
        timestep to ``t`` and ``dt``. Call it on all MPI ranks.

        Parameters
        ----------
        checkpoint : firedrake.CheckpointFile
            A file that is open for reading.
        name : str, default 'state'
            The name of the state in the file.

        Raises
        ------
        TypeError
            If ``t`` or ``dt`` is not a :class:`~firedrake.constant.Constant`.
        ValueError
            If ``name`` is not a valid name, or if the file holds no state with
            this name.
        ValueError
            If the state does not match the stepper. :meth:`restore_checkpoint`
            lists the conditions. The stepper stays unchanged.
        """
        metadata, _ = inspect_checkpoint_file(checkpoint, name=name)
        try:
            history_count = int(metadata["history_count"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("checkpoint history count is invalid") from error
        if history_count < 0:
            raise ValueError("checkpoint history count is invalid")
        expected_fields = ("u", "initial", "previous") + tuple(
            f"increment_{index:08d}" for index in range(history_count)
        )
        state, loaded = load_checkpoint_file(
            checkpoint,
            name=name,
            mesh=self._space.mesh(),
            expected_fields=expected_fields,
        )
        state["u"] = loaded["u"].dat.data_ro.tolist()
        state["initial"] = loaded["initial"].dat.data_ro.tolist()
        state["previous"] = loaded["previous"].dat.data_ro.tolist()
        state["increments"] = [
            loaded[f"increment_{index:08d}"].dat.data_ro.tolist()
            for index in range(history_count)
        ]
        self.restore_checkpoint(state)

    def _validate_checkpoint_times(self, times: list[float]) -> None:
        """Reject checkpoint time grids this stepper cannot continue from.

        Called before ``restore_checkpoint`` changes any state.
        """

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        """Restore a state that :meth:`checkpoint_state` returned.

        The method assigns the stored time and timestep to ``t`` and ``dt``. The
        next ``advance()`` builds a new nonlinear solver.

        Parameters
        ----------
        state : dict
            The dictionary from ``checkpoint_state()`` of a stepper with the same
            markers, representation and formulation, on the same mesh partition.

        Raises
        ------
        TypeError
            If ``t`` or ``dt`` is not a :class:`~firedrake.constant.Constant`.
        ValueError
            If the markers, the values of ``alpha``, the
            representation or the formulation of the state differ from the stepper.
        ValueError
            If a stored array does not have the local size of its field, or if a
            stored value is not finite.
        ValueError
            For a method with a uniform timestep, if the stored steps are not
            uniform.
        """
        self._require_assignable_time("t", "dt")
        representations = validate_stepper_metadata(
            state,
            kind="full_history",
            operator_kinds=self._operator_kinds,
            parameters=self.alphas,
        )
        formulation = dict(state.get("formulation") or {})
        if formulation != self._formulation_metadata():
            raise ValueError("checkpoint formulation does not match")
        for metadata, alpha in zip(
            representations,
            self.alphas,
            strict=True,
        ):
            validate_checkpoint_representation(
                metadata,
                self.representation,
                alpha,
            )

        increments = state.get("increments")
        if not isinstance(increments, list):
            raise ValueError("checkpoint history is invalid")
        try:
            history_count = int(state["history_count"])
            times = [float(value) for value in state["times"]]
            checkpoint_time = float(state["time"])
            checkpoint_dt = float(state["dt"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("checkpoint time metadata is invalid") from error
        if (
            history_count != len(increments)
            or len(times) != history_count + 1
            or not all(isfinite(value) for value in times)
            or any(
                right <= left
                for left, right in zip(
                    times[:-1],
                    times[1:],
                    strict=True,
                )
            )
            or not self._same_time(checkpoint_time, times[-1])
        ):
            raise ValueError("checkpoint history times are invalid")
        self._validate_checkpoint_times(times)
        if not isfinite(checkpoint_dt) or checkpoint_dt <= 0.0:
            raise ValueError("checkpoint dt must be finite and positive")

        physical = np.asarray(state.get("u"), dtype=np.float64)
        initial = np.asarray(state.get("initial"), dtype=np.float64)
        previous = np.asarray(state.get("previous"), dtype=np.float64)
        increment_arrays = [
            np.asarray(values, dtype=np.float64) for values in increments
        ]
        local_shape = self._local_shape
        if (
            physical.shape != local_shape
            or initial.shape != local_shape
            or previous.shape != local_shape
            or any(values.shape != local_shape for values in increment_arrays)
        ):
            raise ValueError("checkpoint history field has the wrong local shape")
        if not all(
            np.all(np.isfinite(values))
            for values in (physical, initial, previous, *increment_arrays)
        ):
            raise ValueError("checkpoint fields must contain finite values")

        try:
            stats = dict(state.get("stats") or {})
            solve_count = int(stats.get("solves", 0))
            failure_count = int(stats.get("failures", 0))
            nonlinear_iterations = int(stats.get("nonlinear_iterations", 0))
            linear_iterations = int(stats.get("linear_iterations", 0))
            last_step_size = stats.get("last_step_size")
            if last_step_size is not None:
                last_step_size = float(last_step_size)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("checkpoint solver statistics are invalid") from error
        if (
            solve_count != history_count
            or min(
                solve_count,
                failure_count,
                nonlinear_iterations,
                linear_iterations,
            )
            < 0
        ):
            raise ValueError("checkpoint solver statistics are invalid")
        if last_step_size is not None and (
            not isfinite(last_step_size) or last_step_size <= 0.0
        ):
            raise ValueError("checkpoint last step size must be finite and positive")

        self.u.dat.data[:] = physical
        self._initial.dat.data[:] = initial
        self._previous.dat.data[:] = previous
        self._history_values = np.empty(
            (history_count, self._local_size),
            dtype=np.float64,
        )
        for index, values in enumerate(increment_arrays):
            self._history_values[index] = values.reshape(-1)
        self._history_count = history_count
        self._times = times
        self.t.assign(checkpoint_time)
        self.dt.assign(checkpoint_dt)
        for history_term in self._history_terms:
            history_term.assign(0.0)
        for initial_trace_term in self._initial_trace_terms:
            initial_trace_term.assign(0.0)
        self._clear_term_values(current=False)
        self._solve_count = solve_count
        self._failure_count = failure_count
        self._nonlinear_iterations = nonlinear_iterations
        self._linear_iterations = linear_iterations
        self._last_step_size = last_step_size
        self._rebuild_solver = True


class LubichCQStepper(FullHistoryStepper):
    """Advance ``u`` with Lubich convolution quadrature.

    :func:`~yonderdrake.TimeMemoryStepper` returns this class for
    :class:`~yonderdrake.LubichCQ`. The class has the attributes and the
    methods of :class:`~yonderdrake.time.full_history.FullHistoryStepper`. It
    requires a uniform timestep: ``advance()`` raises :class:`ValueError` when
    ``dt`` differs from the first step.
    """

    representation: LubichCQ

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._uniform_step_size: float | None = None
        self._cq_weight_cache: dict[float, np.ndarray] = {}
        super().__init__(*args, **kwargs)

    def _weights_through(self, alpha: float, step: int) -> np.ndarray:
        cached = self._cq_weight_cache.get(alpha)
        if cached is None or cached.size <= step:
            cached = _lubich_cq_weights(
                alpha,
                self.representation.order,
                step + 1,
                start=cached,
            )
            self._cq_weight_cache[alpha] = cached
        return cached[: step + 1]

    def _prepare_step(self, current: float, step_size: float) -> float:
        target = current + step_size
        if not isfinite(target) or target <= current:
            raise ValueError("t + dt must be finite and greater than t")
        if len(self._times) != self._history_count + 1:
            raise RuntimeError("convolution-quadrature history is inconsistent")
        if self._uniform_step_size is None:
            self._uniform_step_size = step_size
        elif not self._same_time(step_size, self._uniform_step_size):
            raise ValueError("LubichCQ requires a uniform time step")

        step = self._history_count + 1
        corrections = self.representation.num_corrections
        assert corrections is not None
        for kind, alpha, history_term, implicit_weight, initial_trace_term in zip(
            self._operator_kinds,
            self.alphas,
            self._history_terms,
            self._implicit_weights,
            self._initial_trace_terms,
            strict=True,
        ):
            cq_weights = self._weights_through(alpha, step)
            increment_weights = np.cumsum(cq_weights[:-1])[::-1]
            starting = _lubich_starting_weights(
                alpha,
                cq_weights,
                step,
                corrections,
            )
            for increment_index in range(starting.size):
                increment_weights[increment_index] += float(
                    np.sum(starting[increment_index:])
                )
            scale = step_size ** (-alpha)
            self._assign_history_matvec(
                history_term,
                scale * increment_weights[:-1],
            )
            implicit_weight.assign(scale * increment_weights[-1])
            if kind == "riemann_liouville":
                initial_trace_term.assign(
                    riemann_liouville_trace_scale(target - self._times[0], alpha)
                    * self._initial
                )
        self._last_step_size = step_size
        return target

    def solver_stats(self) -> dict[str, Any]:
        """Return the counters and the storage figures of the stepper.

        Returns
        -------
        dict
            The keys of :meth:`FullHistoryStepper.solver_stats
            <yonderdrake.time.full_history.FullHistoryStepper.solver_stats>` and
            these keys:

            ``'history_method'``
                The ``order`` of the method, ``'bdf1'`` or ``'bdf2'``.
            ``'num_starting_corrections'``
                The ``num_corrections`` of the method.
            ``'work_class'``, ``'storage_class'``
                The growth of the work and of the storage with the step count
                :math:`N`, as text.
        """
        stats = super().solver_stats()
        stats.update(
            {
                "history_method": self.representation.order,
                "num_starting_corrections": (self.representation.num_corrections),
                "work_class": "O(N^2) total",
                "storage_class": "O(N) fields",
            }
        )
        return stats

    def reset(self, u0: Any, t0: Any = None) -> None:
        super().reset(u0, t0=t0)
        self._uniform_step_size = None

    def _validate_checkpoint_times(self, times: list[float]) -> None:
        if len(times) > 1 and _uniform_width(times) is None:
            raise ValueError("LubichCQ checkpoint steps are not uniform")

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        super().restore_checkpoint(state)
        self._uniform_step_size = _uniform_width(self._times)


class AlikhanovL21SigmaStepper(FullHistoryStepper):
    r"""Advance ``u`` with Alikhanov's L2-1\ :math:`\sigma` formula.

    :func:`~yonderdrake.TimeMemoryStepper` returns this class for
    :class:`~yonderdrake.AlikhanovL21Sigma`. The class has the attributes and
    the methods of :class:`~yonderdrake.time.full_history.FullHistoryStepper`,
    with these differences:

    - The stepper evaluates the residual at :math:`t + \sigma\,dt`, with
      :math:`\sigma = 1 - \alpha/2`. ``advance()`` still leaves ``u`` at
      :math:`t + dt`.
    - The class requires a uniform timestep: ``advance()`` raises
      :class:`ValueError` when ``dt`` differs from the first step.
    - The class accepts :func:`~yonderdrake.CaputoDerivative` markers of one
      order only.
    """

    representation: AlikhanovL21Sigma

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._uniform_step_size: float | None = None
        super().__init__(*args, **kwargs)

    def _build_transformed_residual(self) -> Any:
        import ufl

        if any(kind != "caputo" for kind in self._operator_kinds):
            raise NotImplementedError(
                "AlikhanovL21Sigma is defined for Caputo markers only"
            )
        if len(set(self.alphas)) != 1:
            raise NotImplementedError(
                "AlikhanovL21Sigma requires one shared alpha because the "
                "residual has one offset evaluation time"
            )
        sigma = 1.0 - 0.5 * self.alphas[0]
        replacements = self._marker_replacements()
        replacements[self.u] = sigma * self.u + (1.0 - sigma) * self._previous
        if isinstance(self.t, ufl.core.expr.Expr):
            replacements[self.t] = self.t + sigma * self.dt
        return ufl.replace(self.F, replacements)

    def _prepare_step(self, current: float, step_size: float) -> float:
        target = current + step_size
        if not isfinite(target) or target <= current:
            raise ValueError("t + dt must be finite and greater than t")
        if len(self._times) != self._history_count + 1:
            raise RuntimeError("L2-1-sigma history is inconsistent")
        if self._uniform_step_size is None:
            self._uniform_step_size = step_size
        elif not self._same_time(step_size, self._uniform_step_size):
            raise ValueError("AlikhanovL21Sigma requires a uniform time step")

        step = self._history_count + 1
        for alpha, history_term, implicit_weight in zip(
            self.alphas,
            self._history_terms,
            self._implicit_weights,
            strict=True,
        ):
            increment_weights = _alikhanov_increment_weights(alpha, step)
            scale = step_size ** (-alpha) / gamma(2.0 - alpha)
            self._assign_history_matvec(
                history_term,
                scale * increment_weights[:-1],
            )
            implicit_weight.assign(scale * increment_weights[-1])
        self._last_step_size = step_size
        return target

    def _formulation_metadata(self) -> dict[str, Any]:
        return {
            "kind": "direct-history",
            "interpolant": "quadratic",
            "evaluation": "n+sigma",
        }

    def solver_stats(self) -> dict[str, Any]:
        r"""Return the counters and the storage figures of the stepper.

        Returns
        -------
        dict
            The keys of :meth:`FullHistoryStepper.solver_stats
            <yonderdrake.time.full_history.FullHistoryStepper.solver_stats>` and
            these keys:

            ``'history_method'``
                The text ``'L2-1-sigma'``.
            ``'evaluation_offset'``
                The value of :math:`\sigma`.
            ``'work_class'``, ``'storage_class'``
                The growth of the work and of the storage with the step count
                :math:`N`, as text.
        """
        stats = super().solver_stats()
        stats.update(
            {
                "history_method": "L2-1-sigma",
                "evaluation_offset": 1.0 - 0.5 * self.alphas[0],
                "work_class": "O(N^2) total",
                "storage_class": "O(N) fields",
            }
        )
        return stats

    def reset(self, u0: Any, t0: Any = None) -> None:
        super().reset(u0, t0=t0)
        self._uniform_step_size = None

    def _validate_checkpoint_times(self, times: list[float]) -> None:
        if len(times) > 1 and _uniform_width(times) is None:
            raise ValueError("AlikhanovL21Sigma checkpoint steps are not uniform")

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        super().restore_checkpoint(state)
        self._uniform_step_size = _uniform_width(self._times)
