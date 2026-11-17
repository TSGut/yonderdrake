"""Initial-pressure reconstruction for Caputo-Wismer acoustics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from yonderdrake.applications.caputo_wismer.propagation import (
    AttenuationMode,
    CaputoWismerModel,
    _nonnegative_real,
    _positive_integer,
)

ReconstructionMethod = Literal["kaltenbacher", "adjoint", "time_reversal"]


class ReconstructionConvergenceWarning(UserWarning):
    """Warn that the iterative reconstruction stopped before its tolerance.

    :func:`~yonderdrake.applications.reconstruct_initial_pressure` emits the
    warning and returns the last iterate.
    """


@dataclass(frozen=True, slots=True)
class CaputoWismerReconstruction:
    """Hold the result of :meth:`CaputoWismerInverseProblem.solve`.

    The object stores each parameter as an attribute of the same name.

    Parameters
    ----------
    pressure : firedrake.Function
        The last iterate of the initial pressure.
    converged : bool
        Whether the optimizer met its tolerance.
    iterations : int
        The number of iterations of the optimizer.
    objective : float
        The value of the objective at ``pressure``.
    objective_history : tuple of float
        The value of the objective at each evaluation, in order.
    message : str
        The reason for which the optimizer stopped.
    function_evaluations : int
        The number of evaluations of the objective and its gradient.
    forward_seconds : float
        The wall time of all propagations.
    adjoint_seconds : float
        The wall time of all transpose applications.
    elapsed_seconds : float
        The wall time of the whole call.
    """

    pressure: Any
    converged: bool
    iterations: int
    objective: float
    objective_history: tuple[float, ...]
    message: str
    function_evaluations: int
    forward_seconds: float
    adjoint_seconds: float
    elapsed_seconds: float


def _sensor_data(model: CaputoWismerModel, values: Any) -> np.ndarray:
    if model.sensors is None:
        raise ValueError("the model must contain a sensor array")
    data = np.asarray(values, dtype=np.float64)
    expected = (model.num_steps + 1, model.sensors.num_sensors)
    if data.shape != expected:
        raise ValueError(f"sensor_data must have shape {expected}")
    if not np.all(np.isfinite(data)):
        raise ValueError("sensor_data must be finite")
    return data.copy()


def _trapezoid_time_weights(model: CaputoWismerModel) -> np.ndarray:
    """Trapezoid weights of the sensor time grid, shared by every data term."""
    weights = np.full(model.num_steps + 1, model.dt)
    weights[[0, -1]] *= 0.5
    return weights


class CaputoWismerInverseProblem:
    r"""Pose the reconstruction of an initial pressure from sensor data.

    The objective for an initial pressure :math:`p_0` is

    .. math::

       J(p_0) = \frac12 \sum_n w_n\,|S p^n - d^n|^2
                + \frac{\lambda}{2}\,\|p_0\|_{L^2}^2 .

    Here :math:`S p^n` is the sensor data of the model at step :math:`n` and
    :math:`d^n` is the given data. The trapezoidal weights of the time grid
    are :math:`w_n`, and :math:`\lambda` is ``regularization``.

    Parameters
    ----------
    model : ~yonderdrake.applications.CaputoWismerModel
        The model, with sensors.
    sensor_data : numpy.ndarray
        The data :math:`d`: finite values of shape
        ``(num_steps + 1, num_sensors)``.
    regularization : float, default 1e-6
        The weight :math:`\lambda`, finite and at least 0.

    Attributes
    ----------
    model : ~yonderdrake.applications.CaputoWismerModel
        The argument ``model``.
    space : firedrake.FunctionSpace
        The space of the model.
    sensor_data : numpy.ndarray
        A copy of the data.
    regularization : float
        The weight :math:`\lambda`.

    Raises
    ------
    TypeError
        If ``model`` is not a
        :class:`~yonderdrake.applications.CaputoWismerModel` object, or if
        ``regularization`` is not a real number.
    ValueError
        If the model has no sensors, or if ``regularization`` is negative or
        not finite.
    ValueError
        If ``sensor_data`` does not have the stated shape or holds a value
        that is not finite.
    """

    def __init__(
        self,
        model: CaputoWismerModel,
        sensor_data: Any,
        *,
        regularization: float = 1.0e-6,
    ) -> None:
        if not isinstance(model, CaputoWismerModel):
            raise TypeError("model must be a CaputoWismerModel")
        self.model = model
        self.space = model.space
        self.sensor_data = _sensor_data(model, sensor_data)
        self.regularization = _nonnegative_real(regularization, "regularization")
        self._candidate = model._function("initial_pressure_candidate")
        self._time_weights = _trapezoid_time_weights(model)
        self._function_evaluations = 0
        self._forward_seconds = 0.0
        self._adjoint_seconds = 0.0

    def objective_gradient(self, candidate: Any) -> tuple[float, Any]:
        """Return the objective and its gradient at an initial pressure.

        One call costs one propagation and one transpose application.

        Parameters
        ----------
        candidate : firedrake.Function
            The initial pressure, on the space of the model.

        Returns
        -------
        objective : float
            The value :math:`J` of the objective.
        gradient : firedrake.Cofunction
            The derivative of :math:`J` with respect to the coefficients of
            ``candidate``.

        Raises
        ------
        ValueError
            If ``candidate`` is on another space.
        """
        if candidate.function_space() != self.space:
            raise ValueError("candidate must belong to the inversion space")
        started = perf_counter()
        predicted = self.model.propagate(candidate).sensor_data
        assert predicted is not None
        residual = predicted - self.sensor_data
        self._forward_seconds += perf_counter() - started
        weighted_residual = self._time_weights[:, None] * residual
        objective = 0.5 * float(np.sum(residual * weighted_residual))
        started = perf_counter()
        gradient = self.model.adjoint_covector(weighted_residual)
        self._adjoint_seconds += perf_counter() - started
        self._function_evaluations += 1
        if self.regularization:
            objective += (
                0.5
                * self.regularization
                * float(
                    self.model._fd.assemble(candidate * candidate * self.model._fd.dx)
                )
            )
            self.model._matrix_axpy(
                self.model._l2_mass,
                candidate,
                gradient,
                self.regularization,
            )
        return objective, gradient

    def _scaled_adjoint_initial_guess(self, *, positivity: bool) -> Any:
        weighted_data = self._time_weights[:, None] * self.sensor_data
        started = perf_counter()
        direction = self.model.adjoint(weighted_data)
        self._adjoint_seconds += perf_counter() - started
        if positivity:
            direction.dat.data[:] = np.maximum(direction.dat.data_ro, 0.0)
        started = perf_counter()
        traces = self.model.propagate(direction).sensor_data
        assert traces is not None
        self._forward_seconds += perf_counter() - started
        numerator = float(
            np.sum(self.sensor_data * self._time_weights[:, None] * traces)
        )
        denominator = float(np.sum(traces * self._time_weights[:, None] * traces))
        if self.regularization:
            denominator += self.regularization * float(
                self.model._fd.assemble(direction * direction * self.model._fd.dx)
            )
        scale = max(0.0, numerator / denominator) if denominator > 0.0 else 0.0
        direction *= scale
        return direction

    def _solve_distributed(
        self,
        *,
        max_iterations: int,
        tolerance: float,
        positivity: bool,
        started: float,
    ) -> CaputoWismerReconstruction:
        from petsc4py import PETSc

        history: list[float] = []
        solution = self._candidate.copy(deepcopy=True)
        gradient_buffer = self.model._covector("tao_objective_gradient")
        tao = PETSc.TAO().create(comm=self.space.mesh().comm)
        tao.setType(PETSc.TAO.Type.BLMVM if positivity else PETSc.TAO.Type.LMVM)
        tao.setTolerances(gatol=tolerance, grtol=tolerance, gttol=tolerance)
        tao.setMaximumIterations(max_iterations)

        def objective_gradient(
            _tao: Any,
            coefficients: Any,
            output_gradient: Any,
        ) -> float:
            with self._candidate.dat.vec as candidate_vector:
                coefficients.copy(candidate_vector)
            value, gradient = self.objective_gradient(self._candidate)
            with gradient.dat.vec_ro as gradient_vector:
                gradient_vector.copy(output_gradient)
            history.append(value)
            return value

        lower = self.model._function("tao_lower_bound")
        upper = self.model._function("tao_upper_bound")
        lower.assign(0.0)
        upper.assign(PETSc.INFINITY)
        with (
            solution.dat.vec as solution_vector,
            gradient_buffer.dat.vec as gradient_vector,
            lower.dat.vec_ro as lower_vector,
            upper.dat.vec_ro as upper_vector,
        ):
            tao.setObjectiveGradient(objective_gradient, gradient_vector)
            if positivity:
                tao.setVariableBounds((lower_vector, upper_vector))
            tao.solve(solution_vector)

        iterations, objective, _, _, _, reason = tao.getSolutionStatus()
        result = CaputoWismerReconstruction(
            pressure=solution.copy(deepcopy=True),
            converged=int(reason) > 0,
            iterations=int(iterations),
            objective=float(objective),
            objective_history=tuple(history),
            message=str(reason),
            function_evaluations=self._function_evaluations,
            forward_seconds=self._forward_seconds,
            adjoint_seconds=self._adjoint_seconds,
            elapsed_seconds=perf_counter() - started,
        )
        result.pressure.rename("kaltenbacher_initial_pressure")
        tao.destroy()
        return result

    def solve(
        self,
        *,
        initial_guess: Any = None,
        max_iterations: int = 100,
        tolerance: float = 1.0e-5,
        positivity: bool = True,
        warm_start: bool = True,
    ) -> CaputoWismerReconstruction:
        """Minimize the objective and return the result with its diagnostics.

        The optimizer is L-BFGS-B of SciPy on one MPI rank. On several MPI ranks
        it is BLMVM of PETSc TAO with ``positivity`` and LMVM without.

        Parameters
        ----------
        initial_guess : firedrake.Function, optional
            The first iterate, on the space of the model. It overrides
            ``warm_start``.
        max_iterations : int, default 100
            The largest number of iterations, at least 1.
        tolerance : float, default 1e-5
            The stopping tolerance of the optimizer, finite and positive.
        positivity : bool, default True
            ``True`` bounds every coefficient of the pressure below by zero.
        warm_start : bool, default True
            ``True`` starts from a scaled adjoint image of the data. ``False``
            starts from zero.

        Returns
        -------
        ~yonderdrake.applications.CaputoWismerReconstruction
            The last iterate and the diagnostics. The method returns it also when
            the optimizer stopped before the tolerance, with ``converged`` false.

        Raises
        ------
        TypeError
            If ``tolerance`` is not a real number.
        ValueError
            If ``max_iterations`` is not a positive ``int``, if ``tolerance`` is
            not finite and positive, or if ``initial_guess`` is on another space.

        Notes
        -----
        L-BFGS-B receives ``tolerance`` as ``ftol`` and ``gtol``. TAO receives it
        as the absolute and the two relative gradient tolerances.
        """
        _positive_integer(max_iterations, "max_iterations")
        tolerance_value = _nonnegative_real(tolerance, "tolerance")
        if tolerance_value == 0.0:
            raise ValueError("tolerance must be positive")
        self._function_evaluations = 0
        self._forward_seconds = 0.0
        self._adjoint_seconds = 0.0
        started = perf_counter()
        if initial_guess is not None:
            if initial_guess.function_space() != self.space:
                raise ValueError("initial_guess must belong to the inversion space")
            self._candidate.assign(initial_guess)
        elif warm_start:
            self._candidate.assign(
                self._scaled_adjoint_initial_guess(positivity=positivity)
            )
        else:
            self._candidate.assign(0.0)
        if self.space.mesh().comm.size > 1:
            return self._solve_distributed(
                max_iterations=max_iterations,
                tolerance=tolerance_value,
                positivity=positivity,
                started=started,
            )

        initial_values = np.asarray(
            self._candidate.dat.data_ro, dtype=np.float64
        ).copy()
        history: list[float] = []

        def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
            self._candidate.dat.data[:] = values
            value, gradient = self.objective_gradient(self._candidate)
            history.append(value)
            return value, np.asarray(gradient.dat.data_ro, dtype=np.float64).copy()

        result = minimize(
            objective,
            initial_values,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * initial_values.size if positivity else None,
            options={
                "ftol": tolerance_value,
                "gtol": tolerance_value,
                "maxiter": max_iterations,
            },
        )
        pressure = self.model._function("kaltenbacher_initial_pressure")
        pressure.dat.data[:] = result.x
        return CaputoWismerReconstruction(
            pressure=pressure,
            converged=bool(result.success),
            iterations=int(result.nit),
            objective=float(result.fun),
            objective_history=tuple(history),
            message=str(result.message),
            function_evaluations=self._function_evaluations,
            forward_seconds=self._forward_seconds,
            adjoint_seconds=self._adjoint_seconds,
            elapsed_seconds=perf_counter() - started,
        )


def _default_filter_length(model: CaputoWismerModel) -> float:
    from mpi4py import MPI

    fd = model._fd
    mesh = model.space.mesh()
    cell_space = fd.FunctionSpace(mesh, "DG", 0)
    diameters = fd.Function(cell_space).interpolate(fd.CellDiameter(mesh))
    local_maximum = float(np.max(diameters.dat.data_ro))
    return 1.5 * float(mesh.comm.allreduce(local_maximum, op=MPI.MAX))


def time_reverse_sensor_data(
    model: CaputoWismerModel,
    sensor_data: Any,
    *,
    compensate_attenuation: bool = True,
    filter_length: float | None = None,
    filter_order: int = 2,
    positivity: bool = False,
) -> Any:
    """Return the time-reversal image of sensor data.

    The function builds a second model from ``model`` with the attenuation
    removed or reversed, and applies its
    :meth:`~yonderdrake.applications.CaputoWismerModel.adjoint` to the data
    (:ref:`time-reversal-and-attenuation-compensation`). It weights the data
    by the trapezoidal rule of the time grid.

    Parameters
    ----------
    model : ~yonderdrake.applications.CaputoWismerModel
        The model that describes the medium, with sensors.
    sensor_data : numpy.ndarray
        Finite values of shape ``(num_steps + 1, num_sensors)``.
    compensate_attenuation : bool, default True
        ``True`` reverses the sign of the fractional term and filters it.
        ``False`` removes the term.
    filter_length : float, optional
        The length of the Helmholtz filter under ``compensate_attenuation``,
        finite and positive. The default is 1.5 times the largest cell
        diameter.
    filter_order : int, default 2
        The number of applications of the filter at each step, at least 1.
    positivity : bool, default False
        ``True`` replaces every negative coefficient of the image by zero.

    Returns
    -------
    firedrake.Function
        The image, on the space of the model.

    Raises
    ------
    ValueError
        If the model has no sensors, or if ``sensor_data`` does not have the
        stated shape or holds a value that is not finite.
    ValueError
        If ``filter_length`` is given with ``compensate_attenuation=False``,
        if ``filter_length`` is not finite and positive, or if
        ``filter_order`` is not a positive ``int``.

    Notes
    -----
    The second model takes the default solver parameters and ignores the
    sources of ``model``.
    """
    values = _sensor_data(model, sensor_data)
    assert model.sensors is not None
    attenuation: AttenuationMode
    if compensate_attenuation:
        length = (
            _default_filter_length(model) if filter_length is None else filter_length
        )
        attenuation = "reversed"
    else:
        if filter_length is not None:
            raise ValueError(
                "filter_length is only used when attenuation is compensated"
            )
        length = None
        attenuation = "none"
    reverse_model = CaputoWismerModel(
        model.space,
        materials=model.materials,
        dt=model.dt,
        num_steps=model.num_steps,
        sensors=model.sensors,
        boundaries=model.boundaries,
        pml=model.pml,
        attenuation=attenuation,
        attenuation_filter_length=length,
        attenuation_filter_order=filter_order,
        num_modes=model.num_modes,
        representation=model.representation,
        stiffness_theta=model.stiffness_theta,
        # The filtered reverse system need not share the forward solver's symmetry.
        solver_parameters=None,
    )
    # Time reversal is the adjoint of the modified model applied to the traces,
    # weighted by the same trapezoid rule as the misfit so that it coincides
    # with method="adjoint" when the two models agree.
    pressure = reverse_model.adjoint(_trapezoid_time_weights(model)[:, None] * values)
    pressure.rename("time_reversed_initial_pressure")
    del reverse_model
    communicator = model.space.mesh().comm
    if communicator.size > 1:
        import gc

        from petsc4py import PETSc

        gc.collect()
        PETSc.garbage_cleanup(communicator)
    if positivity:
        pressure.dat.data[:] = np.maximum(pressure.dat.data_ro, 0.0)
    return pressure


def reconstruct_initial_pressure(
    model: CaputoWismerModel,
    sensor_data: Any,
    *,
    method: ReconstructionMethod = "kaltenbacher",
    regularization: float = 1.0e-6,
    initial_guess: Any = None,
    max_iterations: int = 100,
    tolerance: float = 1.0e-5,
    positivity: bool = True,
    warm_start: bool = True,
    compensate_attenuation: bool = True,
    filter_length: float | None = None,
    filter_order: int = 2,
) -> Any:
    """Return an image of the initial pressure from sensor data.

    Parameters
    ----------
    model : ~yonderdrake.applications.CaputoWismerModel
        The model, with sensors.
    sensor_data : numpy.ndarray
        Finite values of shape ``(num_steps + 1, num_sensors)``.
    method : {'kaltenbacher', 'adjoint', 'time_reversal'}, default 'kaltenbacher'
        ``'kaltenbacher'`` minimizes the objective of
        :class:`~yonderdrake.applications.CaputoWismerInverseProblem`.
        ``'adjoint'`` applies the transpose of the model once to the data with
        trapezoidal time weights. ``'time_reversal'`` calls
        :func:`~yonderdrake.applications.time_reverse_sensor_data`.
    regularization : float, default 1e-6
        For ``'kaltenbacher'``: the weight of the regularization term.
    initial_guess : firedrake.Function, optional
        For ``'kaltenbacher'``: the first iterate.
    max_iterations : int, default 100
        For ``'kaltenbacher'``: the largest number of iterations.
    tolerance : float, default 1e-5
        For ``'kaltenbacher'``: the stopping tolerance of the optimizer.
    positivity : bool, default True
        For ``'kaltenbacher'`` and ``'time_reversal'``: keep the image at or
        above zero. ``'adjoint'`` ignores it.
    warm_start : bool, default True
        For ``'kaltenbacher'``: start from a scaled adjoint image.
    compensate_attenuation : bool, default True
        For ``'time_reversal'``: reverse the attenuation.
    filter_length : float, optional
        For ``'time_reversal'``: the length of the filter.
    filter_order : int, default 2
        For ``'time_reversal'``: the number of applications of the filter.

    Returns
    -------
    firedrake.Function
        The image, on the space of the model.

    Raises
    ------
    ValueError
        If ``method`` has a value outside its list, or if the model has no
        sensors.
    ValueError
        If ``sensor_data`` does not have the stated shape or holds a value
        that is not finite.

    Warns
    -----
    ReconstructionConvergenceWarning
        With ``'kaltenbacher'``, if the optimizer stopped before the tolerance.
        The function then returns the last iterate.

    Notes
    -----
    The function also raises under the conditions of
    :meth:`CaputoWismerInverseProblem.solve
    <yonderdrake.applications.CaputoWismerInverseProblem.solve>`, of the
    constructor of that class, and of
    :func:`~yonderdrake.applications.time_reverse_sensor_data`.
    """
    values = _sensor_data(model, sensor_data)
    if method == "adjoint":
        return model.adjoint(_trapezoid_time_weights(model)[:, None] * values)
    if method == "time_reversal":
        return time_reverse_sensor_data(
            model,
            values,
            compensate_attenuation=compensate_attenuation,
            filter_length=filter_length,
            filter_order=filter_order,
            positivity=positivity,
        )
    if method != "kaltenbacher":
        raise ValueError("method must be 'kaltenbacher', 'adjoint', or 'time_reversal'")
    problem = CaputoWismerInverseProblem(
        model,
        values,
        regularization=regularization,
    )
    result = problem.solve(
        initial_guess=initial_guess,
        max_iterations=max_iterations,
        tolerance=tolerance,
        positivity=positivity,
        warm_start=warm_start,
    )
    if not result.converged:
        # A failed line search or the iteration cap still leaves the best
        # iterate found, which is usually the image wanted; report, do not
        # discard. CaputoWismerInverseProblem.solve gives the full status.
        warnings.warn(
            "initial-pressure reconstruction stopped after "
            f"{result.iterations} iterations without meeting its tolerance: "
            f"{result.message}",
            ReconstructionConvergenceWarning,
            stacklevel=2,
        )
    return result.pressure


__all__ = [
    "CaputoWismerInverseProblem",
    "CaputoWismerReconstruction",
    "ReconstructionConvergenceWarning",
    "ReconstructionMethod",
    "reconstruct_initial_pressure",
    "time_reverse_sensor_data",
]
