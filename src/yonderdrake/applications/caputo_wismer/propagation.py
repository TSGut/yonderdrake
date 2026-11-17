"""Forward and adjoint Caputo-Wismer acoustic propagation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, NamedTuple

import numpy as np

from yonderdrake._firedrake import hold_petsc_world_communicator
from yonderdrake.applications.caputo_wismer.model import (
    CaputoWismerMaterial,
    SensorArray,
)
from yonderdrake.applications.caputo_wismer.pml import CaputoWismerPML
from yonderdrake.applications.caputo_wismer.sources import (
    CaputoWismerArraySource,
    CaputoWismerImpedanceBoundary,
    CaputoWismerSource,
)
from yonderdrake.time.coefficients import quadratic_recurrence_coefficients
from yonderdrake.time.representations import BirkSong, _validate_alpha
from yonderdrake.time.stepper import _DIFFUSIVE_DISPATCH, _TIME_STEPPER_DISPATCH

AttenuationMode = Literal["dissipative", "none", "reversed"]


def _nonnegative_real(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _positive_integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _solver_parameters(parameters: Any, *, parallel: bool) -> dict[str, Any]:
    if parameters is not None:
        return dict(parameters)
    if parallel:
        return {
            "snes_type": "ksponly",
            "ksp_type": "gmres",
            "ksp_rtol": 1.0e-12,
            "ksp_max_it": 500,
            "ksp_error_if_not_converged": True,
            "pc_type": "bjacobi",
            "sub_pc_type": "ilu",
        }
    return {
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "lu",
    }


# The model needs positive rates: the representations that
# TimeMemoryStepper passes to the Recurrence formulation.
_MODEL_REPRESENTATIONS = tuple(
    kind
    for kind, dispatch in _TIME_STEPPER_DISPATCH.items()
    if dispatch is _DIFFUSIVE_DISPATCH and kind is not type(None)
)


def _material_model(
    materials: Sequence[CaputoWismerMaterial],
    attenuation: AttenuationMode,
) -> tuple[CaputoWismerMaterial, ...]:
    values = tuple(materials)
    if not values:
        raise ValueError("materials must contain at least one material")
    if any(not isinstance(value, CaputoWismerMaterial) for value in values):
        raise TypeError("materials must contain CaputoWismerMaterial objects")
    if attenuation not in {"dissipative", "none", "reversed"}:
        raise ValueError("attenuation must be 'dissipative', 'none', or 'reversed'")
    sign = -1.0 if attenuation == "reversed" else 1.0
    if attenuation == "none":
        sign = 0.0
    return tuple(
        CaputoWismerMaterial(
            indicator=value.indicator,
            density=value.density,
            wave_speed=value.wave_speed,
            damping=sign * value.damping,
            alpha=_validate_alpha(value.alpha),
        )
        for value in values
    )


@dataclass(frozen=True, slots=True)
class CaputoWismerPropagation:
    """Hold the result of :meth:`CaputoWismerModel.propagate`.

    The object stores each parameter as an attribute of the same name.

    Parameters
    ----------
    final_pressure : firedrake.Function
        The pressure after the last step.
    sensor_data : numpy.ndarray or None
        The sensor values at every time of the model, time zero included: an
        array of shape ``(num_steps + 1, num_sensors)``. ``None`` for a model
        without sensors.
    field_history : tuple of firedrake.Function
        The pressure at every time of the model when the call passed
        ``record_history=True``. Empty otherwise.
    """

    final_pressure: Any
    sensor_data: np.ndarray | None
    field_history: tuple[Any, ...]


class _MemoryRecurrence(NamedTuple):
    """Coefficients of the memory of one material for the uniform step.

    With the increments ``d^n = p^{n+1} - p^n``, the modes and the discrete
    fractional derivative ``D`` advance as

    ``phi^{n+1} = decay * phi^n + current * d^n + previous * d^{n-1}`` and
    ``D^{n+1} = (decay * weights) . phi^n + implicit_weight * d^n
    + previous_weight * d^{n-1}``.

    The pressure has no history before time zero, so ``d^{-1} = 0``.
    """

    decay: np.ndarray
    current: np.ndarray
    previous: np.ndarray
    weights: np.ndarray
    implicit_weight: float
    previous_weight: float


@dataclass(frozen=True, slots=True)
class _PreparedSource:
    load: Any
    signal: np.ndarray


@dataclass(frozen=True, slots=True)
class _PreparedArraySource:
    array: SensorArray
    signals: np.ndarray


class CaputoWismerModel:
    r"""Propagate a pressure over a fixed time grid and apply the exact transpose.

    The model discretizes the equation in
    :doc:`/examples/caputo-wismer-imaging` and assembles its matrices at
    construction. :meth:`propagate` is the forward map from an initial
    pressure to sensor data. :meth:`adjoint_covector` is the transpose of the
    discrete forward map.

    Parameters
    ----------
    space : firedrake.FunctionSpace
        The space of the pressure: scalar ``CG`` on a mesh in 2D or 3D.
    materials : sequence of ~yonderdrake.applications.CaputoWismerMaterial
        The materials, at least one.
    dt : float
        The timestep, finite and positive.
    num_steps : int
        The number of steps, at least 1.
    sensors : ~yonderdrake.applications.SensorArray, optional
        The sensors, on ``space``. :meth:`adjoint_covector` and
        :meth:`adjoint` need them.
    sources : sequence, default ``()``
        :class:`~yonderdrake.applications.CaputoWismerSource` and
        :class:`~yonderdrake.applications.CaputoWismerArraySource` objects.
    boundaries : sequence, default ``()``
        :class:`~yonderdrake.applications.CaputoWismerImpedanceBoundary`
        objects.
    pml : ~yonderdrake.applications.CaputoWismerPML, optional
        A perfectly matched layer. It selects the trapezoidal update of a
        first-order system. :meth:`CaputoWismerPML.box
        <yonderdrake.applications.CaputoWismerPML.box>` gives the width that
        the layer needs.
    attenuation : {'dissipative', 'none', 'reversed'}, default 'dissipative'
        ``'dissipative'`` keeps the fractional term. ``'none'`` removes it.
        ``'reversed'`` changes its sign
        (:ref:`time-reversal-and-attenuation-compensation`).
    attenuation_filter_length : float, optional
        The length of the Helmholtz filter of the fractional term, finite and
        positive. ``'reversed'`` requires it, and the other two values take
        none.
    attenuation_filter_order : int, default 2
        The number of applications of the filter at each step, at least 1.
    num_modes : int, default 32
        The number of memory modes of the default representation, at least 1.
    representation : object, optional
        A representation with positive rates: :class:`~yonderdrake.BirkSong`,
        :class:`~yonderdrake.Cayley`, :class:`~yonderdrake.Jacobi`,
        :class:`~yonderdrake.Diethelm2008`, :class:`~yonderdrake.Diethelm2022`,
        :class:`~yonderdrake.YuanAgrawal` or
        :class:`~yonderdrake.SumOfExponentials`. The default is
        :class:`~yonderdrake.BirkSong` with ``num_modes`` memory modes.
    stiffness_theta : float, optional
        The Newmark parameter :math:`\beta` of a model without ``pml``, from 0
        through 1. The default 0 is the explicit central difference. The
        Notes give the step limit.
    solver_parameters : dict, optional
        The PETSc options of the linear solve of each step. The default is LU
        on one MPI rank. On several ranks it is GMRES with block Jacobi, ILU
        and the relative tolerance ``1e-12``.

    Attributes
    ----------
    space, sensors, pml, attenuation, attenuation_filter_order
        The arguments of the same name.
    dt, attenuation_filter_length : float
        The arguments of the same name as ``float``.
    num_steps, num_modes : int
        The arguments of the same name.
    materials, sources, boundaries : tuple
        The arguments of the same name as tuples.
    representation : object
        The representation in use.
    stiffness_theta : float or None
        The Newmark parameter. ``None`` for a model with ``pml``.
    solver_parameters : dict
        A copy of the PETSc options in use.
    dimension : int
        The dimension of the mesh, 2 or 3.

    Raises
    ------
    RuntimeError
        If Firedrake is not installed.
    NotImplementedError
        If ``space`` is not a scalar ``CG`` space, or if the mesh is neither
        2D nor 3D.
    NotImplementedError
        If ``representation`` is a :class:`~yonderdrake.SineDiffusive` object
        or a direct method, such as :class:`~yonderdrake.LubichCQ`.
    TypeError
        If ``dt``, ``stiffness_theta``, ``attenuation_filter_length`` or the
        ``alpha`` of a material is not a real number, or if ``pml`` is not a
        :class:`~yonderdrake.applications.CaputoWismerPML` object.
    TypeError
        If ``materials``, ``sources`` or ``boundaries`` holds an object of
        another class, or if ``representation`` is not one of the listed
        classes.
    ValueError
        If ``dt`` or ``attenuation_filter_length`` is not finite and positive,
        or if ``num_steps``, ``num_modes`` or ``attenuation_filter_order`` is
        not a positive ``int``.
    ValueError
        If ``stiffness_theta`` is outside the closed interval :math:`[0, 1]`,
        or if it is given together with ``pml``.
    ValueError
        If ``attenuation`` has a value outside its list, if it is
        ``'reversed'`` without ``attenuation_filter_length``, or if it has
        another value with ``attenuation_filter_length``.
    ValueError
        If ``sensors`` or the array of an array source is on another space.
    ValueError
        If ``pml`` does not hold one damping field for each axis of the mesh.
    ValueError
        If ``materials`` is empty, or if the ``alpha`` of a material is outside
        the open interval :math:`(0, 1)`.
    ValueError
        If a signal of a source does not have one finite value for each time of
        the model.
    ValueError
        If a volume source has a ``boundary_id``.
    ValueError
        With :class:`~yonderdrake.SumOfExponentials`, if ``dt`` is below
        ``min_step`` or ``num_steps * dt`` exceeds ``t_final``.

    Notes
    -----
    A model without ``pml`` uses the Newmark update with
    :math:`\gamma = 1/2`. A model with ``pml`` advances the pressure, the
    velocity and the PML fields with the trapezoidal rule, and
    ``stiffness_theta`` does not apply.

    The memory integrates the quadratic interpolant of the pressure, as the
    :class:`~yonderdrake.Recurrence` formulation of the time steppers does.
    The pressure has no history before time zero, so the first step takes
    the increment before time zero as zero. The Newmark update averages the
    fractional term with the weights 1/4, 1/2 and 1/4 on three time levels.
    The trapezoidal update averages it over two. Both updates are second
    order in time with attenuation.

    ``tests/integration/test_caputo_wismer_firedrake.py`` measures the error
    of one eigenmode against the exact fractional oscillator. The test uses
    ``alpha=0.8``, a damping of 1.0, :math:`\beta = 1/4` and 20, 40 and 80
    steps to time 1. The largest errors over ten times are 7.42e-4, 2.12e-4
    and 5.89e-5.

    The Newmark update has a step limit on the product of ``dt`` and
    :math:`\omega`, the largest angular frequency of the discrete wave
    operator. The product must stay below :math:`2/\sqrt{1-4\beta}`, and
    :math:`\beta \geq 1/4` has no limit. Attenuation does not change the
    limit.

    With ``pml`` and its ``outer_boundary`` set, the model sets the pressure
    to zero on the boundary of the mesh.

    The PML has one auxiliary field for each axis. The model holds each
    field at the points of the quadrature rule of degree ``2 (k - 1)`` in
    each cell, for a pressure of degree ``k``, and evaluates the damping
    profiles at these points. The update of a field at a point is explicit,
    so the linear system of a step holds only the pressure, the velocity and,
    in 3D, the time integral of the pressure. In 2D the system is the
    Galerkin discretisation of the wave equation in the stretched coordinates
    of the layer, with this rule for the stretched gradient term. In 3D the
    model drops the coupling of the auxiliary fields to the pressure integral,
    which makes the layer grow on unstructured meshes. This is the reduced
    layer of `Kaltenbacher, Kaltenbacher and Sim (2013)
    <https://doi.org/10.1016/j.jcp.2012.10.016>`_. Where both layers were
    stable, their reflection errors agreed to three digits.
    ``tests/verification/test_caputo_wismer_pml.py`` checks the system and
    the step of the model.
    :meth:`CaputoWismerPML.box
    <yonderdrake.applications.CaputoWismerPML.box>` gives the width that the
    layer needs.
    """

    def __init__(
        self,
        space: Any,
        *,
        materials: Sequence[CaputoWismerMaterial],
        dt: float,
        num_steps: int,
        sensors: SensorArray | None = None,
        sources: Sequence[CaputoWismerSource | CaputoWismerArraySource] = (),
        boundaries: Sequence[CaputoWismerImpedanceBoundary] = (),
        pml: CaputoWismerPML | None = None,
        attenuation: AttenuationMode = "dissipative",
        attenuation_filter_length: float | None = None,
        attenuation_filter_order: int = 2,
        num_modes: int = 32,
        representation: Any = None,
        stiffness_theta: float | None = None,
        solver_parameters: Any = None,
    ) -> None:
        try:
            import firedrake as fd
        except ImportError as error:
            raise RuntimeError(
                "CaputoWismerModel requires an active Firedrake environment"
            ) from error
        if space.ufl_element().family() != "Lagrange":
            raise NotImplementedError(
                "CaputoWismerModel supports continuous Lagrange spaces only"
            )
        if space.value_shape != ():
            raise NotImplementedError(
                "CaputoWismerModel supports scalar pressure fields only"
            )
        hold_petsc_world_communicator(space.mesh().comm)
        dimension = int(space.mesh().geometric_dimension)
        if dimension not in {2, 3}:
            raise NotImplementedError("CaputoWismerModel supports 2D or 3D meshes")
        step_size = _nonnegative_real(dt, "dt")
        if step_size == 0.0:
            raise ValueError("dt must be positive")
        _positive_integer(num_steps, "num_steps")
        _positive_integer(num_modes, "num_modes")
        # The scalar update is Newmark with beta = theta and gamma = 1/2; the
        # PML system is advanced by the trapezoidal rule and has no theta.
        theta: float | None
        if pml is not None:
            if stiffness_theta is not None:
                raise ValueError(
                    "stiffness_theta does not apply to the trapezoidal PML update"
                )
            theta = None
        else:
            try:
                theta = 0.0 if stiffness_theta is None else float(stiffness_theta)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "stiffness_theta must be a real scalar or None"
                ) from error
            if not isfinite(theta) or not 0.0 <= theta <= 1.0:
                raise ValueError("stiffness_theta must be between 0 and 1")
        if sensors is not None and sensors.space != space:
            raise ValueError("sensors must belong to the model space")
        if pml is not None:
            if not isinstance(pml, CaputoWismerPML):
                raise TypeError("pml must be a CaputoWismerPML")
            if len(pml.damping) != dimension:
                raise ValueError(
                    f"pml.damping must contain {dimension} directional fields"
                )

        filter_length = None
        if attenuation_filter_length is not None:
            filter_length = _nonnegative_real(
                attenuation_filter_length,
                "attenuation_filter_length",
            )
            if filter_length == 0.0:
                raise ValueError("attenuation_filter_length must be positive")
        _positive_integer(attenuation_filter_order, "attenuation_filter_order")
        if attenuation == "reversed" and filter_length is None:
            raise ValueError("reversed attenuation requires attenuation_filter_length")
        if attenuation != "reversed" and filter_length is not None:
            raise ValueError(
                "attenuation_filter_length is only used with reversed attenuation"
            )

        self._fd = fd
        self.space = space
        self.dimension = dimension
        self.dt = step_size
        self.num_steps = num_steps
        self.num_modes = num_modes
        self.sensors = sensors
        self.pml = pml
        self.boundaries = tuple(boundaries)
        if any(
            not isinstance(boundary, CaputoWismerImpedanceBoundary)
            for boundary in self.boundaries
        ):
            raise TypeError(
                "boundaries must contain CaputoWismerImpedanceBoundary objects"
            )
        self.attenuation = attenuation
        self.attenuation_filter_length = filter_length
        self.attenuation_filter_order = attenuation_filter_order
        self.stiffness_theta = theta
        self.sources = tuple(sources)
        self.representation = (
            BirkSong(num_modes) if representation is None else representation
        )
        kind = type(self.representation)
        if kind not in _MODEL_REPRESENTATIONS:
            if kind in _TIME_STEPPER_DISPATCH:
                raise NotImplementedError(
                    f"{kind.__name__} is available through the time steppers only"
                )
            supported = ", ".join(
                supported_kind.__name__ for supported_kind in _MODEL_REPRESENTATIONS
            )
            raise TypeError(f"representation must be one of: {supported}")
        self.materials = tuple(materials)
        self._effective_materials = _material_model(
            self.materials,
            attenuation,
        )
        self._parameters = _solver_parameters(
            solver_parameters,
            parallel=space.mesh().comm.size > 1,
        )
        self.solver_parameters = dict(self._parameters)

        trial = fd.TrialFunction(space)
        test = fd.TestFunction(space)
        domain_zero = fd.Function(
            fd.FunctionSpace(space.mesh(), "DG", 0),
            name="caputo_wismer_domain_zero",
        )
        self._domain_zero = domain_zero
        self._inverse_density = sum(
            (
                material.indicator / material.density
                for material in self._effective_materials
            ),
            0,
        )
        self._mass_coefficient = sum(
            (
                material.indicator / (material.density * material.wave_speed**2)
                for material in self._effective_materials
            ),
            0,
        )
        wave_mass_form = self._mass_coefficient * fd.inner(trial, test) * fd.dx
        l2_mass_form = fd.inner(trial, test) * fd.dx
        stiffness_form = (
            self._inverse_density * fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx
        )
        damping_forms = tuple(
            material.indicator
            * (material.damping + domain_zero)
            / material.density
            * fd.inner(fd.grad(trial), fd.grad(test))
            * fd.dx
            for material in self._effective_materials
        )
        boundary_forms = tuple(
            (boundary.coefficient + domain_zero)
            * fd.inner(trial, test)
            * (fd.ds if boundary.boundary_id is None else fd.ds(boundary.boundary_id))
            for boundary in self.boundaries
        )
        boundary_form = (
            None if not boundary_forms else sum(boundary_forms[1:], boundary_forms[0])
        )

        self._wave_mass = fd.assemble(wave_mass_form, mat_type="aij")
        self._l2_mass = fd.assemble(l2_mass_form, mat_type="aij")
        self._stiffness = fd.assemble(stiffness_form, mat_type="aij")
        self._damping = tuple(
            fd.assemble(form, mat_type="aij") for form in damping_forms
        )
        self._boundary = (
            None
            if boundary_form is None
            else fd.assemble(boundary_form, mat_type="aij")
        )
        mass_parameters = _solver_parameters(
            None,
            parallel=space.mesh().comm.size > 1,
        )
        self._l2_mass_solver = fd.LinearSolver(
            self._l2_mass,
            solver_parameters=mass_parameters,
        )
        self._wave_mass_solver = fd.LinearSolver(
            self._wave_mass,
            solver_parameters=mass_parameters,
        )

        spectra = tuple(
            self.representation.spectrum(float(material.alpha))
            for material in self._effective_materials
        )
        # The memory integrates the quadratic interpolant of the pressure, as
        # the Recurrence formulation of the time steppers does, so the
        # fractional derivative D^n is second order in the step.
        recurrence = []
        for spectrum in spectra:
            decay, current, previous, implicit_weight, previous_weight = (
                quadratic_recurrence_coefficients(
                    spectrum,
                    step_size,
                    previous_step_size=step_size,
                    final_time=num_steps * step_size,
                )
            )
            recurrence.append(
                _MemoryRecurrence(
                    decay,
                    current,
                    previous,
                    spectrum.weights,
                    implicit_weight,
                    previous_weight,
                )
            )
        self._recurrence = tuple(recurrence)
        # The attenuation is centred by an average of D over the time levels
        # n + 1, n and n - 1. The Newmark update uses the weights 1/4, 1/2,
        # 1/4 and the trapezoidal PML update the weights 1/2, 1/2, 0, which is
        # the same average once the velocity is eliminated. The matrix of the
        # step carries the part of D^{n+1} that multiplies p^{n+1}.
        self._level_weights = (0.25, 0.5, 0.25) if pml is None else (0.5, 0.5, 0.0)
        self._memory_weights = tuple(
            self._level_weights[0] * coefficients.implicit_weight
            for coefficients in recurrence
        )

        self._filter_left = None
        self._filter_solver = None
        self._filter_component_count = 0
        if filter_length is not None:
            self._filter_component_count = attenuation_filter_order
            filter_form = (
                l2_mass_form
                + filter_length**2 * fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx
            )
            self._filter_left = fd.assemble(filter_form, mat_type="aij")
            self._filter_solver = fd.LinearSolver(
                self._filter_left,
                solver_parameters=self._parameters,
            )

        self._mixed_space = None
        self._pml_point_space: Any = None
        self._pml_decay: tuple[Any, ...] = ()
        self._pml_feedback: tuple[Any, ...] = ()
        self._pml_pressure_update: tuple[Any, ...] = ()
        self._outer_bc = None
        self._pressure_outer_bc = None
        self._outer_nodes = None
        self._right = None
        if pml is None:
            assert theta is not None
            if self._filter_component_count:
                self._build_filtered_scalar_system()
            else:
                left_form = (1.0 / step_size**2) * wave_mass_form
                left_form += theta * stiffness_form
                left_form += sum(
                    (
                        weight * form
                        for weight, form in zip(
                            self._memory_weights,
                            damping_forms,
                            strict=True,
                        )
                    ),
                    0,
                )
                if boundary_form is not None:
                    left_form += (0.5 / step_size) * boundary_form
                self._left = fd.assemble(left_form, mat_type="aij")
        else:
            self._build_pml_system()
        self._left_solver = fd.LinearSolver(
            self._left,
            solver_parameters=self._parameters,
        )
        self._sources, self._array_sources = self._prepare_sources(self.sources)

    def _add_filter_chain(
        self,
        form: Any,
        trials: tuple[Any, ...],
        tests: tuple[Any, ...],
        *,
        start: int,
        input_field: Any,
    ) -> tuple[Any, Any]:
        fd = self._fd
        assert self.attenuation_filter_length is not None
        previous = input_field
        for offset in range(self._filter_component_count):
            filtered = trials[start + offset]
            filtered_test = tests[start + offset]
            form += fd.inner(filtered, filtered_test) * fd.dx
            form += (
                self.attenuation_filter_length**2
                * fd.inner(fd.grad(filtered), fd.grad(filtered_test))
                * fd.dx
            )
            form -= fd.inner(previous, filtered_test) * fd.dx
            previous = filtered
        return form, previous

    def _build_filtered_scalar_system(self) -> None:
        fd = self._fd
        component_count = 1 + self._filter_component_count
        mixed_space = self.space
        for _ in range(component_count - 1):
            mixed_space *= self.space
        self._mixed_space = mixed_space
        trials = fd.TrialFunctions(mixed_space)
        tests = fd.TestFunctions(mixed_space)
        pressure = trials[0]
        pressure_test = tests[0]
        form: Any = 0
        form, filtered_pressure = self._add_filter_chain(
            form,
            trials,
            tests,
            start=1,
            input_field=pressure,
        )
        form += (
            (1.0 / self.dt**2)
            * self._mass_coefficient
            * fd.inner(pressure, pressure_test)
            * fd.dx
        )
        if self.stiffness_theta:
            form += (
                self.stiffness_theta
                * self._inverse_density
                * fd.inner(fd.grad(pressure), fd.grad(pressure_test))
                * fd.dx
            )
        for material, weight in zip(
            self._effective_materials,
            self._memory_weights,
            strict=True,
        ):
            form += (
                weight
                * material.indicator
                * (material.damping + self._domain_zero)
                / material.density
                * fd.inner(fd.grad(filtered_pressure), fd.grad(pressure_test))
                * fd.dx
            )
        for boundary in self.boundaries:
            form += (
                (0.5 / self.dt)
                * boundary.coefficient
                * fd.inner(pressure, pressure_test)
                * (
                    fd.ds
                    if boundary.boundary_id is None
                    else fd.ds(boundary.boundary_id)
                )
            )
        self._left = fd.assemble(form, mat_type="aij")

    def _build_pml_system(self) -> None:
        fd = self._fd
        assert self.pml is not None
        include_integral = self.dimension == 3
        physical_component_count = 2 + int(include_integral)
        # Each auxiliary field of the layer is held at the points of the
        # quadrature rule of degree 2 (k - 1) for a pressure of degree k, and
        # the damping profiles are evaluated at these points. The auxiliary
        # equation then holds at each point, and the trapezoidal rule gives
        #     phi^{n+1} = a phi^n - b (g^{n+1} + g^n),
        #     a = (1/dt - sigma/2) / (1/dt + sigma/2),
        #     b = (1/2) / (1/dt + sigma/2),
        # with g the source term of the field. The step eliminates the fields
        # with this update. The solve holds the pressure, the velocity, the
        # pressure integral in 3D and the attenuation filter chain, and the
        # fields enter its right side.
        mesh = self.space.mesh()
        rule_degree = 2 * (self.space.ufl_element().degree() - 1)
        point_space = fd.FunctionSpace(
            mesh,
            fd.FiniteElement(
                "Quadrature", mesh.ufl_cell(), rule_degree, quad_scheme="default"
            ),
        )
        point_measure = fd.dx(degree=rule_degree, scheme="default")
        self._pml_point_space = point_space
        trailing_count = int(include_integral) + self._filter_component_count
        mixed_space = fd.MixedFunctionSpace(
            [self.space, self.space] + [self.space] * trailing_count
        )
        self._mixed_space = mixed_space
        trials = fd.TrialFunctions(mixed_space)
        tests = fd.TestFunctions(mixed_space)
        pressure = trials[0]
        pressure_test = tests[0]
        velocity = trials[1]
        velocity_test = tests[1]
        integral = trials[2] if include_integral else None
        integral_test = tests[2] if include_integral else None
        sigma = tuple(field + self._domain_zero for field in self.pml.damping)
        sigma_sum = sum(sigma)
        sigma_pair_sum = sum(
            sigma[first] * sigma[second]
            for first in range(self.dimension)
            for second in range(first + 1, self.dimension)
        )
        sigma_product = sigma[0] * sigma[1] * sigma[2] if include_integral else 0

        # The first-order system reads M y' + A y = f. The trapezoidal rule
        # gives (M/dt + A/2) y^{n+1} = (M/dt - A/2) y^n + f^{n+1/2}, so the
        # time-derivative masses and the coupling operator are kept apart.
        # Only the attenuation memory and the Helmholtz filter chain are
        # evaluated at the end of the step and therefore enter the left side
        # alone.
        mass = (1.0 / self.dt) * fd.inner(pressure, pressure_test) * fd.dx
        mass += (
            (1.0 / self.dt)
            * self._mass_coefficient
            * fd.inner(velocity, velocity_test)
            * fd.dx
        )
        coupling = -fd.inner(velocity, pressure_test) * fd.dx
        coupling += (
            sigma_sum
            * self._mass_coefficient
            * fd.inner(velocity, velocity_test)
            * fd.dx
        )
        coupling += (
            sigma_pair_sum
            * self._mass_coefficient
            * fd.inner(pressure, velocity_test)
            * fd.dx
        )
        coupling += (
            self._inverse_density
            * fd.inner(fd.grad(pressure), fd.grad(velocity_test))
            * fd.dx
        )
        for boundary in self.boundaries:
            coupling += (
                boundary.coefficient
                * fd.inner(velocity, velocity_test)
                * (
                    fd.ds
                    if boundary.boundary_id is None
                    else fd.ds(boundary.boundary_id)
                )
            )
        if include_integral:
            assert integral is not None
            coupling += (
                sigma_product
                * self._mass_coefficient
                * fd.inner(integral, velocity_test)
                * fd.dx
            )

        # The field of each axis enters the equation for the velocity as
        # phi d_a w. Its update adds -b (g^{n+1} + g^n) d_a w to the coupling
        # and a phi^n d_a w to the right side. The source term is
        # g = b_a d_a p / rho, with b_a the damping of the axis minus that of
        # the other axes. In 3D the stretched coordinates also give a term
        # -c_a d_a psi / rho in g, with c_a the product of the other two
        # dampings and psi the pressure integral. That term makes the layer
        # grow on unstructured tetrahedral meshes, and the model drops it, as
        # the reduced layer of Kaltenbacher, Kaltenbacher and Sim (2013) does.
        point_trial = fd.TrialFunction(point_space)
        space_trial = fd.TrialFunction(self.space)
        space_test = fd.TestFunction(self.space)
        inverse_step = 1.0 / self.dt
        decay = []
        feedback = []
        pressure_update = []
        for axis in range(self.dimension):
            others = [sigma[index] for index in range(self.dimension) if index != axis]
            b_coefficient = sigma[axis] - sum(others)
            denominator = inverse_step + 0.5 * sigma[axis]
            forcing = 0.5 / denominator
            rate = (inverse_step - 0.5 * sigma[axis]) / denominator
            coupling -= (
                forcing
                * self._inverse_density
                * b_coefficient
                * pressure.dx(axis)
                * velocity_test.dx(axis)
                * point_measure
            )
            decay.append(
                fd.Function(point_space, name=f"pml_decay_{axis}").interpolate(rate)
            )
            feedback.append(
                fd.assemble(
                    -0.5
                    * (1.0 + rate)
                    * point_trial
                    * space_test.dx(axis)
                    * point_measure,
                    mat_type="aij",
                )
            )
            pressure_update.append(
                fd.assemble(
                    fd.interpolate(
                        -forcing
                        * self._inverse_density
                        * b_coefficient
                        * space_trial.dx(axis),
                        point_space,
                    )
                )
            )
        self._pml_decay = tuple(decay)
        self._pml_feedback = tuple(feedback)
        self._pml_pressure_update = tuple(pressure_update)
        if include_integral:
            assert integral is not None and integral_test is not None
            mass += (1.0 / self.dt) * fd.inner(integral, integral_test) * fd.dx
            coupling -= fd.inner(pressure, integral_test) * fd.dx

        end_of_step: Any = 0
        attenuation_pressure = pressure
        if self._filter_component_count:
            end_of_step, attenuation_pressure = self._add_filter_chain(
                end_of_step,
                trials,
                tests,
                start=physical_component_count,
                input_field=pressure,
            )
        for material, weight in zip(
            self._effective_materials,
            self._memory_weights,
            strict=True,
        ):
            end_of_step += (
                weight
                * material.indicator
                * (material.damping + self._domain_zero)
                / material.density
                * fd.inner(fd.grad(attenuation_pressure), fd.grad(velocity_test))
                * fd.dx
            )

        bcs = None
        if self.pml.outer_boundary:
            self._outer_bc = fd.DirichletBC(mixed_space.sub(0), 0.0, "on_boundary")
            pressure_outer_bc = fd.DirichletBC(self.space, 0.0, "on_boundary")
            self._pressure_outer_bc = pressure_outer_bc
            self._outer_nodes = pressure_outer_bc.nodes
            bcs = self._outer_bc
        self._left = fd.assemble(
            mass + 0.5 * coupling + end_of_step,
            bcs=bcs,
            mat_type="aij",
        )
        self._right = fd.assemble(mass - 0.5 * coupling, mat_type="aij")

    def _prepare_sources(
        self,
        sources: Sequence[CaputoWismerSource | CaputoWismerArraySource],
    ) -> tuple[tuple[_PreparedSource, ...], tuple[_PreparedArraySource, ...]]:
        fd = self._fd
        test = fd.TestFunction(self.space)
        prepared = []
        arrays = []
        for source in sources:
            if isinstance(source, CaputoWismerSource):
                signal = np.asarray(source.signal, dtype=np.float64)
                if signal.shape != (self.num_steps + 1,):
                    raise ValueError(
                        f"source signal must have shape ({self.num_steps + 1},)"
                    )
                if not np.all(np.isfinite(signal)):
                    raise ValueError("source signal must be finite")
                if source.region == "volume":
                    if source.boundary_id is not None:
                        raise ValueError(
                            "boundary_id is only valid for a boundary source"
                        )
                    measure = fd.dx
                elif source.region == "boundary":
                    measure = (
                        fd.ds
                        if source.boundary_id is None
                        else fd.ds(source.boundary_id)
                    )
                else:
                    raise ValueError("source region must be 'volume' or 'boundary'")
                load = fd.assemble(fd.inner(source.profile, test) * measure)
                prepared.append(_PreparedSource(load=load, signal=signal.copy()))
                continue
            if isinstance(source, CaputoWismerArraySource):
                if source.array.space != self.space:
                    raise ValueError("array source must belong to the model space")
                signals = np.asarray(source.signals, dtype=np.float64)
                shape = (self.num_steps + 1, source.array.num_sensors)
                if signals.shape != shape:
                    raise ValueError(f"array source signals must have shape {shape}")
                if not np.all(np.isfinite(signals)):
                    raise ValueError("array source signals must be finite")
                arrays.append(
                    _PreparedArraySource(
                        array=source.array,
                        signals=signals.copy(),
                    )
                )
                continue
            raise TypeError(
                "sources must contain CaputoWismerSource or "
                "CaputoWismerArraySource objects"
            )
        return tuple(prepared), tuple(arrays)

    def _function(self, name: str) -> Any:
        return self._fd.Function(self.space, name=name)

    def _covector(self, name: str) -> Any:
        return self._fd.Cofunction(self.space.dual(), name=name)

    @staticmethod
    def _axpy(target: Any, scale: float, source: Any) -> None:
        with target.dat.vec as target_vector, source.dat.vec_ro as source_vector:
            target_vector.axpy(float(scale), source_vector)

    @staticmethod
    def _matrix_axpy(
        matrix: Any,
        source: Any,
        target: Any,
        scale: float,
        *,
        transpose: bool = False,
        work: Any = None,
    ) -> None:
        temporary = target.copy(deepcopy=True) if work is None else work
        temporary.assign(0.0)
        with source.dat.vec_ro as source_vector, temporary.dat.vec as temporary_vector:
            if transpose:
                matrix.petscmat.multTranspose(source_vector, temporary_vector)
            else:
                matrix.petscmat.mult(source_vector, temporary_vector)
        CaputoWismerModel._axpy(target, scale, temporary)

    def _filter_primal(self, source: Any, *, out: Any = None) -> Any:
        if self._filter_solver is None:
            if out is None:
                return source
            out.assign(source)
            return out
        current = source
        result = self._function("attenuation_filtered_state") if out is None else out
        right_hand_side = self._covector("attenuation_filter_rhs")
        for _ in range(self.attenuation_filter_order):
            right_hand_side.assign(0.0)
            self._matrix_axpy(self._l2_mass, current, right_hand_side, 1.0)
            self._filter_solver.solve(result, right_hand_side)
            current = result
        return result

    def _filter_transpose(self, source: Any, *, out: Any = None) -> Any:
        if self._filter_solver is None:
            if out is None:
                return source
            out.assign(source)
            return out
        current = source
        result = self._covector("attenuation_filter_transpose") if out is None else out
        solution = self._function("attenuation_filter_transpose_solution")
        for _ in range(self.attenuation_filter_order):
            with current.dat.vec_ro as source_vector, solution.dat.vec as target_vector:
                target_vector.set(0.0)
                self._filter_solver.ksp.solveTranspose(source_vector, target_vector)
            result.assign(0.0)
            self._matrix_axpy(self._l2_mass, solution, result, 1.0, transpose=True)
            current = result
        return result

    def _auxiliary_function(self, name: str) -> Any:
        return self._fd.Function(self._pml_point_space, name=name)

    def _auxiliary_covector(self, name: str) -> Any:
        return self._fd.Cofunction(self._pml_point_space.dual(), name=name)

    def _new_pml_state(self) -> tuple[tuple[Any, ...], Any | None]:
        if self.pml is None:
            return (), None
        auxiliaries = tuple(
            self._auxiliary_function(f"pml_auxiliary_{axis}")
            for axis in range(self.dimension)
        )
        integral = (
            self._function("pml_pressure_integral") if self.dimension == 3 else None
        )
        return auxiliaries, integral

    def _source_rhs(
        self,
        target: Any,
        weighted_steps: tuple[tuple[int, float], ...],
    ) -> None:
        for step, weight in weighted_steps:
            for source in self._sources:
                self._axpy(target, weight * source.signal[step], source.load)
            for array_source in self._array_sources:
                load = array_source.array.adjoint_covector(array_source.signals[step])
                self._axpy(target, weight, load)

    def _pressure_rhs(
        self,
        current: Any,
        previous: Any,
        previous_increment: np.ndarray,
        modes: tuple[np.ndarray, ...],
        memory: tuple[np.ndarray, ...],
        step: int,
    ) -> Any:
        """Right side of the Newmark update centred on ``current`` at ``step``.

        The attenuation uses ``(D^{n+1} + 2 D^n + D^{n-1}) / 4``. The rows of
        each array in ``memory`` hold ``D^n`` and ``D^{n-1}``, and
        ``previous_increment`` holds ``p^n - p^{n-1}`` for the memory.
        """
        assert self.stiffness_theta is not None
        theta = self.stiffness_theta
        rhs = self._covector("caputo_wismer_pressure_rhs")
        work = self._covector("caputo_wismer_matrix_work")
        material_state = self._function("caputo_wismer_material_state")
        filtered_state = self._function("caputo_wismer_filtered_material_state")
        inverse_dt_squared = 1.0 / self.dt**2
        self._matrix_axpy(
            self._wave_mass,
            current,
            rhs,
            2.0 * inverse_dt_squared,
            work=work,
        )
        self._matrix_axpy(
            self._wave_mass,
            previous,
            rhs,
            -inverse_dt_squared,
            work=work,
        )
        self._matrix_axpy(
            self._stiffness,
            current,
            rhs,
            -(1.0 - 2.0 * theta),
            work=work,
        )
        self._matrix_axpy(
            self._stiffness,
            previous,
            rhs,
            -theta,
            work=work,
        )
        if self._boundary is not None:
            self._matrix_axpy(
                self._boundary,
                previous,
                rhs,
                0.5 / self.dt,
                work=work,
            )
        for damping, mode_values, levels, coefficients in zip(
            self._damping,
            modes,
            memory,
            self._recurrence,
            strict=True,
        ):
            self._explicit_attenuation(
                coefficients,
                mode_values,
                levels,
                current,
                previous_increment,
                out=material_state,
            )
            action_state = self._filter_primal(material_state, out=filtered_state)
            self._matrix_axpy(damping, action_state, rhs, -1.0, work=work)
        self._source_rhs(rhs, ((step, 1.0),))
        return rhs

    def _explicit_attenuation(
        self,
        coefficients: _MemoryRecurrence,
        mode_values: np.ndarray,
        levels: np.ndarray,
        current: Any,
        previous_increment: np.ndarray,
        *,
        out: Any,
    ) -> None:
        """Set ``out`` to the averaged ``D`` without its ``p^{n+1}`` part."""
        new, present, old = self._level_weights
        data = out.dat.data
        np.matmul(
            new * (coefficients.decay * coefficients.weights),
            mode_values,
            out=data,
        )
        data -= new * coefficients.implicit_weight * current.dat.data_ro
        data += new * coefficients.previous_weight * previous_increment
        data += present * levels[0]
        data += old * levels[1]

    def _advance_memory(
        self,
        modes: tuple[np.ndarray, ...],
        memory: tuple[np.ndarray, ...],
        increment: np.ndarray,
        previous_increment: np.ndarray,
    ) -> None:
        """Advance the modes and the levels of ``D`` by one step."""
        for mode_values, levels, coefficients in zip(
            modes,
            memory,
            self._recurrence,
            strict=True,
        ):
            levels[1] = levels[0]
            np.matmul(
                coefficients.decay * coefficients.weights,
                mode_values,
                out=levels[0],
            )
            levels[0] += coefficients.implicit_weight * increment
            levels[0] += coefficients.previous_weight * previous_increment
            mode_values *= coefficients.decay[:, None]
            mode_values += coefficients.current[:, None] * increment[None, :]
            mode_values += coefficients.previous[:, None] * previous_increment[None, :]

    def _consistent_previous(self, initial_pressure: Any) -> Any:
        """Return ``p^{-1} = p^0 + dt^2 a^0 / 2`` for a field at rest.

        Starting the three-level update from ``p^{-1} = p^0`` would impose
        the zero initial velocity only to first order.
        """
        residual = self._covector("caputo_wismer_initial_residual")
        work = self._covector("caputo_wismer_initial_work")
        self._matrix_axpy(self._stiffness, initial_pressure, residual, -1.0, work=work)
        self._source_rhs(residual, ((0, 1.0),))
        acceleration = self._function("caputo_wismer_initial_acceleration")
        self._wave_mass_solver.solve(acceleration, residual)
        previous = initial_pressure.copy(deepcopy=True)
        self._axpy(previous, 0.5 * self.dt**2, acceleration)
        return previous

    def _solve_scalar_step(self, pressure_rhs: Any) -> Any:
        if self._filter_component_count:
            assert self._mixed_space is not None
            rhs = self._fd.Cofunction(
                self._mixed_space.dual(), name="caputo_wismer_filtered_rhs"
            )
            rhs.subfunctions[0].assign(pressure_rhs)
            solution = self._fd.Function(
                self._mixed_space, name="caputo_wismer_filtered_solution"
            )
            self._left_solver.solve(solution, rhs)
            pressure = self._function("caputo_wismer_next_pressure")
            pressure.assign(solution.subfunctions[0])
            return pressure
        pressure = self._function("caputo_wismer_next_pressure")
        self._left_solver.solve(pressure, pressure_rhs)
        return pressure

    def _solve_pml_step(
        self,
        current: Any,
        previous_increment: np.ndarray,
        velocity: Any,
        modes: tuple[np.ndarray, ...],
        memory: tuple[np.ndarray, ...],
        auxiliaries: tuple[Any, ...],
        integral: Any | None,
        step: int,
    ) -> tuple[Any, Any, tuple[Any, ...], Any | None]:
        assert self.pml is not None
        assert self._mixed_space is not None
        assert self._right is not None
        state = self._fd.Function(self._mixed_space, name="caputo_wismer_mixed_state")
        state.subfunctions[0].assign(current)
        state.subfunctions[1].assign(velocity)
        if integral is not None:
            state.subfunctions[2].assign(integral)
        rhs = self._fd.Cofunction(
            self._mixed_space.dual(), name="caputo_wismer_mixed_rhs"
        )
        with state.dat.vec_ro as state_vector, rhs.dat.vec as rhs_vector:
            self._right.petscmat.mult(state_vector, rhs_vector)
        work = self._covector("caputo_wismer_pml_rhs_work")
        velocity_block = rhs.subfunctions[1]
        for feedback, auxiliary in zip(self._pml_feedback, auxiliaries, strict=True):
            self._matrix_axpy(feedback, auxiliary, velocity_block, 1.0, work=work)
        material_state = self._function("caputo_wismer_pml_material_state")
        filtered_state = self._function("caputo_wismer_pml_filtered_material_state")
        for damping, mode_values, levels, coefficients in zip(
            self._damping,
            modes,
            memory,
            self._recurrence,
            strict=True,
        ):
            self._explicit_attenuation(
                coefficients,
                mode_values,
                levels,
                current,
                previous_increment,
                out=material_state,
            )
            action_state = self._filter_primal(
                material_state,
                out=filtered_state,
            )
            self._matrix_axpy(
                damping,
                action_state,
                velocity_block,
                -1.0,
                work=work,
            )
        self._source_rhs(velocity_block, ((step, 0.5), (step + 1, 0.5)))
        if self._outer_nodes is not None:
            rhs.subfunctions[0].dat.data_with_halos[self._outer_nodes] = 0.0
        solution = self._fd.Function(
            self._mixed_space, name="caputo_wismer_mixed_solution"
        )
        self._left_solver.solve(solution, rhs)
        pressure = self._function("caputo_wismer_next_pressure")
        pressure.assign(solution.subfunctions[0])
        next_velocity = self._function("caputo_wismer_next_velocity")
        next_velocity.assign(solution.subfunctions[1])
        next_integral = None
        if integral is not None:
            next_integral = self._function("pml_pressure_integral_next")
            next_integral.assign(solution.subfunctions[2])
        pressure_sum = self._function("pml_pressure_sum")
        pressure_sum.assign(pressure)
        pressure_sum += current
        next_auxiliaries = []
        for axis, auxiliary in enumerate(auxiliaries):
            next_auxiliary = self._auxiliary_function(f"pml_auxiliary_{axis}_next")
            point_work = self._auxiliary_function("pml_auxiliary_work")
            self._matrix_axpy(
                self._pml_pressure_update[axis],
                pressure_sum,
                next_auxiliary,
                1.0,
                work=point_work,
            )
            next_auxiliary.dat.data[:] += (
                self._pml_decay[axis].dat.data_ro * auxiliary.dat.data_ro
            )
            next_auxiliaries.append(next_auxiliary)
        return pressure, next_velocity, tuple(next_auxiliaries), next_integral

    def propagate(
        self,
        initial_pressure: Any,
        *,
        record_history: bool = False,
    ) -> CaputoWismerPropagation:
        """Advance an initial pressure over all steps of the model.

        The sources of the model drive the equation. The initial velocity is
        zero.

        Parameters
        ----------
        initial_pressure : firedrake.Function
            The pressure at time zero, on ``space``. The method leaves it
            unchanged.
        record_history : bool, default False
            Pass ``True`` to keep a copy of the pressure at every time.

        Returns
        -------
        ~yonderdrake.applications.CaputoWismerPropagation
            The final pressure, the sensor data and the recorded history.

        Raises
        ------
        ValueError
            If ``initial_pressure`` is on another space.
        """
        if initial_pressure.function_space() != self.space:
            raise ValueError("initial_pressure must belong to the model space")
        current = initial_pressure.copy(deepcopy=True)
        if self._pressure_outer_bc is not None:
            self._pressure_outer_bc.apply(current)
        previous = (
            self._consistent_previous(current)
            if self.pml is None
            else current.copy(deepcopy=True)
        )
        velocity = self._function("caputo_wismer_velocity")
        modes = tuple(
            np.zeros(
                (coefficients.decay.size, current.dat.data_ro.size),
                dtype=np.float64,
            )
            for coefficients in self._recurrence
        )
        memory = tuple(
            np.zeros((2, current.dat.data_ro.size), dtype=np.float64)
            for _ in self._recurrence
        )
        auxiliaries, integral = self._new_pml_state()
        sensor_data = (
            None
            if self.sensors is None
            else np.empty(
                (self.num_steps + 1, self.sensors.num_sensors),
                dtype=np.float64,
            )
        )
        if sensor_data is not None:
            assert self.sensors is not None
            sensor_data[0] = self.sensors.sample(current)
        history = [current.copy(deepcopy=True)] if record_history else []
        increment = self._function("caputo_wismer_pressure_increment")
        previous_increment = self._function("caputo_wismer_previous_increment")
        for step in range(self.num_steps):
            if self.pml is None:
                pressure_rhs = self._pressure_rhs(
                    current,
                    previous,
                    previous_increment.dat.data_ro,
                    modes,
                    memory,
                    step,
                )
                next_pressure = self._solve_scalar_step(pressure_rhs)
                next_velocity = velocity
                next_auxiliaries = ()
                next_integral = None
            else:
                (
                    next_pressure,
                    next_velocity,
                    next_auxiliaries,
                    next_integral,
                ) = self._solve_pml_step(
                    current,
                    previous_increment.dat.data_ro,
                    velocity,
                    modes,
                    memory,
                    auxiliaries,
                    integral,
                    step,
                )
            increment.assign(next_pressure)
            increment -= current
            self._advance_memory(
                modes,
                memory,
                increment.dat.data_ro,
                previous_increment.dat.data_ro,
            )
            previous_increment.assign(increment)
            previous.assign(current)
            current.assign(next_pressure)
            velocity.assign(next_velocity)
            auxiliaries = next_auxiliaries
            integral = next_integral
            if sensor_data is not None:
                assert self.sensors is not None
                sensor_data[step + 1] = self.sensors.sample(current)
            if record_history:
                history.append(current.copy(deepcopy=True))
        current.rename("caputo_wismer_final_pressure")
        return CaputoWismerPropagation(
            final_pressure=current,
            sensor_data=sensor_data,
            field_history=tuple(history),
        )

    def _new_adjoint_memory(
        self, size: int
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], np.ndarray]:
        """Zero multipliers of the modes, of the levels of ``D``, and of the
        previous increment."""
        modes = tuple(
            np.zeros((coefficients.decay.size, size), dtype=np.float64)
            for coefficients in self._recurrence
        )
        memory = tuple(np.zeros((2, size), dtype=np.float64) for _ in self._recurrence)
        return modes, memory, np.zeros(size, dtype=np.float64)

    def _advance_memory_transpose(
        self,
        adjoint_modes: tuple[np.ndarray, ...],
        adjoint_memory: tuple[np.ndarray, ...],
        adjoint_increment: np.ndarray,
        next_pressure: Any,
        current_pressure: Any,
    ) -> None:
        """Transpose of :meth:`_advance_memory` with respect to the increments.

        On entry ``adjoint_increment`` multiplies ``p^{n+1} - p^n`` as the
        previous increment of the next step. On return it multiplies
        ``p^n - p^{n-1}``.
        """
        contribution = np.empty_like(adjoint_increment)
        previous = np.zeros_like(adjoint_increment)
        for mode_values, levels, coefficients in zip(
            adjoint_modes,
            adjoint_memory,
            self._recurrence,
            strict=True,
        ):
            np.matmul(coefficients.current, mode_values, out=contribution)
            adjoint_increment += contribution
            adjoint_increment += coefficients.implicit_weight * levels[0]
            np.matmul(coefficients.previous, mode_values, out=contribution)
            previous += contribution
            previous += coefficients.previous_weight * levels[0]
        next_pressure.dat.data[:] += adjoint_increment
        current_pressure.dat.data[:] -= adjoint_increment
        adjoint_increment[:] = previous

    def _explicit_attenuation_transpose(
        self,
        coefficients: _MemoryRecurrence,
        mode_values: np.ndarray,
        levels: np.ndarray,
        adjoint_increment: np.ndarray,
        material_action: Any,
        current_pressure: Any,
    ) -> None:
        """Transpose of :meth:`_explicit_attenuation` and of the memory state.

        ``material_action`` is the transposed damping applied to the
        multiplier of the step. The method moves ``mode_values`` and
        ``levels`` one time level back.
        """
        new, present, old = self._level_weights
        action = material_action.dat.data_ro
        self._axpy(
            current_pressure,
            new * coefficients.implicit_weight,
            material_action,
        )
        adjoint_increment -= new * coefficients.previous_weight * action
        history = levels[0] - new * action
        mode_values *= coefficients.decay[:, None]
        mode_values += (coefficients.decay * coefficients.weights)[:, None] * (
            history[None, :]
        )
        levels[0] = levels[1] - present * action
        levels[1] = -old * action

    def _solve_step_transpose(
        self,
        pressure: Any,
    ) -> Any:
        if self._filter_component_count:
            assert self._mixed_space is not None
            rhs = self._fd.Cofunction(
                self._mixed_space.dual(), name="caputo_wismer_filtered_adjoint_rhs"
            )
            rhs.subfunctions[0].assign(pressure)
            solution = self._fd.Function(
                self._mixed_space,
                name="caputo_wismer_filtered_adjoint_multiplier",
            )
            with rhs.dat.vec_ro as source_vector, solution.dat.vec as target_vector:
                target_vector.set(0.0)
                self._left_solver.ksp.solveTranspose(source_vector, target_vector)
            result = self._function("caputo_wismer_adjoint_multiplier")
            result.assign(solution.subfunctions[0])
            return result
        result = self._function("caputo_wismer_adjoint_multiplier")
        with pressure.dat.vec_ro as source_vector, result.dat.vec as target_vector:
            target_vector.set(0.0)
            self._left_solver.ksp.solveTranspose(source_vector, target_vector)
        return result

    def _solve_pml_step_transpose(
        self,
        pressure: Any,
        velocity: Any,
        auxiliaries: tuple[Any, ...],
        integral: Any | None,
    ) -> tuple[Any, Any, tuple[Any, ...]]:
        """Transpose one trapezoidal step.

        Returns the velocity multiplier, which the attenuation memory needs,
        the multiplier of the state of the solve at the start of the step, and
        the multipliers of the auxiliary fields at the start of the step.
        """
        assert self.pml is not None
        assert self._mixed_space is not None
        assert self._right is not None
        # Transpose of the point update of the auxiliary fields. It takes the
        # sum of the pressures at both ends of the step.
        pressure_update = self._covector("pml_pressure_update_adjoint")
        update_work = self._covector("pml_update_adjoint_work")
        for axis, auxiliary in enumerate(auxiliaries):
            self._matrix_axpy(
                self._pml_pressure_update[axis],
                auxiliary,
                pressure_update,
                1.0,
                transpose=True,
                work=update_work,
            )
        rhs = self._fd.Cofunction(
            self._mixed_space.dual(), name="caputo_wismer_mixed_adjoint_rhs"
        )
        rhs.subfunctions[0].assign(pressure)
        self._axpy(rhs.subfunctions[0], 1.0, pressure_update)
        rhs.subfunctions[1].assign(velocity)
        if integral is not None:
            rhs.subfunctions[2].assign(integral)
        if self._outer_nodes is not None:
            rhs.subfunctions[0].dat.data_with_halos[self._outer_nodes] = 0.0
        solution = self._fd.Function(
            self._mixed_space, name="caputo_wismer_mixed_adjoint_multiplier"
        )
        with rhs.dat.vec_ro as source_vector, solution.dat.vec as target_vector:
            target_vector.set(0.0)
            self._left_solver.ksp.solveTranspose(source_vector, target_vector)
        if self._outer_bc is not None:
            self._outer_bc.apply(solution)
        velocity_result = self._function("pml_velocity_adjoint_multiplier")
        velocity_result.assign(solution.subfunctions[1])
        state_contribution = self._fd.Cofunction(
            self._mixed_space.dual(), name="caputo_wismer_mixed_adjoint_state"
        )
        with (
            solution.dat.vec_ro as multiplier_vector,
            state_contribution.dat.vec as contribution_vector,
        ):
            self._right.petscmat.multTranspose(multiplier_vector, contribution_vector)
        self._axpy(state_contribution.subfunctions[0], 1.0, pressure_update)
        auxiliary_contributions = []
        for axis, auxiliary in enumerate(auxiliaries):
            contribution = self._auxiliary_covector("adjoint_pml_auxiliary_input")
            self._matrix_axpy(
                self._pml_feedback[axis],
                solution.subfunctions[1],
                contribution,
                1.0,
                transpose=True,
            )
            contribution.dat.data[:] += (
                self._pml_decay[axis].dat.data_ro * auxiliary.dat.data_ro
            )
            auxiliary_contributions.append(contribution)
        return velocity_result, state_contribution, tuple(auxiliary_contributions)

    def _adjoint_covector_pml(self, values: np.ndarray) -> Any:
        assert self.sensors is not None
        adjoint_pressure = self.sensors.adjoint_covector(values[-1])
        adjoint_velocity = self._covector("adjoint_pml_velocity")
        adjoint_auxiliaries = tuple(
            self._auxiliary_covector(f"adjoint_pml_auxiliary_{axis}")
            for axis in range(self.dimension)
        )
        adjoint_integral = (
            self._covector("adjoint_pml_integral") if self.dimension == 3 else None
        )
        adjoint_modes, adjoint_memory, adjoint_increment = self._new_adjoint_memory(
            adjoint_pressure.dat.data_ro.size
        )
        matrix_work = self._covector("adjoint_pml_matrix_work")
        damping_action = self._covector("adjoint_pml_damping_action")
        filtered_action = self._covector("adjoint_pml_filtered_damping_action")
        observation = self._covector("adjoint_pml_sensor_observation")

        for step in range(self.num_steps - 1, -1, -1):
            pressure_contribution = self._covector("adjoint_pml_pressure_input")
            velocity_contribution = self._covector("adjoint_pml_velocity_input")
            self._advance_memory_transpose(
                adjoint_modes,
                adjoint_memory,
                adjoint_increment,
                adjoint_pressure,
                pressure_contribution,
            )

            (
                velocity_multiplier,
                state_contribution,
                next_auxiliary_adjoint,
            ) = self._solve_pml_step_transpose(
                adjoint_pressure,
                adjoint_velocity,
                adjoint_auxiliaries,
                adjoint_integral,
            )
            self._axpy(pressure_contribution, 1.0, state_contribution.subfunctions[0])
            self._axpy(velocity_contribution, 1.0, state_contribution.subfunctions[1])
            for damping, mode_values, levels, coefficients in zip(
                self._damping,
                adjoint_modes,
                adjoint_memory,
                self._recurrence,
                strict=True,
            ):
                damping_action.assign(0.0)
                self._matrix_axpy(
                    damping,
                    velocity_multiplier,
                    damping_action,
                    1.0,
                    transpose=True,
                    work=matrix_work,
                )
                material_action = self._filter_transpose(
                    damping_action,
                    out=filtered_action,
                )
                self._explicit_attenuation_transpose(
                    coefficients,
                    mode_values,
                    levels,
                    adjoint_increment,
                    material_action,
                    pressure_contribution,
                )

            next_integral_adjoint = None
            if adjoint_integral is not None:
                next_integral_adjoint = self._covector("adjoint_pml_integral_input")
                next_integral_adjoint.assign(state_contribution.subfunctions[2])
            self.sensors.adjoint_covector(values[step], out=observation)
            self._axpy(pressure_contribution, 1.0, observation)
            adjoint_pressure = pressure_contribution
            adjoint_velocity = velocity_contribution
            adjoint_auxiliaries = next_auxiliary_adjoint
            adjoint_integral = next_integral_adjoint

        if self._outer_nodes is not None:
            adjoint_pressure.dat.data_with_halos[self._outer_nodes] = 0.0
        adjoint_pressure.rename("initial_pressure_adjoint")
        return adjoint_pressure

    def adjoint_covector(self, sensor_values: Any) -> Any:
        """Apply the transpose of the map from the initial pressure to sensor data.

        The map is that of :meth:`propagate` for a model without sources. The
        transpose acts on the coefficient vectors and is exact for the discrete
        update.

        Parameters
        ----------
        sensor_values : numpy.ndarray
            Finite values of shape ``(num_steps + 1, num_sensors)``.

        Returns
        -------
        firedrake.Cofunction
            A cofunction on the dual of ``space``. Its pairing with an initial
            pressure equals the sum of ``sensor_values`` times the sensor data of
            that pressure.

        Raises
        ------
        ValueError
            If the model has no sensors, or if ``sensor_values`` does not have the
            stated shape or holds a value that is not finite.
        """
        if self.sensors is None:
            raise ValueError("the model has no sensor array")
        values = np.asarray(sensor_values, dtype=np.float64)
        expected_shape = (self.num_steps + 1, self.sensors.num_sensors)
        if values.shape != expected_shape:
            raise ValueError(f"sensor_values must have shape {expected_shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("sensor_values must be finite")
        if self.pml is not None:
            return self._adjoint_covector_pml(values)

        assert self.stiffness_theta is not None
        theta = self.stiffness_theta
        adjoint_current = self.sensors.adjoint_covector(values[-1])
        adjoint_previous = self._covector("adjoint_previous_pressure")
        adjoint_modes, adjoint_memory, adjoint_increment = self._new_adjoint_memory(
            adjoint_current.dat.data_ro.size
        )
        inverse_dt_squared = 1.0 / self.dt**2
        matrix_work = self._covector("adjoint_matrix_work")
        damping_action = self._covector("adjoint_damping_action")
        filtered_action = self._covector("adjoint_filtered_damping_action")
        observation = self._covector("adjoint_sensor_observation")

        for step in range(self.num_steps - 1, -1, -1):
            current_contribution = self._covector("adjoint_current_contribution")
            current_contribution.assign(adjoint_previous)
            previous_contribution = self._covector("adjoint_previous_contribution")
            self._advance_memory_transpose(
                adjoint_modes,
                adjoint_memory,
                adjoint_increment,
                adjoint_current,
                current_contribution,
            )

            multiplier = self._solve_step_transpose(adjoint_current)
            self._matrix_axpy(
                self._wave_mass,
                multiplier,
                current_contribution,
                2.0 * inverse_dt_squared,
                transpose=True,
                work=matrix_work,
            )
            self._matrix_axpy(
                self._wave_mass,
                multiplier,
                previous_contribution,
                -inverse_dt_squared,
                transpose=True,
                work=matrix_work,
            )
            self._matrix_axpy(
                self._stiffness,
                multiplier,
                current_contribution,
                -(1.0 - 2.0 * theta),
                transpose=True,
                work=matrix_work,
            )
            self._matrix_axpy(
                self._stiffness,
                multiplier,
                previous_contribution,
                -theta,
                transpose=True,
                work=matrix_work,
            )
            if self._boundary is not None:
                self._matrix_axpy(
                    self._boundary,
                    multiplier,
                    previous_contribution,
                    0.5 / self.dt,
                    transpose=True,
                    work=matrix_work,
                )
            for damping, mode_values, levels, coefficients in zip(
                self._damping,
                adjoint_modes,
                adjoint_memory,
                self._recurrence,
                strict=True,
            ):
                damping_action.assign(0.0)
                self._matrix_axpy(
                    damping,
                    multiplier,
                    damping_action,
                    1.0,
                    transpose=True,
                    work=matrix_work,
                )
                material_action = self._filter_transpose(
                    damping_action,
                    out=filtered_action,
                )
                self._explicit_attenuation_transpose(
                    coefficients,
                    mode_values,
                    levels,
                    adjoint_increment,
                    material_action,
                    current_contribution,
                )

            self.sensors.adjoint_covector(values[step], out=observation)
            self._axpy(current_contribution, 1.0, observation)
            adjoint_current = current_contribution
            adjoint_previous = previous_contribution

        result = self._covector("initial_pressure_adjoint")
        result.assign(adjoint_current)
        self._axpy(result, 1.0, adjoint_previous)
        # Transpose of the consistent start p^{-1} = p^0 - dt^2 M^-1 K p^0 / 2.
        start_multiplier = self._function("adjoint_initial_acceleration")
        with (
            adjoint_previous.dat.vec_ro as source_vector,
            start_multiplier.dat.vec as target_vector,
        ):
            target_vector.set(0.0)
            self._wave_mass_solver.ksp.solveTranspose(source_vector, target_vector)
        self._matrix_axpy(
            self._stiffness,
            start_multiplier,
            result,
            -0.5 * self.dt**2,
            transpose=True,
            work=matrix_work,
        )
        return result

    def adjoint(self, sensor_values: Any) -> Any:
        """Return the :math:`L^2` representative of :meth:`adjoint_covector`.

        The method solves a mass system with the cofunction as right-hand side.

        Parameters
        ----------
        sensor_values : numpy.ndarray
            Finite values of shape ``(num_steps + 1, num_sensors)``.

        Returns
        -------
        firedrake.Function
            A field on ``space``.

        Raises
        ------
        ValueError
            If the model has no sensors, or if ``sensor_values`` does not have the
            stated shape or holds a value that is not finite.
        """
        covector = self.adjoint_covector(sensor_values)
        result = self._function("initial_pressure_adjoint")
        self._l2_mass_solver.solve(result, covector)
        return result


__all__ = [
    "AttenuationMode",
    "CaputoWismerModel",
    "CaputoWismerPropagation",
]
