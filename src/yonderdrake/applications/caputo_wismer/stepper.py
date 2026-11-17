"""Caputo-Wismer wave stepping."""

from __future__ import annotations

from collections.abc import Sequence
from math import isclose, isfinite
from typing import Any

from yonderdrake.applications.caputo_wismer.model import CaputoWismerMaterial
from yonderdrake.applications.caputo_wismer.sources import (
    CaputoWismerImpedanceBoundary,
)
from yonderdrake.time.marker import CaputoDerivative
from yonderdrake.time.representations import (
    AlikhanovL21Sigma,
    BirkSong,
    SineDiffusive,
)
from yonderdrake.time.stepper import TimeMemoryStepper


class CaputoWismerStepper:
    r"""Advance the Caputo-Wismer wave equation one step at a time.

    The class builds the residual of the equation in
    :doc:`/examples/caputo-wismer-imaging` and passes it to
    :func:`~yonderdrake.TimeMemoryStepper`. The wave operator uses the Newmark
    update with :math:`\beta` equal to ``stiffness_theta`` and
    :math:`\gamma = 1/2`. The stepper centres the fractional term at the time
    level of the acceleration.

    Parameters
    ----------
    u : firedrake.Function
        The pressure, on a scalar ``CG`` space. Its value at construction is
        the initial pressure.
    t : firedrake.Constant or float
        The time at the start of the next step. Assign ``t + dt`` to it after
        each :meth:`advance`. A float cannot be assigned, so it permits one
        step only. Pass a :class:`~firedrake.constant.Constant` for a time
        loop.
    dt : firedrake.Constant or float
        The timestep.
    materials : sequence of ~yonderdrake.applications.CaputoWismerMaterial
        The materials, at least one.
    representation : object, optional
        A representation or a direct method, as
        :func:`~yonderdrake.TimeMemoryStepper` takes it. The default is
        :class:`~yonderdrake.BirkSong` with ``num_modes`` memory modes.
    num_modes : int, default 32
        The number of memory modes of the default representation, at least 1.
    volume_source : ufl.core.expr.Expr, optional
        The volume load :math:`f`. The default is a new field with the value
        zero, stored as the attribute ``volume_source``. The stepper reads a
        load that is an expression of ``t`` at the start of the step.
    boundary_source : ufl.core.expr.Expr, optional
        The boundary load :math:`g` on the whole boundary. The default is a new
        field with the value zero, stored as the attribute ``boundary_source``.
    boundaries : sequence, default ``()``
        :class:`~yonderdrake.applications.CaputoWismerImpedanceBoundary`
        objects.
    initial_velocity : float or ufl.core.expr.Expr, default 0.0
        The time derivative of the pressure at the initial time.
    bcs : firedrake.DirichletBC or sequence of firedrake.DirichletBC, optional
        Dirichlet conditions on the space of ``u``.
    stiffness_theta : float, default 0.25
        The Newmark parameter :math:`\beta`, from 0 through 1. The update is
        unconditionally stable for :math:`\beta \geq 1/4`.
    solver_parameters : dict, optional
        The PETSc options of the nonlinear solver.
    appctx : dict, optional
        The application context of the nonlinear solver.

    Attributes
    ----------
    u, t, dt, representation
        The arguments of the same name, with the default representation
        filled in.
    materials, boundaries : tuple
        The arguments of the same name as tuples.
    previous, older : firedrake.Function
        The pressure one step and two steps before ``u``.
    memory_previous, memory_older : tuple of firedrake.Function
        The discrete fractional derivative of ``previous`` and of ``older``,
        one field for each material. Materials with the same ``alpha`` share
        a field.
    volume_source, boundary_source
        The two loads. The update needs their value at ``t``, the start of
        the step. Before each :meth:`advance`, assign that value to a load
        field. A load that is an expression of ``t`` needs no assignment.
    residual : ufl.form.Form
        The residual that :func:`~yonderdrake.TimeMemoryStepper` received.

    Raises
    ------
    RuntimeError
        If Firedrake is not installed.
    TypeError
        If ``materials`` or ``boundaries`` holds an object of another class, or
        if ``stiffness_theta`` or the ``alpha`` of a material is not a real
        number.
    ValueError
        If ``materials`` is empty, if ``num_modes`` is not a positive ``int``,
        or if ``stiffness_theta`` is outside the closed interval
        :math:`[0, 1]`.
    NotImplementedError
        If ``u`` is not on a scalar ``CG`` space, or if ``representation`` is a
        :class:`~yonderdrake.SineDiffusive` or
        :class:`~yonderdrake.AlikhanovL21Sigma` object.

    Notes
    -----
    The constructor also raises under the conditions of
    :func:`~yonderdrake.TimeMemoryStepper`.

    The stepper centres the update at ``t``, the time of ``previous``. The
    fractional term has the weights :math:`1/4`, :math:`1/2` and :math:`1/4`
    on the discrete derivative at ``t + dt``, ``t`` and ``t - dt``. The two
    stored derivatives start at zero.

    The update uses the second difference of a uniform time grid.
    :meth:`advance` raises :class:`ValueError` when ``dt`` changes between
    steps, or between the start and the first step.

    The update is second order in time with and without damping, for the
    default representation and for ``LubichCQ(order="bdf2")``. Without
    damping, it has no numerical dissipation for every :math:`\beta`.
    ``tests/integration/test_caputo_wismer_firedrake.py`` measures the error of
    one eigenmode against the exact fractional oscillator. The test uses
    ``alpha=0.3``, a damping of 0.05 and 20, 40 and 80 steps to time 1. The
    errors are 1.39e-3, 3.47e-4 and 8.66e-5.

    Two conditions lower the convergence order in time:

    - A method of lower convergence order limits the update to that order.
      These are :class:`~yonderdrake.FullHistory`, ``LubichCQ(order="bdf1")``
      and :class:`~yonderdrake.FastObliviousCQ`.
    - A nonzero initial velocity with damping. The fractional derivative of
      the pressure then starts like :math:`t^{1-\alpha}`. With ``alpha=0.8``
      and a damping of 0.2, the same test file measures the convergence
      orders 1.37 and 1.29.

    Damping keeps the stability of the lossless update. The update has no
    step limit for :math:`\beta \geq 1/4`, and :math:`\beta = 0` keeps the
    limit of the central difference. A mode with ``dt`` times its angular
    frequency far above 2 alternates in sign from step to step. The three
    weights cancel on such a mode, so the update attenuates it weakly.

    The start is second order: the constructor solves a mass system for the
    initial acceleration. That solve reads the loads at construction. It
    assumes Dirichlet values that are constant in time and sets the
    acceleration to zero on their part of the boundary.

    To restart a run, store ``u``, ``previous``, ``older``, ``memory_previous``
    and ``memory_older`` with the checkpoint of :attr:`fractional_stepper`.
    Restore all of them before the next :meth:`advance`.
    """

    def __init__(
        self,
        u: Any,
        t: Any,
        dt: Any,
        *,
        materials: Sequence[CaputoWismerMaterial],
        representation: Any = None,
        num_modes: int = 32,
        volume_source: Any = None,
        boundary_source: Any = None,
        boundaries: Sequence[CaputoWismerImpedanceBoundary] = (),
        initial_velocity: Any = 0.0,
        bcs: Any = None,
        stiffness_theta: float = 0.25,
        solver_parameters: Any = None,
        appctx: Any = None,
    ) -> None:
        try:
            import firedrake as fd
            import ufl
        except ImportError as error:
            raise RuntimeError(
                "CaputoWismerStepper requires an active Firedrake environment"
            ) from error
        material_values = tuple(materials)
        if not material_values:
            raise ValueError("materials must contain at least one material")
        if any(
            not isinstance(material, CaputoWismerMaterial)
            for material in material_values
        ):
            raise TypeError("materials must contain CaputoWismerMaterial objects")
        if u.ufl_shape != ():
            raise NotImplementedError("CaputoWismerStepper supports scalar fields only")
        space = u.function_space()
        if space.ufl_element().family() != "Lagrange":
            raise NotImplementedError(
                "CaputoWismerStepper supports continuous Lagrange spaces only"
            )
        if (
            not isinstance(num_modes, int)
            or isinstance(num_modes, bool)
            or num_modes < 1
        ):
            raise ValueError("num_modes must be a positive integer")
        try:
            theta = float(stiffness_theta)
        except (TypeError, ValueError) as error:
            raise TypeError("stiffness_theta must be a real scalar") from error
        if not isfinite(theta) or not 0.0 <= theta <= 1.0:
            raise ValueError("stiffness_theta must be between 0 and 1")
        boundary_values = tuple(boundaries)
        if any(
            not isinstance(boundary, CaputoWismerImpedanceBoundary)
            for boundary in boundary_values
        ):
            raise TypeError(
                "boundaries must contain CaputoWismerImpedanceBoundary objects"
            )

        self._fd = fd
        self.u = u
        self.t = t
        self.dt = dt
        self.materials = material_values
        self.boundaries = boundary_values
        self.representation = (
            BirkSong(num_modes) if representation is None else representation
        )
        if isinstance(self.representation, SineDiffusive):
            raise NotImplementedError(
                "SineDiffusive is available through the time steppers only"
            )
        # L2-1-sigma moves u to t + sigma dt in the whole residual, which
        # breaks the three-level wave update.
        if isinstance(self.representation, AlikhanovL21Sigma):
            raise NotImplementedError(
                "AlikhanovL21Sigma is available through the time steppers only"
            )
        self.previous = u.copy(deepcopy=True)
        self.older = u.copy(deepcopy=True)
        try:
            orders = tuple(float(material.alpha) for material in material_values)
        except (TypeError, ValueError) as error:
            raise TypeError("alpha must be a real scalar") from error
        # One pair of stored derivatives for each order: the derivative of u
        # depends on alpha only, so materials with the same alpha share it.
        self._memory_levels = {
            alpha: (
                fd.Function(space, name=f"caputo_wismer_memory_previous_{index:02d}"),
                fd.Function(space, name=f"caputo_wismer_memory_older_{index:02d}"),
            )
            for index, alpha in enumerate(dict.fromkeys(orders))
        }
        self.memory_previous = tuple(self._memory_levels[alpha][0] for alpha in orders)
        self.memory_older = tuple(self._memory_levels[alpha][1] for alpha in orders)
        self.volume_source = (
            fd.Function(space, name="caputo_wismer_volume_source")
            if volume_source is None
            else volume_source
        )
        self.boundary_source = (
            fd.Function(space, name="caputo_wismer_boundary_source")
            if boundary_source is None
            else boundary_source
        )

        # TimeMemoryStepper evaluates the residual at t + dt. The update is
        # centred at t, so a load that is an expression of t moves back by dt.
        def load_at_start(load: Any) -> Any:
            if isinstance(t, ufl.core.expr.Expr) and isinstance(
                load, ufl.core.expr.Expr
            ):
                return ufl.replace(load, {t: t - dt})
            return load

        test = fd.TestFunction(space)
        # A plain zero damping or impedance coefficient would otherwise fold
        # its whole term to a domainless UFL zero.
        domain_zero = fd.Function(
            fd.FunctionSpace(space.mesh(), "DG", 0),
            name="caputo_wismer_domain_zero",
        )
        acceleration = (u - 2.0 * self.previous + self.older) / dt**2
        stiffness_field = (
            theta * u + (1.0 - 2.0 * theta) * self.previous + theta * self.older
        )
        mass_coefficient = sum(
            (
                material.indicator / (material.density * material.wave_speed**2)
                for material in material_values
            ),
            0,
        )
        stiffness = sum(
            (
                fd.inner(
                    material.indicator / material.density * fd.grad(stiffness_field),
                    fd.grad(test),
                )
                * fd.dx
                for material in material_values
            ),
            0,
        )
        # The weights 1/4, 1/2, 1/4 centre the fractional term at the time of
        # ``previous``, where the acceleration and the stiffness are centred.
        memory = sum(
            (
                fd.inner(
                    material.indicator
                    * (material.damping + domain_zero)
                    / material.density
                    * fd.grad(
                        0.25 * CaputoDerivative(u, material.alpha)
                        + 0.5 * memory_previous
                        + 0.25 * memory_older
                    ),
                    fd.grad(test),
                )
                * fd.dx
                for material, memory_previous, memory_older in zip(
                    material_values,
                    self.memory_previous,
                    self.memory_older,
                    strict=True,
                )
            ),
            0,
        )
        boundary = sum(
            (
                (condition.coefficient + domain_zero)
                * fd.inner((u - self.older) / (2.0 * dt), test)
                * (
                    fd.ds
                    if condition.boundary_id is None
                    else fd.ds(condition.boundary_id)
                )
                for condition in boundary_values
            ),
            0,
        )
        residual = (
            mass_coefficient * fd.inner(acceleration, test) * fd.dx
            + stiffness
            + memory
            + boundary
            - fd.inner(load_at_start(self.volume_source), test) * fd.dx
            - fd.inner(load_at_start(self.boundary_source), test) * fd.ds
        )
        self.residual = residual
        self._bcs = bcs
        self._domain_zero = domain_zero
        self._mass_coefficient = mass_coefficient
        self._stepper = TimeMemoryStepper(
            residual,
            self.representation,
            t,
            dt,
            u,
            bcs=bcs,
            solver_parameters=solver_parameters,
            appctx=appctx,
        )
        # The modal class names the orders ``parameters``, the direct classes
        # ``alphas``; both follow the order of ``term_values``.
        self._marker_orders = tuple(
            float(order)
            for order in (
                self._stepper.alphas
                if hasattr(self._stepper, "alphas")
                else self._stepper.parameters
            )
        )
        self._start_three_level_history(initial_velocity)

    def _start_three_level_history(self, initial_velocity: Any) -> None:
        """Set ``older`` to ``u - dt v0 + dt^2 a0 / 2`` from the initial data.

        The three-level update needs a second-order consistent start; taking
        ``older = u - dt v0`` would carry a first-order velocity error.
        """
        fd = self._fd
        space = self.u.function_space()
        velocity = (
            initial_velocity
            if hasattr(initial_velocity, "ufl_shape")
            else fd.Constant(float(initial_velocity))
        )
        trial = fd.TrialFunction(space)
        test = fd.TestFunction(space)
        mass = self._mass_coefficient * fd.inner(trial, test) * fd.dx
        load: Any = 0
        for material in self.materials:
            load -= (
                fd.inner(
                    material.indicator / material.density * fd.grad(self.u),
                    fd.grad(test),
                )
                * fd.dx
            )
        for condition in self.boundaries:
            load -= (
                (condition.coefficient + self._domain_zero)
                * fd.inner(velocity, test)
                * (
                    fd.ds
                    if condition.boundary_id is None
                    else fd.ds(condition.boundary_id)
                )
            )
        load += fd.inner(self.volume_source, test) * fd.dx
        load += fd.inner(self.boundary_source, test) * fd.ds
        acceleration = fd.Function(space, name="caputo_wismer_initial_acceleration")
        # A Dirichlet value is held fixed in time, so the acceleration there
        # is zero whatever the value is; the user's conditions are homogenised.
        if self._bcs is None:
            acceleration_bcs = None
        else:
            conditions = (
                self._bcs if isinstance(self._bcs, (tuple, list)) else (self._bcs,)
            )
            acceleration_bcs = [
                fd.DirichletBC(condition.function_space(), 0.0, condition.sub_domain)
                for condition in conditions
            ]
        fd.solve(
            mass == load,
            acceleration,
            bcs=acceleration_bcs,
            solver_parameters={
                "ksp_type": "cg",
                "pc_type": "jacobi",
                "ksp_rtol": 1.0e-12,
            },
        )
        # ``older`` fixes the step size of the three-level update.
        self._start_step_size = float(self.dt)
        self.older.assign(self.u)
        self.older -= self.dt * velocity
        self.older += 0.5 * self.dt**2 * acceleration

    @property
    def fractional_stepper(self) -> Any:
        """The stepper object from :func:`~yonderdrake.TimeMemoryStepper`.

        :ref:`stepper-objects` documents its methods.
        """
        return self._stepper

    def advance(self) -> None:
        """Solve for ``u`` at the end of the step and shift the stored pressures.

        The method leaves ``t`` unchanged. Assign ``t + dt`` to ``t`` after the
        call.

        Raises
        ------
        RuntimeError
            If ``t`` did not move after the last accepted step.
        ValueError
            If ``dt`` differs from the timestep of the last step. Before the
            first step, if ``dt`` differs from its value at construction or at
            the last :meth:`reset`.

        Notes
        -----
        The method calls ``advance()`` of :attr:`fractional_stepper` and raises
        under its conditions (:ref:`stepper-objects`). After a failed solve,
        ``previous``, ``older`` and the stored derivatives keep their values.
        """
        # A restored checkpoint carries the step size of its own run, so the
        # fractional stepper holds the reference after the first step.
        last_step_size = self._stepper.solver_stats()["last_step_size"]
        expected = self._start_step_size if last_step_size is None else last_step_size
        if not isclose(float(self.dt), expected, rel_tol=1.0e-13, abs_tol=1.0e-14):
            raise ValueError("CaputoWismerStepper requires a uniform time step")
        self._stepper.advance()
        self.older.assign(self.previous)
        self.previous.assign(self.u)
        # Two markers of the same order hold the same value, so one of them
        # serves the shared pair.
        values = dict(zip(self._marker_orders, self._stepper.term_values, strict=True))
        for alpha, (memory_previous, memory_older) in self._memory_levels.items():
            memory_older.assign(memory_previous)
            memory_previous.assign(values[alpha])

    def reset(
        self,
        u0: Any,
        *,
        initial_velocity: Any = 0.0,
        t0: Any = None,
    ) -> None:
        """Start again from a new initial pressure.

        The method assigns ``u0`` to ``u`` and ``previous`` and computes ``older``
        as the constructor does. It clears the memory of the fractional term
        and sets ``memory_previous`` and ``memory_older`` to zero.

        Parameters
        ----------
        u0 : firedrake.Function or float
            The new initial pressure.
        initial_velocity : float or ufl.core.expr.Expr, default 0.0
            The time derivative of the pressure at the initial time.
        t0 : float, optional
            The new initial time. The method assigns it to ``t``. When omitted,
            ``t`` keeps its value and becomes the initial time.
        """
        self.u.assign(u0)
        self.previous.assign(self.u)
        self._start_three_level_history(initial_velocity)
        for memory_previous, memory_older in self._memory_levels.values():
            memory_previous.assign(0.0)
            memory_older.assign(0.0)
        self._stepper.reset(self.u, t0=t0)

    def solver_stats(self) -> dict[str, Any]:
        """Return the solver counters of :attr:`fractional_stepper`.

        Returns
        -------
        dict
            A copy of the dictionary that ``solver_stats()`` of the stepper object
            returns (:ref:`stepper-objects`).
        """
        return dict(self._stepper.solver_stats())
