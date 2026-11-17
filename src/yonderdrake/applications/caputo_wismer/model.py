"""Caputo-Wismer material and sensor models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, pi
from typing import Any

import numpy as np


def _positive_real(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar") from error
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _centre(values: Sequence[float], dimension: int) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (dimension,) or not np.all(np.isfinite(result)):
        raise ValueError(f"center must contain {dimension} finite coordinates")
    return result


def ring_sensor_locations(
    num_sensors: int,
    radius: float,
    *,
    center: Sequence[float] = (0.0, 0.0),
) -> np.ndarray:
    """Return sensor centres at uniform angles on a circle.

    Parameters
    ----------
    num_sensors : int
        The number of sensors, at least 1.
    radius : float
        The radius of the circle, finite and positive.
    center : sequence of float, optional
        The centre of the circle. The default is the origin.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(num_sensors, 2)`` with one row for each sensor.
        The first sensor lies at the angle zero.

    Raises
    ------
    TypeError
        If ``radius`` is not a real number.
    ValueError
        If ``num_sensors`` is not a positive ``int``, if ``radius`` is not
        finite and positive, or if ``center`` does not hold two finite numbers.
    """
    if (
        not isinstance(num_sensors, int)
        or isinstance(num_sensors, bool)
        or num_sensors < 1
    ):
        raise ValueError("num_sensors must be a positive integer")
    radius_value = _positive_real(radius, "radius")
    center_values = _centre(center, 2)
    angles = 2.0 * pi * np.arange(num_sensors, dtype=np.float64) / num_sensors
    return center_values + radius_value * np.column_stack(
        (np.cos(angles), np.sin(angles))
    )


def sphere_sensor_locations(
    num_sensors: int,
    radius: float,
    *,
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return sensor centres in a golden-angle arrangement on a sphere.

    The arrangement covers the sphere with approximately uniform density.

    Parameters
    ----------
    num_sensors : int
        The number of sensors, at least 1.
    radius : float
        The radius of the sphere, finite and positive.
    center : sequence of float, optional
        The centre of the sphere. The default is the origin.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(num_sensors, 3)`` with one row for each sensor.

    Raises
    ------
    TypeError
        If ``radius`` is not a real number.
    ValueError
        If ``num_sensors`` is not a positive ``int``, if ``radius`` is not
        finite and positive, or if ``center`` does not hold three finite
        numbers.
    """
    if (
        not isinstance(num_sensors, int)
        or isinstance(num_sensors, bool)
        or num_sensors < 1
    ):
        raise ValueError("num_sensors must be a positive integer")
    radius_value = _positive_real(radius, "radius")
    center_values = _centre(center, 3)
    indices = np.arange(num_sensors, dtype=np.float64)
    z = 1.0 - 2.0 * (indices + 0.5) / num_sensors
    azimuth = pi * (3.0 - np.sqrt(5.0)) * indices
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    points = np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))
    return center_values + radius_value * points


@dataclass(frozen=True, slots=True, kw_only=True)
class CaputoWismerMaterial:
    r"""Describe one material of a Caputo-Wismer model.

    :doc:`/examples/caputo-wismer-imaging` states the equation in which the
    five fields appear. The object stores each parameter as an attribute of the
    same name. Every parameter is keyword-only.

    Parameters
    ----------
    indicator : ufl.core.expr.Expr
        The indicator :math:`\chi_m` of the region that the material fills. The
        indicators of all materials of a model partition the domain.
    density : float or ufl.core.expr.Expr
        The density :math:`\rho_m`.
    wave_speed : float or ufl.core.expr.Expr
        The wave speed :math:`c_m`.
    damping : float or ufl.core.expr.Expr
        The damping coefficient :math:`b_m` of the fractional term.
    alpha : float
        The order :math:`\alpha_m` of the Caputo derivative, with
        :math:`0 < \alpha_m < 1`.

    Notes
    -----
    The class checks no value. :class:`~yonderdrake.applications.CaputoWismerModel`
    and :class:`~yonderdrake.applications.CaputoWismerStepper` raise
    ``ValueError`` for an ``alpha`` outside the open interval :math:`(0, 1)`.
    """

    indicator: Any
    density: Any
    wave_speed: Any
    damping: Any
    alpha: Any


class SensorArray:
    r"""Hold Gaussian sensors on a scalar ``CG`` space in 2D or 3D.

    Sensor :math:`i` records the integral of a field against the kernel
    :math:`k_i(x) = c_i \exp(-|x - x_i|^2 / (2 w^2))` with the centre
    :math:`x_i` and the width :math:`w`. The constant :math:`c_i` gives the
    kernel the integral one. :doc:`/examples/caputo-wismer-imaging` shows the
    layouts.

    Parameters
    ----------
    space : firedrake.FunctionSpace
        The space of the fields that the sensors sample.
    locations : numpy.ndarray
        The sensor centres, an array of shape ``(num_sensors, dimension)`` with
        at least one row.
    width : float
        The width :math:`w` of every kernel, finite and positive.

    Attributes
    ----------
    space : firedrake.FunctionSpace
        The argument ``space``.
    locations : numpy.ndarray
        A read-only copy of the sensor centres.
    width : float
        The width of every kernel.
    dimension : int
        The dimension of the mesh, 2 or 3.

    Raises
    ------
    RuntimeError
        If Firedrake is not installed.
    NotImplementedError
        If ``space`` is not a scalar ``CG`` space, or if the mesh is neither 2D
        nor 3D.
    TypeError
        If ``width`` is not a real number.
    ValueError
        If ``locations`` does not have the stated shape or holds a value that
        is not finite, or if ``width`` is not finite and positive.
    ValueError
        If the kernel of a sensor has the integral zero on the mesh. A sensor
        far outside the mesh is an example.
    """

    def __init__(
        self,
        space: Any,
        locations: Any,
        *,
        width: float,
    ) -> None:
        try:
            import firedrake as fd
        except ImportError as error:
            raise RuntimeError(
                "SensorArray requires an active Firedrake environment"
            ) from error
        if space.ufl_element().family() != "Lagrange":
            raise NotImplementedError(
                "SensorArray supports continuous Lagrange spaces only"
            )
        if space.value_shape != ():
            raise NotImplementedError("SensorArray supports scalar fields only")
        mesh = space.mesh()
        dimension = int(mesh.geometric_dimension)
        if dimension not in {2, 3}:
            raise NotImplementedError("SensorArray supports 2D or 3D meshes")
        points = np.asarray(locations, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[0] == 0
            or points.shape[1] != dimension
            or not np.all(np.isfinite(points))
        ):
            raise ValueError(f"locations must have shape (num_sensors, {dimension})")
        width_value = _positive_real(width, "width")

        self._fd = fd
        self.space = space
        self.locations = points.copy()
        self.locations.setflags(write=False)
        self.width = width_value
        self.dimension = dimension
        coordinates = fd.SpatialCoordinate(mesh)
        degree = int(space.ufl_element().degree())
        coordinate_space = fd.VectorFunctionSpace(mesh, "CG", degree)
        coordinate_values = np.asarray(
            fd.Function(coordinate_space).interpolate(coordinates).dat.data_ro,
            dtype=np.float64,
        )
        if coordinate_values.shape != (space.dof_dset.size, dimension):
            raise RuntimeError("sensor coordinate and field layouts do not match")
        offsets = coordinate_values[None, :, :] - points[:, None, :]
        kernel_values = np.exp(
            -0.5 * np.sum(offsets * offsets, axis=2) / width_value**2
        )

        trial = fd.TrialFunction(space)
        test = fd.TestFunction(space)
        mass_matrix = fd.assemble(
            fd.inner(trial, test) * fd.dx,
            mat_type="aij",
        )
        load = fd.assemble(test * fd.dx)
        local_masses = kernel_values @ np.asarray(
            load.dat.data_ro,
            dtype=np.float64,
        )
        self._comm = mesh.comm
        masses = np.asarray(
            self._comm.allreduce(local_masses),
            dtype=np.float64,
        )
        if np.any(~np.isfinite(masses)) or np.any(masses <= np.finfo(np.float64).tiny):
            index = int(
                np.flatnonzero(
                    (~np.isfinite(masses)) | (masses <= np.finfo(np.float64).tiny)
                )[0]
            )
            raise ValueError(f"sensor {index} has no resolvable support on the mesh")
        kernel_values /= masses[:, None]
        kernel_buffer = fd.Function(space, name="sensor_kernel")
        row_buffer = fd.Cofunction(space.dual(), name="sensor_row")
        row_values = np.empty_like(kernel_values)
        for index, values in enumerate(kernel_values):
            kernel_buffer.dat.data[:] = values
            with (
                kernel_buffer.dat.vec_ro as kernel_vector,
                row_buffer.dat.vec as row_vector,
            ):
                mass_matrix.petscmat.mult(kernel_vector, row_vector)
            row_values[index] = row_buffer.dat.data_ro
        self._kernel_values = kernel_values
        self._row_values = row_values
        self._adjoint_buffer = fd.Function(space, name="sensor_adjoint")

    @classmethod
    def ring(
        cls,
        space: Any,
        num_sensors: int,
        radius: float,
        *,
        width: float,
        center: Sequence[float] = (0.0, 0.0),
    ) -> SensorArray:
        """Build a sensor array on a circle in 2D.

        :func:`~yonderdrake.applications.ring_sensor_locations` places the
        centres.

        Parameters
        ----------
        space : firedrake.FunctionSpace
            The space of the fields that the sensors sample.
        num_sensors : int
            The number of sensors, at least 1.
        radius : float
            The radius of the circle, finite and positive.
        width : float
            The width of every kernel, finite and positive.
        center : sequence of float, optional
            The centre of the circle. The default is the origin.

        Returns
        -------
        ~yonderdrake.applications.SensorArray
            The sensor array.

        Raises
        ------
        TypeError, ValueError, NotImplementedError, RuntimeError
            Under the conditions of
            :func:`~yonderdrake.applications.ring_sensor_locations` and of the
            constructor.
        """
        return cls(
            space,
            ring_sensor_locations(
                num_sensors,
                radius,
                center=center,
            ),
            width=width,
        )

    @classmethod
    def sphere(
        cls,
        space: Any,
        num_sensors: int,
        radius: float,
        *,
        width: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> SensorArray:
        """Build a sensor array on a sphere in 3D.

        :func:`~yonderdrake.applications.sphere_sensor_locations` places the
        centres.

        Parameters
        ----------
        space : firedrake.FunctionSpace
            The space of the fields that the sensors sample.
        num_sensors : int
            The number of sensors, at least 1.
        radius : float
            The radius of the sphere, finite and positive.
        width : float
            The width of every kernel, finite and positive.
        center : sequence of float, optional
            The centre of the sphere. The default is the origin.

        Returns
        -------
        ~yonderdrake.applications.SensorArray
            The sensor array.

        Raises
        ------
        TypeError, ValueError, NotImplementedError, RuntimeError
            Under the conditions of
            :func:`~yonderdrake.applications.sphere_sensor_locations` and of the
            constructor.
        """
        return cls(
            space,
            sphere_sensor_locations(
                num_sensors,
                radius,
                center=center,
            ),
            width=width,
        )

    @property
    def num_sensors(self) -> int:
        """The number of sensors."""
        return int(self.locations.shape[0])

    def sample(self, field: Any) -> np.ndarray:
        """Return the value that each sensor records for a field.

        Parameters
        ----------
        field : firedrake.Function
            A field on ``space``.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(num_sensors,)``. Entry :math:`i` is the integral
            of the field against the kernel of sensor :math:`i`.

        Raises
        ------
        ValueError
            If ``field`` is on another space.
        """
        if field.function_space() != self.space:
            raise ValueError("field must belong to the sensor function space")
        local_values = self._row_values @ np.asarray(
            field.dat.data_ro,
            dtype=np.float64,
        )
        return np.asarray(
            self._comm.allreduce(local_values),
            dtype=np.float64,
        )

    def adjoint_field(
        self,
        values: Any,
        *,
        out: Any = None,
    ) -> Any:
        r"""Return the combination of the sensor kernels with the given weights.

        The result is the :math:`L^2` adjoint of :meth:`sample`: the field
        :math:`\sum_i v_i k_i` for the values :math:`v_i`.

        Parameters
        ----------
        values : numpy.ndarray
            One finite value for each sensor, an array of shape
            ``(num_sensors,)``.
        out : firedrake.Function, optional
            A field on ``space`` that receives the result.

        Returns
        -------
        firedrake.Function
            ``out`` when given. Otherwise a field that the sensor array owns: the
            next call without ``out`` overwrites it.

        Raises
        ------
        ValueError
            If ``values`` does not have the stated shape or holds a value that is
            not finite, or if ``out`` is on another space.
        """
        coefficients = np.asarray(values, dtype=np.float64)
        if coefficients.shape != (self.num_sensors,):
            raise ValueError(f"values must have shape ({self.num_sensors},)")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("sensor values must be finite")
        result = self._adjoint_buffer if out is None else out
        if result.function_space() != self.space:
            raise ValueError("out must belong to the sensor function space")
        result.dat.data[:] = coefficients @ self._kernel_values
        return result

    def adjoint_covector(
        self,
        values: Any,
        *,
        out: Any = None,
    ) -> Any:
        """Apply the transpose of :meth:`sample` on the coefficient vectors.

        Parameters
        ----------
        values : numpy.ndarray
            One finite value for each sensor, an array of shape
            ``(num_sensors,)``.
        out : firedrake.Cofunction, optional
            A cofunction on the dual of ``space`` that receives the result.

        Returns
        -------
        firedrake.Cofunction
            ``out`` when given, and a new cofunction otherwise. Its pairing with a
            field equals the dot product of ``values`` with ``sample(field)``.

        Raises
        ------
        ValueError
            If ``values`` does not have the stated shape or holds a value that is
            not finite, or if ``out`` is on another space.
        """
        coefficients = np.asarray(values, dtype=np.float64)
        if coefficients.shape != (self.num_sensors,):
            raise ValueError(f"values must have shape ({self.num_sensors},)")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("sensor values must be finite")
        result = (
            self._fd.Cofunction(self.space.dual(), name="sensor_covector")
            if out is None
            else out
        )
        if result.function_space() != self.space.dual():
            raise ValueError("out must belong to the dual sensor space")
        result.dat.data[:] = coefficients @ self._row_values
        return result
