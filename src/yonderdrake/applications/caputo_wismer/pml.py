"""Real-valued auxiliary-differential-equation acoustic PML."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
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


def _bounds(values: Any, dimension: int, name: str) -> tuple[tuple[float, float], ...]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (dimension, 2) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape ({dimension}, 2)")
    if np.any(array[:, 0] >= array[:, 1]):
        raise ValueError(f"every interval in {name} must have positive width")
    return tuple((float(lower), float(upper)) for lower, upper in array)


@dataclass(frozen=True, slots=True, kw_only=True)
class CaputoWismerPML:
    """Hold the damping fields of a perfectly matched layer (PML).

    Build the object with :meth:`box` and pass it as ``pml`` to
    :class:`~yonderdrake.applications.CaputoWismerModel`. The object stores
    each parameter as an attribute of the same name. Every parameter is
    keyword-only.

    Parameters
    ----------
    damping : tuple of ufl.core.expr.Expr
        One damping field for each axis of the mesh. A field is zero outside
        the layer. The model evaluates each field at the points of a
        quadrature rule in each cell.
    outer_boundary : bool, default True
        ``True`` sets the pressure to zero on the boundary of the mesh.
    interior_bounds : tuple of tuple of float, optional
        The lower and upper bound of the region without damping on each axis.
        :meth:`box` records it, and the model ignores it.
    reflection : float, optional
        The reflection target of :meth:`box`. The model ignores it.
    polynomial_order : int, optional
        The polynomial order of :meth:`box`. The model ignores it.

    Notes
    -----
    The class checks no value. The model raises ``ValueError`` when the number
    of damping fields differs from the dimension of the mesh.
    """

    damping: tuple[Any, ...]
    outer_boundary: bool = True
    interior_bounds: tuple[tuple[float, float], ...] | None = None
    reflection: float | None = None
    polynomial_order: int | None = None

    @classmethod
    def box(
        cls,
        mesh: Any,
        interior_bounds: Any,
        *,
        reference_speed: float,
        reflection: float = 1.0e-6,
        polynomial_order: int = 3,
        outer_bounds: Any = None,
        outer_boundary: bool = True,
    ) -> CaputoWismerPML:
        r"""Build a layer between an interior box and the outer box of the mesh.

        On each axis, the damping at the distance :math:`d` into a layer of width
        :math:`w` is :math:`\sigma_{\max}(d/w)^p`, with
        :math:`\sigma_{\max} = -(p + 1)\,c\,\ln R / (2w)`. Here :math:`c` is
        ``reference_speed``, :math:`R` is ``reflection`` and :math:`p` is
        ``polynomial_order``.

        Parameters
        ----------
        mesh : object
            A Firedrake mesh in 2D or 3D that extends beyond the interior box on
            every side.
        interior_bounds : sequence of sequence of float
            The lower and upper bound of the interior box on each axis: finite
            values of shape ``(dimension, 2)``. The damping is zero inside the box.
        reference_speed : float
            The wave speed in the layer, finite and positive.
        reflection : float, default 1e-6
            The reflection target :math:`R`, in the open interval :math:`(0, 1)`.
            A smaller value gives a stronger damping.
        polynomial_order : int, default 3
            The order :math:`p` of the damping profile, at least 1.
        outer_bounds : sequence of sequence of float, optional
            The lower and upper bound of the outer box on each axis. The default is
            the bounding box of the mesh.
        outer_boundary : bool, default True
            ``True`` sets the pressure to zero on the boundary of the mesh.

        Returns
        -------
        ~yonderdrake.applications.CaputoWismerPML
            The layer.

        Raises
        ------
        RuntimeError
            If Firedrake is not installed.
        NotImplementedError
            If the mesh is neither 2D nor 3D.
        TypeError
            If ``reference_speed`` or ``reflection`` is not a real number.
        ValueError
            If ``interior_bounds`` or ``outer_bounds`` does not have the stated
            shape, holds a value that is not finite, or holds an interval without
            positive width.
        ValueError
            If ``reference_speed`` is not finite and positive, if ``reflection`` is
            outside the open interval :math:`(0, 1)`, or if ``polynomial_order`` is
            not a positive ``int``.
        ValueError
            If the interior box touches or exceeds the outer box on a side.

        Notes
        -----
        Make the layer at least two cells wide on every side. The discrete
        layer has no stability proof. With the default ``reflection`` and
        ``polynomial_order``, on regular and unstructured meshes, the layer
        had no growing mode in 2D for pressure degrees 1 to 4 from 1.5 cells
        wide, and in 3D for degree 1 from one cell and for degrees 2 and 3
        from 1.8 cells. These layers were 0.5 wide or more with
        ``reference_speed=1``. In 3D on unstructured meshes, a smaller
        ``reflection`` made layers 0.5 wide grow, and wider layers stayed
        stable: widen the layer before lowering ``reflection``.
        ``tests/verification/test_caputo_wismer_pml.py`` checks regular
        meshes in 2D and 3D and one unstructured mesh in 3D.
        """
        try:
            import firedrake as fd
            from mpi4py import MPI
        except ImportError as error:
            raise RuntimeError(
                "CaputoWismerPML.box requires an active Firedrake environment"
            ) from error
        dimension = int(mesh.geometric_dimension)
        if dimension not in {2, 3}:
            raise NotImplementedError("CaputoWismerPML supports 2D or 3D meshes")
        interior = _bounds(interior_bounds, dimension, "interior_bounds")
        if outer_bounds is None:
            coordinates = np.asarray(mesh.coordinates.dat.data_ro, dtype=np.float64)
            local_lower = np.min(coordinates, axis=0)
            local_upper = np.max(coordinates, axis=0)
            global_lower = np.empty_like(local_lower)
            global_upper = np.empty_like(local_upper)
            mesh.comm.Allreduce(local_lower, global_lower, op=MPI.MIN)
            mesh.comm.Allreduce(local_upper, global_upper, op=MPI.MAX)
            outer = tuple(
                (float(global_lower[index]), float(global_upper[index]))
                for index in range(dimension)
            )
        else:
            outer = _bounds(outer_bounds, dimension, "outer_bounds")
        speed = _positive_real(reference_speed, "reference_speed")
        try:
            target = float(reflection)
        except (TypeError, ValueError) as error:
            raise TypeError("reflection must be a real scalar") from error
        if not isfinite(target) or not 0.0 < target < 1.0:
            raise ValueError("reflection must satisfy 0 < reflection < 1")
        if (
            not isinstance(polynomial_order, int)
            or isinstance(polynomial_order, bool)
            or polynomial_order < 1
        ):
            raise ValueError("polynomial_order must be a positive integer")

        x = fd.SpatialCoordinate(mesh)
        profiles = []
        for axis, ((inner_lower, inner_upper), (outer_lower, outer_upper)) in enumerate(
            zip(interior, outer, strict=True)
        ):
            left_width = inner_lower - outer_lower
            right_width = outer_upper - inner_upper
            if left_width <= 0.0 or right_width <= 0.0:
                raise ValueError(
                    "interior_bounds must leave a positive PML width on every side"
                )
            left_max = -((polynomial_order + 1) * speed * log(target)) / (
                2.0 * left_width
            )
            right_max = -((polynomial_order + 1) * speed * log(target)) / (
                2.0 * right_width
            )
            left_distance = fd.max_value(inner_lower - x[axis], 0.0)
            right_distance = fd.max_value(x[axis] - inner_upper, 0.0)
            profiles.append(
                left_max * (left_distance / left_width) ** polynomial_order
                + right_max * (right_distance / right_width) ** polynomial_order
            )
        return cls(
            damping=tuple(profiles),
            outer_boundary=outer_boundary,
            interior_bounds=interior,
            reflection=target,
            polynomial_order=polynomial_order,
        )


__all__ = ["CaputoWismerPML"]
