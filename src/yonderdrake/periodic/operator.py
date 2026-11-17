"""Periodic Fourier fractional Laplacian."""

from __future__ import annotations

from math import isfinite
from typing import Any

from yonderdrake._firedrake import (
    ExternalOperatorData,
    hold_petsc_world_communicator,
    require_real_float64_petsc,
)


def PeriodicFractionalLaplacian(u: Any, s: Any) -> Any:
    """Return the periodic fractional Laplacian of ``u``.

    The operator multiplies the Fourier coefficient of wave vector :math:`k`
    by :math:`|k|^{2s}` (:doc:`/theory/periodic-laplacian`).
    :ref:`spectral-vs-riesz` compares it with the other two operators.

    Parameters
    ----------
    u : firedrake.Function
        The field. Its space is scalar, continuous and of degree one, on a
        uniform mesh of intervals, quadrilaterals or hexahedra. Every
        direction of the mesh is periodic and has at least three cells.
    s : float or firedrake.Constant
        The order :math:`s`, with :math:`0 < s < 1`. The operator reads the
        value at construction.

    Returns
    -------
    ~yonderdrake.periodic._external.PeriodicExternalOperator
        A UFL operator with the shape of ``u``, for use in a residual.
        Assembly of the operator alone returns a
        :class:`firedrake.function.Function`.

    Raises
    ------
    TypeError
        If ``s`` is not a real number, or if ``u`` has no function space.
    ValueError
        If ``s`` is outside the open interval :math:`(0, 1)`. Also if a
        direction of the mesh is not periodic or has fewer than three cells,
        or if the mesh is not uniform and axis-aligned.
    NotImplementedError
        If ``u`` is not scalar, if its space is not continuous of degree one,
        or if the cells are triangles or tetrahedra. Also if PETSc does not
        use real double-precision scalars.

    Notes
    -----
    One application costs one forward and one inverse FFT. The operator takes
    no ``bcs`` and has no quadrature parameter. The constant mode has the
    multiplier zero.

    A solve whose residual contains the operator needs matrix-free solver
    parameters (:ref:`matrix-free-solver-parameters`).

    A change of ``s`` after construction raises ``RuntimeError`` at the next
    application. Build a new operator for a new order.
    """
    try:
        order = float(s)
    except (TypeError, ValueError) as error:
        raise TypeError("s must be a real scalar") from error
    if not isfinite(order) or not 0.0 < order < 1.0:
        raise ValueError("s must satisfy 0 < s < 1")
    try:
        space = u.function_space()
    except AttributeError as error:
        raise TypeError(
            "u must be a Firedrake Function or symbolic coefficient"
        ) from error
    if u.ufl_shape != ():
        raise NotImplementedError(
            "PeriodicFractionalLaplacian supports scalar fields only"
        )
    element = space.ufl_element()
    degree = element.degree()
    degrees = degree if isinstance(degree, tuple) else (degree,)
    if element.family() not in {"Lagrange", "Q"} or any(
        value != 1 for value in degrees
    ):
        raise NotImplementedError(
            "PeriodicFractionalLaplacian supports continuous degree-one "
            "nodal fields only"
        )
    mesh = space.mesh()
    dimension = int(mesh.geometric_dimension)
    cell = mesh.ufl_cell().cellname
    supported_cell = {1: "interval", 2: "quadrilateral", 3: "hexahedron"}
    if dimension not in supported_cell or cell != supported_cell[dimension]:
        raise NotImplementedError(
            "PeriodicFractionalLaplacian currently supports 1D intervals, "
            "2D quadrilateral rectangles, and 3D hexahedral boxes"
        )
    require_real_float64_petsc()
    hold_petsc_world_communicator(space.mesh().comm)

    from yonderdrake.periodic._external import PeriodicExternalOperator
    from yonderdrake.periodic.grid import PeriodicGridMap

    grid = PeriodicGridMap.from_space(space)
    return PeriodicExternalOperator(
        u,
        function_space=space,
        operator_data=ExternalOperatorData(
            order=order,
            order_operand=s,
            grid=grid,
            manager=None,
        ),
    )
