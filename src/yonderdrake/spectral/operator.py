"""Spectral fractional powers of Dirichlet and Neumann Laplacians."""

from __future__ import annotations

from math import isfinite
from typing import Any

from yonderdrake._firedrake import (
    ExternalOperatorData,
    hold_petsc_world_communicator,
    require_real_float64_petsc,
    validate_exterior_bcs,
)
from yonderdrake.spectral.sinc import positive_power_sinc

# UFL element families of continuous Lagrange spaces on simplex and
# tensor-product cells. Vector and tensor spaces report the same family.
_CONTINUOUS_LAGRANGE = frozenset({"Lagrange", "Q"})


def SpectralFractionalLaplacian(
    u: Any,
    s: Any,
    *,
    bcs: Any = None,
    sinc_truncation_target: float = 1.0e-10,
    shift_cache: str = "stream",
    shift_solver_parameters: Any = None,
    mass_solver_parameters: Any = None,
) -> Any:
    r"""Return the spectral fractional Laplacian :math:`(-\Delta_B)^s u`.

    The operator is the fractional power of the discrete Laplacian with a
    homogeneous boundary condition :math:`B`. Without ``bcs``, :math:`B` is the
    Neumann condition. With ``bcs``, :math:`B` is the Dirichlet condition.
    :doc:`/theory/spectral-laplacian` defines the operator, and
    :ref:`spectral-vs-riesz` compares it with the other two operators.

    Parameters
    ----------
    u : firedrake.Function
        The field. Its space is continuous Lagrange, ``CG`` or ``Q``: scalar,
        vector or tensor.
    s : float or firedrake.Constant
        The order :math:`s`, with :math:`0 < s < 1`. The operator reads the
        value at construction.
    bcs : firedrake.DirichletBC or sequence of firedrake.DirichletBC, optional
        Homogeneous Dirichlet conditions on the space of ``u`` that together
        cover the whole boundary. ``None`` selects the Neumann condition.
    sinc_truncation_target : float, default 1e-10
        The truncation estimate of the sinc rule, in the open interval
        :math:`(0, 1)`. A smaller value gives more sinc nodes. The value is no
        bound on the error of the operator
        (:doc:`/theory/spectral-laplacian`).
    shift_cache : {'stream', 'all'}, default 'stream'
        ``'stream'`` keeps two shifted solvers and assembles a matrix for every
        shifted solve. ``'all'`` keeps one matrix and one solver for each sinc
        node.
    shift_solver_parameters : mapping, optional
        PETSc options for the shifted solves. The default is
        ``{"ksp_type": "preonly", "pc_type": "lu"}`` without ``bcs`` and
        ``{"ksp_type": "cg", "pc_type": "lu", "ksp_rtol": 1e-12}`` with
        ``bcs``.
    mass_solver_parameters : mapping, optional
        PETSc options for the mass solve of the adjoint action. The default is
        ``{"ksp_type": "preonly", "pc_type": "lu"}``.

    Returns
    -------
    ~yonderdrake.spectral._external.SpectralExternalOperator
        A UFL operator with the shape of ``u``, for use in a residual.
        Assembly of the operator alone returns a
        :class:`firedrake.function.Function`.

    Raises
    ------
    TypeError
        If ``s`` or ``sinc_truncation_target`` is not a real number, or if
        ``u`` has no function space.
    TypeError
        If ``bcs`` holds an object that is not a
        :class:`firedrake.bcs.DirichletBC`, or if a solver-parameter argument
        is not a mapping.
    ValueError
        If ``s`` or ``sinc_truncation_target`` is outside the open interval
        :math:`(0, 1)`, or if the sinc rule needs more than 100,000 nodes.
    ValueError
        If ``shift_cache`` is neither ``'stream'`` nor ``'all'``.
    ValueError
        If ``bcs`` is empty, acts on another space, is inhomogeneous, or
        leaves part of the boundary uncovered.
    NotImplementedError
        If the space of ``u`` is not continuous Lagrange, or if PETSc does not
        use real double-precision scalars.

    Warns
    -----
    RuntimeWarning
        If ``sinc_truncation_target`` is below the float64 machine epsilon.
        The rule then uses the machine epsilon.

    Notes
    -----
    One application costs one shifted elliptic solve for each sinc node.
    A solve whose residual contains the operator needs matrix-free solver
    parameters (:ref:`matrix-free-solver-parameters`).

    Without ``bcs``, constants form the zero eigenspace, and the operator maps
    a constant to zero.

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
        truncation_target = float(sinc_truncation_target)
    except (TypeError, ValueError) as error:
        raise TypeError("sinc_truncation_target must be a real scalar") from error
    if not isfinite(truncation_target) or not 0.0 < truncation_target < 1.0:
        raise ValueError(
            "sinc_truncation_target must satisfy 0 < sinc_truncation_target < 1"
        )
    quadrature = positive_power_sinc(order, truncation_target)
    if shift_cache not in {"all", "stream"}:
        raise ValueError("shift_cache must be 'all' or 'stream'")
    try:
        space = u.function_space()
    except AttributeError as error:
        raise TypeError(
            "u must be a Firedrake Function or symbolic coefficient"
        ) from error
    # The shifted solves use the bilinear form inner(grad(u), grad(v))*dx with
    # no facet terms. That form is the Laplacian only on a continuous space.
    # The family belongs to the element, so every MPI rank gets the same answer.
    family = space.ufl_element().family()
    if family not in _CONTINUOUS_LAGRANGE:
        raise NotImplementedError(
            "SpectralFractionalLaplacian supports continuous Lagrange spaces "
            f"only; the space of u has the element family {family!r}"
        )
    require_real_float64_petsc()
    hold_petsc_world_communicator(space.mesh().comm)
    boundary_conditions = (
        ()
        if bcs is None
        else validate_exterior_bcs(
            space,
            bcs,
            required=True,
            operator_name="the homogeneous-Dirichlet spectral realization",
        )
    )
    try:
        shift_parameters = dict(
            (
                {
                    "ksp_type": "preonly",
                    "pc_type": "lu",
                }
                if not boundary_conditions
                else {
                    "ksp_type": "cg",
                    "pc_type": "lu",
                    "ksp_rtol": 1.0e-12,
                }
            )
            if shift_solver_parameters is None
            else shift_solver_parameters
        )
        mass_parameters = dict(
            {"ksp_type": "preonly", "pc_type": "lu"}
            if mass_solver_parameters is None
            else mass_solver_parameters
        )
    except (TypeError, ValueError) as error:
        raise TypeError("solver parameters must be mappings") from error

    from yonderdrake.spectral._external import SpectralExternalOperator

    data = ExternalOperatorData(
        order=order,
        order_operand=s,
        quadrature=quadrature,
        bcs=boundary_conditions,
        shift_cache=shift_cache,
        shift_solver_parameters=shift_parameters,
        mass_solver_parameters=mass_parameters,
        manager=None,
    )
    return SpectralExternalOperator(
        u,
        function_space=space,
        operator_data=data,
    )
