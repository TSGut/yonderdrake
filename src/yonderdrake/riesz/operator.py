"""Zero-exterior Riesz/restricted fractional Laplacian."""

from __future__ import annotations

from math import isfinite
from typing import Any

from yonderdrake._firedrake import (
    ExternalOperatorData,
    hold_petsc_world_communicator,
    require_real_float64_petsc,
    validate_exterior_bcs,
)


def RieszFractionalLaplacian(
    u: Any,
    s: Any,
    *,
    extension: str = "zero",
    source_evaluation: str = "hybrid",
    source_quadrature_degree: int = 6,
    target_quadrature_degree: int = 6,
    target_quadrature_rule: str = "boundary",
    assembly: str = "matfree",
    compression_tolerance: float = 1.0e-6,
    admissibility: float = 1.0,
    leaf_size: int = 16,
    bcs: Any = None,
    mass_solver_parameters: Any = None,
) -> Any:
    r"""Return the Riesz fractional Laplacian of the zero extension of ``u``.

    The operator applies the whole-space singular integral to the field that
    equals ``u`` in the domain and zero outside
    (:doc:`/theory/riesz-laplacian`). :ref:`spectral-vs-riesz` compares it with
    the other two operators.

    Parameters
    ----------
    u : firedrake.Function
        The field. Its space is scalar ``CG`` of degree 1 or 2 on affine
        triangles or affine tetrahedra.
    s : float or firedrake.Constant
        The order :math:`s`, with :math:`0 < s < 1`. The operator reads the
        value at construction.
    extension : {'zero'}, default 'zero'
        The extension of ``u`` outside the domain. ``'zero'`` is the only
        value.
    source_evaluation : {'hybrid', 'endpoint'}, default 'hybrid'
        How the operator integrates over each source cell. ``'hybrid'`` uses
        Gauss quadrature for well-separated cells and analytic formulas for
        near cells. ``'endpoint'`` uses the analytic formulas for every pair.
    source_quadrature_degree : int, default 6
        The degree of the Gauss rule on a source cell under ``'hybrid'``.
        ``'endpoint'`` ignores it.
    target_quadrature_degree : int, default 6
        The degree of the rule on a target cell.
    target_quadrature_rule : {'boundary', 'ordinary'}, default 'boundary'
        ``'boundary'`` selects Gauss-Jacobi rules on centroid-to-facet sectors
        that fit the singularity at the facets. ``'ordinary'`` selects a Duffy
        tensor-Gauss rule.
    assembly : {'matfree', 'dense', 'hmatrix'}, default 'matfree'
        The backend (:ref:`riesz-backends`). ``'matfree'`` stores no matrix
        and evaluates the kernel at every application. ``'dense'`` assembles
        the full matrix and runs on one MPI rank only. ``'hmatrix'`` stores
        near blocks densely and compresses far blocks to low ACA rank.
    compression_tolerance : float, default 1e-6
        The tolerance of the adaptive cross approximation of ``'hmatrix'``, in
        the open interval :math:`(0, 1)`.
    admissibility : float, default 1.0
        The parameter of the separation test, finite and positive. The test
        splits cell pairs into near and well-separated pairs for
        ``'hybrid'``, and cluster pairs into near and far blocks for
        ``'hmatrix'``.
    leaf_size : int, default 16
        The size at which ``'hmatrix'`` stops the subdivision of a cluster.
    bcs : firedrake.DirichletBC or sequence of firedrake.DirichletBC, optional
        Homogeneous Dirichlet conditions on the space of ``u`` that together
        cover the whole boundary. They are required for :math:`s \geq 1/2`.
    mass_solver_parameters : mapping, optional
        PETSc options for the mass solve of each application. The default is
        ``{"ksp_type": "cg", "ksp_rtol": 1e-12, "ksp_atol": 1e-15,
        "pc_type": "jacobi"}``.

    Returns
    -------
    ~yonderdrake.riesz._external.RieszExternalOperator
        A UFL operator with the shape of ``u``, for use in a residual.
        Assembly of the operator alone returns a
        :class:`firedrake.function.Function`.

    Raises
    ------
    TypeError
        If ``s``, ``compression_tolerance`` or ``admissibility`` is not a real
        number, or if ``u`` has no function space.
    TypeError
        If ``bcs`` holds an object that is not a
        :class:`firedrake.bcs.DirichletBC`, or if ``mass_solver_parameters``
        is not a mapping.
    ValueError
        If ``s`` or ``compression_tolerance`` is outside the open interval
        :math:`(0, 1)`, or if ``admissibility`` is not finite and positive.
    ValueError
        If a quadrature degree or ``leaf_size`` is not a positive ``int``, or
        if a string option has a value outside its list.
    ValueError
        If :math:`s \geq 1/2` and ``bcs`` is ``None``. Also if ``bcs`` is
        empty, acts on another space, is inhomogeneous, or leaves part of the
        boundary uncovered.
    ValueError
        If the mesh is periodic.
    NotImplementedError
        If ``u`` is not scalar, or if the space is not ``CG`` of degree 1 or 2.
    NotImplementedError
        If the cells are not triangles in 2D or tetrahedra in 3D, or if the
        mesh coordinates have a degree above one.
    NotImplementedError
        If ``assembly`` is ``'dense'`` on more than one MPI rank, or if PETSc
        does not use real double-precision scalars.

    Notes
    -----
    The first application builds the backend. It raises ``ValueError`` if a
    cell is degenerate, or if the total cell measure exceeds the measure of
    the convex hull of the mesh. The second check finds overlapping cells on a
    convex domain only. On a nonconvex domain, overlapping cells can pass it,
    and the result is then wrong without an error.

    A solve whose residual contains the operator needs matrix-free solver
    parameters (:ref:`matrix-free-solver-parameters`).

    A change of ``s`` after construction raises ``RuntimeError`` at the next
    application. Build a new operator for a new order.
    """
    if extension != "zero":
        raise ValueError("extension must be 'zero'")
    return _build_operator(
        u,
        s,
        realization="zero_exterior",
        source_evaluation=source_evaluation,
        source_quadrature_degree=source_quadrature_degree,
        target_quadrature_degree=target_quadrature_degree,
        target_quadrature_rule=target_quadrature_rule,
        assembly=assembly,
        compression_tolerance=compression_tolerance,
        admissibility=admissibility,
        leaf_size=leaf_size,
        bcs=bcs,
        mass_solver_parameters=mass_solver_parameters,
    )


def _build_operator(
    u: Any,
    s: Any,
    *,
    realization: str,
    source_evaluation: str,
    source_quadrature_degree: int,
    target_quadrature_degree: int,
    target_quadrature_rule: str,
    assembly: str,
    compression_tolerance: float,
    admissibility: float,
    leaf_size: int,
    bcs: Any,
    mass_solver_parameters: Any,
) -> Any:
    """Validate the arguments shared by the Riesz and regional operators."""
    regional = realization == "regional"
    name = "RegionalFractionalLaplacian" if regional else "RieszFractionalLaplacian"
    try:
        order = float(s)
    except (TypeError, ValueError) as error:
        raise TypeError("s must be a real scalar") from error
    if not isfinite(order) or not 0.0 < order < 1.0:
        raise ValueError("s must satisfy 0 < s < 1")
    if source_evaluation not in {"endpoint", "hybrid"}:
        raise ValueError("source_evaluation must be 'endpoint' or 'hybrid'")
    if target_quadrature_rule not in {"boundary", "ordinary"}:
        raise ValueError("target_quadrature_rule must be 'boundary' or 'ordinary'")
    if assembly not in {"dense", "matfree", "hmatrix"}:
        raise ValueError("assembly must be 'dense', 'matfree', or 'hmatrix'")
    if (
        not isinstance(source_quadrature_degree, int)
        or isinstance(source_quadrature_degree, bool)
        or source_quadrature_degree < 1
    ):
        raise ValueError("source_quadrature_degree must be a positive integer")
    if (
        not isinstance(target_quadrature_degree, int)
        or isinstance(target_quadrature_degree, bool)
        or target_quadrature_degree < 1
    ):
        raise ValueError("target_quadrature_degree must be a positive integer")
    try:
        compression_tolerance = float(compression_tolerance)
    except (TypeError, ValueError) as error:
        raise TypeError("compression_tolerance must be a real scalar") from error
    if not isfinite(compression_tolerance) or not 0.0 < compression_tolerance < 1.0:
        raise ValueError("compression_tolerance must satisfy 0 < tolerance < 1")
    try:
        admissibility = float(admissibility)
    except (TypeError, ValueError) as error:
        raise TypeError("admissibility must be a real scalar") from error
    if not isfinite(admissibility) or admissibility <= 0.0:
        raise ValueError("admissibility must be finite and positive")
    if not isinstance(leaf_size, int) or isinstance(leaf_size, bool) or leaf_size < 1:
        raise ValueError("leaf_size must be a positive integer")
    try:
        mass_parameters = dict(
            {
                "ksp_type": "cg",
                "ksp_rtol": 1.0e-12,
                "ksp_atol": 1.0e-15,
                "pc_type": "jacobi",
            }
            if mass_solver_parameters is None
            else mass_solver_parameters
        )
    except (TypeError, ValueError) as error:
        raise TypeError("mass_solver_parameters must be a mapping") from error
    try:
        space = u.function_space()
    except AttributeError as error:
        raise TypeError(
            "u must be a Firedrake Function or symbolic coefficient"
        ) from error
    if u.ufl_shape != ():
        raise NotImplementedError(f"{name} supports scalar fields only")
    mesh = space.mesh()
    cell_name = mesh.ufl_cell().cellname
    supported_cell = (mesh.geometric_dimension, cell_name) in {
        (2, "triangle"),
        (3, "tetrahedron"),
    }
    if not supported_cell:
        raise NotImplementedError(
            f"{name} supports affine 2D triangle and "
            f"3D tetrahedral meshes only; this mesh has {cell_name} cells in "
            f"{mesh.geometric_dimension}D"
        )
    element = space.ufl_element()
    if element.family() != "Lagrange" or element.degree() not in {1, 2}:
        raise NotImplementedError(f"{name} supports continuous Lagrange degree 1 or 2")
    require_real_float64_petsc()
    hold_petsc_world_communicator(space.mesh().comm)
    boundary_conditions = validate_exterior_bcs(
        space,
        bcs,
        required=order >= 0.5 and not regional,
        operator_name="the zero-exterior Riesz realization",
    )
    coordinate_element = mesh.coordinates.function_space().ufl_element()
    coordinate_degree = coordinate_element.degree()
    degree_values = (
        coordinate_degree
        if isinstance(coordinate_degree, tuple)
        else (coordinate_degree,)
    )
    if any(degree != 1 for degree in degree_values):
        raise NotImplementedError(f"{name} requires degree-1 affine mesh coordinates")
    # Firedrake stores periodic coordinates discontinuously, and the source
    # geometry below indexes them with the continuous vertex numbering.
    if coordinate_element.family() != "Lagrange":
        raise ValueError(
            f"{name} requires continuous mesh coordinates; "
            "periodic meshes are unsupported"
        )
    if mesh.comm.size != 1 and assembly == "dense":
        raise NotImplementedError(
            "assembly='dense' currently supports serial execution only"
        )

    from yonderdrake.riesz._external import RieszExternalOperator

    return RieszExternalOperator(
        u,
        function_space=space,
        operator_data=ExternalOperatorData(
            order=order,
            order_operand=s,
            realization=realization,
            source_evaluation=source_evaluation,
            source_quadrature_degree=source_quadrature_degree,
            target_quadrature_degree=target_quadrature_degree,
            target_quadrature_rule=target_quadrature_rule,
            assembly=assembly,
            compression_tolerance=compression_tolerance,
            admissibility=admissibility,
            leaf_size=leaf_size,
            bcs=boundary_conditions,
            mass_solver_parameters=mass_parameters,
            manager=None,
        ),
    )


def RegionalFractionalLaplacian(
    u: Any,
    s: Any,
    *,
    source_evaluation: str = "hybrid",
    source_quadrature_degree: int = 6,
    target_quadrature_degree: int = 6,
    target_quadrature_rule: str = "boundary",
    assembly: str = "matfree",
    compression_tolerance: float = 1.0e-6,
    admissibility: float = 1.0,
    leaf_size: int = 16,
    bcs: Any = None,
    mass_solver_parameters: Any = None,
) -> Any:
    r"""Return the regional fractional Laplacian of ``u`` on its domain.

    The operator integrates the Riesz kernel over the domain only
    (:ref:`regional-laplacian`):

    .. math::

        L_{\Omega,s} u(x) = C_{d,s}\,\operatorname{PV}\int_\Omega
        \frac{u(x)-u(y)}{|x-y|^{d+2s}}\,dy .

    Without ``bcs``, the operator is the natural Neumann realization: the
    Galerkin form of the energy
    :math:`a_s(u,v)=\tfrac{C_{d,s}}{2}\int_\Omega\int_\Omega
    (u(x)-u(y))(v(x)-v(y))|x-y|^{-d-2s}\,dx\,dy` on the whole space of
    ``u``. With ``bcs``, it acts on functions of zero trace. Two points
    interact through their straight-line distance, also across a wall of a
    nonconvex domain.

    Parameters
    ----------
    u : firedrake.Function
        The field. Its space is scalar ``CG`` of degree 1 or 2 on affine
        triangles or affine tetrahedra.
    s : float or firedrake.Constant
        The order :math:`s`, with :math:`0 < s < 1`. The operator reads the
        value at construction.
    source_evaluation : {'hybrid', 'endpoint'}, default 'hybrid'
        How the operator integrates over each source cell. ``'hybrid'`` uses
        Gauss quadrature for well-separated cells and analytic formulas for
        near cells. ``'endpoint'`` uses the analytic formulas for every pair.
    source_quadrature_degree : int, default 6
        The degree of the Gauss rule on a source cell under ``'hybrid'``.
        ``'endpoint'`` ignores it.
    target_quadrature_degree : int, default 6
        The degree of the rule on a target cell.
    target_quadrature_rule : {'boundary', 'ordinary'}, default 'boundary'
        ``'boundary'`` selects Gauss-Jacobi rules on centroid-to-facet sectors
        that fit the singularity at the facets. ``'ordinary'`` selects a Duffy
        tensor-Gauss rule.
    assembly : {'matfree', 'dense', 'hmatrix'}, default 'matfree'
        The backend (:ref:`riesz-backends`). ``'matfree'`` stores no matrix
        and evaluates the kernel at every application. ``'dense'`` assembles
        the full matrix and runs on one MPI rank only. ``'hmatrix'`` stores
        near blocks densely and compresses far blocks to low ACA rank. On
        several MPI ranks it keeps the geometry of every cell on every rank.
    compression_tolerance : float, default 1e-6
        The tolerance of the adaptive cross approximation of ``'hmatrix'``, in
        the open interval :math:`(0, 1)`.
    admissibility : float, default 1.0
        The parameter of the separation test, finite and positive. The test
        splits cell pairs into near and well-separated pairs for
        ``'hybrid'``, and cluster pairs into near and far blocks for
        ``'hmatrix'``.
    leaf_size : int, default 16
        The size at which ``'hmatrix'`` stops the subdivision of a cluster.
    bcs : firedrake.DirichletBC or sequence of firedrake.DirichletBC, optional
        Homogeneous Dirichlet conditions on the space of ``u`` that together
        cover the whole boundary. ``None`` selects the Neumann realization.
    mass_solver_parameters : mapping, optional
        PETSc options for the mass solve of each application. The default is
        ``{"ksp_type": "cg", "ksp_rtol": 1e-12, "ksp_atol": 1e-15,
        "pc_type": "jacobi"}``.

    Returns
    -------
    ~yonderdrake.riesz._external.RieszExternalOperator
        A UFL operator with the shape of ``u``, for use in a residual.
        Assembly of the operator alone returns a
        :class:`firedrake.function.Function`.

    Raises
    ------
    TypeError, ValueError, NotImplementedError
        As for :func:`~yonderdrake.RieszFractionalLaplacian`, except that no
        order requires ``bcs``.

    Notes
    -----
    The operator is symmetric, with constants in its kernel, so the mean of an
    unforced solution is conserved exactly. A steady Neumann problem needs a
    source of zero mean and the constant nullspace in the solver; a time step
    with the mass matrix needs neither.
    """
    return _build_operator(
        u,
        s,
        realization="regional",
        source_evaluation=source_evaluation,
        source_quadrature_degree=source_quadrature_degree,
        target_quadrature_degree=target_quadrature_degree,
        target_quadrature_rule=target_quadrature_rule,
        assembly=assembly,
        compression_tolerance=compression_tolerance,
        admissibility=admissibility,
        leaf_size=leaf_size,
        bcs=bcs,
        mass_solver_parameters=mass_solver_parameters,
    )
