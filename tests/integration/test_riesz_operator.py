"""Firedrake integration tests for all Riesz assembly backends."""

from __future__ import annotations

from math import gamma

import numpy as np
import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import RieszFractionalLaplacian  # noqa: E402
from yonderdrake.riesz.dense import unshared_facets  # noqa: E402


def make_problem(assembly: str):
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(0.2 + x - 0.3 * y)
    operator = RieszFractionalLaplacian(
        u,
        0.3,
        assembly=assembly,
        target_quadrature_degree=5,
        compression_tolerance=1.0e-8,
        admissibility=1.0,
        leaf_size=1,
    )
    return space, u, operator


@pytest.mark.verification
def test_riesz_dense_matfree_and_hmatrix_actions_agree() -> None:
    dense_space, dense_u, dense_operator = make_problem("dense")
    free_space, free_u, free_operator = make_problem("matfree")
    hierarchical_space, hierarchical_u, hierarchical_operator = make_problem("hmatrix")
    dense_action = fd.assemble(dense_operator)
    free_action = fd.assemble(free_operator)
    hierarchical_action = fd.assemble(hierarchical_operator)
    # Backends share the kernel; the comparison needs a nonzero reference.
    assert fd.norm(dense_action) > 0.1
    np.testing.assert_allclose(
        dense_action.dat.data_ro,
        free_action.dat.data_ro,
        rtol=3.0e-11,
        atol=3.0e-11,
    )
    np.testing.assert_allclose(
        hierarchical_action.dat.data_ro,
        dense_action.dat.data_ro,
        rtol=2.0e-7,
        atol=2.0e-8,
    )

    dense_test = fd.TestFunction(dense_space)
    weak = fd.assemble(fd.inner(dense_operator, dense_test) * fd.dx)
    weak_reference = fd.assemble(fd.inner(dense_action, dense_test) * fd.dx)
    with weak.dat.vec_ro as actual, weak_reference.dat.vec_ro as expected:
        difference = actual.copy()
        difference.axpy(-1.0, expected)
        assert difference.norm() < 2.0e-11

    assert dense_operator.diagnostics()["stored_entries"] == dense_space.dim() ** 2
    assert free_operator.diagnostics()["stored_entries"] == 0
    assert hierarchical_operator.diagnostics()["assembly"] == "hmatrix"
    assert dense_operator.diagnostics()["target_quadrature_rule"] == "boundary"
    assert dense_u.function_space().dim() == free_u.function_space().dim()
    assert hierarchical_u.function_space().dim() == dense_space.dim()
    assert hierarchical_space.dim() == dense_space.dim()


@pytest.mark.verification
def test_riesz_ordinary_quadrature_remains_selectable() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    operator = RieszFractionalLaplacian(
        fd.Function(space).assign(1.0),
        0.3,
        target_quadrature_degree=4,
        target_quadrature_rule="ordinary",
    )
    fd.assemble(operator)
    diagnostics = operator.diagnostics()
    assert diagnostics["target_quadrature_rule"] == "ordinary"
    assert diagnostics["target_quadrature_points_per_cell"] == 9


@pytest.mark.verification
def test_riesz_edge_quadrature_defaults_are_live() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    boundary = fd.DirichletBC(space, 0.0, "on_boundary")
    operator = RieszFractionalLaplacian(
        fd.Function(space),
        0.7,
        bcs=boundary,
    )
    fd.assemble(operator)
    diagnostics = operator.diagnostics()
    assert diagnostics["target_quadrature_rule"] == "boundary"
    assert diagnostics["target_quadrature_degree"] == 6
    assert diagnostics["target_quadrature_points_per_cell"] == 48


@pytest.mark.verification
def test_riesz_cg2_backends_agree() -> None:
    results = []
    for assembly in ("dense", "matfree", "hmatrix"):
        mesh = fd.UnitSquareMesh(1, 1)
        space = fd.FunctionSpace(mesh, "CG", 2)
        x, y = fd.SpatialCoordinate(mesh)
        u = fd.Function(space).interpolate(0.2 + x - 0.3 * y + 0.4 * x * y)
        operator = RieszFractionalLaplacian(
            u,
            0.3,
            assembly=assembly,
            target_quadrature_degree=6,
            compression_tolerance=1.0e-9,
            leaf_size=2,
        )
        results.append(fd.assemble(operator).dat.data_ro.copy())
    assert np.linalg.norm(results[0]) > 0.1
    np.testing.assert_allclose(results[1], results[0], rtol=4.0e-11, atol=4.0e-11)
    np.testing.assert_allclose(results[2], results[0], rtol=2.0e-7, atol=2.0e-8)


@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_riesz_tetrahedral_backends_agree(degree: int) -> None:
    results = []
    for assembly in ("dense", "matfree", "hmatrix"):
        mesh = fd.UnitCubeMesh(1, 1, 1)
        space = fd.FunctionSpace(mesh, "CG", degree)
        x, y, z = fd.SpatialCoordinate(mesh)
        source = fd.Function(space).interpolate(
            0.2 + x - 0.3 * y + 0.1 * z + 0.2 * x * y
        )
        operator = RieszFractionalLaplacian(
            source,
            0.3,
            assembly=assembly,
            target_quadrature_degree=1,
            compression_tolerance=1.0e-8,
            leaf_size=2,
        )
        result = fd.assemble(operator)
        assert result.function_space() == space
        results.append(result.dat.data_ro.copy())
        diagnostics = operator.diagnostics()
        assert diagnostics["target_quadrature_rule"] == "boundary"
        assert diagnostics["assembly"] == assembly
    assert np.linalg.norm(results[0]) > 0.1
    np.testing.assert_allclose(results[1], results[0], rtol=3.0e-11, atol=3.0e-11)
    np.testing.assert_allclose(results[2], results[0], rtol=3.0e-11, atol=3.0e-11)


@pytest.mark.verification
def test_riesz_mass_solver_parameters_reach_the_mass_solve() -> None:
    # One Jacobi-preconditioned Richardson sweep from zero returns the
    # lumped-diagonal approximation of the mass inverse, which differs from
    # the exact solve by 88% on this mesh; both runs share the weak action.
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(1.0 + x * y)
    parameters = {
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    exact_operator = RieszFractionalLaplacian(
        u,
        0.3,
        target_quadrature_degree=3,
        mass_solver_parameters=parameters,
    )
    exact = fd.assemble(exact_operator)
    assert exact_operator.diagnostics()["mass_solver_parameters"] == parameters
    one_sweep = fd.assemble(
        RieszFractionalLaplacian(
            u,
            0.3,
            target_quadrature_degree=3,
            mass_solver_parameters={
                "ksp_type": "richardson",
                "pc_type": "jacobi",
                "ksp_max_it": 1,
                "ksp_convergence_test": "skip",
            },
        )
    )
    assert fd.norm(exact) > 0.1
    assert fd.norm(one_sweep - exact) > 0.1 * fd.norm(exact)


@pytest.mark.parametrize("assembly", ["dense", "matfree", "hmatrix"])
@pytest.mark.verification
def test_riesz_jacobian_action_matrix_and_adjoint(assembly: str) -> None:
    space, u, operator = make_problem(assembly)
    x, y = fd.SpatialCoordinate(space.mesh())
    direction = fd.Function(space).interpolate(0.1 + x * y)
    direction_operator = RieszFractionalLaplacian(
        direction,
        0.3,
        assembly=assembly,
        target_quadrature_degree=5,
    )
    expected = fd.assemble(direction_operator)
    jacobian = fd.derivative(operator, u, fd.TrialFunction(space))
    action = fd.assemble(fd.action(jacobian, direction))
    np.testing.assert_allclose(action.dat.data_ro, expected.dat.data_ro, rtol=2.0e-11)

    matrix = fd.assemble(jacobian)
    matrix_action = fd.Function(space)
    with direction.dat.vec_ro as source, matrix_action.dat.vec as target:
        matrix.petscmat.mult(source, target)
    np.testing.assert_allclose(
        matrix_action.dat.data_ro,
        expected.dat.data_ro,
        rtol=2.0e-11,
    )

    test = fd.TestFunction(space)
    covector = fd.assemble(fd.inner(direction, test) * fd.dx)
    adjoint_action = fd.assemble(fd.action(fd.adjoint(jacobian), covector))
    adjoint_reference = fd.Cofunction(space.dual())
    with covector.dat.vec_ro as source, adjoint_reference.dat.vec as target:
        matrix.petscmat.multTranspose(source, target)
    with (
        adjoint_action.dat.vec_ro as actual,
        adjoint_reference.dat.vec_ro as reference,
    ):
        difference = actual.copy()
        difference.axpy(-1.0, reference)
        assert difference.norm() < 2.0e-11


@pytest.mark.parametrize("assembly", ["dense", "matfree", "hmatrix"])
@pytest.mark.parametrize(
    "degree,order,with_bcs",
    [
        pytest.param(1, 0.3, False, id="cg1-neumann"),
        pytest.param(1, 0.7, True, id="cg1-dirichlet"),
        pytest.param(2, 0.7, True, id="cg2-dirichlet"),
    ],
)
@pytest.mark.verification
def test_riesz_adjoint_is_one_exact_transpose(
    assembly: str,
    degree: int,
    order: float,
    with_bcs: bool,
) -> None:
    mesh = fd.UnitSquareMesh(3, 3)
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(x * (1.0 - x) * y * (1.0 - y))
    bc = fd.DirichletBC(space, 0.0, "on_boundary") if with_bcs else None
    operator = RieszFractionalLaplacian(
        u,
        order,
        assembly=assembly,
        target_quadrature_degree=4,
        source_quadrature_degree=4,
        compression_tolerance=1.0e-10,
        leaf_size=2,
        bcs=bc,
        mass_solver_parameters={"ksp_type": "preonly", "pc_type": "lu"},
    )
    jacobian = fd.derivative(operator, u, fd.TrialFunction(space))
    matrix = fd.assemble(jacobian)

    test = fd.TestFunction(space)
    covector = fd.assemble(fd.inner(fd.cos(3.0 * x) + y, test) * fd.dx)
    before = operator.diagnostics()
    adjoint_action = fd.assemble(fd.action(fd.adjoint(jacobian), covector))
    after = operator.diagnostics()
    # One transpose and one mass solve, rather than one application per DOF.
    assert after["transpose_applications"] == before["transpose_applications"] + 1
    assert after["applications"] == before["applications"]
    assert after["riesz_mass_solves"] == before["riesz_mass_solves"] + 1

    adjoint_reference = fd.Cofunction(space.dual())
    with covector.dat.vec_ro as source, adjoint_reference.dat.vec as target:
        matrix.petscmat.multTranspose(source, target)
    with (
        adjoint_action.dat.vec_ro as actual,
        adjoint_reference.dat.vec_ro as reference,
    ):
        difference = actual.copy()
        difference.axpy(-1.0, reference)
        assert difference.norm() < 1.0e-11 * max(reference.norm(), 1.0)


@pytest.mark.unit
def test_riesz_validation_is_immediate() -> None:
    with pytest.raises(TypeError, match="real scalar"):
        RieszFractionalLaplacian(object(), object())
    with pytest.raises(ValueError, match="0 < s < 1"):
        RieszFractionalLaplacian(object(), 0.0)
    with pytest.raises(ValueError, match="extension"):
        RieszFractionalLaplacian(object(), 0.4, extension="periodic")
    with pytest.raises(ValueError, match="assembly"):
        RieszFractionalLaplacian(object(), 0.4, assembly="sparse")
    with pytest.raises(ValueError, match="target_quadrature_rule"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            target_quadrature_rule="adaptive",
        )
    for degree in (0, 1.5, True):
        with pytest.raises(ValueError, match="target_quadrature_degree"):
            RieszFractionalLaplacian(
                object(),
                0.4,
                target_quadrature_degree=degree,
            )
    with pytest.raises(TypeError, match="compression_tolerance"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            compression_tolerance=object(),
        )
    with pytest.raises(ValueError, match="compression_tolerance"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            compression_tolerance=0.0,
        )
    with pytest.raises(TypeError, match="admissibility"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            admissibility=object(),
        )
    with pytest.raises(ValueError, match="admissibility"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            admissibility=float("inf"),
        )
    with pytest.raises(ValueError, match="leaf_size"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            leaf_size=True,
        )
    with pytest.raises(TypeError, match="mass_solver_parameters"):
        RieszFractionalLaplacian(
            object(),
            0.4,
            mass_solver_parameters=object(),
        )
    with pytest.raises(TypeError, match="Firedrake Function"):
        RieszFractionalLaplacian(object(), 0.4)

    base_mesh = fd.UnitSquareMesh(1, 1)
    coordinate_space = fd.VectorFunctionSpace(base_mesh, "CG", 2)
    x, y = fd.SpatialCoordinate(base_mesh)
    curved_coordinates = fd.Function(coordinate_space).interpolate(
        fd.as_vector((x, y + 0.1 * x * (1.0 - x)))
    )
    curved_mesh = fd.Mesh(curved_coordinates)
    curved_space = fd.FunctionSpace(curved_mesh, "CG", 1)
    with pytest.raises(NotImplementedError, match="degree-1 affine"):
        RieszFractionalLaplacian(fd.Function(curved_space), 0.4)

    space = fd.FunctionSpace(base_mesh, "CG", 1)
    u = fd.Function(space)
    vector = fd.Function(fd.VectorFunctionSpace(base_mesh, "CG", 1))
    with pytest.raises(NotImplementedError, match="scalar"):
        RieszFractionalLaplacian(vector, 0.4)
    with pytest.raises(NotImplementedError, match="degree 1 or 2"):
        RieszFractionalLaplacian(
            fd.Function(fd.FunctionSpace(base_mesh, "CG", 3)),
            0.4,
        )
    with pytest.raises(ValueError, match="bcs is required"):
        RieszFractionalLaplacian(u, 0.5)
    partial = fd.DirichletBC(space, 0.0, 1)
    with pytest.raises(ValueError, match="complete exterior boundary"):
        RieszFractionalLaplacian(u, 0.5, bcs=partial)
    nonzero = fd.DirichletBC(space, 1.0, "on_boundary")
    with pytest.raises(ValueError, match="homogeneous"):
        RieszFractionalLaplacian(u, 0.5, bcs=nonzero)

    interval_space = fd.FunctionSpace(fd.UnitIntervalMesh(1), "CG", 1)
    with pytest.raises(NotImplementedError, match="2D triangle"):
        RieszFractionalLaplacian(fd.Function(interval_space), 0.4)


@pytest.mark.unit
@pytest.mark.parametrize("order", [0.4, 0.6])
def test_riesz_names_the_cell_type_of_an_unsupported_mesh(order: float) -> None:
    mesh = fd.UnitSquareMesh(1, 1, quadrilateral=True)
    for degree in (1, 2, 3):
        u = fd.Function(fd.FunctionSpace(mesh, "CG", degree))
        with pytest.raises(NotImplementedError, match="quadrilateral cells"):
            RieszFractionalLaplacian(u, order)
    interval = fd.Function(fd.FunctionSpace(fd.UnitIntervalMesh(1), "CG", 1))
    with pytest.raises(NotImplementedError, match="interval cells"):
        RieszFractionalLaplacian(interval, order)


@pytest.mark.unit
def test_riesz_operator_data_has_identity_semantics() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    u = fd.Function(space)
    left = RieszFractionalLaplacian(u, 0.3)
    right = RieszFractionalLaplacian(u, 0.3)
    assert left != right
    assert len({left, right}) == 2


@pytest.mark.verification
@pytest.mark.parametrize("assembly", ["dense", "matfree", "hmatrix"])
def test_riesz_diagnostics_keep_every_setting_after_the_first_application(
    assembly: str,
) -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    operator = RieszFractionalLaplacian(
        fd.Function(space).assign(1.0),
        0.3,
        assembly=assembly,
        target_quadrature_degree=2,
        compression_tolerance=1.0e-5,
        leaf_size=3,
    )
    before = operator.diagnostics()
    fd.assemble(operator)
    after = operator.diagnostics()
    assert set(before) < set(after)
    counters = {"applications", "riesz_mass_solves"}
    assert all(after[name] == before[name] for name in set(before) - counters)
    assert all(before[name] == 0 and after[name] == 1 for name in counters)


@pytest.mark.verification
def test_riesz_cache_invalidation_and_order_immutability() -> None:
    mesh = fd.UnitSquareMesh(1, 1)
    space = fd.FunctionSpace(mesh, "CG", 1)
    order = fd.Constant(0.3)
    operator = RieszFractionalLaplacian(
        fd.Function(space).assign(1.0),
        order,
        target_quadrature_degree=2,
    )
    assert operator.diagnostics()["applications"] == 0
    fd.assemble(operator)
    first_manager = operator.operator_data["manager"]
    operator.invalidate_cache()
    assert operator.diagnostics()["applications"] == 0
    fd.assemble(operator)
    assert operator.operator_data["manager"] is not first_manager

    order.assign(0.4)
    with pytest.raises(RuntimeError, match="changing s"):
        fd.assemble(operator)


def _assert_trace_is_projected(space, bc, source, order: float) -> None:
    """The operator is ``P R P``: a nonzero trace must not reach the kernel."""
    projected = source.copy(deepcopy=True)
    bc.apply(projected)
    assert fd.norm(source - projected) > 0.1
    options = {"bcs": bc, "target_quadrature_degree": 1}
    result = fd.assemble(RieszFractionalLaplacian(source, order, **options))
    expected = fd.assemble(RieszFractionalLaplacian(projected, order, **options))
    interior = np.setdiff1d(np.arange(space.dim()), bc.nodes)
    assert interior.size > 0
    assert np.all(np.isfinite(result.dat.data_ro))
    assert np.min(np.abs(result.dat.data_ro[interior])) > 0.1
    np.testing.assert_allclose(result.dat.data_ro[bc.nodes], 0.0)
    np.testing.assert_allclose(
        result.dat.data_ro,
        expected.dat.data_ro,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_riesz_complete_boundary_conditions_define_high_order_domain(
    degree: int,
) -> None:
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y = fd.SpatialCoordinate(mesh)
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    source = fd.Function(space).interpolate(1.0 + x - 0.5 * y)
    _assert_trace_is_projected(space, bc, source, 0.75)


@pytest.mark.verification
def test_riesz_tetrahedral_boundary_conditions_define_high_order_domain() -> None:
    # The six-cell cube has one interior CG2 node, the centre; a nonzero
    # trace is projected off before the kernel sees it.
    mesh = fd.UnitCubeMesh(1, 1, 1)
    space = fd.FunctionSpace(mesh, "CG", 2)
    x, y, z = fd.SpatialCoordinate(mesh)
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    source = fd.Function(space).interpolate(1.0 + x - 0.5 * y + 0.2 * z)
    _assert_trace_is_projected(space, bc, source, 0.7)


@pytest.mark.verification
@pytest.mark.parametrize("degree", [1, 2])
def test_riesz_tetrahedral_interior_action_is_positive_on_a_refined_cube(
    degree: int,
) -> None:
    # The bubble is positive with zero trace; above order one half its action
    # must be finite, zero on the boundary nodes and positive at the centre.
    mesh = fd.UnitCubeMesh(2, 2, 2)
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y, z = fd.SpatialCoordinate(mesh)
    source = fd.Function(space).interpolate(
        x * (1.0 - x) * y * (1.0 - y) * z * (1.0 - z)
    )
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    operator = RieszFractionalLaplacian(
        source,
        0.7,
        bcs=bc,
        target_quadrature_degree=1,
    )
    result = fd.assemble(operator)
    assert np.all(np.isfinite(result.dat.data_ro))
    np.testing.assert_allclose(result.dat.data_ro[bc.nodes], 0.0)
    coordinates = fd.Function(fd.VectorFunctionSpace(mesh, "CG", degree))
    coordinates.interpolate(fd.SpatialCoordinate(mesh))
    centre = int(np.argmin(np.linalg.norm(coordinates.dat.data_ro - 0.5, axis=1)))
    assert result.dat.data_ro[centre] > 0.0


@pytest.mark.verification
@pytest.mark.parametrize(
    ("make_mesh", "boundary_facets"),
    [
        (lambda: fd.UnitSquareMesh(3, 3), 12),
        (lambda: fd.UnitCubeMesh(1, 1, 1), 12),
    ],
)
def test_riesz_target_rule_sees_the_exterior_facets(make_mesh, boundary_facets) -> None:
    # Facet i is opposite vertex i, and only facets on the domain boundary
    # are fitted to the trace jump; their midpoints lie on the unit box.
    mesh = make_mesh()
    space = fd.FunctionSpace(mesh, "CG", 1)
    operator = RieszFractionalLaplacian(fd.Function(space), 0.3, assembly="matfree")
    fd.assemble(operator)
    mesh_data = operator.operator_data["manager"].backend.mesh_data
    assert mesh_data.exterior_facets == unshared_facets(mesh_data.geometry_cells)
    count = 0
    for cell, facets in zip(
        mesh_data.geometry_cells, mesh_data.exterior_facets, strict=True
    ):
        for opposite in facets:
            vertices = [v for local, v in enumerate(cell) if local != opposite]
            midpoint = mesh_data.vertex_coordinates[vertices].mean(axis=0)
            assert np.any(np.isclose(midpoint, 0.0) | np.isclose(midpoint, 1.0))
            count += 1
    assert count == boundary_facets
    quadrature = operator.operator_data["manager"].backend.quadrature
    boundary_rule = quadrature.for_cell(mesh_data.exterior_facets[0] or (0,))
    assert boundary_rule.singular_exponent == pytest.approx(-0.6)
    assert quadrature.for_cell(()).singular_exponent == 0.0


def _tetrahedral_linear_problem(
    subdivisions: int,
    assembly: str,
    *,
    target_quadrature_degree: int = 1,
):
    mesh = fd.UnitCubeMesh(subdivisions, subdivisions, subdivisions)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y, z = fd.SpatialCoordinate(mesh)
    source = fd.Function(space).interpolate(0.2 + x - 0.3 * y + 0.1 * z)
    operator = RieszFractionalLaplacian(
        source,
        0.3,
        assembly=assembly,
        source_evaluation="hybrid",
        source_quadrature_degree=4,
        target_quadrature_degree=target_quadrature_degree,
    )
    return source, operator


@pytest.mark.slow
@pytest.mark.verification
def test_riesz_tetrahedral_galerkin_matrix_on_a_refined_cube() -> None:
    # Below s = 1/2 no trace condition is needed, so every vertex of the
    # 2x2x2 cube is an active degree of freedom and the 48 cells exercise the
    # coincident, edge-, face- and vertex-adjacent and separated tetrahedron
    # pairs of the boundary reduction. Serial dense assembly takes about 40 s.
    source, dense_operator = _tetrahedral_linear_problem(2, "dense")
    dense_action = fd.assemble(dense_operator)
    matrix = dense_operator.operator_data["manager"].backend.assemble()
    assert matrix.shape == (27, 27)
    assert np.all(np.isfinite(matrix))

    # Row i integrates over the support of phi_i, row j over that of phi_j,
    # so the assembled matrix is symmetric up to target-quadrature error only.
    scale = np.max(np.abs(matrix))
    assert np.max(np.abs(matrix - matrix.T)) < 1.0e-2 * scale
    symmetric = 0.5 * (matrix + matrix.T)
    assert np.all(matrix.diagonal() > 0.0)
    assert np.min(np.linalg.eigvalsh(symmetric)) > 1.0e-2 * scale

    # The same linear field on the coarser mesh is the same zero-extended
    # function, so int_Omega (-Delta)^s u is mesh independent, and the 6-cell
    # cube at target degree 12 is a cheap reference for it (about 2.18; the
    # degree-1 rules give 2.13 on 6 cells and 2.09 on 48 cells).
    coarse_source, coarse_operator = _tetrahedral_linear_problem(
        1, "dense", target_quadrature_degree=12
    )
    fd.assemble(coarse_operator)
    coarse_matrix = coarse_operator.operator_data["manager"].backend.assemble()
    fine_total = np.sum(matrix @ np.asarray(source.dat.data_ro))
    reference_total = np.sum(coarse_matrix @ np.asarray(coarse_source.dat.data_ro))
    assert fine_total > 0.0
    assert abs(fine_total - reference_total) < 6.0e-2 * abs(reference_total)

    _, matfree_operator = _tetrahedral_linear_problem(2, "matfree")
    matfree_action = fd.assemble(matfree_operator)
    np.testing.assert_allclose(
        matfree_action.dat.data_ro,
        dense_action.dat.data_ro,
        rtol=1.0e-11,
        atol=1.0e-11 * np.max(np.abs(dense_action.dat.data_ro)),
    )


@pytest.mark.unit
def test_riesz_rejects_periodic_geometry() -> None:
    # Larger meshes than the 2x2 case: those failed only through a
    # degenerate-triangle check on misindexed coordinates.
    meshes = (
        fd.PeriodicUnitSquareMesh(4, 4, quadrilateral=False),
        fd.PeriodicRectangleMesh(
            5,
            5,
            1.0,
            1.0,
            direction="x",
            quadrilateral=False,
        ),
    )
    for mesh in meshes:
        space = fd.FunctionSpace(mesh, "CG", 1)
        with pytest.raises(ValueError, match="periodic meshes"):
            RieszFractionalLaplacian(fd.Function(space), 0.3)


def _unit_disk_weak_action_error(
    level: int,
    degree: int,
    order: float,
    rule: str,
) -> float:
    """Relative interior error of the weak action against the closed form.

    ``u = (1 - |x|^2)_+^s`` has ``(-Delta)^s u = 2^(2s) Gamma(1+s)^2`` on the
    unit disk, so the weak action of its interpolant must approach that
    constant times the test-function integrals. Boundary rows carry the
    polygonal-boundary and interpolation error and are excluded.
    """
    mesh = fd.UnitDiskMesh(level)
    space = fd.FunctionSpace(mesh, "CG", degree)
    x, y = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(fd.max_value(1.0 - x * x - y * y, 0.0) ** order)
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    operator = RieszFractionalLaplacian(
        u,
        order,
        bcs=bc if order >= 0.5 else None,
        target_quadrature_degree=5,
        target_quadrature_rule=rule,
    )
    test = fd.TestFunction(space)
    weak = fd.assemble(fd.inner(operator, test) * fd.dx)
    constant = 2.0 ** (2.0 * order) * gamma(1.0 + order) ** 2
    reference = fd.assemble(constant * test * fd.dx)
    interior = np.setdiff1d(np.arange(space.dim()), bc.nodes)
    actual = weak.dat.data_ro[interior]
    expected = reference.dat.data_ro[interior]
    assert np.linalg.norm(expected) > 0.1
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest.mark.verification
@pytest.mark.parametrize(
    ("degree", "order", "fine_bound"),
    [
        pytest.param(2, 0.3, 0.05, id="cg2-s0.3"),
        pytest.param(2, 0.7, 0.10, id="cg2-s0.7"),
        pytest.param(1, 0.7, 0.08, id="cg1-s0.7"),
    ],
)
def test_riesz_weak_action_matches_unit_disk_closed_form(
    degree: int,
    order: float,
    fine_bound: float,
) -> None:
    # Measured interior relative errors at levels 1/2 with the boundary rule:
    # CG2 s=0.3 0.053/0.040, CG2 s=0.7 0.100/0.089, CG1 s=0.7 0.073/0.066.
    # A 5% error in C(2, s) raises the CG2 s=0.3 level-2 error above 0.06.
    coarse = _unit_disk_weak_action_error(1, degree, order, "boundary")
    fine = _unit_disk_weak_action_error(2, degree, order, "boundary")
    assert fine < fine_bound
    assert fine < coarse


@pytest.mark.verification
def test_riesz_boundary_rule_beats_ordinary_rule_on_the_unit_disk() -> None:
    # With a trace condition above order one half the kink exponent 1-2s is
    # fitted on every sector; the plain Duffy rule measured 0.126 against
    # 0.066 at level 2 (ratio 0.52) for CG1 at s = 0.7.
    boundary = _unit_disk_weak_action_error(2, 1, 0.7, "boundary")
    ordinary = _unit_disk_weak_action_error(2, 1, 0.7, "ordinary")
    assert boundary < 0.75 * ordinary


@pytest.mark.verification
def test_riesz_operator_solves_in_a_variational_residual() -> None:
    # The external operator inside fd.solve against the same equation built
    # from the dense weak matrix: (M + A) u = M f with A from the backend.
    mesh = fd.UnitSquareMesh(2, 2)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    forcing = fd.Function(space).interpolate(1.0 + x * (1.0 - y))
    u = fd.Function(space, name="u")
    test = fd.TestFunction(space)
    trial = fd.TrialFunction(space)
    operator = RieszFractionalLaplacian(
        u,
        0.3,
        assembly="dense",
        target_quadrature_degree=3,
    )
    residual = (
        fd.inner(u, test) + fd.inner(operator, test) - fd.inner(forcing, test)
    ) * fd.dx
    fd.solve(
        residual == 0,
        u,
        solver_parameters={
            "snes_type": "ksponly",
            "mat_type": "matfree",
            "ksp_type": "gmres",
            "pc_type": "none",
            "ksp_rtol": 1.0e-12,
        },
    )
    mass = fd.assemble(fd.inner(trial, test) * fd.dx)
    mass_array = mass.petscmat.convert("dense").getDenseArray()
    weak = operator.operator_data["manager"].backend.assemble()
    expected = np.linalg.solve(
        mass_array + weak,
        mass_array @ forcing.dat.data_ro,
    )
    assert np.linalg.norm(expected) > 0.1
    np.testing.assert_allclose(u.dat.data_ro, expected, rtol=1.0e-9, atol=1.0e-10)
