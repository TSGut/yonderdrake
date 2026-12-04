"""Steady regional fractional Laplacian with an insulated boundary."""

from firedrake import (
    Function,
    FunctionSpace,
    SpatialCoordinate,
    TestFunction,
    UnitSquareMesh,
    VectorSpaceBasis,
    assemble,
    dx,
    exp,
    inner,
    norm,
    solve,
)

from yonderdrake import RegionalFractionalLaplacian


def main() -> None:
    """Solve L u = f with a source and an equal sink, and fix the mean."""
    mesh = UnitSquareMesh(4, 4)
    space = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    v = TestFunction(space)
    source = Function(space).interpolate(
        exp(-30 * ((x - 0.25) ** 2 + (y - 0.25) ** 2))
        - exp(-30 * ((x - 0.75) ** 2 + (y - 0.75) ** 2))
    )
    source -= assemble(source * dx)
    u = Function(space, name="regional_steady_state")
    # [docs-begin operator]
    operator = RegionalFractionalLaplacian(
        u,
        0.6,
        target_quadrature_degree=4,
        assembly="dense",
    )
    constants = VectorSpaceBasis(constant=True, comm=mesh.comm)
    solve(
        (inner(operator, v) - source * v) * dx == 0,
        u,
        nullspace=constants,
        transpose_nullspace=constants,
        solver_parameters={
            "snes_type": "ksponly",
            "mat_type": "matfree",
            "ksp_type": "gmres",
            "ksp_rtol": 1e-10,
            "pc_type": "python",
            "pc_python_type": "firedrake.MassInvPC",
            "Mp_pc_type": "lu",
        },
    )
    u -= assemble(u * dx)  # the solution is unique up to a constant
    # [docs-end operator]

    print(f"mean: {assemble(u * dx):.3e}, L2 norm: {norm(u):.6e}")
    print(operator.diagnostics())


if __name__ == "__main__":
    main()
