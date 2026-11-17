"""Caputo heat equation with a spectral Dirichlet fractional Laplacian."""

from math import gamma, pi, sqrt

from firedrake import (
    Constant,
    DirichletBC,
    Function,
    FunctionSpace,
    SpatialCoordinate,
    TestFunction,
    UnitSquareMesh,
    assemble,
    dx,
    inner,
    norm,
    sin,
)

from yonderdrake import (
    BirkSong,
    CaputoDerivative,
    SpectralFractionalLaplacian,
    TimeMemoryStepper,
)


def main() -> None:
    """Solve the problem whose solution is t^2 sin(pi x) sin(pi y)."""
    mesh = UnitSquareMesh(16, 16)
    space = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    u = Function(space, name="u")
    v = TestFunction(space)
    bc = DirichletBC(space, 0.0, "on_boundary")
    t = Constant(0.0)
    dt = Constant(0.01)
    alpha = 0.7
    s = 0.4

    # The stepper evaluates the residual at t + dt, so the source uses t.
    profile = sin(pi * x) * sin(pi * y)
    source = (
        2.0 * t ** (2.0 - alpha) / gamma(3.0 - alpha) + (2.0 * pi**2) ** s * t**2
    ) * profile
    # [docs-begin operator]
    spatial = SpectralFractionalLaplacian(u, s, bcs=bc)
    residual = (
        inner(CaputoDerivative(u, alpha), v) + inner(spatial, v) - inner(source, v)
    ) * dx
    # [docs-end operator]
    # [docs-begin solver]
    solver_parameters = {
        "snes_type": "ksponly",
        "mat_type": "matfree",
        "ksp_type": "gmres",
        "pc_type": "python",
        "pc_python_type": "firedrake.MassInvPC",
    }
    # [docs-end solver]
    # [docs-begin stepper]
    stepper = TimeMemoryStepper(
        residual,
        BirkSong(num_modes=48),
        t,
        dt,
        u,
        bcs=bc,
        solver_parameters=solver_parameters,
    )
    # [docs-end stepper]

    while float(t) < 0.1 - 0.5 * float(dt):
        stepper.advance()
        t.assign(t + dt)
        size = norm(u)
        if mesh.comm.rank == 0:
            print(f"t = {float(t):.2f}, L2 norm of u = {size:.4e}")

    exact = float(t) ** 2 * profile
    error = sqrt(assemble((u - exact) ** 2 * dx(degree=4)))
    if mesh.comm.rank == 0:
        print(f"L2 error at t = {float(t):.2f}: {error:.3e}")


if __name__ == "__main__":
    main()
