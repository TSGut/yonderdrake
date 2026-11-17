"""Time-fractional heat equation on the unit square with a known solution."""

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
    grad,
    inner,
    norm,
    sin,
)

from yonderdrake import BirkSong, CaputoDerivative, TimeMemoryStepper


def main() -> None:
    """Solve the Caputo heat equation whose solution is t^2 sin(pi x) sin(pi y)."""
    mesh = UnitSquareMesh(16, 16)
    space = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    u = Function(space, name="u")
    v = TestFunction(space)
    bc = DirichletBC(space, 0.0, "on_boundary")
    t = Constant(0.0)
    dt = Constant(0.01)
    alpha = 0.7

    # The stepper evaluates the residual at t + dt, so the source uses t.
    profile = sin(pi * x) * sin(pi * y)
    source = (
        2.0 * t ** (2.0 - alpha) / gamma(3.0 - alpha) + 2.0 * pi**2 * t**2
    ) * profile
    residual = (
        inner(CaputoDerivative(u, alpha), v)
        + inner(grad(u), grad(v))
        - inner(source, v)
    ) * dx
    stepper = TimeMemoryStepper(residual, BirkSong(num_modes=48), t, dt, u, bcs=bc)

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
