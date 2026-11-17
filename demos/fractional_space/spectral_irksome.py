"""Spectral fractional diffusion advanced by an Irksome Runge-Kutta method."""

from math import exp, pi, sqrt

import irksome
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
    sin,
)

from yonderdrake import SpectralFractionalLaplacian


def main() -> None:
    """Advance one Dirichlet eigenmode and compare it with its exact decay."""
    mesh = UnitSquareMesh(16, 16)
    space = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    profile = sin(pi * x) * sin(pi * y)
    u = Function(space, name="u").interpolate(profile)
    v = TestFunction(space)
    bc = DirichletBC(space, 0.0, "on_boundary")
    t = Constant(0.0)
    dt = Constant(0.01)
    s = 0.7

    spatial = SpectralFractionalLaplacian(u, s, bcs=bc)
    residual = (inner(irksome.Dt(u), v) + inner(spatial, v)) * dx
    stepper = irksome.TimeStepper(
        residual,
        irksome.GaussLegendre(1),
        t,
        dt,
        u,
        bcs=bc,
        solver_parameters={
            "snes_type": "ksponly",
            "mat_type": "matfree",
            "ksp_type": "gmres",
            "pc_type": "none",
        },
    )

    # As with TimeMemoryStepper, the caller assigns t after each advance().
    for _ in range(5):
        stepper.advance()
        t.assign(t + dt)

    exact = exp(-((2.0 * pi**2) ** s) * float(t)) * profile
    error = sqrt(assemble((u - exact) ** 2 * dx(degree=4)))
    if mesh.comm.rank == 0:
        print(f"L2 error at t = {float(t):.2f}: {error:.3e}")


if __name__ == "__main__":
    main()
