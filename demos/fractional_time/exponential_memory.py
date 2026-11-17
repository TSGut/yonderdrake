"""Exponential memory with a known linear solution."""

from firedrake import (
    Constant,
    Function,
    FunctionSpace,
    TestFunction,
    UnitIntervalMesh,
    dx,
    exp,
    inner,
)

from yonderdrake import ExponentialMemory, TimeMemoryStepper


def main() -> None:
    """Solve the exponential-memory equation whose solution is u(t) = t."""
    mesh = UnitIntervalMesh(1)
    space = FunctionSpace(mesh, "CG", 1)
    u = Function(space, name="u")
    v = TestFunction(space)
    t = Constant(0.0)
    dt = Constant(0.05)
    decay_rate = 1.7

    # The stepper evaluates the residual at t + dt, so the source uses t.
    source = (1.0 - exp(-decay_rate * t)) / decay_rate
    residual = (inner(ExponentialMemory(u, decay_rate), v) - inner(source, v)) * dx
    stepper = TimeMemoryStepper(residual, None, t, dt, u)

    while float(t) < 1.0 - 0.5 * float(dt):
        stepper.advance()
        t.assign(t + dt)

    print(f"u({float(t):.2f}) = {u.dat.data_ro[0]:.12f}")


if __name__ == "__main__":
    main()
