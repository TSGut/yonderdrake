# Fractional time derivatives

Every example on this page is a scalar ODE on a one-cell mesh. The scripts
are in `demos/fractional_time/`.

## Caputo relaxation

`caputo_relaxation.py` solves

$$
D_C^{0.6}u+u=0,\qquad u(0)=1,
$$

with 48 Birk-Song memory modes and the default eliminated recurrence:

```{literalinclude} ../../../demos/fractional_time/caputo_relaxation.py
:language: python
:start-at: "residual = (inner(CaputoDerivative"
:end-before: "while float(t)"
:dedent: 4
```

{doc}`../quickstart` shows the complete script. {doc}`refining` says which
control to refine.

## Changing the representation

To change the representation, change the second argument of the stepper. In
`caputo_relaxation.py`, replace the stepper by:

```python
stepper = TimeMemoryStepper(residual, Diethelm2008(num_modes=48), t, dt, u)
```

Import `Diethelm2008` from `yonderdrake`. Equal mode counts do not give equal
errors. To compare two representations:

1. Fix the problem and the timestep.
2. Refine the mode count of each representation separately.
3. Measure both against the same analytic or high-accuracy reference.

{ref}`time-derivative-representation-benchmarks` compares every
representation in this way.

`FullHistory` stores the solution history and has no spectrum to tune. In
`caputo_relaxation.py`, replace the stepper by:

```python
stepper = TimeMemoryStepper(residual, FullHistory(), t, dt, u)
```

`FullHistory` stores one field for each step, so its cost grows with the
number of steps. Use it as the reference method ({ref}`direct-time-methods`).

## Choosing modes from an error target

`caputo_sum_of_exponentials.py` solves the same relaxation problem.
`SumOfExponentials` derives its mode count from an absolute error target for
the kernel:

```{literalinclude} ../../../demos/fractional_time/caputo_sum_of_exponentials.py
:language: python
:start-after: "[docs-begin representation]"
:end-before: "[docs-end representation]"
:dedent: 4
```

The stepper checks every step against the interval from `min_step` to
`t_final`. To lower the timestep, rebuild the representation with the new
`min_step`.

## Comparing the sine diffusive construction

`caputo_sine_diffusive.py` recovers the solution $u=t$ from its analytic
Caputo derivative:

```{literalinclude} ../../../demos/fractional_time/caputo_sine_diffusive.py
:language: python
:start-after: "[docs-begin problem]"
:end-before: "[docs-end problem]"
:dedent: 4
```

{ref}`sine-diffusive-oscillators` describes the representation and its
`Oscillator` formulation.

## Changing the formulation

`AuxiliaryODE` solves the physical field and all memory modes together as
$m+1$ mixed fields, so PETSc has access to the memory fields.
`caputo_auxiliary_ode.py` uses it with six memory modes:

```{literalinclude} ../../../demos/fractional_time/caputo_auxiliary_ode.py
:language: python
:start-after: "[docs-begin stepper]"
:end-before: "[docs-end stepper]"
:dedent: 4
```

`scheme="trapezoidal"` is the other scheme. {ref}`time-stepping` gives the
cost, accuracy and restrictions of `AuxiliaryODE`. {doc}`solvers-and-mpi`
explains the field split that the script passes as `solver_parameters`.

The direct methods `FullHistory`, `LubichCQ`, `FastObliviousCQ`, and
`AlikhanovL21Sigma` take no `formulation` argument.

## Riemann-Liouville

To use the Riemann-Liouville derivative, change the marker. In
`caputo_relaxation.py`, replace the residual by:

```python
residual = (inner(RiemannLiouvilleDerivative(u, 0.6), v) + inner(u, v)) * dx
```

Import `RiemannLiouvilleDerivative` from `yonderdrake`. The stepper adds the
initial-trace term of $u(t_0)$, where $t_0$ is the value of `t` at
construction. {ref}`riemann-liouville-initial-trace` gives the formula and
its restrictions.

## Exponential memory

`ExponentialMemory` and `CaputoFabrizioOperator` have bounded kernels and
need no representation. {doc}`exponential-memory` gives an example.
