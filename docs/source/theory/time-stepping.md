(time-stepping)=
# How the memory is advanced

A diffusive representation fixes the memory modes. The formulation decides
how the stepper advances them alongside the physical solve. Pass it to
`TimeMemoryStepper` as `formulation`. There are two formulations for
positive-rate representations: `Recurrence`, the default, and `AuxiliaryODE`.

```{figure} ../_static/visuals/memory-formulations.svg
:alt: Full history, eliminated recurrence, and auxiliary ODE memory formulations
:class: doc-figure

Three treatments of the same fractional derivative. Full history stores the
whole past. The eliminated recurrence updates a fixed set of memory modes
outside the field solve. The auxiliary ODE solves for those memory modes in
one mixed system.
```

Every formulation and every direct method requires a continuous Lagrange
space.

## Eliminated recurrence (default)

`Recurrence()` advances each memory mode outside the Firedrake solve. It
accepts one or more markers on a scalar or vector field. Its default
interpolant is the quadratic through the current step and the preceding
accepted value. For equal steps, the exact variation-of-constants update is

$$
\phi_j^{n+1}
=e^{-\lambda_jh}\phi_j^n
+A(\lambda_jh)(u^{n+1}-u^n)
+Q(\lambda_jh)(u^n-u^{n-1}),
$$

where

$$
A(z)=\tfrac12\varphi_1(z)+\psi(z),\qquad
Q(z)=\tfrac12\varphi_1(z)-\psi(z),\qquad
\psi(z)=\frac{1-\varphi_1(z)}{z},\qquad
\varphi_1(z)=\frac{1-e^{-z}}{z}.
$$

The first step uses the linear update because no preceding increment exists.
Unequal accepted steps use the corresponding variable-step quadratic
coefficients. The quadratic interpolant stores one more physical field than
the linear interpolant, for the whole stepper and not for each memory mode.

Set `Recurrence(interpolant="linear")` to use the piecewise-linear
assumption,

$$
\phi_j^{n+1}
=e^{-\lambda_jh}\phi_j^n
+\varphi_1(\lambda_jh)(u^{n+1}-u^n).
$$

(recurrence-convergence-orders)=
### Convergence orders

On smooth solutions, the observed convergence order through the stepper is
$2-\alpha$ for the linear interpolant and $3-\alpha$ for the quadratic
interpolant. On a solution with a $t^\alpha$ initial singularity, both are
approximately first order on uniform steps, and the first step dominates the
error. Grade the time levels for such a solution; {doc}`../examples/refining`
gives the sequence.

## Auxiliary ODE

`AuxiliaryODE` puts every memory mode into one mixed problem on $V^{m+1}$,

$$
\dot\phi_j+\lambda_j\phi_j=\dot u,\qquad
D^\alpha_Cu\approx\sum_jw_j\phi_j ,
$$

discretized with backward Euler (`scheme="backward_euler"`, the default) or
the trapezoidal rule (`scheme="trapezoidal"`). PETSc then sees the memory
modes as fields. `stepper.appctx["yonderdrake"]` gives the field indices for
a field split ({doc}`../examples/solvers-and-mpi`).

Use `AuxiliaryODE` when PETSc needs access to the memory fields, not for
accuracy:

- It requires exactly one marker on a scalar field.
- Every solve has $m+1$ fields, where the eliminated recurrence solves for
  one. Both formulations store $O(m)$ fields.
- Backward Euler is first-order accurate. The trapezoidal rule is
  approximately second-order accurate on smooth solutions.
- Both schemes fall to first order on a $t^\alpha$ initial singularity.

(sine-diffusive-oscillator)=
`Oscillator` is the formulation of the `SineDiffusive` representation only.
See {ref}`its description <sine-diffusive-oscillators>`.

(full-history)=
`FullHistory` and the other direct methods take no formulation
({ref}`direct-time-methods`).
