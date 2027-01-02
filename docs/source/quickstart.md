# Quickstart

Yonderdrake adds markers and a stepper to Firedrake. A marker is a UFL term
for a memory operator. You write it inside the residual. The stepper advances
a residual that contains markers.

(a-time-fractional-ode-to-start-with)=
## A time-fractional ODE

The Caputo derivative $D_C^\alpha u$ of order $0<\alpha<1$ is a weighted
integral of $u'$ over the whole past ({ref}`time-derivatives`). The
Mittag-Leffler function $E_\alpha$ is the fractional counterpart of the
exponential: $E_\alpha(-t^\alpha)$ solves

$$
D_C^{\alpha}u+u=0,\qquad u(0)=1 .
$$

`demos/fractional_time/caputo_relaxation.py` solves this problem for
$\alpha=0.6$:

```{literalinclude} ../../demos/fractional_time/caputo_relaxation.py
:language: python
```

The script prints a value near `u(1.00) = 0.41377`. The exact value is
$E_{0.6}(-1)=0.41333$. The difference is the error of the timestep and of the
48 modes.

```{figure} _static/visuals/quickstart-relaxation.png
:alt: Computed and exact time-fractional relaxation over the quickstart interval, followed by the absolute error on a logarithmic scale
:class: doc-figure

The same computation over $0\leq t\leq1$, compared with
$E_{0.6}(-t^{0.6})$. The lower panel shows the absolute error on a base-10
logarithmic scale.
```

The script makes three choices:

| Choice | Here | Alternatives |
| --- | --- | --- |
| Which derivative | `CaputoDerivative` | `RiemannLiouvilleDerivative` |
| How the stepper represents memory | `BirkSong(num_modes=48)` | `Diethelm2008`, `SumOfExponentials`, `FullHistory` |
| How the stepper advances memory | default `Recurrence` | `AuxiliaryODE` |

Each alternative changes one argument. Start with `BirkSong`. {doc}`methods`
gives the choice for each situation.

(adding-space)=
## A time-fractional heat equation

`demos/fractional_time/time_fractional_diffusion.py` solves

$$
D_C^{\alpha}u-\Delta u=f\quad\text{in }\Omega=(0,1)^2,
\qquad
u=0\quad\text{on }\partial\Omega,
\qquad
u(0)=0,
$$

for $\alpha=0.7$. The source $f$ gives the solution
$u=t^2\sin(\pi x)\sin(\pi y)$.

```{literalinclude} ../../demos/fractional_time/time_fractional_diffusion.py
:language: python
```

The loop prints the $L^2$ norm of `u` after each step. The last line reports
an $L^2$ error near `4.0e-05` at $t=0.1$.

The marker wraps the stepped field `u` itself. A spatial operator goes around
the marker, as in `grad(CaputoDerivative(u, alpha))`
({ref}`markers-wrap-the-stepped-field`).

The stepper and the caller share the time variable `t` as follows:

- The stepper evaluates the residual at `t + dt`. Write a time-dependent
  source with `t`, as the script does.
- The caller owns `t`. Assign `t.assign(t + dt)` after each `advance()`.
- The next `advance()` raises `RuntimeError` if `t` still holds the previous
  value.
- Irksome's `TimeStepper` follows the same convention: the caller assigns `t`
  after each `advance()`.

{ref}`stepper-objects` documents every method of the stepper.

## A spectral fractional Laplacian

`demos/fractional_space/spectral_fractional_diffusion.py` is the same program
for

$$
D_C^{\alpha}u+(-\Delta_D)^s u=f,
\qquad s=0.4 ,
$$

where $(-\Delta_D)^s$ is the fractional power of the Dirichlet Laplacian. The
operator replaces the gradient term:

```{literalinclude} ../../demos/fractional_space/spectral_fractional_diffusion.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

The stepper also needs solver parameters:

```{literalinclude} ../../demos/fractional_space/spectral_fractional_diffusion.py
:language: python
:start-after: "[docs-begin solver]"
:end-before: "[docs-end solver]"
:dedent: 4
```

```{literalinclude} ../../demos/fractional_space/spectral_fractional_diffusion.py
:language: python
:start-after: "[docs-begin stepper]"
:end-before: "[docs-end stepper]"
:dedent: 4
```

A spatial operator has no assembled matrix. Firedrake's default assembled
Jacobian applies the operator once per degree of freedom. With
`"mat_type": "matfree"`, GMRES applies the operator once per iteration.
`firedrake.MassInvPC` preconditions with the inverse mass matrix and needs no
assembled Jacobian. {doc}`examples/solvers-and-mpi` covers other solver choices.

`SpectralFractionalLaplacian`, `RieszFractionalLaplacian`,
`RegionalFractionalLaplacian`, and `PeriodicFractionalLaplacian` are four
different operators, not four approximations of one. {ref}`spectral-vs-riesz` gives the choice.

## Controlling numerical error

A fractional problem has more independent error sources than a classical
one. Refine one at a time:

| Symptom | Control | Remark |
| --- | --- | --- |
| Memory poorly resolved | mode count, `rate_scale` | independent of `dt`; depends on the time unit ({ref}`time-units`) |
| Time discretization | `dt` | independent of mode count |
| Spatial discretization | mesh | refine last |
| Spectral quadrature | `sinc_truncation_target` | controls the sinc model error only, not the FE error |
| Riesz quadrature | `target_quadrature_degree` | separate from compression tolerance |
| Periodic Fourier | uniform grid size | keep represented modes below Nyquist |
| Algebraic | PETSc tolerances | keep below the discretization error |

{doc}`examples/refining` gives a refinement sequence for each operator and
refines the first example on this page.

## Next

- {ref}`guides-and-examples`: worked examples, one feature at a time.
- {doc}`notebooks`: complete problems built up step by step.
- {doc}`gallery/index`: larger applications, with animations.
- {ref}`mathematics-and-methods`: definitions, methods, and their papers.
- {doc}`api-reference`: signatures and docstrings.
