(time-memory-theory)=
# Time memory: a primer

A fractional time derivative at time $t$ depends on every earlier value of
the solution. This page explains the choices that follow from that fact and
defines the terms the time pages use. The pages listed at the end give the
formulas.

## Two derivatives

For a fractional order $0<\alpha<1$, the Caputo derivative is a weighted
integral of $u'$ over the past:

$$
D_C^\alpha u(t)
=\frac{1}{\Gamma(1-\alpha)}
  \int_0^t (t-\tau)^{-\alpha}u'(\tau)\,d\tau .
$$

The Caputo derivative of a constant is zero. An equation with a Caputo
derivative takes the initial condition $u(0)=u_0$, as a classical ODE does.

The Riemann-Liouville derivative applies the same weight to $u$ and then
differentiates the integral. It equals the Caputo derivative plus one term
that depends on the initial value and is singular at the initial time.

Use `CaputoDerivative` unless the model is stated with the Riemann-Liouville
derivative. {ref}`time-derivatives` gives both definitions.

## Storing the past

A stepper for a fractional derivative has to store the past of $u$ in some
form. Yonderdrake has two families of methods. Both are passed to
`TimeMemoryStepper` as its `representation` argument.

A direct method stores the solution history. It keeps one field for each
accepted step and combines the stored fields with convolution weights. The
work at step $n$ grows with $n$. `FullHistory`, `LubichCQ`, and
`AlikhanovL21Sigma` are direct methods of this kind. `FastObliviousCQ`
compresses the older history, so its storage grows like the logarithm of the
step count ({ref}`direct-time-methods`).

A diffusive representation replaces the kernel $(t-\tau)^{-\alpha}$ by a sum
of $m$ decaying exponentials. Each exponential defines one memory mode: an
extra field $\phi_j$ that obeys a first-order ODE driven by $u'$,

$$
D_C^\alpha u(t)\approx\sum_{j=1}^m w_j\phi_j(t),
\qquad
\dot\phi_j+\lambda_j\phi_j=\dot u .
$$

The stepper stores $m$ fields, however many steps it takes. The price is a
second error source: the quadrature error of the $m$ memory modes, which does
not depend on the timestep ({ref}`diffusive-representations`).

{doc}`../methods` gives the choice for each situation.

## Advancing the memory modes

A diffusive representation fixes the memory modes. A formulation decides how
the stepper advances them:

- `Recurrence`, the default, updates each memory mode in closed form outside
  the solve. Each solve involves only the physical field.
- `AuxiliaryODE` solves the physical field and all memory modes in one mixed
  system, so PETSc sees the memory modes as fields.

Direct methods take no formulation. {ref}`time-stepping` describes both
formulations.

## Exponential memory

`ExponentialMemory` is a different operator: its kernel is one decaying
exponential, not a power law. One memory mode represents it exactly, so it
needs no representation ({ref}`exponential-memory`).

(time-memory-glossary)=
## Glossary

| Term | Meaning |
| --- | --- |
| Marker | A UFL term such as `CaputoDerivative(u, alpha)` that records which time operator the residual contains. |
| Stepper | A `TimeMemoryStepper`. It advances a residual that contains markers by one step per `advance()` call. |
| Representation | The object passed to the stepper as `representation`: a diffusive representation, a direct method, or `None` for exponential memory alone. |
| Diffusive representation | An approximation of the power-law kernel by a sum of decaying exponentials, such as `BirkSong`. |
| Memory mode | One exponential of a diffusive representation, with a rate $\lambda_j$, a weight $w_j$ and one stored field $\phi_j$. |
| Spectrum | The rates $\lambda_j$ and weights $w_j$ of a diffusive representation for one fractional order. |
| Rate window | The interval of rates that a spectrum has to cover. A run to $t_{\mathrm{final}}$ with smallest step $\Delta t_{\min}$ needs $\log_{10}(t_{\mathrm{final}}/\Delta t_{\min})$ decades. |
| Direct method | A method that stores the solution history itself: `FullHistory`, `LubichCQ`, `AlikhanovL21Sigma`, or `FastObliviousCQ`. |
| Convolution weights | The coefficients $\omega_j$ of a direct method, as in $D_C^\alpha u(t_n)\approx h^{-\alpha}\sum_j\omega_{n-j}(u_j-u_0)$. |
| Convolution quadrature (CQ) | Lubich's construction of convolution weights from a linear multistep method. `LubichCQ` uses BDF1 or BDF2. |
| L1 | The direct method that integrates the Caputo kernel exactly against the piecewise-linear interpolant of $u$. `FullHistory` implements it. |
| L2-1$\sigma$ | Alikhanov's direct method. It uses quadratic interpolation and evaluates the equation at $t_n+\sigma h$ with $\sigma=1-\alpha/2$. |
| Talbot contour | A contour in the complex plane for the numerical inverse Laplace transform. `FastObliviousCQ` integrates the older history on it. |
| Formulation | How the stepper advances the memory modes of a diffusive representation: `Recurrence`, `AuxiliaryODE`, or `Oscillator`. |
| Eliminated recurrence | The `Recurrence` formulation. It updates the memory modes outside the solve, so each solve involves only the physical field. |
| $\varphi_1$ | The function $\varphi_1(z)=(1-e^{-z})/z$. It appears in the exact update of a memory mode over one step. |
| Initial trace | The value $u(t_0)$ at the lower limit of a Riemann-Liouville derivative. The initial-trace term is $u(t_0)(t-t_0)^{-\alpha}/\Gamma(1-\alpha)$. |
| Mittag-Leffler function | $E_\alpha(z)=\sum_{k\ge0}z^k/\Gamma(\alpha k+1)$. The function $E_\alpha(-t^\alpha)$ solves $D_C^\alpha u+u=0$ with $u(0)=1$. |

## Pages in this section

```{toctree}
:maxdepth: 1

time-derivatives
diffusive-representations
direct-time-methods
exponential-memory
time-stepping
```
