(exponential-memory)=
# Exponential (fading) memory

`ExponentialMemory(u, decay_rate)` represents

$$
\mathcal E_\lambda u(t)
=\int_{t_0}^{t}e^{-\lambda(t-\tau)}u'(\tau)\,d\tau,
\qquad \lambda>0.
$$

The operator is nonlocal in $u$, and one internal state carries its complete
history:

$$
z'(t)+\lambda z(t)=u'(t),\qquad z(t_0)=0,\qquad
\mathcal E_\lambda u=z .
$$

This state is one memory mode of a
{ref}`diffusive representation <diffusive-representations>`, used on its own.
The kernel is bounded, decays on one timescale and does not follow a power
law.

## Exactness

For a step $h$ and the linear interpolant, `Recurrence(interpolant="linear")`,
the mode recurrence is exact:

$$
z_{n+1}=e^{-\lambda h}z_n
+\frac{1-e^{-\lambda h}}{\lambda h}(u_{n+1}-u_n).
$$

The default `Recurrence()` uses the quadratic interpolant from
{ref}`time-stepping` and integrates that interpolant exactly too. The stepper
stores one field for each marker. The operator has no quadrature error and no
mode count to refine.

## Caputo-Fabrizio

`CaputoFabrizioOperator(u, alpha, normalization=1.0)` is the
parameterization proposed by
[Caputo and Fabrizio (2015)](https://www.naturalspublishing.com/download.asp?ArtcID=8820). It is
a rescaled exponential memory:

$$
{}^{CF}D^\alpha u(t)
=\frac{B(\alpha)}{1-\alpha}
 \int_{t_0}^t\exp\!\left(-\frac{\alpha}{1-\alpha}(t-\tau)\right)u'(\tau)\,d\tau
=\frac{B(\alpha)}{1-\alpha}\,\mathcal E_{\alpha/(1-\alpha)}u(t),
$$

for $0<\alpha<1$. The argument `normalization` is the positive constant
$B(\alpha)$. Yonderdrake builds the operator from the `ExponentialMemory`
marker, so it has no quadrature error either.

The transfer function of this operator is a one-pole high-pass filter
([Ortigueira and Machado (2018)](https://doi.org/10.1016/j.cnsns.2017.12.001)).
No refinement turns the exponential model into a power-law kernel. Use
`CaputoDerivative` for a power-law kernel ({ref}`time-derivatives`).

## Stepping

Exponential-memory markers need no representation. Pass `None`, as
`demos/fractional_time/exponential_memory.py` does:

```{literalinclude} ../../../demos/fractional_time/exponential_memory.py
:language: python
:start-at: "residual = (inner(ExponentialMemory"
:end-at: "stepper = TimeMemoryStepper"
:dedent: 4
```

{doc}`../examples/exponential-memory` explains the complete script.

A residual can mix exponential-memory markers with fractional markers. Pass a
positive-rate diffusive representation for the fractional markers in that
case. The direct methods and `SineDiffusive` reject such a residual
({ref}`supported-combinations`).

:::{warning}
If the operator is the leading time operator of the equation, check the
initial data before you set `warn_initial_compatibility=False`. The operator
is zero at $t=t_0$, so the rest of the residual must vanish for the initial
data. Construction emits `ExponentialMemoryCompatibilityWarning` as a
reminder.
[Diethelm, Garrappa, Giusti, and Stynes (2020)](https://doi.org/10.1515/fca-2020-0032)
discuss this restriction and the modelling with nonsingular kernels.
:::
