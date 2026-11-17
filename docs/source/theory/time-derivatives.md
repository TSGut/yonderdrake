(time-derivatives)=
# Caputo and Riemann-Liouville derivatives

Both time derivatives are symbolic markers. A marker records which derivative
the residual contains. The representation and the formulation decide how the
stepper computes it. The order $\alpha$ is fixed at construction and satisfies
$0<\alpha<1$.

```{figure} ../_static/visuals/derivative-initial-trace.svg
:alt: A constant input has zero Caputo derivative and a decaying Riemann-Liouville initial-trace term
:class: doc-figure

For the same constant input, the Caputo derivative is zero and the
Riemann-Liouville derivative keeps its singular initial-trace term.
```

## Caputo

For a sufficiently regular $u$,

$$
D_C^\alpha u(t)
=\frac{1}{\Gamma(1-\alpha)}
  \int_0^t (t-\tau)^{-\alpha}u'(\tau)\,d\tau .
$$

`CaputoDerivative(u, alpha)` marks this. The Caputo derivative of a constant
is zero, so classical initial data need no special treatment.

(riemann-liouville-initial-trace)=
## Riemann-Liouville

The supported left derivative with lower limit $t_0$ is

$$
{}_{t_0}D_{RL}^{\alpha}u(t)
=\frac{d}{dt}\left[
  \frac{1}{\Gamma(1-\alpha)}
  \int_{t_0}^t(t-\tau)^{-\alpha}u(\tau)\,d\tau
\right],
$$

and for a $u$ with a classical trace at $t_0$ it splits as

$$
{}_{t_0}D_{RL}^{\alpha}u(t)
={}_{t_0}D_C^\alpha u(t)
+\frac{u(t_0)}{\Gamma(1-\alpha)}(t-t_0)^{-\alpha}.
$$

The second term is the initial-trace term.
`RiemannLiouvilleDerivative(u, alpha)` approximates the Caputo part with the
chosen representation or direct method and adds the initial-trace term in
closed form. The Riemann-Liouville derivative of a nonzero constant is
therefore nonzero.

Construction records $t_0$ and $u(t_0)$ from the values of `t` and `u` at that
moment. `stepper.reset(u0, t0=...)` replaces both. The marker does not support
evaluation at $t_0$, arbitrary prehistory, or fractional-integral initial
data. The splitting follows
[Yuan, Gao, Xiu, and Shi (2020)](https://doi.org/10.11948/20190317).

`AlikhanovL21Sigma` rejects Riemann-Liouville markers
({ref}`supported-combinations`).

(markers-wrap-the-stepped-field)=
## Markers must wrap the stepped field

The stepper replaces each marker before form compilation and differentiation,
so the marker has to wrap `u` itself. Fixed spatial UFL operators go around
the marker:

```python
Du = CaputoDerivative(u, alpha)
F_damping = b * fd.inner(fd.grad(Du), fd.grad(v)) * fd.dx
```

This is the weak form of $-b\Delta D_C^\alpha u$. A marker that wraps a
transformed expression, such as `CaputoDerivative(fd.grad(u), alpha)`, raises
`ValueError`.

The justification is commutation. Let $L$ be a linear, time-independent
spatial operator on a fixed domain. If $u$ is regular enough for $L$ to pass
through the defining integral, then

$$
L D_C^\alpha u=D_C^\alpha L u,
$$

and for the Riemann-Liouville marker the classical trace must also
lie in the domain of $L$. Time-dependent or nonlinear spatial operators and
moving domains break this identity. Do not place a marker inside them.

## Multi-term damping

One residual can contain markers of several orders, for example one per
material. {ref}`several-orders-in-one-residual` gives the weak form and its
restrictions.
