(diffusive-representations)=
# Diffusive representations of time memory

A Caputo derivative depends on the whole history of $u$. A positive-rate
diffusive representation replaces that history by a fixed number of
first-order memory modes,

$$
D_C^\alpha u(t)\approx\sum_{j=1}^m w_j\phi_j(t),
\qquad
\dot\phi_j+\lambda_j\phi_j=\dot u,
\qquad
\phi_j(0)=0,
$$

with positive rates $\lambda_j$ and weights $w_j$ obtained by quadrature of

$$
D_C^\alpha u(t)
=\frac{\sin(\pi\alpha)}{\pi}
 \int_0^\infty \lambda^{\alpha-1}\phi(t,\lambda)\,d\lambda ,
\qquad
\dot\phi(t,\lambda)+\lambda\phi(t,\lambda)=\dot u(t).
$$

Storage is $O(m)$ fields for each fractional term. The positive-rate
representations differ in how they discretize that improper integral.
`SineDiffusive` uses the separate undamped construction described
{ref}`below <sine-diffusive-oscillators>`.

| Representation | Quadrature | Status | Source |
| --- | --- | --- | --- |
| `Cayley` | Gauss-Jacobi after a Cayley map of selectable exponent | Family of the default `BirkSong` | Generalizes [Diethelm (2008)](https://doi.org/10.1007/s11075-008-9193-8) and [Birk and Song (2010)](https://doi.org/10.1007/s00466-010-0510-4) |
| `Jacobi` | Gauss-Jacobi after a two-parameter endpoint map | Expert | [Diethelm (2023)](https://doi.org/10.1109/ICFDA58234.2023.10153228) |
| `SumOfExponentials` | Dyadic Gaussian construction over a requested interval | Supported alternative | [Jiang et al. (2017)](https://doi.org/10.4208/cicp.OA-2016-0136) |
| `Diethelm2022` | Truncated trapezoidal rule on the log-rate axis by default. Options: the published Gauss-Laguerre rule, Simpson, Gauss-Legendre | Comparison only | [Diethelm (2022)](https://doi.org/10.3390/math10081245), [(2023)](https://doi.org/10.1007/978-981-19-7716-9_1) |
| `YuanAgrawal` | Original Gauss-Laguerre rule | Comparison only | [Yuan and Agrawal (2002)](https://doi.org/10.1115/1.1448322) |
| `SineDiffusive` | Generalized Gauss-Laguerre quadrature of sine modes | Comparison only | [Khosravian-Arab and Dehghan (2024)](https://doi.org/10.1016/j.apnum.2024.06.017) |

The comparison-only representations exist to reproduce the literature. Use
`BirkSong`, `Cayley` or `SumOfExponentials` for production runs.

## The Gauss-Jacobi family

`Cayley` maps the semi-infinite rate axis onto the Gauss-Jacobi reference
interval. Writing $r=(1-x)/(1+x)$ and taking rates $\lambda=r^{p}$, the
integral above becomes

$$
\frac{2p\sin(\pi\alpha)}{\pi}
\int_{-1}^{1}(1-x)^{p\alpha-1}(1+x)^{p(1-\alpha)-1}
\,\frac{\phi(t,\lambda(x))}{(1+x)^{p}}\,dx ,
$$

a Jacobi weight times the remainder $\phi/(1+x)^p$. Both exponents exceed
$-1$ for every $p>0$ and every $\alpha\in(0,1)$.

The exponent $p$ sets how many decades of rate a given mode count spans. A
larger $p$ reaches further and resolves each decade less finely. The best $p$
follows the width of the rate window and depends only weakly on $\alpha$.

- `Cayley(n, t_final=..., min_step=...)` sizes the exponent from that declared
  time range.
- `Cayley(n, power=p)` sets the exponent directly. `power=1` is rejected,
  because it puts the Jacobi exponents on the degenerate $\alpha+\beta=-1$
  recurrence.

Two of these exponents are published as methods and are available under their
own names: `Diethelm2008(n)` is `Cayley(n, power=2)` and `BirkSong(n)` is
`Cayley(n, power=4)`.

The two ends of the map can also take different exponents. The map
$\lambda(x)=(1-x)^{\sigma}/(1+x)^{\rho}$ gives Jacobi exponents
$\sigma\alpha-1$ and $\rho(1-\alpha)-1$, which exceed $-1$ for every positive
$\sigma$ and $\rho$. Yonderdrake implements this family as
`Jacobi(n, sigma=..., rho=...)`, and $\sigma=\rho=p$ recovers
`Cayley(n, power=p)`. A larger $\sigma$ extends the long-memory end and a
larger $\rho$ extends the short-memory end.

`Jacobi` is an expert option with no automatic calibration. Choose `sigma` and
`rho` by measuring the kernel error over the time interval and the fractional
orders of the problem. For each fractional order, `Jacobi` rejects a pair with
$\sigma\alpha+\rho(1-\alpha)=1$, where the recurrence degenerates.

## The Diethelm 2022 quadratures

For `Diethelm2022`, `quadrature="gauss-laguerre"` is the quadrature published
with the 2022 representation. Each Laguerre node produces one memory mode from
each half of the real-line integral. `num_modes` is therefore even and equals
twice the Laguerre node count. This construction has no truncation radius and
no rate scaling, and it rejects `truncation_radius`, `decay_scale` and
`rate_scale`.

The `"trapezoidal"`, `"simpson"`, and `"gauss-legendre"` choices truncate the
log-rate integral. These variants follow the 2024 analyses by
[Chaudhary and Diethelm](https://doi.org/10.1016/j.ifacol.2024.08.226) and
[Chaudhary and Diethelm](https://doi.org/10.1016/j.ifacol.2024.08.227).

## Sum of exponentials on a declared interval

`SumOfExponentials` derives its mode count from the requested accuracy and
time range:

```python
representation = SumOfExponentials(
    target_error=1e-6,
    min_step=0.01,
    t_final=2.0,
)
```

The Jiang construction approximates $t^{-1-\alpha}$ by positive
exponentials on `[min_step, t_final]`. Yonderdrake converts the same Gaussian
nodes to the Caputo memory weights. The newest interval keeps the exact L1
coefficient and the memory modes carry the older history.

`spectrum(alpha).metadata` reports the achieved `num_modes`, which differs
between fractional orders. A step below `min_step` or an advance past
`t_final` raises an error. Rebuild the representation with a new `min_step`
before you lower the timestep. `spectrum(alpha)` raises `ValueError` if the
construction does not reach `target_error`, or if the ratio of `min_step` to
`t_final` is too small for finite rates.

(mode-count-limits)=
## Mode-count limits

Each fixed-count representation has a recommended maximum mode count. A
larger count stays available for convergence experiments. It emits
`ModeCountAdvisoryWarning` and sets `mode_count_recommended=False` in the
representation metadata. A count above the ceiling raises an error.

| Representation | Recommended maximum | Ceiling |
| --- | ---: | ---: |
| `BirkSong`, `Cayley`, `Diethelm2008`, `Jacobi` | 256 | 16,384 |
| `SineDiffusive` | 128 | 16,384 |
| `YuanAgrawal` | 2,048 | 16,384 |
| `Diethelm2022` | 16,385 | 65,536 |

(sine-diffusive-oscillators)=
## Sine diffusive oscillators

`SineDiffusive` represents the Caputo derivative as

$$
D_C^\alpha u(t)=\int_0^\infty z^\alpha\omega(z,t)\,dz,
\qquad
\ddot\omega+z^2\omega
=\frac{2\cos(\pi\alpha/2)}{\pi}\dot u.
$$

Each quadrature node stores the pair $(\omega,\dot\omega)$, so the
representation uses two fields for each memory mode. Its formulation is
`Oscillator()`, which the stepper selects when `formulation` is omitted. For
a solution that is linear in time over each step, `Oscillator` applies the
exact rotation

$$
\begin{bmatrix}\omega^{n+1}\\\dot\omega^{n+1}\end{bmatrix}
=
\begin{bmatrix}
\cos(zh)&\sin(zh)/z\\
-z\sin(zh)&\cos(zh)
\end{bmatrix}
\begin{bmatrix}\omega^n\\\dot\omega^n\end{bmatrix}
+\text{linear Duhamel forcing}
$$

and supports variable steps.

`SineDiffusive` converges slowly: the error of its integrated kernel decays
as $O(m^{\alpha-1})$. The rotation is undamped, so old error does not decay
over a long run. The Caputo-Wismer application accepts positive-rate
representations only.

## Refining a representation

For the fixed-count positive-rate representations, the mode count and
`rate_scale` are quadrature parameters of the memory integral. They are
independent of the time grid. A smaller `dt` does not improve a badly
resolved spectrum, and more memory modes do not fix a coarse timestep. Refine
one control at a time, as in {doc}`../examples/refining`.
