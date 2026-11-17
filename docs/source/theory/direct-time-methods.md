(direct-time-methods)=
# Direct convolution methods

A direct method acts on the convolution itself and stores the solution
history. It has no memory modes and takes no `formulation`. Yonderdrake has
four direct methods:

| Method | Timestep | Convergence on smooth solutions | History storage after $N$ steps |
| --- | --- | --- | --- |
| `FullHistory` | variable | order $2-\alpha$ | $N$ fields |
| `LubichCQ` | uniform | second order with BDF2, first order with BDF1 | $N$ fields |
| `AlikhanovL21Sigma` | uniform | second order | $N$ fields |
| `FastObliviousCQ` | uniform | first order | $O(\log N)$ fields |

{doc}`../methods` gives the situation that each method fits.

## Full history

`FullHistory()` integrates the piecewise-linear solution history against the
Caputo kernel. This is the L1 method on variable steps:

$$
D_C^\alpha u(t_n)\approx
\frac1{\Gamma(2-\alpha)}
\sum_{k=0}^{n-1}
\frac{u_{k+1}-u_k}{t_{k+1}-t_k}
\left[
(t_n-t_k)^{1-\alpha}-(t_n-t_{k+1})^{1-\alpha}
\right].
$$

The method has no spectrum to tune, so the timestep is its only error source
in time. Its convergence order on smooth solutions is $2-\alpha$. It stores
one increment for each accepted step, and the work at each step grows with
the number of accepted steps.
[Lin and Xu (2007)](https://doi.org/10.1016/j.jcp.2007.02.001) analyse the L1
formula on uniform steps.

## Lubich convolution quadrature

`LubichCQ` generates convolution weights from a backward
difference symbol. For the Caputo derivative, it applies the weights to
$u-u(0)$:

$$
D_C^\alpha u(t_n) \approx
h^{-\alpha}\sum_{j=0}^n \omega_{n-j}\left(u_j-u_0\right),
\qquad
\sum_{j=0}^\infty \omega_j\zeta^j=\delta(\zeta)^\alpha.
$$

The available symbols are

$$
\delta_{\mathrm{BDF1}}(\zeta)=1-\zeta,
\qquad
\delta_{\mathrm{BDF2}}(\zeta)=\frac32-2\zeta+\frac12\zeta^2.
$$

BDF2 is the default. `num_corrections` adds Lubich starting weights that are
exact for the first powers $t^{\alpha},t^{2\alpha},\ldots$. The default is one
correction for BDF1 and two for BDF2, and the allowed values are 0 through 16.

A singular solution at $t=0$ reduces the observed convergence order of BDF2.
The starting corrections restore it for the powers they cover. If the linear
system for the starting weights is poorly conditioned, construction emits
`StartingCorrectionAdvisoryWarning`. Lower `num_corrections` in that case.

The method requires a uniform timestep. It stores $O(n)$ fields and does
$O(n)$ work at step $n$, so the history work of $N$ steps is $O(N^2)$.

## Alikhanov L2-1-sigma

`AlikhanovL21Sigma` uses Alikhanov's quadratic L2-1$\sigma$ approximation with

$$
\sigma=1-\frac{\alpha}{2}.
$$

The method evaluates the complete residual at $t_{n+\sigma}$. Yonderdrake
therefore replaces an ordinary occurrence of the solution by
$\sigma u_{n+1}+(1-\sigma)u_n$ and replaces the symbolic time by
$t_n+\sigma h$. The fractional marker and every other term then share the
same offset equation.

The method is second-order accurate on smooth solutions. It requires a
uniform timestep and Caputo markers with one shared $\alpha$. It stores the
full increment history: $O(N)$ fields and $O(N^2)$ total history work.

## Fast oblivious convolution quadrature

`FastObliviousCQ` accelerates BDF1 convolution quadrature. It applies the
most recent increments exactly. It groups older increments into dyadic blocks
and integrates them on conjugate Talbot contours. The Firedrake problem stays
real-valued.

For $N$ accepted steps, the history has $O(\log N)$ work per step and
$O(\log N)$ distributed-field storage, giving $O(N\log N)$ total history work.
The constants include the contour nodes at every active level, so
`FullHistory` is smaller and faster for short runs. The time discretization
is BDF1 and is therefore first-order accurate.

The controls are:

| Control | Meaning | Allowed values |
| --- | --- | --- |
| `target_error` | Relative accuracy of every contour weight for $\alpha\le0.9$. It selects the default number of contour nodes. | $10^{-8}$ up to, but not including, 1 |
| `nodes_per_level` | Number of contour nodes for each dyadic level, when set explicitly | 4 through 64 |
| `direct_steps` | Number of recent increments that the method applies exactly | 6 through 4096 |
| `num_levels` | Dyadic depth. A run takes at most $2^{\mathtt{num\_levels}}-1$ steps. | 1 through 60 |
| `contour` | `"talbot"`, the only contour | |

`contour_ages(level)` reports the range of history ages that a level serves.

The method requires a uniform timestep. Increase `nodes_per_level` to check
contour convergence independently of timestep convergence. Increase
`num_levels` before a run if the run needs more steps than the maximum.

## Riemann-Liouville markers

`FullHistory`, `LubichCQ` and `FastObliviousCQ` discretize the Caputo part of
a Riemann-Liouville marker and add the initial-trace term
({ref}`riemann-liouville-initial-trace`). `AlikhanovL21Sigma` rejects
Riemann-Liouville markers.
