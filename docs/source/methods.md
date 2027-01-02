(choosing-a-method)=
# Choosing operators and methods

## Time memory

Choose the row that matches the problem.

| Situation | Use | Why | Restriction |
| --- | --- | --- | --- |
| Default, with variable or uniform `dt` | `BirkSong(48)` | Storage is fixed at one field per mode. | Check the mode count: rerun with 24 and 96 modes and compare. For a run far shorter or longer than one time unit, set `rate_scale` ({ref}`time-units`). |
| Known time range, few modes | `Cayley(n, t_final=..., min_step=...)` | The representation fits its rates to the declared time range, in any unit of time. | Declare the smallest step and the final time. |
| Known time range and kernel tolerance | `SumOfExponentials(target_error=..., t_final=..., min_step=...)` | The representation derives its mode count from the tolerance. | A step below `min_step` or an advance past `t_final` raises an error. |
| Reference solution, or few steps | `FullHistory()` | The method has no mode count to tune and accepts variable `dt`. | Storage grows by one field per step. |
| Uniform `dt`, second order | `LubichCQ()` | BDF2 convolution quadrature. | Storage grows by one field per step. |
| Uniform `dt`, second order, Caputo only | `AlikhanovL21Sigma()` | L2-1$\sigma$ formula. | All markers share one $\alpha$. Storage grows by one field per step. |
| Long run with uniform `dt` | `FastObliviousCQ()` | Storage grows with the logarithm of the step count. | The method is first order. |
| Solution singular near $t=0$ | Grade the time steps first, with `BirkSong` or `FullHistory`. | Step grading gains more than a higher-order method. | See {doc}`examples/refining`. |

`BirkSong(n)` is `Cayley(n, power=4)`. `Diethelm2008(n)` is
`Cayley(n, power=2)`, for narrow rate spans. `Jacobi` is an expert option with
two exponents ({ref}`diffusive-representations`).

`Diethelm2022`, `YuanAgrawal`, and `SineDiffusive` exist for comparison with
the literature. Do not choose them for a new problem.

For single-exponential memory, see {doc}`examples/exponential-memory`.

(supported-combinations)=
## Supported combinations

A cell says whether `TimeMemoryStepper` constructs a stepper for that case and
takes one step.

```{csv-table}
:file: time-combinations.csv
:header-rows: 1
```

Each column is one case on a scalar CG1 field, unless the column names another
field. "Several orders" means two Caputo markers with different $\alpha$.
`tests/integration/test_time_combinations.py` reads the same file and checks
every cell.

`AuxiliaryODE` accepts one marker on a scalar field ({ref}`time-stepping`).

## Spatial operators

The four spatial operators solve four different problems. The model fixes
which one applies. See
{ref}`choosing a spatial operator <spectral-vs-riesz>`.

(method-map)=
## Method map

| Operator | Method | What it is | Use | Primary source |
| --- | --- | --- | --- | --- |
| Caputo and Riemann-Liouville | `Cayley` | Diffusive modes, Gauss-Jacobi after a Cayley map of selectable exponent | Family of the default `BirkSong`. Requires `power` or a declared time range | Generalizes [Diethelm (2008)](https://doi.org/10.1007/s11075-008-9193-8) and [Birk and Song (2010)](https://doi.org/10.1007/s00466-010-0510-4) |
|  | `Jacobi` | Diffusive modes with independent low-rate and high-rate map exponents | Expert option for measured asymmetric rate ranges | [Diethelm (2023)](https://doi.org/10.1109/ICFDA58234.2023.10153228) |
|  | `SumOfExponentials` | Tolerance-driven positive exponential sum on a declared time interval | Supported alternative | [Jiang et al. (2017)](https://doi.org/10.4208/cicp.OA-2016-0136) |
|  | `Diethelm2022` | Truncated trapezoidal rule on the log-rate axis by default. Options: the published Gauss-Laguerre rule, Simpson, Gauss-Legendre | Comparison only | [Diethelm (2022)](https://doi.org/10.3390/math10081245), [(2023)](https://doi.org/10.1007/978-981-19-7716-9_1) |
|  | `YuanAgrawal` | Original Gauss-Laguerre rule | Comparison only | [Yuan and Agrawal (2002)](https://doi.org/10.1115/1.1448322) |
|  | `SineDiffusive` | Generalized Gauss-Laguerre quadrature of undamped sine modes | Comparison only | [Khosravian-Arab and Dehghan (2024)](https://doi.org/10.1016/j.apnum.2024.06.017) |
|  | `LubichCQ` | Uniform-grid BDF1 or BDF2 convolution quadrature with starting corrections | Direct first- or second-order method | [Lubich (1986)](https://doi.org/10.1137/0517050), [(1988, Part I)](https://doi.org/10.1007/BF01398686), [(1988, Part II)](https://doi.org/10.1007/BF01462237) |
|  | `FastObliviousCQ` | BDF1 CQ with dyadic Talbot-contour history | Long uniform-grid histories | [Schädle, López-Fernández, and Lubich (2006)](https://doi.org/10.1137/050623139) |
|  | `AlikhanovL21Sigma` | Uniform-grid quadratic formula at $t_{n+\sigma}$ | Direct second-order method | [Alikhanov (2015)](https://doi.org/10.1016/j.jcp.2014.09.031) |
|  | `FullHistory` | Variable-step L1 history integral | Reference method | [Lin and Xu (2007)](https://doi.org/10.1016/j.jcp.2007.02.001) |
| Exponential memory | `ExponentialMemory` | One-timescale exponential convolution | Direct fading-memory operator | Standard one-state realization |
| Spectral fractional Laplacian | `SpectralFractionalLaplacian` | Power of the homogeneous-Dirichlet or natural-Neumann Laplacian | Spectral realization | [Bonito and Pasciak (2015)](https://doi.org/10.1090/S0025-5718-2015-02937-8) |
| Riesz fractional Laplacian | `RieszFractionalLaplacian` | Whole-space integral on the zero extension | Integral realization | [Acosta and Borthagaray (2017)](https://doi.org/10.1137/15M1033952) |
| Regional fractional Laplacian | `RegionalFractionalLaplacian` | Integral over the domain only; natural Neumann or zero-trace realization | Integral realization | [Fall (2020)](https://arxiv.org/abs/2007.04808) |
| Periodic fractional Laplacian | `PeriodicFractionalLaplacian` | Fourier multiplier on a uniform periodic cell | Periodic realization | Standard Fourier-series multiplier |

(convenience-constructors)=
## Convenience constructors

The constructors below are published members of the families above. Each is
the general class at a fixed setting and behaves identically to it.

| Constructor | Equivalent to | Use | Primary source |
| --- | --- | --- | --- |
| `BirkSong(n)` | `Cayley(n, power=4)` | Default representation | [Birk and Song (2010)](https://doi.org/10.1007/s00466-010-0510-4) |
| `Diethelm2008(n)` | `Cayley(n, power=2)` | Narrow rate spans | [Diethelm (2008)](https://doi.org/10.1007/s11075-008-9193-8) |
| `CaputoFabrizioOperator` | Rescaled `ExponentialMemory` | Labelled Caputo-Fabrizio interface | [Caputo and Fabrizio (2015)](https://www.naturalspublishing.com/download.asp?ArtcID=8820), with the classification in [Ortigueira and Machado (2018)](https://doi.org/10.1016/j.cnsns.2017.12.001) |
