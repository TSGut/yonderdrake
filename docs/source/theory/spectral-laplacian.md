# Spectral fractional Laplacian

`SpectralFractionalLaplacian(u, s, bcs=...)` is the fractional power of a
discrete Laplacian. Omitting `bcs`, the default, selects the natural
homogeneous Neumann realization ($B=N$). Complete homogeneous exterior `bcs`
select the Dirichlet realization ($B=D$). With eigenpairs
$\{(\lambda_k,q_k)\}$ of the selected Laplacian $-\Delta_B$, orthonormal in
$L^2(\Omega)$,

$$
(-\Delta_B)^s u=\sum_k \lambda_k^s (u,q_k)_{L^2(\Omega)}q_k .
$$

The finite-element eigenproblem is $Kq_k=\lambda_kMq_k$ with the selected
boundary realization and $q_i^TMq_j=\delta_{ij}$, so the discrete operator is

$$
A_h^su=Q\,\operatorname{diag}(\lambda_k^s)Q^TMu,
\qquad A_h=M^{-1}K .
$$

## Discretization

Yonderdrake does not form the eigendecomposition. It evaluates the
Balakrishnan integral representation of $A_h^s$ with sinc quadrature. Each
application is then a sum of shifted elliptic solves, one for each sinc node.

The operator has three controls:

- `sinc_truncation_target` is a truncation estimate for the sinc rule at
  unit-scale eigenvalues. It is not a relative accuracy on the discrete
  spectrum. The achieved error grows like $\lambda_{\max}^{1-s}$ on finer
  meshes or smaller domains. Mesh resolution controls the finite-element
  error.
- `shift_cache="stream"` keeps two shifted solvers. `shift_cache="all"`
  keeps one matrix and one KSP for each sinc node, which costs memory and
  saves setup time.
- `diagnostics()` reports the sinc node count, the model estimate, and the
  numbers of setups, assemblies, solves, and reuses.
  {ref}`The API reference <spatial-operator-objects>` lists every key.

With Neumann conditions, constants form the zero eigenspace, and the operator
maps a constant to zero. {doc}`../examples/spatial-operators` lists the
supported spaces and the requirements on `bcs`.

Refine the sinc target on a fixed mesh before you measure finite-element
convergence. On a coarse mesh the finite-element error is larger than the
sinc error, and a tighter sinc target changes nothing.

## Sources

[Bonito and Pasciak (2015)](https://doi.org/10.1090/S0025-5718-2015-02937-8)
for fractional powers of elliptic operators, and
[Bonito, Lei, and Pasciak (2019)](https://doi.org/10.1515/jnma-2017-0116) for
the sinc quadrature analysis.

The {doc}`Riesz operator <riesz-laplacian>` and the
{doc}`periodic Fourier operator <periodic-laplacian>` are different
operators. {ref}`spectral-vs-riesz` compares the three.
