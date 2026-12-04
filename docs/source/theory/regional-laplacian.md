(regional-laplacian)=
# Regional fractional Laplacian

`RegionalFractionalLaplacian(u, s)` uses the kernel of the
{doc}`Riesz operator <riesz-laplacian>`, integrated over the domain only:

$$
L_{\Omega,s}u(x)=C_{d,s}\,\operatorname{PV}\int_{\Omega}
\frac{u(x)-u(y)}{|x-y|^{d+2s}}\,dy .
$$

Two points of the domain interact through their straight-line distance. A
wall of a nonconvex domain does not block the interaction, and separate
components of a disconnected domain interact too. Nothing outside the domain
enters.

## Boundary conditions

Without `bcs` the boundary is insulated. The operator is the natural Neumann
realization: the Galerkin form of the energy

$$
a_s(u,v)=\frac{C_{d,s}}{2}\int_\Omega\int_\Omega
\frac{(u(x)-u(y))(v(x)-v(y))}{|x-y|^{d+2s}}\,dx\,dy
$$

on the whole finite-element space, at every order $0<s<1$
([Fall (2020)](https://arxiv.org/abs/2007.04808),
[Fall and Ros-Oton (2021)](https://arxiv.org/abs/2106.07593)). Constants are
in its kernel, and the mean of an unforced solution is conserved. This is not
the Neumann condition of
[Dipierro, Ros-Oton, and Valdinoci (2017)](https://doi.org/10.4171/RMI/942),
which prescribes a flux outside the domain.

With homogeneous Dirichlet `bcs` on the whole boundary, the operator acts on
functions of zero trace. No order requires `bcs`.

A steady Neumann problem needs a source of zero mean, the constant nullspace
in the solver, and a fixed mean; {doc}`../examples/spatial-operators` shows
the solve. A time step with the mass matrix needs none of these.

## Method

The operator reuses the analytic source formulas, the target rules, and the
backends of the Riesz operator. At every target quadrature point it subtracts
$u(x)\,(-\Delta)^s\mathbf 1_\Omega(x)$ from the action of the zero extension.
Each term grows without bound at the boundary, but their difference stays
integrable at every order. The assembled operator is then made exactly
symmetric, with constants in its kernel, so the mean is conserved to rounding.

`target_quadrature_degree`, `source_quadrature_degree`, and
`compression_tolerance` control the error as for the Riesz operator.
Convergence in `target_quadrature_degree` is algebraic. All three backends
run in serial. `matfree` and `hmatrix` also run under MPI; there, `hmatrix`
keeps the geometry of every cell on every MPI rank.
