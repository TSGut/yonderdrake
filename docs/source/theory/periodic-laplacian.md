# Periodic Fourier fractional Laplacian

`PeriodicFractionalLaplacian(u, s)` is the fractional power of the Laplacian
on a flat periodic cell. For a box with side lengths
$L=(L_1,\ldots,L_d)$ and Fourier coefficients $\widehat u_k$,

$$
(-\Delta_{\mathrm{per}})^s u
=\sum_{k\in\mathbb Z^d}
\left|2\pi\left(\frac{k_1}{L_1},\ldots,\frac{k_d}{L_d}\right)\right|^{2s}
\widehat u_k e^{2\pi i\sum_j k_jx_j/L_j}.
$$

The constant mode has multiplier zero. This is neither the fractional power
of a Dirichlet finite-element Laplacian nor the whole-space integral of a
zero extension.

## Discretization

Yonderdrake applies the operator in three steps:

1. It applies a real multidimensional FFT to the unique periodic nodal values.
2. It multiplies every discrete Fourier mode by $|k|^{2s}$.
3. It transforms the result back into the same Firedrake space.

When the returned field appears in `inner(Lu, v) * dx`, Firedrake supplies the
finite-element mass action. The operator has no sinc parameter and no
singular quadrature parameter.

{doc}`../examples/spatial-operators` lists the meshes and spaces that the
operator accepts.

Use at least three cells in every direction. With two periodic cells,
Firedrake's coordinate field places both cells on the same interval, so the
FFT grid cannot be reconstructed from the coordinates.

Construction checks the whole mesh on all MPI ranks together. It requires
uniform spacing, axis-aligned tensor cells, periodicity in every direction,
and exactly one degree of freedom at each grid point.

`diagnostics()` reports the grid shape, the side lengths, the spacing, the
MPI rank count, the FFT backend, and the application count.
{ref}`The API reference <spatial-operator-objects>` lists every key.
