# Zero-exterior Riesz fractional Laplacian

`RieszFractionalLaplacian(u, s)` is the whole-space singular integral applied
to the zero extension of the interior function:

$$
(-\Delta)^s u(x)
=C_{d,s}\,\operatorname{PV}\int_{\mathbb R^d}
 \frac{u(x)-u(y)}{|x-y|^{d+2s}}\,dy,
\qquad u=0\quad\text{on }\Omega^c .
$$

"Riesz" and "restricted" both refer to this construction, with the
normalization $C_{d,s}$ fixed in {doc}`conventions` so that the whole-space
multiplier is $|\xi|^{2s}$. The operator follows
[Di Nezza, Palatucci, and Valdinoci (2012)](https://doi.org/10.1016/j.bulsci.2011.12.004)
and its finite-element treatment follows
[Acosta and Borthagaray (2017)](https://doi.org/10.1137/15M1033952).

## Galerkin action

The assembled operator uses the weak Galerkin action

$$
A_{ij}=\int_\Omega\phi_i(x)(-\Delta)^s\phi_j(x)\,dx .
$$

The target integrand is singular at $\partial\Omega$. The default
boundary-sector Gauss-Jacobi target rule resolves this singularity.
`target_quadrature_degree` controls it, and
`target_quadrature_rule="ordinary"` selects a Duffy tensor-Gauss alternative.

The rule splits each element into centroid-to-facet sectors and fits each
sector to the power of the distance to its own facet. Across an interior
facet the piecewise polynomial has a kink, so the integrand behaves like
$\mathrm{dist}^{1-2s}$. That power is singular only for $s\geq1/2$, and the
rule fits it there.

On a facet of $\partial\Omega$ without a trace condition and with $s<1/2$,
the zero extension jumps and the integrand behaves like
$\mathrm{dist}^{-2s}$. The rule fits only those sectors to the jump. The
weights are exact for their singular family in every sector and are not
rescaled. Convergence remains algebraic because the kernel is not a pure
power of one distance.

For $s\geq1/2$, homogeneous `bcs` on the whole boundary are required,
because a nonzero trace has infinite zero-extension energy. For $s<1/2$, no
trace is needed. {doc}`../examples/spatial-operators` lists the supported
spaces and meshes.

Cells must not overlap. The operator rejects a mesh whose total cell measure
exceeds the measure of its convex hull. That check catches overlapping cells
on a convex domain. On a nonconvex domain, overlapping cells can pass the
check, and the result is then wrong without an error.

## Simplex-supported source action

For a polynomial $P$ on one affine simplex $T$, extended by zero, the endpoint
route removes the source singularity analytically. Let $Q_m$ be the
homogeneous Taylor terms of $P$ at the target $z$. The divergence theorem
reduces the volume integral to the facets $F$ of $T$, with outward normals
$n_F$ and signed distances $h_F=(y-z)\cdot n_F$:

$$
(-\Delta)^s(P1_T)(z)
=C_{d,s}\sum_{F\subset\partial T}
\left[
\frac{P(z)\,h_F}{2s}\int_F\frac{dS}{|y-z|^{d+2s}}
+\frac{n_F\cdot\nabla P(z)}{d-2+2s}\int_F\frac{dS}{|y-z|^{d-2+2s}}
-\sum_{m\geq2}\frac{h_F}{m-2s}\int_F\frac{Q_m(y-z)}{|y-z|^{d+2s}}\,dS
\right].
$$

The first two terms are regular at $s=1/2$. The facet integrals depend on the
simplex, the target, and $s$, but not on $P$, so all basis functions of a cell
share them.

On a triangle, with $x$ the coordinate along an edge, the facet integrals are
combinations of the edge moments

$$
X_j=\int x^j\,(h_F^2+x^2)^{-1-s}\,dx .
$$

$X_0$ and the integral of the second term are Gauss hypergeometric functions
of the edge endpoints, $X_1$ is elementary, and $X_2$ and the higher moments
follow from them by a recurrence. At $s=1/2$ every edge integral is
elementary.

On a tetrahedron, let $u$ be the position in the plane of a face relative to
the projected target. The part of $Q_m$ of each degree $j$ in $u$ splits into
a multiple of $|u|^j$ and a rest with zero mean on circles. The first needs
the face moments

$$
I_e=\int_F(h_F^2+|u|^2)^{-e}\,dS,\qquad e=\tfrac32+s-i,\quad i=0,1,\ldots
$$

These reduce to the edges of the face. There $I_{3/2+s}$ has an Appell $F_1$
primitive, and the others follow from it and from Gauss functions by
recurrences. The rest is the divergence of a polynomial field. Its flux
through an edge is a polynomial in the edge parameter $\tau$ against
$(H^2+L^2\tau^2)^{-1/2-s}$, with $H$ the distance from the target to the line
of the edge and $L$ the edge length. In exact arithmetic each edge endpoint of
a face needs one Appell and one Gauss function, whatever the degree of $P$. At
$s=1/2$ dilogarithms replace the Appell function in $I_{1/2+s}$.

These relations are exact but can lose digits in floating point. The
implementation therefore uses further Gauss functions for some of the
integrals, and treats these cases separately:

- For degrees above two, the higher moments use a Gauss-Legendre rule along an
  edge that extends no further from the foot of the target than the target's
  distance from the edge line.
- For $s$ within $2\times10^{-3}$ of $1/2$ but not equal to it, the integral of
  the second term on triangles uses a quadrature rule in a stretched edge
  coordinate.
- Where the endpoint values of a face moment nearly cancel, an adaptive rule
  integrates along the edge.
- Near the plane of a face, the singular constant of the face moments is
  added once, with the exact angle that the face subtends at the projected
  target.

The operators use this evaluation for CG1 and CG2.

(riesz-simplex-action)=
### Polynomials of any degree

The source evaluation itself accepts polynomials of any degree. These
functions apply it to one triangle or tetrahedron, without Firedrake:

```{literalinclude} ../../../demos/fractional_space/simplex_polynomial_action.py
:language: python
:start-after: "[docs-begin action]"
:end-before: "[docs-end action]"
```

- **On the boundary:** the action is finite only where $P$ vanishes, and for
  $s\geq1/2$ only where the slope of $P$ into the simplex vanishes too.
  Elsewhere the functions raise `SingularPointError`.
- **Far away:** the terms of the boundary formula grow like a power of the
  distance and cancel. More than 0.4 diameters from the simplex these
  functions integrate over it with a Gauss rule instead.

### Source evaluation in the operators

`source_evaluation` controls how each simplex source is evaluated:

| `source_evaluation` | Source action | Use |
| --- | --- | --- |
| `hybrid` (default) | automatically choose source quadrature, edge quadrature, or an analytic endpoint formula | general use |
| `endpoint` | analytic boundary formula for every source and target pair | reference |

The `endpoint` route loses digits for distant pairs, as described above, and
most for CG2 on tetrahedra with $s$ close to one. `hybrid` integrates such pairs
by quadrature.

`source_quadrature_degree` controls the Gauss rule for `hybrid` and has no
numerical effect under `endpoint`. The admissibility parameter determines the
near and far split. `hybrid` uses:

```text
2D
├─ well-separated → source-simplex quadrature
└─ near/coincident → analytic edge formula

3D
├─ well-separated → source-simplex quadrature
├─ moderately separated → boundary reduction + edge quadrature
└─ poorly separated → boundary reduction + analytic edge formula
```

(riesz-backends)=
## Backends

| Assembly | Storage | Parallel | Use |
| --- | --- | --- | --- |
| `matfree` (default) | no $N^2$ matrix, replicated source geometry | serial or MPI | general use, $O(N^2)$ work for each application |
| `hmatrix` | dense near blocks, low-rank far factors | serial or MPI | many applications when the $N^2$ matrix does not fit in memory |
| `dense` | $N^2$ weak entries | serial | many applications when the $N^2$ matrix fits in memory |

When the dense matrix fits, `dense` builds and applies faster than `hmatrix`.
In 2D, up to 6498 unknowns on one laptop core, the `hmatrix` build took 1.9 to
7 times as long as the dense build, and each application was 50 to 700 times
slower. At 6498 unknowns `hmatrix` used about 6 times less memory than dense
would need (about 14 GB).

`hmatrix` compresses admissible far-field blocks with adaptive cross
approximation (ACA), following
[Bebendorf (2000)](https://doi.org/10.1007/PL00005410). `compression_tolerance`,
`admissibility`, and `leaf_size` control it.

Every backend applies the exact transpose, so adjoint solves need no extra
setting.

Source quadrature, target quadrature, and compression have independent error
controls. `diagnostics()` reports the following:

- the selected source evaluation, and the source and target degrees
- evaluation counts, storage, timings, and solves
- the block counts, the ACA ranks, and the achieved compression.

{ref}`The API reference <spatial-operator-objects>` lists every key and the
backend that returns it.
