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

For a CG1 or CG2 polynomial on one affine simplex, extended by zero, the
endpoint route removes the source singularity analytically. The divergence
theorem reduces the volume integral to its boundary. Triangle sources reduce
to analytic edge integrals. Tetrahedral sources reduce to triangular-face
integrals; the radial direction is integrated analytically, and the remaining
edge integrals have Appell $F_1$ primitives. For an affine triangle polynomial
$p$,

$$
(-\Delta)^s(p1_T)(x)
=\frac{C_{2,s}}{2s}\sum_{e\subset\partial T}
\left[
p(x)d_e\int_e|y-x|^{-2-2s}\,dl
+(\nabla p\cdot n_e)\int_e|y-x|^{-2s}\,dl
\right],
$$

with $d_e=(y-x)\cdot n_e$. Quadratic terms reduce to the same family of
one-dimensional edge integrals. In 3D the corresponding formula uses all four
tetrahedron faces and the normalization $C_{3,s}$.

`source_evaluation` controls how each simplex source is evaluated:

| `source_evaluation` | Source action | Use |
| --- | --- | --- |
| `hybrid` (default) | automatically choose source quadrature, edge quadrature, or an analytic endpoint formula | general use |
| `endpoint` | analytic boundary formula for every source and target pair | reference |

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
└─ poorly separated → boundary reduction + analytic Appell formula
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
