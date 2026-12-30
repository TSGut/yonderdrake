# Fractional space

Yonderdrake has four spatial operators. Each one is a UFL term: build it
from the field and use it in a residual. A solve that contains a spatial
operator needs {ref}`matrix-free solver parameters
<matrix-free-solver-parameters>`.

(spectral-vs-riesz)=
## Choosing a spatial realization

Choose the operator by the physical model:

| Physical model | Operator | Requirements | MPI |
| --- | --- | --- | --- |
| Fractional power of the Dirichlet Laplacian on a bounded domain | `SpectralFractionalLaplacian(u, s, bcs=bc)` | `CG` or `Q` space, scalar, vector or tensor, in 1D, 2D or 3D. Homogeneous Dirichlet `bcs` on the whole boundary. | Yes |
| Insulated boundary | `SpectralFractionalLaplacian(u, s)` | The same spaces. No `bcs`, which selects the Neumann condition. | Yes |
| Field that is zero outside the domain | `RieszFractionalLaplacian(u, s)` | Scalar CG1 or CG2 space on affine triangles in 2D or affine tetrahedra in 3D. `bcs` for $s\geq1/2$. | `matfree` and `hmatrix` backends |
| Nonlocal interaction inside the domain only, insulated boundary | `RegionalFractionalLaplacian(u, s)` | The same spaces. No `bcs`, which selects the Neumann condition; `bcs` select the zero-trace realization. | `matfree` and `hmatrix` backends |
| Periodic cell | `PeriodicFractionalLaplacian(u, s)` | Scalar degree-one space on a uniform, fully periodic interval, quadrilateral rectangle, or hexahedral box. No `bcs`. | Yes |

The operators differ in the cost of one application:

| Operator | Cost of one application |
| --- | --- |
| Spectral | One shifted elliptic solve for each sinc node |
| Riesz or regional, `matfree` backend | $O(N^2)$ kernel evaluations for $N$ degrees of freedom |
| Riesz or regional, `dense` or `hmatrix` backend | One matrix product, after one assembly |
| Periodic | One forward and one inverse FFT |

The four operators have different definitions.
`SpectralFractionalLaplacian` applies the fractional power of the Laplacian
with a homogeneous boundary condition $B$ on $\partial\Omega$. Without `bcs`,
$B$ is the Neumann condition. With `bcs`, $B$ is the Dirichlet condition.
With eigenpairs $(\lambda_k,q_k)$ of that Laplacian,

$$
(-\Delta_B)^su=\sum_k\lambda_k^s(u,q_k)q_k .
$$

`RieszFractionalLaplacian` applies the whole-space singular integral to the
zero extension:

$$
C_{2,s}\operatorname{PV}\int_{\mathbb R^2}
\frac{u(x)-u(y)}{|x-y|^{2+2s}}\,dy .
$$

`RegionalFractionalLaplacian` integrates the same kernel over the domain
only ({ref}`regional-laplacian`):

$$
C_{2,s}\operatorname{PV}\int_{\Omega}
\frac{u(x)-u(y)}{|x-y|^{2+2s}}\,dy .
$$

Without `bcs` the boundary is insulated: constants are in the kernel, and the
mean is conserved.

`PeriodicFractionalLaplacian` acts on a flat periodic cell through the
Fourier-series multiplier

$$
\widehat{(-\Delta_{\mathrm{per}})^s u}_k=|k_L|^{2s}\widehat u_k,
\qquad
k_L=2\pi(k_1/L_1,\ldots,k_d/L_d).
$$

The spectral operator with Dirichlet `bcs` differs from the Riesz operator,
even for a field that is zero on $\partial\Omega$.

```{figure} ../_static/visuals/spatial-realizations.svg
:alt: Dirichlet spectral, zero-exterior Riesz, and periodic Fourier fractional Laplacians
:class: doc-figure

The same field on the same square produces three different responses. The
spectral panel uses Dirichlet `bcs`. The spectral and Riesz panels use
triangular meshes. The periodic panel uses the uniform quadrilateral periodic
mesh that the operator requires.
```

The {ref}`maze gallery experiment <fractional-maze-gallery>` compares the
classical, spectral, and regional operators on one domain.

## Spectral, Dirichlet or Neumann

Pass `bcs` to select the homogeneous Dirichlet realization.
`demos/fractional_space/spectral_unit_square.py` builds the operator for
$s=0.6$:

```{literalinclude} ../../../demos/fractional_space/spectral_unit_square.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

{doc}`../quickstart` uses the operator in a time-fractional residual.

The operator has these requirements:

- The function space is continuous Lagrange, `CG` or `Q`: scalar, vector, or
  tensor. Any other element family raises `NotImplementedError`.
- Dirichlet `bcs` are homogeneous and cover the whole boundary.

The tests cover degrees 1 to 3 on triangles and degrees 1 and 2 on
quadrilaterals.

Omit `bcs` to select the Neumann realization. Constants then form the zero
eigenspace. A steady Neumann problem needs a compatible source and a fixed
mean, as in the {ref}`maze gallery experiment <fractional-maze-gallery>`.

The operator has two solver controls:

- `shift_cache="stream"`, the default, keeps two shifted solvers and bounds
  the storage. `shift_cache="all"` keeps one solver for each sinc node. Use
  it for a small problem that applies the operator many times.
- `shift_solver_parameters` and `mass_solver_parameters` are separate PETSc
  dictionaries. Both default to LU ({doc}`solvers-and-mpi`).

`operator.diagnostics()` reports the sinc node count and the reuse of shifted
solvers ({ref}`spatial-operator-objects`). {doc}`refining` gives the
refinement sequence.

## Riesz, zero exterior

The operator extends the field by zero outside the polygonal or polyhedral
domain. `demos/fractional_space/riesz_zero_exterior.py` applies it for
$s=0.35$:

```{literalinclude} ../../../demos/fractional_space/riesz_zero_exterior.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

`RieszFractionalLaplacian(u, 0.35)` alone selects the zero extension,
`target_quadrature_degree=6`, and the `matfree` backend.

The operator has these requirements:

- The function space is scalar CG1 or CG2.
- The mesh has affine triangles in 2D or affine tetrahedra in 3D.
- For $s\geq1/2$, pass homogeneous Dirichlet `bcs` on the whole boundary. For
  $s<1/2$, no `bcs` are needed.
- The mesh is not periodic.
- The cells do not overlap.

{doc}`../theory/riesz-laplacian` gives the reasons and the backend table.

`demos/fractional_space/riesz_fractional_diffusion.py` uses the operator in a
time-fractional residual:

```{literalinclude} ../../../demos/fractional_space/riesz_fractional_diffusion.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

A three-dimensional problem uses the same interface.
`benchmarks/riesz_3d_runtime.py` applies
`RieszFractionalLaplacian(u, 0.7, bcs=bc, assembly=backend)` to a CG1 field
on the 48 tetrahedra of `UnitCubeMesh(2, 2, 2)`.

The 3D kernels are written in Python with NumPy and SciPy. On one core of an
Apple M3 Pro, that script takes about these times at the default target degree:

| Step | Time |
| --- | --- |
| `dense` assembly | 25 seconds |
| One application of the assembled `dense` operator | 2 milliseconds |
| One `matfree` application | 25 seconds |

In 3D, follow these rules:

- Assemble once and reuse the operator across timesteps: with `dense` when
  its $N^2$ matrix fits in memory, otherwise with `hmatrix`.
- Use 3D for verification and small problems. The `hmatrix` backend
  compresses the interaction of well-separated cells. It does not reduce the
  cost of one kernel evaluation.
- Refine `compression_tolerance` separately from `target_quadrature_degree`.

The {ref}`Koch snowflake gallery experiment <fractional-snowflake-gallery>`
compares this operator with the classical and spectral operators.

## Regional, Neumann or Dirichlet

The operator integrates over the domain only
({doc}`../theory/regional-laplacian`). Without `bcs` the boundary is
insulated. `demos/fractional_space/regional_neumann.py` solves a steady
problem with a source and an equal sink:

```{literalinclude} ../../../demos/fractional_space/regional_neumann.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

A steady Neumann problem is unique only up to a constant: the solve needs the
constant nullspace, and the mean is fixed afterwards. A time-dependent
residual needs neither.

The operator has these requirements:

- The spaces and meshes are those of the Riesz operator.
- `bcs` are optional at every order. Homogeneous Dirichlet `bcs` on the whole
  boundary select the realization on functions of zero trace.

The {ref}`maze gallery experiment <fractional-maze-gallery>` compares this
operator with the classical and spectral Neumann operators.

## Periodic Fourier

`demos/fractional_space/periodic_fourier.py` applies the operator to a
Fourier mode on a periodic rectangle:

```{literalinclude} ../../../demos/fractional_space/periodic_fourier.py
:language: python
:start-after: "[docs-begin operator]"
:end-before: "[docs-end operator]"
:dedent: 4
```

The operator has these requirements:

- The mesh is a uniform `PeriodicIntervalMesh`,
  `PeriodicRectangleMesh(..., quadrilateral=True)`, or
  `PeriodicBoxMesh(..., hexahedral=True)`.
- Every direction is periodic and has at least three cells.
- The function space is scalar and has degree one.
- The operator takes no `bcs` and has no quadrature controls.

Construction raises an error for a mesh that is nonuniform, periodic in only
some directions, triangular, tetrahedral, or deformed.

For a three-dimensional cell, replace the mesh, space and field in
`periodic_fourier.py` by:

```python
mesh = fd.PeriodicBoxMesh(
    24,
    20,
    16,
    2.0 * pi,
    2.0 * pi,
    2.0 * pi,
    hexahedral=True,
)
space = fd.FunctionSpace(mesh, "Q", 1)
x, y, z = fd.SpatialCoordinate(mesh)
u = fd.Function(space, name="periodic_mode").interpolate(
    fd.sin(2.0 * x) * fd.cos(3.0 * y)
)
```

The {ref}`periodic gyroid gallery experiment <periodic-gyroid-gallery>`
applies the three-dimensional operator to a multiscale periodic field.
{doc}`../theory/periodic-laplacian` gives the definition and the reason for
the three-cell rule.
