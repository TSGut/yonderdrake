# Yonderdrake

:::{note}
Yonderdrake is alpha software. Report bugs and missing features on the
[issue tracker](https://github.com/TSGut/yonderdrake/issues).
:::

Yonderdrake adds fractional time derivatives, exponential memory, and
fractional Laplacians to [UFL](https://docs.fenicsproject.org/ufl/main/)
forms solved with [Firedrake](https://www.firedrakeproject.org/). A memory
operator is a marker in the residual, and `TimeMemoryStepper` advances a
residual that contains markers. A fractional Laplacian is a term in the
residual and needs
{ref}`matrix-free solver parameters <matrix-free-solver-parameters>`. One
residual can contain a memory marker and a fractional Laplacian.

```{literalinclude} ../../demos/fractional_time/caputo_relaxation.py
:language: python
:start-at: "residual = (inner(CaputoDerivative"
:end-before: "while float(t)"
:dedent: 4
```

These lines are from `demos/fractional_time/caputo_relaxation.py`. The
{doc}`quickstart` shows the whole script.

## What it supports

- Caputo and Riemann-Liouville time derivatives of order $0<\alpha<1$. The
  methods are full-history stepping, convolution quadrature, and diffusive
  representations with $O(m)$ storage (static memory,
  [Gutleb and Carrillo (2023)](https://doi.org/10.1016/j.jcp.2023.112522)).
- Single-exponential memory, including the Caputo-Fabrizio operator.
- Spectral (Dirichlet or Neumann), zero-exterior Riesz, regional (Neumann or
  Dirichlet), and periodic Fourier fractional Laplacians of order $0<s<1$.
- Caputo-Wismer waves with power-law attenuation in 2D and 3D. The model has
  heterogeneous density, volume and boundary sources, impedance boundaries, a
  perfectly matched layer, sensor arrays, exact adjoints, time reversal, and
  regularized inverse reconstruction.
- Variable time steps, MPI, PETSc solver options, and checkpoint and restart.
- Fractional Laplacians combined with
  [Irksome](https://www.firedrakeproject.org/Irksome/index.html) for classical
  time integration.

## Start here

- {doc}`installation`: install into a Firedrake environment.
- {doc}`support`: tested platforms and versions.
- {doc}`quickstart`: three complete programs.
- {doc}`methods`: which operator and method to choose.
- {ref}`guides-and-examples`: one capability at a time.
- {doc}`gallery/index`: larger applications and their animations.
- {ref}`mathematics-and-methods`: definitions, methods, and their papers.
- {doc}`api-reference`: signatures and docstrings.

(guides-and-examples)=
## Guides and examples

Each guide covers one capability and shows a runnable demo.

- {doc}`examples/time-fractional-odes` and {doc}`examples/time-fractional-pdes`:
  fractional time derivatives.
- {doc}`examples/exponential-memory`: single-exponential and Caputo-Fabrizio
  memory.
- {doc}`examples/spatial-operators`: spectral, Riesz, regional, and periodic
  fractional Laplacians.
- {doc}`examples/refining`, {doc}`examples/solvers-and-mpi`,
  {doc}`examples/checkpointing`, and {doc}`examples/irksome`: workflows.
- {doc}`examples/caputo-wismer-imaging`: fractionally damped waves and imaging.

(mathematics-and-methods)=
## Mathematics and methods

- {doc}`methods`: which method to use, with its primary source.
- {doc}`theory/time-memory`: time derivatives, memory representations, and
  time stepping.
- {doc}`theory/spectral-laplacian`, {doc}`theory/riesz-laplacian`,
  {doc}`theory/regional-laplacian`, and {doc}`theory/periodic-laplacian`: the
  four fractional Laplacians.
- {doc}`theory/conventions`: notation and normalizations.
- {doc}`references`: the complete bibliography.

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting started

installation
support
quickstart
notebooks
methods
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Fractional time

examples/time-fractional-odes
examples/time-fractional-pdes
examples/exponential-memory
theory/time-memory
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Fractional space

examples/spatial-operators
theory/spectral-laplacian
theory/riesz-laplacian
theory/regional-laplacian
theory/periodic-laplacian
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Workflows

examples/refining
examples/solvers-and-mpi
examples/checkpointing
examples/irksome
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Applications

examples/caputo-wismer-imaging
gallery/index
gallery/data-and-mpi
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

api-reference
theory/conventions
examples/benchmarks
references
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Development

contributing
logo
```
