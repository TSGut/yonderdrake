# Classical time stepping with Irksome

[Irksome](https://www.firedrakeproject.org/Irksome/index.html) generates
Runge-Kutta methods for UFL forms solved with Firedrake. Irksome supplies the
time integrator, and Yonderdrake supplies the fractional Laplacian.
`demos/fractional_space/spectral_irksome.py` advances one Dirichlet eigenmode
of

$$
u_t+(-\Delta_D)^{0.7}u=0
$$

with the implicit midpoint rule:

```{literalinclude} ../../../demos/fractional_space/spectral_irksome.py
:language: python
```

The script prints an $L^2$ error near `3.5e-03` at $t=0.05$.

Irksome transforms `Dt(u)`. The fractional Laplacian supplies its action and
its derivative. Follow these rules:

- Set `"mat_type": "matfree"`, as for every fractional Laplacian
  ({ref}`matrix-free-solver-parameters`).
- Set a preconditioner that needs no assembled matrix. Firedrake's default
  for a matrix-free operator is Jacobi, which asks the operator for its
  diagonal and fails.
- Assign `t` after each `advance()`, as with `TimeMemoryStepper`.

Irksome is optional. Use `TimeMemoryStepper` when the residual contains a
fractional time marker. The {doc}`../gallery/index` shows both compositions.

The [Irksome repository](https://github.com/firedrakeproject/Irksome) gives
its installation and its time-stepping interface.
