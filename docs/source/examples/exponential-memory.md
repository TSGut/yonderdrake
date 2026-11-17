# Exponential memory and Caputo-Fabrizio

Exponential memory has a bounded kernel ({ref}`exponential-memory`). It needs
no representation, so the stepper receives `None`.

`demos/fractional_time/exponential_memory.py` solves

$$
\mathcal E_\lambda u(t)=
\frac{1-e^{-\lambda t}}{\lambda},
\qquad u(0)=0,
$$

whose solution is $u(t)=t$.

```{literalinclude} ../../../demos/fractional_time/exponential_memory.py
:language: python
```

The script prints `u(1.00) = 1.000000000000`. The recurrence is exact for a
solution that is linear in time, so only the algebraic error remains.
Construction emits `ExponentialMemoryCompatibilityWarning`, because the memory
starts at zero. The initial data of this problem are compatible with that
start.

To use the Caputo-Fabrizio parameterization, replace the marker in
`exponential_memory.py`:

```python
residual = (inner(CaputoFabrizioOperator(u, 0.4), v) - inner(source, v)) * dx
```

Import `CaputoFabrizioOperator` from `yonderdrake`.
{ref}`exponential-memory` defines the operator.
