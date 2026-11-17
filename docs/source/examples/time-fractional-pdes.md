# Time-fractional PDEs

A fractional time derivative combines with ordinary Firedrake spatial forms.
The marker wraps the stepped field. The spatial operator goes around the
marker.

## Time-fractional diffusion

`demos/fractional_time/time_fractional_diffusion.py` solves the Caputo heat
equation on the unit square with `BirkSong(num_modes=48)`. Its residual is:

```{literalinclude} ../../../demos/fractional_time/time_fractional_diffusion.py
:language: python
:start-at: "residual = ("
:end-at: ") * dx"
:dedent: 4
```

{doc}`../quickstart` shows the complete script. {doc}`refining` gives the
refinement sequence.

## Caputo-Wismer-Kelvin damping

The fractionally damped acoustic wave equation is

$$
u_{tt}-c^2\Delta u-b\Delta(D_C^\alpha u)=0,
\qquad 0<\alpha<1 .
$$

For homogeneous Dirichlet data, integrate both Laplacians by parts. The marker
wraps the stepped field, and the gradient goes around the marker
({ref}`markers-wrap-the-stepped-field`).

To obtain this equation from `time_fractional_diffusion.py`, replace its
residual and stepper by the following lines. Here `c` and `b` are positive
constants.

```python
u_prev = u.copy(deepcopy=True)
u_older = u.copy(deepcopy=True)
u_tt = (u - 2 * u_prev + u_older) / dt**2
residual = (
    inner(u_tt, v)
    + c**2 * inner(grad(u), grad(v))
    + b * inner(grad(CaputoDerivative(u, alpha)), grad(v))
) * dx
stepper = TimeMemoryStepper(residual, BirkSong(32), t, dt, u, bcs=bc)
```

`u_tt` is a backward difference, which is first order in time and adds
numerical damping. After each `advance()`, assign `u_prev` to `u_older` and
`u` to `u_prev`.

`CaputoWismerStepper` solves the same equation with a Newmark update, which
adds no numerical damping ({doc}`caputo-wismer-imaging`).
`demos/gallery/caputo_wismer/visual_time_derivative_dragon_wave.py` uses that
stepper.

`RiemannLiouvilleDerivative` takes the same weak form
({ref}`riemann-liouville-initial-trace`).

(several-orders-in-one-residual)=
## Several materials at once

One residual can contain markers of several fractional orders. With fixed
indicator functions $\chi_m(x)$, one for each material, the damped wave
equation becomes

$$
(u_{tt},v)+(c^2(x)\nabla u,\nabla v)
+\sum_m(b_m\chi_m\nabla D_C^{\alpha_m}u,\nabla v)=(f,v).
$$

In the script above, replace the damping term by a sum over the materials.
Here `materials` is a list of tuples `(b_m, chi_m, alpha_m)`.

```python
damping = sum(
    b_m * chi_m * inner(grad(CaputoDerivative(u, alpha_m)), grad(v)) * dx
    for b_m, chi_m, alpha_m in materials
)
residual = (inner(u_tt, v) + c**2 * inner(grad(u), grad(v))) * dx + damping
```

The following rules apply:

- The stepper takes one representation and builds one spectrum for each
  fractional order.
- All markers wrap the same field and share the timestep.
- `AuxiliaryODE` accepts one marker only.
- `AlikhanovL21Sigma` accepts one fractional order only
  ({ref}`supported-combinations`).

`CaputoWismerStepper` builds a residual of this form from one
`CaputoWismerMaterial` for each material. The BrainWeb and skullball demos in
{doc}`../gallery/index` use it under MPI. {doc}`caputo-wismer-imaging`
describes the 2D and 3D wave and sensor-array helpers.
