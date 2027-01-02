# Caputo-Wismer imaging

The application layer advances the conservative heterogeneous model

$$
\sum_m \frac{\chi_m}{\rho_m c_m^2}p_{tt}
-\nabla\!\cdot\!\left(\sum_m\frac{\chi_m}{\rho_m}\nabla p\right)
-\nabla\!\cdot\!\left(
  \sum_m\frac{b_m\chi_m}{\rho_m}
  \nabla D_C^{\alpha_m}p
\right)=f.
$$

Each material supplies an indicator $\chi_m$, density $\rho_m$, wave speed
$c_m$, damping coefficient $b_m$, and fractional order $\alpha_m$. Choose
indicators that partition the domain.

The fragments on this page are schematic: they use fields and parameters that
a complete program defines first.
`demos/gallery/caputo_wismer/visual_caputo_wismer_open_domain_imaging.py` is a
complete program with materials, sensors, a perfectly matched layer, and three
images.

```python
from yonderdrake.applications import (
    CaputoWismerImpedanceBoundary,
    CaputoWismerMaterial,
    CaputoWismerModel,
    SensorArray,
)

materials = (
    CaputoWismerMaterial(
        indicator=tissue_mask,
        density=tissue_density,
        wave_speed=tissue_wave_speed,
        damping=tissue_damping,
        alpha=tissue_alpha,
    ),
)
sensors = SensorArray.ring(
    V,
    num_sensors=64,
    radius=0.9,
    width=0.04,
)
outer_boundary = CaputoWismerImpedanceBoundary(
    coefficient=1.0 / (bath_density * bath_wave_speed),
)
model = CaputoWismerModel(
    V,
    materials=materials,
    sensors=sensors,
    boundaries=(outer_boundary,),
    dt=dt,
    num_steps=num_steps,
    num_modes=32,
)
result = model.propagate(initial_pressure)
data = result.sensor_data
```

`result.final_pressure` is the final field. Pass `record_history=True` to
keep every pressure field in `result.field_history`.

The model has these controls:

- `num_modes` is the mode count of the default `BirkSong` representation. Pass
  another diffusive representation as `representation=`. The default suits a
  run whose length is of order one in the time unit of the model. For a
  model in seconds with a run of microseconds, pass a representation with a
  `rate_scale` ({ref}`time-units`).
- `stiffness_theta` is the Newmark parameter $\beta$ of a model without PML,
  with $\gamma=1/2$. The default $\beta=0$ is the explicit central
  difference. The step limit applies to the product of `dt` and $\omega$, the
  largest angular frequency of the discrete wave operator. The product must
  stay below $2/\sqrt{1-4\beta}$, and $\beta\ge1/4$ has no limit. Attenuation
  does not change the limit.
- `attenuation` is `"dissipative"` by default. `"none"` removes the fractional
  term. `"reversed"` changes its sign and requires
  `attenuation_filter_length`
  ({ref}`time-reversal-and-attenuation-compensation`).
- `solver_parameters` are the PETSc options of the linear solve of each step.
  The default is LU on one MPI rank. On several ranks it is GMRES with block
  Jacobi, ILU and the relative tolerance `1e-12`.

Every $\beta$ gives a second-order update without numerical dissipation. Any
observed decay therefore comes from the fractional attenuation, the impedance
boundaries, or the PML.

The model centres the fractional term in time as well. Without PML, it uses
the weights $1/4$, $1/2$ and $1/4$ on three time levels. With PML, it averages
the term over two time levels. The memory integrates the quadratic interpolant
of the pressure. The update with attenuation is therefore second order in time
as well.

`CaputoWismerStepper` advances the same equation one step at a time in a
user-written loop. It defaults to $\beta=1/4$. With the default
representation, it uses the weights and the memory of the model without PML.
It therefore has the same convergence order and the same step limit. The two
classes start the memory differently in the first step. Their results
therefore differ by less than the time error, but not by round-off only.

`tests/integration/test_caputo_wismer_firedrake.py` measures the convergence
order of both classes on one eigenmode:

| Class | $\alpha$ | Damping | Error, 40 steps | Error, 80 steps |
| --- | --- | --- | --- | --- |
| `CaputoWismerStepper` | 0.3 | 0.05 | $3.47\times10^{-4}$ | $8.66\times10^{-5}$ |
| `CaputoWismerModel` | 0.8 | 1.0 | $2.12\times10^{-4}$ | $5.89\times10^{-5}$ |

The stepper error is at time 1. The model error is the largest over ten
times up to time 1. The class reference of the stepper lists the conditions
that lower the convergence order.

The stepper needs each load at the start of the step. Assign that value to a
load field before each `advance()`. A load that is an expression of `t` needs
no assignment.

## Sensors

The user controls the sensor count, placement, and averaging width.

```python
ring = SensorArray.ring(V2, 64, radius=0.9, width=0.04)
sphere = SensorArray.sphere(V3, 128, radius=0.9, width=0.06)
custom = SensorArray(V2, locations_xy, width=0.04)
```

```{figure} ../_static/visuals/sensor-array-layouts.svg
:alt: Ring, sphere, and custom sensor arrays shown in a row
:class: doc-figure

The constructors place sensor centres. `width` controls the local averaging
footprint around each centre. The small 3D panel is an orthographic view of the
spherical arrangement.
```

The sphere uses an approximately uniform golden-angle arrangement. Custom
locations contain one `(x, y)` or `(x, y, z)` row per sensor.
`sensors.locations` contains the positions used by the model. The pressure and
sensors share one scalar continuous Lagrange space. CG1 and CG2 are both
supported in 2D and 3D.

A sensor array has two adjoints of its sampling:

- `sensors.adjoint_field(values)` returns a field, the $L^2$ adjoint.
- `sensors.adjoint_covector(values)` returns a cofunction, the exact transpose
  on the coefficient vectors.

## Acoustic sources

A source has a spatial profile and one signal value at every model time,
including time zero.

```python
from yonderdrake.applications import (
    CaputoWismerArraySource,
    CaputoWismerSource,
)

pulse = CaputoWismerSource.volume(source_profile, signal)
incoming_flux = CaputoWismerSource.boundary(
    boundary_profile,
    boundary_signal,
    boundary_id=3,
)
array_drive = CaputoWismerArraySource(
    array=sensors,
    signals=independent_sensor_signals,
)

driven_model = CaputoWismerModel(
    V,
    materials=materials,
    sources=(pulse, incoming_flux, array_drive),
    dt=dt,
    num_steps=num_steps,
)
```

Volume and boundary sources enter the weak load directly. An array source
uses the exact transpose of sensor sampling. Its `signals` array is
time-major, with shape `(num_steps + 1, num_sensors)`. Use an array source for
controlled emission and for backpropagation of sensor data.

## Open boundaries

With neither `boundaries` nor `pml`, the weak form has a reflecting natural
boundary. `CaputoWismerImpedanceBoundary` adds the first-order condition

$$
\frac{1}{\rho}\partial_n p+\eta p_t=g,
$$

where $\eta=1/(\rho c)$ is the outgoing plane-wave value for a homogeneous
exterior medium. Set `boundary_id` when only one marked part of the boundary
uses the condition. A `CaputoWismerSource.boundary(...)` supplies $g$.

For an open-domain calculation, extend the mesh beyond the physical region
and place a perfectly matched layer (PML) in the extension.
`demos/gallery/caputo_wismer/visual_caputo_wismer_open_domain_imaging.py`
computes three one-pass images of an open-domain source: the adjoint image,
lossless time reversal, and compensated time reversal. It does not run the
iterative reconstruction.

```{figure} ../_static/gallery/caputo-wismer-open-domain-imaging.png
:alt: Open-domain Caputo-Wismer model, outgoing pressure, recorded pressure, and three one-pass images
:class: doc-figure

Top row: the model with its source, sensors, and perfectly matched layer, a
snapshot of the outgoing pressure, and the recorded pressure. Bottom row: the
adjoint image, lossless time reversal, and compensated time reversal.
```

```python
from yonderdrake.applications import CaputoWismerPML

pml = CaputoWismerPML.box(
    mesh,
    interior_bounds=((-1.0, 1.0), (-1.0, 1.0)),
    reference_speed=bath_wave_speed,
    reflection=1.0e-6,
    polynomial_order=3,
)
model = CaputoWismerModel(
    V,
    materials=materials,
    sensors=sensors,
    pml=pml,
    dt=dt,
    num_steps=num_steps,
)
```

The outer mesh bounds define the end of the layer. The interior bounds define
where directional damping begins. Use a homogeneous bath material throughout
the layer and choose its speed as `reference_speed`. The PML works in 2D and
3D.

A model with a PML advances a first-order system for the pressure, the
velocity, and the PML fields with the trapezoidal rule. That rule is second
order, has no step limit, and is free of numerical dissipation.
`stiffness_theta` does not apply to it. The PML adds one field per spatial
axis and, in 3D, one more field. The exact discrete adjoint includes these
fields.

The model holds the field of each axis at the quadrature points of each cell
and evaluates the damping profile there, so the layer works on any mesh. In
2D the system is the Galerkin discretisation of the wave equation in the
stretched coordinates of the layer. In 3D that system can grow in time on
unstructured meshes, so the model uses the reduced layer of [Kaltenbacher,
Kaltenbacher, and Sim (2013)](https://doi.org/10.1016/j.jcp.2012.10.016),
which drops one coupling term. Make the layer at least two cells wide on every
side. A thinner layer, or stronger damping than the default, can have modes
that grow in time. `CaputoWismerPML.box` gives the tested limits.

A PML reduces outgoing reflections but costs more than the scalar pressure
update. The model updates the fields of the axes point by point, so the
linear system of a step holds 2 times the unknowns of the pressure in 2D and
3 times in 3D. Use a first-order impedance boundary when the mesh cannot be
extended.

## Reconstruction

One model object defines the forward map and its transpose. Both therefore
use the same materials, PML fields, boundary conditions, time stepping, and
sensor normalization.

```python
from yonderdrake.applications import (
    CaputoWismerInverseProblem,
    reconstruct_initial_pressure,
)

problem = CaputoWismerInverseProblem(
    model,
    data,
    regularization=1.0e-2,
)
result = problem.solve(
    max_iterations=100,
    tolerance=1.0e-5,
    positivity=True,
)
image = result.pressure

quick_backprojection = reconstruct_initial_pressure(
    model,
    data,
    method="adjoint",
)
```

The iterative method minimizes the regularized sensor misfit. It starts from a
scaled adjoint image and enforces positivity by default. The optimizer is
BLMVM of PETSc TAO with positivity and LMVM without, on every number of MPI
ranks. It stops when the gradient meets the tolerance `1e-5` or after 100
iterations. Set `tolerance` and `max_iterations` to change either.

The misfit is not scaled by the size of the data, so the best `regularization`
depends on it. The default `1e-2` gave the smallest image error on the two
gallery problems. On the BrainWeb problem with 2% noise, `1e-6` gave more than
twice the error.

The result records convergence, the objective history, the function
evaluations, and the forward and adjoint timings.
`reconstruct_initial_pressure` returns the last iterate. If the optimizer
stopped before the tolerance, the function emits
`ReconstructionConvergenceWarning` with the optimizer's reason.

`method="adjoint"` applies the exact discrete transpose once. The result is a
quick image and a diagnostic. It does not minimize the sensor misfit.
`method="time_reversal"` runs the time reversal of the next section.

(time-reversal-and-attenuation-compensation)=
## Time reversal and attenuation compensation

Time reversal backpropagates the sensor data through a modified acoustic
model.

```python
from yonderdrake.applications import time_reverse_sensor_data

lossless_time_reversal = time_reverse_sensor_data(
    model,
    data,
    compensate_attenuation=False,
)
compensated_time_reversal = time_reverse_sensor_data(
    model,
    data,
    compensate_attenuation=True,
    filter_order=2,
)
```

Both variants weight the sensor data by the trapezoidal rule of the misfit in
`CaputoWismerInverseProblem`. Both apply the exact transpose of a modified
model. On a model without attenuation, `compensate_attenuation=False`
therefore returns the same field as `method="adjoint"`.

Lossless time reversal removes the attenuation term during backpropagation.
Attenuation compensation reverses its sign. The reversed evolution amplifies
high spatial frequencies, so the model applies a self-adjoint Helmholtz filter
to the attenuation term at every step. A model with `attenuation="reversed"`
therefore requires `attenuation_filter_length`.

`time_reverse_sensor_data` takes the filter length as `filter_length`. The
default is 1.5 times the largest cell diameter. Refine the mesh and vary the
filter length to assess the resolution and stability of the image.

## Gallery

The {ref}`sensor-array vessel imaging gallery
<sensor-array-vessel-imaging>` applies these tools to layered and anatomical
head models. The forward attenuation model follows [Wismer
(2006)](https://pubmed.ncbi.nlm.nih.gov/17225379/). The iterative inverse
method follows [Kaltenbacher and Schlintl
(2022)](https://doi.org/10.1016/j.jcp.2021.110789). The PML uses the
real-valued formulation of [Kaltenbacher, Kaltenbacher, and Sim
(2013)](https://doi.org/10.1016/j.jcp.2012.10.016).

For a time-fractional, static-memory Fourier pseudo-spectral model of
power-law ultrasound absorption, see [King, Gutleb, Treeby, and Cox
(2025)](https://doi.org/10.1121/10.0035937). For the k-Wave toolbox for
photoacoustic simulation and reconstruction, see [Treeby and Cox
(2010)](https://doi.org/10.1117/1.3360308).
