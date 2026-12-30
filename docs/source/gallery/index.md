# Gallery

The gallery scripts are larger applications. Each script writes an animation
or a figure, and CSV data for replotting. The repository contains the
animations and figures below. It does not contain the CSV files, which each
script writes beside its figure.

Each script is a Python file with a `main()` function. The installed package
does not contain the scripts. Clone the repository and run them in a Firedrake
environment with the `visual` extra:

```console
git clone https://github.com/TSGut/yonderdrake.git
cd yonderdrake
python -m pip install '.[visual]'
python demos/gallery/<script>.py
python demos/gallery/caputo_wismer/<script>.py
```

The snowflake and monotile demos also need
[Irksome](https://www.firedrakeproject.org/Irksome/index.html) for their
classical time integration. The scripts write to `demos/demo-output/`.
{doc}`data-and-mpi` describes the BrainWeb data and the runs under MPI. Check
a result with {doc}`../examples/refining` before you use its numbers.

The scripts write each animation as a GIF file. To convert a GIF file to an
MP4 file of a given width, run:

```console
ffmpeg -i <name>.gif -vf "scale=<width>:-2:flags=lanczos" -c:v libx264 \
    -crf 23 -pix_fmt yuv420p -movflags +faststart -an <name>.mp4
```

Each entry below gives the equation, the parameters, the discretization, and
the quantity that each panel plots.

## Fractional time

### Damped waves on a dragon

[visual_time_derivative_dragon_wave.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/caputo_wismer/visual_time_derivative_dragon_wave.py)
solves a damped wave equation on a 2D dragon silhouette with zero Dirichlet
data:

$$
u_{tt}-c^2\Delta u-b\,\Delta\mathcal{D}_t u=0,
\qquad c=1.85,\quad b=0.055 .
$$

The three rows differ in the operator $\mathcal{D}_t$:

- Classical: $\mathcal{D}_t=\partial_t$, which is Kelvin-Voigt damping. The
  script writes this row by hand with a Newmark update, $\beta=1/4$.
- Caputo, $\alpha=0.58$: $\mathcal{D}_t=D_C^{0.58}$, which is
  Caputo-Wismer-Kelvin damping ({doc}`../examples/time-fractional-pdes`).
- Caputo, $\alpha=0.82$: $\mathcal{D}_t=D_C^{0.82}$.

Both Caputo rows use `CaputoWismerStepper` with `density=1` and
`damping=b/c**2` ({doc}`../examples/caputo-wismer-imaging`). The stepper uses
the same Newmark update and its default representation, `BirkSong(32)`.

The initial data are $u(x,0)=1.45e^{-17r^2}-0.72e^{-4.8r^2}$ and
$u_t(x,0)=0$, with $r^2=(x-1.82)^2+(y-0.72)^2$. The discretization is CG2 on a
mesh of 4,090 vertices, with timestep 0.0015625 and final time 2. The
animation shows every eighth timestep.

A run with a quarter of that timestep changes the final classical field by
0.015% in the $L^2$ norm. It changes the two Caputo fields by 0.11% and
0.039%.

The left and middle columns show $u$ as a graph and as a heatmap. The colour
scale is linear near zero and logarithmic above 3% of its limit. The right
panel plots the attenuation $\operatorname{Im}k$ of a plane wave against the
angular frequency $\omega$. Its legend gives the fitted slope of each curve
for $\omega\le 0.8$: 2.00, 1.58 and 1.82.

At the final time, the largest $|u|$ is 0.046 in the classical row. It is
0.081 for $\alpha=0.58$ and 0.052 for $\alpha=0.82$. The script runs under MPI
({doc}`data-and-mpi`).

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Three damped waves on a dragon-shaped mesh, with the attenuation of each damping operator">
    <source src="../_static/gallery/time-derivative-dragon-wave.mp4" type="video/mp4">
    <a href="../_static/gallery/time-derivative-dragon-wave.mp4">Download the dragon-wave animation.</a>
  </video>
  <figcaption>The field u for classical damping and for Caputo damping of orders 0.58 and 0.82, and the plane-wave attenuation of each operator.</figcaption>
</figure>

### Phase separation on a sphere

[visual_time_derivative_phase_separation.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_time_derivative_phase_separation.py)
solves the Allen-Cahn equation on the unit sphere with three time derivatives:

$$
\mathcal{D}_t u-\varepsilon^2\Delta_{S^2}u+u^3-u=0,
\qquad
\mathcal{D}_t\in\{\partial_t,\,D_C^{0.70},\,D_{RL}^{0.70}\},
\qquad \varepsilon=0.04 .
$$

The three rows start from the same field, which the header of the animation
gives. The classical row uses backward Euler. The Caputo and Riemann-Liouville
rows use `TimeMemoryStepper` with `BirkSong(32)`. The discretization is CG1 on
a mesh of 10,242 vertices, with timestep 0.015 and final time 1.2.

Each row shows $u$ on the sphere and two curves against time. The teal curve
is the free energy
$\mathcal{F}[u]=\int_{S^2}\bigl[\tfrac12\varepsilon^2|\nabla_\Gamma u|^2
+\tfrac14(u^2-1)^2\bigr]\,dS$, on the left axis. The coral curve is
$C[u]=\int_{S^2}u^2\,dS$, on the right axis.

The free energy is 2.743 at time 0. At the final time it is 2.037 (classical),
1.978 (Caputo) and 2.899 (Riemann-Liouville). The Riemann-Liouville derivative
of nonzero initial data contains a singular term
({ref}`riemann-liouville-initial-trace`).

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Allen-Cahn phase separation on a sphere with classical, Caputo and Riemann-Liouville time derivatives">
    <source src="../_static/gallery/time-derivative-phase-separation.mp4" type="video/mp4">
    <a href="../_static/gallery/time-derivative-phase-separation.mp4">Download the phase-separation animation.</a>
  </video>
  <figcaption>The field u on the sphere, the free energy (teal) and the integral of u squared (coral) for the three time derivatives, with α = 0.70.</figcaption>
</figure>

### A moving heat source on a torus

[visual_time_derivative_thermal_scanner.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_time_derivative_thermal_scanner.py)
solves a heat equation with a moving source on a torus of major radius 2 and
minor radius 0.68:

$$
\mathcal{D}_t T-\kappa\Delta_\Gamma T+\lambda T=q(x,t),
\qquad
\mathcal{D}_t\in\{\partial_t,\,D_C^{0.64},\,D_{RL}^{0.64}\},
$$

with $\kappa=0.018$ and $\lambda=0.16$. The source is
$q=9\exp(-|x-x_b(t)|^2/0.30^2)$. Its centre $x_b(t)$ goes once around the
torus between time 0 and time 1.5. The initial temperature is
$0.08+0.009x+0.025z/0.68$.

The classical row uses backward Euler. The Caputo and Riemann-Liouville rows
use `TimeMemoryStepper` with `BirkSong(32)`. The discretization is CG1 on a
mesh of 4,608 vertices, with timestep 0.015.

Each row shows $T$ on the torus and the temperature at three sensors against
time. The sensors are the mesh vertices nearest to the source centre at 12%,
47% and 78% of the time interval. The largest temperature over all vertices
and frames is 0.546 (classical), 1.189 (Caputo) and 1.106 (Riemann-Liouville).

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="A moving heat source on a torus with classical, Caputo and Riemann-Liouville time derivatives">
    <source src="../_static/gallery/time-derivative-thermal-scanner.mp4" type="video/mp4">
    <a href="../_static/gallery/time-derivative-thermal-scanner.mp4">Download the thermal-scanner animation.</a>
  </video>
  <figcaption>The temperature on the torus and at three sensors for the three time derivatives, with α = 0.64.</figcaption>
</figure>

### Head models

Four scripts compare a layered material with a homogenized material:

- `visual_brainweb_wismer_pulse.py` and `visual_brainweb_wismer_sources.py`
  use slice 80 (z = 8 mm) of the BrainWeb normal phantom, with six materials.
- `visual_skullball_wismer_pulse.py` and `visual_skullball_wismer_sources.py`
  use a disc that contains three nested ellipses, with four materials. They
  need no external data.

All four scripts use `CaputoWismerStepper` with one `CaputoWismerMaterial` for
each material ({ref}`several-orders-in-one-residual`). With the indicator
function $\chi_m$ of material $m$, the BrainWeb scripts solve

$$
\sum_m\frac{\chi_m}{\rho_m c_m^2}\,u_{tt}
-\nabla\cdot\sum_m\frac{\chi_m}{\rho_m}\nabla u
-\nabla\cdot\sum_m\frac{b_m\chi_m}{\rho_m}\nabla D_C^{\alpha_m}u=f .
$$

The skullball scripts solve
$u_{tt}-\nabla\cdot(c^2\nabla u)
-\sum_m\nabla\cdot(b_m\chi_m\nabla D_C^{\alpha_m}u)=f$. A first-order
impedance condition holds on the outer boundary of both domains. The materials
are:

| BrainWeb material | $\rho$ | $c$ | $b$ | $\alpha$ |
| --- | --- | --- | --- | --- |
| bath | 1.00 | 0.96 | 0.003 | 0.10 |
| scalp | 1.05 | 0.94 | 0.018 | 0.16 |
| skull | 1.85 | 1.95 | 0.110 | 0.41 |
| CSF | 1.00 | 1.00 | 0.004 | 0.12 |
| grey matter | 1.04 | 1.00 | 0.015 | 0.58 |
| white matter | 1.04 | 1.03 | 0.017 | 0.62 |

| Skullball material | $c$ | $b$ | $\alpha$ |
| --- | --- | --- | --- |
| bath | 0.96 | 0.003 | 0.10 |
| skin | 0.94 | 0.018 | 0.16 |
| skull | 1.95 | 0.110 | 0.41 |
| brain | 1.00 | 0.014 | 0.58 |

The homogenized material takes the area averages of $c^2$, $b$ and $\alpha$
over the domain. The BrainWeb scripts also average the density. The averages
are $c^2=1.079$, $b=0.0141$, $\alpha=0.301$ (BrainWeb) and $c^2=1.383$,
$b=0.0247$, $\alpha=0.322$ (skullball).

The pulse scripts start from $u(x,0)=1.30e^{-72r^2}-0.52e^{-18r^2}$ and
$u_t(x,0)=0$, with $f=0$. Here $r$ is the distance from the pulse centre. The
sources scripts start from zero data and apply three sources. The script
draws their positions, frequencies and phases with the fixed seed 20260724.

The discretization is CG2 with timestep 0.01 and final time 4.8. The BrainWeb
mesh has 10,961 vertices and the skullball mesh has 1,089 vertices.

Each animation has three panels: the layered field, the homogenized field,
and the absolute value of their difference. The pressure colour scale is
linear near zero and logarithmic above 2.5% of its limit. The difference
colour scale is linear. The four scripts run under MPI ({doc}`data-and-mpi`).

<div class="doc-video-grid">
  <figure class="doc-video">
    <video autoplay controls loop muted playsinline preload="metadata"
           aria-label="A pulse in the layered and homogenized BrainWeb head models">
      <source src="../_static/gallery/caputo-wismer-brainweb-pulse.mp4" type="video/mp4">
      <a href="../_static/gallery/caputo-wismer-brainweb-pulse.mp4">Download the BrainWeb pulse animation.</a>
    </video>
    <figcaption>BrainWeb pulse: the layered field, the homogenized field, and their absolute difference.</figcaption>
  </figure>
  <figure class="doc-video">
    <video autoplay controls loop muted playsinline preload="metadata"
           aria-label="Three sources in the layered and homogenized BrainWeb head models">
      <source src="../_static/gallery/caputo-wismer-brainweb-sources.mp4" type="video/mp4">
      <a href="../_static/gallery/caputo-wismer-brainweb-sources.mp4">Download the BrainWeb sources animation.</a>
    </video>
    <figcaption>BrainWeb sources: the layered field, the homogenized field, and their absolute difference.</figcaption>
  </figure>
  <figure class="doc-video">
    <video autoplay controls loop muted playsinline preload="metadata"
           aria-label="A pulse in the layered and homogenized skullball models">
      <source src="../_static/gallery/caputo-wismer-skullball-pulse.mp4" type="video/mp4">
      <a href="../_static/gallery/caputo-wismer-skullball-pulse.mp4">Download the skullball pulse animation.</a>
    </video>
    <figcaption>Skullball pulse: the layered field, the homogenized field, and their absolute difference.</figcaption>
  </figure>
  <figure class="doc-video">
    <video autoplay controls loop muted playsinline preload="metadata"
           aria-label="Three sources in the layered and homogenized skullball models">
      <source src="../_static/gallery/caputo-wismer-skullball-sources.mp4" type="video/mp4">
      <a href="../_static/gallery/caputo-wismer-skullball-sources.mp4">Download the skullball sources animation.</a>
    </video>
    <figcaption>Skullball sources: the layered field, the homogenized field, and their absolute difference.</figcaption>
  </figure>
</div>

(sensor-array-vessel-imaging)=
### Sensor-array vessel imaging

`visual_brainweb_sensor_imaging.py` and `visual_circular_sensor_imaging.py`
reconstruct an initial pressure in the shape of a vessel. The data are the
pressure that 128 exterior sensors record.
{doc}`../examples/caputo-wismer-imaging` describes the forward model, the
sensor geometries and the reconstruction methods.

Each figure has six panels:

- Top left: the true initial pressure and the sensor positions.
- Top right: the recorded pressure of each sensor against time.
- Middle left: the iterative method with the true material map.
- Middle right: the iterative method with a homogenized material.
- Bottom left: lossless time reversal with the true material map.
- Bottom right: compensated time reversal with the true material map.

Each reconstruction panel shows the image inside the brain or tissue region,
divided by its largest absolute value there. The panel title gives two numbers
that the script computes from the unscaled image in that region. The first is
the relative error in the 2-norm. The second is the ratio of the reconstructed
peak to the true peak.

The iterative method runs with at most 300 iterations, tolerance `1e-5` and
regularization `1e-2`. In both figures it converged before the cap. The
figures come from runs on one MPI rank. {doc}`data-and-mpi`
compares the middle row with a run on two ranks.

```{figure} ../_static/gallery/caputo-wismer-brainweb-imaging-comparison.png
:alt: BrainWeb vessel source, sensor pressure, two iterative reconstructions, lossless time reversal, and compensated time reversal
:class: doc-figure
:target: ../_static/gallery/caputo-wismer-brainweb-imaging-comparison.png

BrainWeb anatomy with an elliptical sensor array: CG2, `num_modes=16`,
timestep 0.003, final time 3.0.
```

```{figure} ../_static/gallery/caputo-wismer-ball-imaging-comparison.png
:alt: Vessel source in a layered disc, sensor pressure, two iterative reconstructions, lossless time reversal, and compensated time reversal
:class: doc-figure
:target: ../_static/gallery/caputo-wismer-ball-imaging-comparison.png

Layered disc (bath, skull, tissue) with a circular sensor array of radius
0.90: CG2, `num_modes=12`, timestep 0.003, final time 2.4.
```

## Fractional space

(fractional-snowflake-gallery)=
### Fractional heat on a Koch snowflake

[visual_fractional_heat_snowflake.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_fractional_heat_snowflake.py)
solves a heat equation with three operators on one Koch snowflake:

$$
\partial_t u+\kappa\,\mathcal{A}u=0,
\qquad
\mathcal{A}\in\{-\Delta_D,\,(-\Delta_D)^{0.72},\,(-\Delta)_R^{0.72}\},
\qquad \kappa=0.32 .
$$

The classical and spectral operators take zero Dirichlet data. The Riesz
operator takes a zero exterior condition ({ref}`spectral-vs-riesz`). The
initial field is 1 on an inner plateau, 0.56 on an outer plateau, and 0
elsewhere.

The discretization is CG1 on a mesh of 1,229 vertices. The time integrator is
`RadauIIA(1)` of Irksome with timestep 0.02 and final time 0.90. The top row
shows $u$ as a graph and the bottom row shows $u$ as a heatmap.

The script sets `sinc_truncation_target=2e-3`, `compression_tolerance=2e-3`,
`target_quadrature_degree=2` and `leaf_size=12`. These options are looser than
the library defaults. A run to time 0.1 with the library defaults changed the
spectral field by at most 9.4e-5. It changed the Riesz field by at most
5.5e-3. That run took 612 s of processor time, and the run with the script
options took 240 s. Each option has a command-line flag.

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Classical, spectral fractional and Riesz heat flow on a Koch snowflake">
    <source src="../_static/gallery/fractional-heat-koch-snowflake.mp4" type="video/mp4">
    <a href="../_static/gallery/fractional-heat-koch-snowflake.mp4">Download the snowflake heat-flow animation.</a>
  </video>
  <figcaption>The temperature u for the classical, spectral and Riesz operators, as a graph (top) and as a heatmap (bottom), with s = 0.72.</figcaption>
</figure>

(fractional-maze-gallery)=
### Source and sink in a maze

[visual_fractional_maze.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_fractional_maze.py)
puts a source at the start of a maze of 7 by 5 cells and a sink at its goal.
It solves

$$
\mathcal{A}u=q_{\mathrm{start}}-q_{\mathrm{goal}},
\qquad
\mathcal{A}\in\{-\Delta_N,\,(-\Delta_N)^{0.58},\,L_{\Omega,0.58}\}.
$$

The source and the sink are Gaussians of width 0.24, and the forcing has zero
integral. All three operators have insulated walls, and the potentials have
zero mean. The regional operator ({ref}`regional-laplacian`) integrates its
kernel over the maze only, so points on either side of a wall interact through
their straight-line distance. The classical problem is based on
[Connolly, Burns, and Weiss][maze-paper] and the
[FiniteVolumeMethod.jl maze tutorial][finite-volume-maze].

The discretization is CG1 on a mesh of 1,685 vertices. The script sets
`sinc_truncation_target=2e-3` and `target_quadrature_degree=4`, looser than
the library defaults, and assembles the regional operator with
`assembly="dense"` (`hmatrix` under MPI).

```{figure} ../_static/gallery/fractional-maze.png
:alt: Gradient magnitude of the classical, spectral fractional, and regional potentials in one maze
:class: doc-figure
:target: ../_static/gallery/fractional-maze.png

The gradient magnitude $|\nabla u|$ of each steady field on each cell. The
colour scale of each panel is logarithmic and spans three decades below the
largest value in that panel. The blue circle is the source and the black star
is the sink.
```

The animation shows the transient problem

$$
\partial_t u+\mathcal{A}u=q_{\mathrm{start}}-q_{\mathrm{goal}},
\qquad u(x,0)=0 .
$$

The time integrator is backward Euler with 160 timesteps. The timesteps grow
geometrically from 0.05 and end at time 120. At that time, each field differs
from its steady field by at most 4.7% of the steady maximum. Each panel keeps
the colour scale of its steady field.

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Classical, spectral fractional and regional diffusion from zero towards the steady field in a maze">
    <source src="../_static/gallery/fractional-maze.mp4" type="video/mp4">
    <a href="../_static/gallery/fractional-maze.mp4">Download the fractional-maze animation.</a>
  </video>
  <figcaption>The gradient magnitude |∇u| of the transient classical, spectral and regional fields, with s = 0.58.</figcaption>
</figure>

The script then solves $\partial_t u+\mathcal{A}u=0$ on the same time grid. The
initial field is the source Gaussian, kept at the nodes of the start room and
scaled to unit mass. The room holds 97% of that mass, and the triangles at its
doorway hold the rest. The goal room is across a wall 0.52 thick from the start
room but 17 passages away along the route. The next room on the route is just
as far from the start room. The figure shows the mass in these two rooms,
integrated exactly over each square room. All three operators conserve the
total mass to about $10^{-13}$.

- **Classical:** mass reaches the goal room only along the route. At
  $t=0.05$ the room holds $1.5\times10^{-32}$, and at $t=120$ it is still
  below its share at equilibrium.
- **Spectral:** this operator is built from the eigenfunctions of the
  classical one, so mass still travels along the maze, but it arrives
  earlier: $3.9\times10^{-5}$ at $t=0.05$.
- **Regional:** the kernel reaches through the wall. The goal room holds
  $2.3\times10^{-3}$ at $t=0.05$ and peaks at 0.039 near $t=3$, about twice
  its share at equilibrium, before the mass spreads through the maze. In
  the next room on the route the mass peaks at 0.12, below the 0.16 of the
  spectral and the 0.22 of the classical operator.

```{figure} ../_static/gallery/fractional-maze-arrival.png
:alt: Mass over time in the goal room and in the next room on the route, for the classical, spectral and regional operators
:class: doc-figure
:target: ../_static/gallery/fractional-maze-arrival.png

The mass in the goal room and in the next room on the route after a unit mass
is released from the start room (left). The time axis is logarithmic and starts
at the first timestep. The dotted lines are each room's share of the mass at
equilibrium: its area divided by the area of the maze.
```

(periodic-gyroid-gallery)=
### Periodic fractional heat flow from a gyroid field

[visual_periodic_fractional_gyroid.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_periodic_fractional_gyroid.py)
solves

$$
\partial_t u+0.18\,(-\Delta_{\mathrm{per}})^s u=0
$$

on the periodic cube $(0,2\pi)^3$ for $s=0.42$ and $s=0.88$. Both runs start
from the same sum of three trigonometric fields, the largest of which is the
gyroid function. The operator is the 3D `PeriodicFractionalLaplacian`, under
which Fourier mode $k$ decays at rate $0.18|k|^{2s}$.

The discretization is Q1 on $24^3$ hexahedra. The time integrator is explicit
Euler with timestep 0.015 and final time 2.4. The animation has 36 frames. The
script runs on one MPI rank.

The top row shows the zero level set of $u$, coloured by height. The bottom
row shows $u$ on the midplane $z=\pi$, with one colour scale for both columns
and the zero contour in black. At the final time, $u$ lies in
$[-1.212, 1.272]$ for $s=0.42$ and in $[-0.826, 0.831]$ for $s=0.88$.

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Two periodic fractional heat flows from one gyroid field, with midplane slices">
    <source src="../_static/gallery/periodic-fractional-gyroid.mp4" type="video/mp4">
    <a href="../_static/gallery/periodic-fractional-gyroid.mp4">Download the periodic-gyroid animation.</a>
  </video>
  <figcaption>The zero level set of u (top) and u on the midplane z = π (bottom) for s = 0.42 and s = 0.88.</figcaption>
</figure>

(fractional-schrodinger-gallery)=
### Fractional Schrödinger equations on a hat tile

[visual_fractional_schrodinger_monotile.py](https://github.com/TSGut/yonderdrake/blob/main/demos/gallery/visual_fractional_schrodinger_monotile.py)
solves four Schrödinger equations on one [hat tile][monotile-paper], the
aperiodic monotile, with zero Dirichlet data:

- Classical: $i\partial_t\psi=(-\Delta_D)\psi$.
- Space fractional: $i\partial_t\psi=(-\Delta_D)^{0.72}\psi$.
- Time fractional: $iD_C^{0.92}\psi=(-\Delta_D)\psi$.
- Fully fractional: $iD_C^{0.92}\psi=(-\Delta_D)^{0.72}\psi$.

The fractional spatial operator is `SpectralFractionalLaplacian` with
`sinc_truncation_target=5e-3`, which is looser than the library default.
Yonderdrake rejects complex PETSc builds ({doc}`../support`), so the script
solves a real system for the real and imaginary parts of $\psi$.

The discretization is CG2 on a mesh of 906 vertices, with timestep 0.01 and
final time 0.80. The first two equations use `GaussLegendre(1)` of Irksome.
The last two use `TimeMemoryStepper` with `BirkSong(24)`. The header of the
animation gives the initial wave packet. Each panel plots the probability
density $|\psi|^2$.

For the fractional Schrödinger equation with zero and linear potentials, see
[Baqer and Boyadjiev (2016)](https://doi.org/10.1515/fca-2016-0053). For the
space-time fractional equation with time-independent potentials, see
[Baqer and Boyadjiev (2016)](https://doi.org/10.1090/conm/658/13121).

<figure class="doc-video">
  <video autoplay controls loop muted playsinline preload="metadata"
         aria-label="Four Schrödinger equations on one hat tile: classical, space fractional, time fractional and fully fractional">
    <source src="../_static/gallery/fractional-schrodinger-aperiodic-monotile.mp4" type="video/mp4">
    <a href="../_static/gallery/fractional-schrodinger-aperiodic-monotile.mp4">Download the monotile animation.</a>
  </video>
  <figcaption>The probability density |ψ|² for the four equations, with α = 0.92 and s = 0.72.</figcaption>
</figure>

[monotile-paper]: https://cs.uwaterloo.ca/~csk/hat/
[maze-paper]: https://doi.org/10.1109/ROBOT.1990.126315
[finite-volume-maze]: https://docs.sciml.ai/FiniteVolumeMethod/stable/tutorials/solving_mazes_with_laplaces_equation/
