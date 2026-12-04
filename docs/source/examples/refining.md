# Refinement workflow

Vary one control at a time and follow the sequence for the operator in use.

| Operator | Refinement sequence | Compare against |
| --- | --- | --- |
| Full history | Reduce $\Delta t$ | Exact solution or the preceding timestep |
| Diffusive memory | Increase the mode count → grade the time levels if the solution has an initial singularity → reduce $\Delta t$ → compare the linear and quadratic interpolants | Analytic or high-accuracy reference |
| Sum of exponentials | Lower `target_error` → reduce $\Delta t$ and rebuild with the new `min_step` | Analytic or full-history reference |
| Sine diffusive memory | Increase the mode count → reduce $\Delta t$ → extend the comparison interval | Full history on the same time grid |
| Exponential memory | Reduce $\Delta t$ | The preceding timestep |
| Spectral fractional Laplacian | Tighten `sinc_truncation_target` → refine the mesh | Generalized eigenvalues |
| Riesz or regional, dense or matrix-free | Increase `target_quadrature_degree` → refine the mesh | Over-resolved direct energy |
| Riesz or regional, H-matrix | Increase `target_quadrature_degree` → lower `compression_tolerance` → refine the mesh | Over-resolved direct energy |
| Periodic Fourier fractional Laplacian | Increase the uniform grid resolution | Resolved Fourier modes |

For a time-dependent PDE, refine the time controls and the space controls
separately. Keep iterative solver tolerances below the measured
discretization error. {doc}`benchmarks` gives numerical examples.
{ref}`recurrence-convergence-orders` gives the convergence orders of the
default recurrence in $\Delta t$.

(refining-the-quickstart)=
## Refining the quickstart

The first quickstart example, `demos/fractional_time/caputo_relaxation.py`,
has two controls: the mode count and the timestep. To refine both, make two
changes in the script:

- Replace `Constant(0.01)` by `Constant(0.001)` in the line that defines `dt`.
- Replace `BirkSong(num_modes=48)` by `BirkSong(num_modes=256)`.

The refined script prints `u(1.00) = 0.41337`. The original script prints
`0.41377`, and the exact value is $E_{0.6}(-1)=0.41333$.

```{figure} ../_static/visuals/quickstart-relaxation-refinement.png
:alt: Time-fractional relaxation and logarithmically scaled absolute error with 48 modes at timestep 0.01 and 256 modes at timestep 0.001
:class: doc-figure

The original calculation uses 48 modes and $\Delta t=0.01$. The refined
calculation uses 256 modes and $\Delta t=0.001$. Refining both controls
reduces the error over the whole interval.
```
