# Notebooks

Two Jupyter notebooks build complete problems on a graded 2D mesh one step at
a time, with plots along the way.

| Notebook | What it builds |
| --- | --- |
| [01-time-fractional-diffusion.ipynb](https://github.com/TSGut/yonderdrake/blob/main/notebooks/01-time-fractional-diffusion.ipynb) | Graded mesh, a Mittag-Leffler warm-up, the 2D Caputo problem, a manufactured solution, separating mode and timestep error, and graded timesteps |
| [02-spectral-fractional-laplacian.ipynb](https://github.com/TSGut/yonderdrake/blob/main/notebooks/02-spectral-fractional-laplacian.ipynb) | The spectral operator on a known eigenfunction, the sinc quadrature control and its discretization floor, solving $(-\Delta_D)^s u=1$, the gain from mesh grading, and coupling to a Caputo derivative |

Run them in an activated Firedrake environment with `jupyter` installed. They
also need `matplotlib` and `mpmath`. The repository stores them without
outputs, so each run produces its own figures. `make notebooks` runs the code
cells of both notebooks without Jupyter. The CI runs that target.

A Jupyter kernel is a single process, so the notebooks run in serial. For a
larger problem, run a script under MPI ({doc}`examples/solvers-and-mpi`). MPI
from Jupyter through `ipyparallel` is untested.
