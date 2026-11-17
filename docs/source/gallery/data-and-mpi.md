# Head-model data and parallel runs

The head demos and the dragon demo run under MPI. Three scripts need the
BrainWeb phantom data described below: `visual_brainweb_wismer_pulse.py`,
`visual_brainweb_wismer_sources.py`, and `visual_brainweb_sensor_imaging.py`.
Every script needs the `visual` extra ({doc}`../installation`).

## Running distributed

```console
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_time_derivative_dragon_wave.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_brainweb_wismer_pulse.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_brainweb_wismer_sources.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_skullball_wismer_pulse.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_skullball_wismer_sources.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_brainweb_sensor_imaging.py
mpiexec -n 4 python demos/gallery/caputo_wismer/visual_circular_sensor_imaging.py
```

The dragon, skullball and circular-array scripts need no external data.

`make mpi-2-gallery` runs the seven scripts on two MPI ranks with a coarser
mesh and a shorter time interval. Each of those runs took between 7 s and
20 s. For the five wave scripts, the fields differ from a run on one rank by
less than `1e-8` of the largest plotted value. On four ranks, the same runs
took between 10 s and 25 s, and the fields agree with one rank to the same
tolerance.

## Imaging results and the number of ranks

The forward and adjoint wave solves of the imaging scripts use the distributed
mesh. The iterative method uses L-BFGS-B of SciPy on one rank and BLMVM of
PETSc TAO on several ranks ({doc}`../examples/caputo-wismer-imaging`). The two
optimizers stop at different iterates, so the images of the iterative method
change with the number of ranks.

The table gives one run of `visual_circular_sensor_imaging.py` with its
default arguments on one rank and on two ranks. The error and the peak ratio
are the two numbers in the panel titles ({ref}`sensor-array-vessel-imaging`).

| Quantity | One rank | Two ranks |
| --- | --- | --- |
| Run time | 1 min 47 s | 9 min 53 s |
| Iterations, true material map | 31 | 100 |
| Final objective, true material map | 2.2e-4 | 2.4e-6 |
| Error and peak ratio, true material map | 0.94, 0.18 | 0.89, 0.33 |
| Iterations, homogenized material | 19 | 100 |
| Error and peak ratio, homogenized material | 0.99, 0.03 | 0.97, 0.08 |

The sensor data of the two runs agree to `4.2e-6` of their largest value. The
two time-reversal images agree to `5.0e-5`.

## BrainWeb data

The scripts download the BrainWeb data into `demos/demo-output/.brainweb/`
and validate its checksum. For manual setup, place the normal model's
gzipped raw-byte file at

```
demos/demo-output/.brainweb/phantom_1.0mm_normal_crisp.rawb.gz
```

## References

- D. L. Collins, A. P. Zijdenbos, V. Kollokian, J. G. Sled, N. J. Kabani,
  C. J. Holmes, and A. C. Evans, *Design and construction of a realistic
  digital brain phantom*, IEEE Transactions on Medical Imaging **17**(3)
  (1998), 463-468,
  [doi:10.1109/42.712135](https://doi.org/10.1109/42.712135).
- [BrainWeb: Simulated Brain Database, normal anatomical
  model](https://brainweb.bic.mni.mcgill.ca/anatomic_normal.html).
