# Solvers, field splits, and MPI

All solver dictionaries pass straight through to Firedrake. The external
spatial operators supply matrix-free Jacobian actions, and an assembled
`aij` Jacobian would instead probe an operator once per degree of freedom:

```python
solver_parameters = {
    "snes_type": "ksponly",
    "mat_type": "matfree",
    "ksp_type": "gmres",
    "pc_type": "python",
    "pc_python_type": "firedrake.MassInvPC",
}
```

## Auxiliary-ODE field splits

With `AuxiliaryODE`, `stepper.appctx["yonderdrake"]` gives the physical field
index, the mode indices, and stable names. Group field zero separately from
fields $1..m$, as in
[caputo_auxiliary_ode.py](https://github.com/TSGut/yonderdrake/blob/main/demos/fractional_time/caputo_auxiliary_ode.py).
Production runs should replace that demo's small-problem LU blocks with
scalable preconditioners.

## Spectral shifts

A reasonable starting point for the shifted solves:

```python
shift_solver_parameters = {
    "ksp_type": "cg",
    "ksp_rtol": 1.0e-9,
    "pc_type": "gamg",
}
```

## MPI execution

All time and space operator families support MPI execution. Reference
backends explicitly marked as serial are the exceptions. The head-model
gallery demos and their data are covered in {doc}`../gallery/data-and-mpi`.

## Riesz under MPI

Both `matfree` and `hmatrix` support MPI. The dense reference backend is
serial. The mass solve is configurable and defaults to CG/Jacobi.

`matfree` replicates every rank's source geometry on every rank. `hmatrix`
owns rows by PETSc ownership and, during the build, broadcasts only the
column view of each rank's degrees of freedom (coordinate, support cells and
bounding box, about 1 kB per degree of freedom); the row-side target
quadrature stays on its owner. Applies then exchange one compressed
request/response per rank pair.

Storage for each method and operator is tabulated in {ref}`memory-storage`.
