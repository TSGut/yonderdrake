# Solvers, field splits, and MPI

The stepper passes `solver_parameters` to Firedrake unchanged.

(matrix-free-solver-parameters)=
## Matrix-free parameters for spatial operators

A spatial operator has no assembled matrix. Firedrake's default assembled
Jacobian applies the operator once per degree of freedom, which is $N$
operator applications for each Jacobian. Set `"mat_type": "matfree"` and
choose a preconditioner that needs no assembled Jacobian.
`demos/fractional_space/spectral_fractional_diffusion.py` uses:

```{literalinclude} ../../../demos/fractional_space/spectral_fractional_diffusion.py
:language: python
:start-after: "[docs-begin solver]"
:end-before: "[docs-end solver]"
:dedent: 4
```

Pass these parameters to `TimeMemoryStepper`, `irksome.TimeStepper`, or
`firedrake.solve`. GMRES then applies the operator once per iteration.

`firedrake.MassInvPC` preconditions with the inverse mass matrix. It suits a
timestep in which the mass term dominates. For a steady fractional Poisson
problem, the GMRES iteration count grows as the mesh is refined.

% SUSPECTED-FIREDRAKE-BUG(action-bcs)

A steady solve with Dirichlet `bcs`, whose Jacobian contains only the
fractional operator, fails with Firedrake's assembled default because of a
suspected bug in Firedrake. The matrix-free parameters above solve that
problem.

## Auxiliary-ODE field splits

With `AuxiliaryODE`, PETSc sees the physical field as field 0 and the memory
modes as fields $1,\ldots,m$. `stepper.appctx["yonderdrake"]` gives these
indices and the field names. `demos/fractional_time/caputo_auxiliary_ode.py`
splits the physical field from the memory fields:

```{literalinclude} ../../../demos/fractional_time/caputo_auxiliary_ode.py
:language: python
:start-after: "[docs-begin solver]"
:end-before: "[docs-end solver]"
:dedent: 4
```

The script solves both blocks with LU, which fits its two-cell mesh. Replace
both LU solves with scalable preconditioners on a large mesh.

## Spectral shifts

Each application of `SpectralFractionalLaplacian` solves one shifted elliptic
problem for each sinc node. The default solver is LU. On a large mesh, pass
an iterative solver as `shift_solver_parameters`. In
`demos/fractional_space/spectral_unit_square.py`, replace the value of that
argument by:

```python
{
    "ksp_type": "cg",
    "ksp_rtol": 1.0e-9,
    "pc_type": "gamg",
}
```

## MPI execution

Every time method and every spatial operator runs under MPI, except the Riesz
`dense` backend, which is serial. Start a script with `mpiexec`:

```console
mpiexec -n 2 python demos/fractional_space/spectral_fractional_diffusion.py
```

{doc}`../gallery/data-and-mpi` covers the head-model gallery demos and their
data.

## Riesz under MPI

The `matfree` and `hmatrix` backends run under MPI. The `dense` backend is
serial. The mass solve defaults to CG with a Jacobi preconditioner, and
`mass_solver_parameters` replaces it.

`matfree` copies the source geometry of every MPI rank to every MPI rank, so
its memory on each MPI rank grows with the global mesh. `hmatrix` distributes
its rows by PETSc ownership and stores only the blocks of the rows it owns.
The regional operator uses the same backends; its `hmatrix` also keeps the
geometry of every cell on every MPI rank.

{ref}`memory-storage` tabulates the storage of each method and operator.
