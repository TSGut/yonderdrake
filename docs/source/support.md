# Supported platforms and dependencies

Yonderdrake is tested with:

- Python 3.10 and 3.13 in the lint, unit-test, and package-build CI jobs
- the Firedrake 2026.4 release series
- PETSc built with real scalars in 64-bit floating-point arithmetic
  (`float64`)
- Ubuntu Linux in CI and ARM macOS in local runs.

Firedrake supplies PETSc and MPI. Install Yonderdrake inside a working
Firedrake environment ({doc}`installation`).

[Irksome](https://www.firedrakeproject.org/Irksome/index.html) is optional.
The local runs use Irksome 2026.0.0.

Intel macOS and native Windows are untested. On Windows, use WSL.

Every operator and stepper raises `NotImplementedError` on any other PETSc
scalar build. For a complex-valued problem, use coupled real fields, as in the
{ref}`Schrödinger demo <fractional-schrodinger-gallery>`.

## Reporting bugs

Report bugs on the
[issue tracker](https://github.com/TSGut/yonderdrake/issues). Include the
Firedrake version, the Yonderdrake version, and a script that reproduces the
problem.
