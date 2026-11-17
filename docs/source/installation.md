# Installation

Install and activate a working Firedrake environment by following the
[Firedrake installation instructions](https://www.firedrakeproject.org/install.html).
Then install Yonderdrake into that environment:

```console
python -m pip install yonderdrake
```

To generate gallery media, install the plotting dependencies as well:

```console
python -m pip install 'yonderdrake[visual]'
```

Firedrake supplies MPI and PETSc and must be installed separately. See
{doc}`support` for tested versions and platforms, then {doc}`quickstart` to
run something.

Confirm that the active interpreter sees Yonderdrake:

```console
python -c "import yonderdrake"
```

The demo scripts are in the repository, not in the installed package. Clone
the repository to run them:

```console
git clone https://github.com/TSGut/yonderdrake.git
cd yonderdrake
python demos/fractional_time/caputo_relaxation.py
```

The script prints a value near `u(1.00) = 0.41377` and solver statistics with
`'failures': 0`. If Python cannot import Firedrake or Yonderdrake, check that
installation and execution use the same activated environment.
