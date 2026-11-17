<p align="center">
<img src="https://timon.gutleb.com/yonderdrake/_static/yonderdrake-logo.png"
     alt="Yonderdrake"
     width="560">
</p>

<h1 align="center">Yonderdrake</h1>

<p align="center">
  Fractional in time, space and other nonlocal operators for
  <a href="https://www.firedrakeproject.org/">Firedrake</a>
</p>

<p align="center">
  <a href="https://github.com/TSGut/yonderdrake/actions/workflows/ci.yml"><img src="https://github.com/TSGut/yonderdrake/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <a href="https://timon.gutleb.com/yonderdrake/"><img src="https://github.com/TSGut/yonderdrake/actions/workflows/docs.yml/badge.svg" alt="Documentation"></a>
  <a href="https://pypi.org/project/yonderdrake/"><img src="https://img.shields.io/pypi/v/yonderdrake.svg" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.21782150"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21782150.svg" alt="DOI"></a>
  <a href="https://github.com/TSGut/yonderdrake/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

> **Alpha software:** Yonderdrake has been broadly tested, but bugs and missing
> features may remain. Please [report them as issues](https://github.com/TSGut/yonderdrake/issues).

Yonderdrake adds fractional time derivatives, exponential memory, and
fractional Laplacians to [UFL](https://docs.fenicsproject.org/ufl/main/) forms
solved with [Firedrake](https://www.firedrakeproject.org/). One residual can
contain a memory operator and a fractional Laplacian.

The eventual goal is to gather all FEM-compatible methods for fractional differential
equations in one place, so that comparing or switching between them does not
mean rebuilding the problem each time.

## Features

The documentation lists the
[supported operators and methods](https://timon.gutleb.com/yonderdrake/#what-it-supports).

## Examples

The demo scripts are in this repository, not in the installed package. Clone
the repository to run them.

### Fractional time

Three sources in a BrainWeb anatomical head, with Caputo-Wismer-Kelvin damping
that depends on the material. The panels show the layered field, the
homogenized field, and their difference:

<p align="center">
  <img src="https://raw.githubusercontent.com/TSGut/yonderdrake/main/demos/demo-output/caputo-wismer-brainweb-sources-readme.gif"
       alt="Three sources in a BrainWeb anatomical head with fractional damping"
       width="900">
</p>

A vessel-shaped initial pressure in a BrainWeb head, reconstructed from the
pressure at 128 exterior sensors. The panels show the true source, the
reconstruction, and the recorded pressure:

<p align="center">
  <img src="https://raw.githubusercontent.com/TSGut/yonderdrake/main/demos/demo-output/caputo-wismer-brainweb-imaging-readme.png"
       alt="Vessel-shaped source, reconstructed pressure, and exterior sensor measurements in a BrainWeb head"
       width="900">
</p>

### Fractional space

Classical, spectral fractional, and Riesz heat flow on a Koch snowflake:

<p align="center">
  <img src="https://raw.githubusercontent.com/TSGut/yonderdrake/main/demos/demo-output/fractional-heat-koch-snowflake.gif"
       alt="Classical, spectral-fractional, and Riesz heat flow on a Koch snowflake"
       width="900">
</p>

See the [guides and examples](https://timon.gutleb.com/yonderdrake/#guides-and-examples)
for small problems and the
[demo gallery](https://timon.gutleb.com/yonderdrake/gallery/index.html) for the
larger applications.

## Installation

Create a [Firedrake environment](https://www.firedrakeproject.org/install.html),
then install into it:

```console
python -m pip install yonderdrake
```

Add the plotting dependencies to run the gallery demos or regenerate their
media:

```console
python -m pip install 'yonderdrake[visual]'
```

Firedrake supplies MPI and PETSc. See
[supported platforms](https://timon.gutleb.com/yonderdrake/support.html).

## Documentation

Start with the [quickstart](https://timon.gutleb.com/yonderdrake/quickstart.html),
then the [guides and examples](https://timon.gutleb.com/yonderdrake/#guides-and-examples).
The [mathematics and methods](https://timon.gutleb.com/yonderdrake/#mathematics-and-methods)
summarize the supported algorithms and the papers behind them. The
[API reference](https://timon.gutleb.com/yonderdrake/api-reference.html) gives
the signatures.

## Contributing

See
[CONTRIBUTING.md](https://github.com/TSGut/yonderdrake/blob/main/CONTRIBUTING.md)
for what a numerical change should include. LLM-assisted contributions are welcome in principle and are held to
the same standards as all others. The human author remains responsible for the
code they submit.

## Logo

The [logo page](https://timon.gutleb.com/yonderdrake/logo.html) describes the
logo.
