"""Yonderdrake public interface."""

import sys

from yonderdrake._firedrake import hold_petsc_world_communicator
from yonderdrake._version import __version__
from yonderdrake.periodic import PeriodicFractionalLaplacian
from yonderdrake.riesz import RegionalFractionalLaplacian, RieszFractionalLaplacian
from yonderdrake.spectral import SpectralFractionalLaplacian
from yonderdrake.time import (
    AlikhanovL21Sigma,
    AuxiliaryODE,
    BirkSong,
    CaputoDerivative,
    CaputoFabrizioOperator,
    Cayley,
    Diethelm2008,
    Diethelm2022,
    ExponentialMemory,
    ExponentialMemoryCompatibilityWarning,
    FastObliviousCQ,
    FullHistory,
    Jacobi,
    LubichCQ,
    ModeCountAdvisoryWarning,
    Oscillator,
    Recurrence,
    RiemannLiouvilleDerivative,
    SineDiffusive,
    StartingCorrectionAdvisoryWarning,
    SumOfExponentials,
    TimeMemoryStepper,
    YuanAgrawal,
)

# SUSPECTED-PETSC-BUG(garbage-cleanup): the package imports without Firedrake
# and must not start PETSc itself, so the call is made only when PETSc is
# already loaded. The constructors of the package cover the other import order.
if "petsc4py.PETSc" in sys.modules:
    hold_petsc_world_communicator()

__all__ = [
    "AlikhanovL21Sigma",
    "AuxiliaryODE",
    "BirkSong",
    "CaputoDerivative",
    "CaputoFabrizioOperator",
    "Cayley",
    "Diethelm2008",
    "Diethelm2022",
    "ExponentialMemory",
    "ExponentialMemoryCompatibilityWarning",
    "FastObliviousCQ",
    "FullHistory",
    "Jacobi",
    "LubichCQ",
    "ModeCountAdvisoryWarning",
    "Oscillator",
    "PeriodicFractionalLaplacian",
    "Recurrence",
    "RegionalFractionalLaplacian",
    "RiemannLiouvilleDerivative",
    "RieszFractionalLaplacian",
    "SineDiffusive",
    "SpectralFractionalLaplacian",
    "StartingCorrectionAdvisoryWarning",
    "SumOfExponentials",
    "TimeMemoryStepper",
    "YuanAgrawal",
    "__version__",
]
