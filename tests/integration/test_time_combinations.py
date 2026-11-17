"""Check the supported-combinations table shown in the documentation.

``docs/source/time-combinations.csv`` is rendered on the "Choosing operators
and methods" page. Each cell says whether ``TimeMemoryStepper`` constructs a
stepper for that method and residual and takes one step. This module reads the
same file and checks every cell, so the table cannot drift from the library.
"""

from __future__ import annotations

import csv
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

fd = pytest.importorskip("firedrake")

from yonderdrake import (  # noqa: E402
    AlikhanovL21Sigma,
    AuxiliaryODE,
    BirkSong,
    CaputoDerivative,
    Cayley,
    Diethelm2008,
    Diethelm2022,
    ExponentialMemory,
    FastObliviousCQ,
    FullHistory,
    Jacobi,
    LubichCQ,
    RiemannLiouvilleDerivative,
    SineDiffusive,
    SumOfExponentials,
    TimeMemoryStepper,
    YuanAgrawal,
)

pytestmark = pytest.mark.verification

TABLE = (
    Path(__file__).resolve().parents[2] / "docs" / "source" / "time-combinations.csv"
)

# One instance of every method and representation, keyed by the name in the
# first column of the table.
METHODS: dict[str, Callable[[], Any]] = {
    "BirkSong": lambda: BirkSong(8),
    "Cayley": lambda: Cayley(8, t_final=1.0, min_step=0.1),
    "Jacobi": lambda: Jacobi(8, sigma=2.0, rho=2.0),
    "Diethelm2008": lambda: Diethelm2008(8),
    "SumOfExponentials": lambda: SumOfExponentials(
        target_error=1.0e-3, t_final=1.0, min_step=0.1
    ),
    "Diethelm2022": lambda: Diethelm2022(8),
    "YuanAgrawal": lambda: YuanAgrawal(8),
    "SineDiffusive": lambda: SineDiffusive(8),
    "FullHistory": lambda: FullHistory(),
    "LubichCQ": lambda: LubichCQ(),
    "AlikhanovL21Sigma": lambda: AlikhanovL21Sigma(),
    "FastObliviousCQ": lambda: FastObliviousCQ(),
}


def _scalar_space() -> Any:
    return fd.FunctionSpace(fd.UnitIntervalMesh(4), "CG", 1)


def _vector_space() -> Any:
    return fd.VectorFunctionSpace(fd.UnitSquareMesh(2, 2), "CG", 1)


def _discontinuous_space() -> Any:
    return fd.FunctionSpace(fd.UnitSquareMesh(2, 2), "DG", 1)


def _caputo(u: Any) -> Any:
    return CaputoDerivative(u, 0.6)


def _riemann_liouville(u: Any) -> Any:
    return RiemannLiouvilleDerivative(u, 0.6)


def _several_orders(u: Any) -> Any:
    return CaputoDerivative(u, 0.3) + CaputoDerivative(u, 0.7)


def _with_exponential_memory(u: Any) -> Any:
    return CaputoDerivative(u, 0.6) + ExponentialMemory(u, 1.5)


# Column header -> (function space, memory terms, use the AuxiliaryODE formulation).
COLUMNS: dict[str, tuple[Callable[[], Any], Callable[[Any], Any], bool]] = {
    "Caputo marker": (_scalar_space, _caputo, False),
    "Riemann-Liouville marker": (_scalar_space, _riemann_liouville, False),
    "Several orders in one residual": (_scalar_space, _several_orders, False),
    "Mixed with `ExponentialMemory`": (_scalar_space, _with_exponential_memory, False),
    "`AuxiliaryODE` formulation": (_scalar_space, _caputo, True),
    "Vector field": (_vector_space, _caputo, False),
    "Non-CG space": (_discontinuous_space, _caputo, False),
}


def _read_table() -> list[tuple[str, str, str]]:
    with TABLE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    header = rows[0]
    return [
        (row[0].strip("`"), column, cell)
        for row in rows[1:]
        for column, cell in zip(header[1:], row[1:], strict=True)
    ]


CELLS = _read_table()


def _takes_one_step(method: str, column: str) -> bool:
    """Return whether the combination constructs a stepper and takes one step.

    Only the exceptions the library raises for an unsupported combination
    count as "no". Any other exception fails the test.
    """
    make_space, memory_terms, auxiliary = COLUMNS[column]
    space = make_space()
    u = fd.Function(space)
    v = fd.TestFunction(space)
    t = fd.Constant(0.0)
    dt = fd.Constant(0.1)
    residual = (fd.inner(memory_terms(u), v) + fd.inner(u, v)) * fd.dx
    formulation = AuxiliaryODE() if auxiliary else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            stepper = TimeMemoryStepper(
                residual, METHODS[method](), t, dt, u, formulation=formulation
            )
        except (NotImplementedError, ValueError):
            return False
        stepper.advance()
    return True


def test_table_lists_every_method_and_column() -> None:
    with TABLE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    assert rows[0][1:] == list(COLUMNS)
    assert [row[0].strip("`") for row in rows[1:]] == list(METHODS)
    assert {cell for _, _, cell in CELLS} <= {"yes", "no"}


@pytest.mark.parametrize(
    ("method", "column", "cell"),
    CELLS,
    ids=[f"{method}-{column.replace('`', '')}" for method, column, _ in CELLS],
)
def test_table_cell_matches_the_library(method: str, column: str, cell: str) -> None:
    assert _takes_one_step(method, column) == (cell == "yes")
