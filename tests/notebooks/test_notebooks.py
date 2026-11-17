"""Run the code cells of every notebook under ``notebooks/``.

The repository stores the notebooks without outputs, so no other test runs
their code. This module runs each notebook in serial as a subprocess. The
subprocess executes the code cells in order in one namespace, as a kernel
does. It does not support IPython magics.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("firedrake")
pytest.importorskip("matplotlib")
pytest.importorskip("mpmath")

pytestmark = [pytest.mark.verification, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
# Runs the notebook named by argv[1]. A traceback names the failing cell by
# its index in the notebook.
RUNNER = """
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    cells = json.load(stream)["cells"]
namespace = {"__name__": "__main__"}
for index, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        source = "".join(cell["source"])
        exec(compile(source, f"{sys.argv[1]}, cell {index}", "exec"), namespace)
"""
# Launcher variables that must not leak from this process into the notebook.
# The user's OMPI_ALLOW_* settings are not launcher state and stay.
MPI_PREFIXES = ("OMPI_", "PMIX_", "PRTE_", "PMI_", "HYDI_")
MPI_KEEP = "OMPI_ALLOW_"


def test_the_repository_has_notebooks() -> None:
    assert NOTEBOOKS


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_runs(notebook: Path, tmp_path: Path) -> None:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(MPI_KEEP) or not key.startswith(MPI_PREFIXES)
    }
    environment["OMP_NUM_THREADS"] = "1"
    environment["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        [sys.executable, "-c", RUNNER, str(notebook)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
