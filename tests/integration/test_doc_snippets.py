"""Run every demo that the documentation shows with ``literalinclude``.

The guide pages take their code from files under ``demos/``. This module finds
each ``literalinclude`` of a demo in ``docs/source`` and runs that demo in
serial as a subprocess, so a page cannot show code that fails to run.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("firedrake")

pytestmark = pytest.mark.verification

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "source"
DEMOS = ROOT / "demos"
INCLUDE = re.compile(r"^```\{literalinclude\}\s+(\S+)\s*$", re.MULTILINE)

# Demos that take longer than five seconds on one core.
SLOW = {
    "fractional_time/caputo_auxiliary_ode.py",
    "fractional_space/spectral_fractional_diffusion.py",
    "fractional_space/spectral_irksome.py",
}
# Optional packages a demo imports beyond Firedrake.
REQUIRES = {"fractional_space/spectral_irksome.py": "irksome"}
# Launcher variables that must not leak from this process into the demo. The
# user's OMPI_ALLOW_* settings are not launcher state and stay.
MPI_PREFIXES = ("OMPI_", "PMIX_", "PRTE_", "PMI_", "HYDI_")
MPI_KEEP = "OMPI_ALLOW_"


def _referenced_demos() -> list[str]:
    found = set()
    for page in DOCS.rglob("*.md"):
        for target in INCLUDE.findall(page.read_text(encoding="utf-8")):
            path = (page.parent / target).resolve()
            if path.is_relative_to(DEMOS):
                found.add(path.relative_to(DEMOS).as_posix())
    return sorted(found)


DEMO_NAMES = _referenced_demos()


def test_the_documentation_includes_demos() -> None:
    assert "fractional_time/caputo_relaxation.py" in DEMO_NAMES
    for name in DEMO_NAMES:
        assert (DEMOS / name).is_file(), name


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name in SLOW else name
        for name in DEMO_NAMES
    ],
)
def test_included_demo_runs(name: str, tmp_path: Path) -> None:
    requirement = REQUIRES.get(name)
    if requirement is not None and importlib.util.find_spec(requirement) is None:
        pytest.skip(f"{requirement} is not installed")
    arguments = []
    if name == "fractional_time/checkpoint_restart.py":
        arguments = ["--checkpoint", str(tmp_path / "restart.h5")]
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(MPI_KEEP) or not key.startswith(MPI_PREFIXES)
    }
    environment["OMP_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, str(DEMOS / name), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
