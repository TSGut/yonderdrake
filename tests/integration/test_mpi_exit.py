"""Exit of an MPI run that leaves a freed PETSc object on one rank."""

# SUSPECTED-PETSC-BUG(garbage-cleanup): this file tests the workaround
# yonderdrake._firedrake.hold_petsc_world_communicator. Remove it with the
# function.

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys

import pytest

fd = pytest.importorskip("firedrake")

# Rank 0 destroys a solver and then frees its preconditioner. The other rank
# frees in the opposite order and keeps no object. Without the workaround,
# the run blocks when it exits.
_LEAVE_ONE_OBJECT = """
from petsc4py import PETSc

comm = PETSc.COMM_WORLD
solver = PETSc.KSP().create(comm=comm)
preconditioner = solver.getPC()
if comm.rank == 0:
    solver.destroy()
    del preconditioner
else:
    del preconditioner
    solver.destroy()
"""

_STEPPER = """
from yonderdrake import BirkSong, CaputoDerivative, TimeMemoryStepper

mesh = fd.UnitSquareMesh(4, 4)
space = fd.FunctionSpace(mesh, "CG", 1)
u, v = fd.Function(space), fd.TestFunction(space)
residual = (CaputoDerivative(u, 0.5) * v + fd.inner(fd.grad(u), fd.grad(v))) * fd.dx
stepper = TimeMemoryStepper(
    residual, BirkSong(num_modes=4), fd.Constant(0.0), fd.Constant(0.1), u
)
del stepper
"""

_SCRIPTS = {
    # The import of the package makes the workaround call.
    "firedrake-first": "import firedrake as fd\nimport yonderdrake\n",
    # PETSc is not loaded at the import, and the constructor makes the call.
    "yonderdrake-first": "import yonderdrake\nimport firedrake as fd\n" + _STEPPER,
}


@pytest.mark.slow
@pytest.mark.parametrize("order", sorted(_SCRIPTS))
def test_two_rank_run_exits_with_one_freed_object_on_one_rank(order: str) -> None:
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None or fd.COMM_WORLD.size > 1:
        pytest.skip("needs mpiexec and a serial pytest run")
    process = subprocess.Popen(
        [mpiexec, "-n", "2", sys.executable, "-c", _SCRIPTS[order] + _LEAVE_ONE_OBJECT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
    )
    try:
        output, _ = process.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        pytest.fail("the two-rank run did not exit")
    assert process.returncode == 0, output
