"""Shared cleanup for Firedrake integration tests."""

from __future__ import annotations

import gc

import pytest


def _hold_petsc_world_communicator() -> None:
    """Keep PETSc's communicator of COMM_WORLD alive on every rank.

    SUSPECTED-PETSC-BUG(garbage-cleanup): workaround for an intermittent hang
    of MPI runs, most often at exit. PETSc frees its inner communicator of
    COMM_WORLD on a rank that holds no more PETSc objects. Another rank can
    still hold an object that Python freed after the parent of the object was
    destroyed. The next collective garbage cleanup then blocks, at the latest
    in PetscFinalize. One object that is never destroyed keeps the
    communicator on every rank, and the cleanup stays collective. Remove this
    function when the cleanup no longer depends on the state of one rank.
    """
    try:
        from petsc4py import PETSc
    except ImportError:
        return
    if PETSc.COMM_WORLD.size > 1:
        PETSc.Vec().create(comm=PETSc.COMM_WORLD).incRef()


# Runs when pytest loads this file, before any test creates a PETSc object.
_hold_petsc_world_communicator()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Destroy cyclic PETSc objects collectively before MPI finalization."""
    del session, exitstatus
    try:
        from petsc4py import PETSc
    except ImportError:
        return
    if PETSc.COMM_WORLD.size > 1:
        gc.collect()
        PETSc.garbage_cleanup(PETSc.COMM_WORLD)
