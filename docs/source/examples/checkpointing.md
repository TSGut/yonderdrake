# Checkpoint and restart

`demos/fractional_time/checkpoint_restart.py` saves a stepper to a Firedrake
`CheckpointFile`, reloads it, and continues. Firedrake stores the mesh under
its name, so the script names the mesh when it builds it:
`UnitIntervalMesh(4, name="restart_mesh")`.

Save after a completed step, when `t` holds the new time. Between
`advance()` and `t.assign(t + dt)`, the save methods raise `RuntimeError`:

```{literalinclude} ../../../demos/fractional_time/checkpoint_restart.py
:language: python
:start-after: "[docs-begin save]"
:end-before: "[docs-end save]"
:dedent: 4
```

To restart, load the mesh, build the same residual and stepper on it, and
restore the state:

```{literalinclude} ../../../demos/fractional_time/checkpoint_restart.py
:language: python
:start-after: "[docs-begin restore]"
:end-before: "[docs-end restore]"
:dedent: 4
```

The following rules apply:

- Call both methods on all MPI ranks, with a file opened on the mesh
  communicator.
- The file stores the physical field, the memory, `t`, `dt`, and the stepper
  configuration.
- `load_checkpoint` raises an error for an incompatible or incomplete
  checkpoint and leaves the stepper unchanged.
- To store several states in one file, pass a different `name` to each
  `save_checkpoint` call.

`stepper.checkpoint_state()` returns the same state as a dictionary, and
`stepper.restore_checkpoint(state)` restores it. Use this pair to keep the
state in memory.

{ref}`stepper-objects` lists the conditions under which each of the four
methods raises.
