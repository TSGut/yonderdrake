"""Time the 3D Riesz operator on a small unit-cube mesh.

Run ``python benchmarks/riesz_3d_runtime.py`` for ``UnitCubeMesh(2, 2, 2)``.
The script prints the wall time of the first and second application of the
dense backend and of the matrix-free backend. The first dense application
includes the assembly.
"""

from __future__ import annotations

import argparse
import platform
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=2, help="cells per cube edge")
    parser.add_argument("--order", type=float, default=0.7, help="fractional order s")
    parser.add_argument(
        "--backends",
        default="dense,matfree",
        help="comma-separated list of dense, matfree and hmatrix",
    )
    args = parser.parse_args()

    import firedrake as fd

    from yonderdrake import RieszFractionalLaplacian

    mesh = fd.UnitCubeMesh(args.cells, args.cells, args.cells)
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y, z = fd.SpatialCoordinate(mesh)
    u = fd.Function(space).interpolate(x * (1 - x) * y * (1 - y) * z * (1 - z))
    bc = fd.DirichletBC(space, 0.0, "on_boundary")
    print(f"{platform.platform()}, {mesh.num_cells()} cells, s={args.order}")

    for backend in (name.strip() for name in args.backends.split(",")):
        operator = RieszFractionalLaplacian(u, args.order, bcs=bc, assembly=backend)
        for label in ("first", "second"):
            start = perf_counter()
            fd.assemble(operator)
            print(f"{backend:8s} {label:6s} apply {perf_counter() - start:9.3f} s")


if __name__ == "__main__":
    main()
