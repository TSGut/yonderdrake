"""Firedrake registrations for the zero-exterior Riesz operator."""

from __future__ import annotations

from typing import Any

import numpy as np
from firedrake import Cofunction, assemble_method
from petsc4py import PETSc

from yonderdrake._external import LinearExternalOperator
from yonderdrake.riesz.dense import (
    DenseRieszBackend,
    RieszMeshData,
    local_polynomial_basis,
)
from yonderdrake.riesz.distributed_hmatrix import (
    DistributedHierarchicalRieszBackend,
    distribute_dofs,
    validate_geometry,
)
from yonderdrake.riesz.geometry import TetrahedronGeometry, TriangleGeometry
from yonderdrake.riesz.hmatrix import HierarchicalRieszBackend
from yonderdrake.riesz.matfree import MatrixFreeRieszBackend
from yonderdrake.riesz.outer_quadrature import (
    FacetFittedQuadrature,
    SimplexQuadrature,
    edge_triangle_quadrature,
    face_tetrahedron_quadrature,
    tetrahedron_quadrature,
    triangle_quadrature,
)
from yonderdrake.riesz.source_evaluation import SourceEvaluation
from yonderdrake.riesz.triangle_action import SimplexPiece


class RieszApplyManager:
    """Bridge Riesz Galerkin backends to primal Firedrake fields."""

    def __init__(
        self,
        space: Any,
        order: float,
        source_evaluation: SourceEvaluation,
        source_quadrature_degree: int,
        target_quadrature_degree: int,
        target_quadrature_rule: str,
        assembly: str,
        compression_tolerance: float,
        admissibility: float,
        leaf_size: int,
        bcs: tuple[Any, ...],
        mass_solver_parameters: dict[str, Any],
        realization: str = "zero_exterior",
    ) -> None:
        import firedrake as fd

        self._fd = fd
        self.space = space
        self.bcs = bcs
        self.realization = realization
        self._row_sums: np.ndarray | None = None
        regional = realization == "regional"
        # Without a zero trace, the zero-exterior target integrand jumps at
        # the boundary; the regional one only has the kink exponent there.
        zero_trace = bool(bcs) or regional
        self._hmatrix_settings = {
            "compression_tolerance": compression_tolerance,
            "admissibility": admissibility,
            "leaf_size": leaf_size,
        }
        mesh = space.mesh()
        dimension = int(mesh.geometric_dimension)
        self._comm = mesh.comm
        self._source = fd.Function(space, name="riesz_source")
        degree = int(space.ufl_element().degree())
        vertex_space = fd.FunctionSpace(mesh, "CG", 1)
        vertex_local_cells = np.asarray(
            vertex_space.cell_node_map().values,
            dtype=np.int64,
        )
        vertex_global_cells = np.asarray(vertex_space.dof_dset.lgmap.indices)[
            vertex_local_cells
        ]
        vertex_values = mesh.coordinates.dat.data_ro_with_halos
        dof_coordinate_space = fd.VectorFunctionSpace(mesh, "CG", degree)
        dof_coordinates = fd.Function(dof_coordinate_space).interpolate(
            fd.SpatialCoordinate(mesh)
        )
        field_local_cells = np.asarray(
            space.cell_node_map().values,
            dtype=np.int64,
        )
        field_global_cells = np.asarray(space.dof_dset.lgmap.indices)[field_local_cells]
        dof_coordinate_values = dof_coordinates.dat.data_ro_with_halos
        owned_cells = int(mesh.cell_set.size)
        vertex_local_cells = vertex_local_cells[:owned_cells]
        vertex_global_cells = vertex_global_cells[:owned_cells]
        field_local_cells = field_local_cells[:owned_cells]
        field_global_cells = field_global_cells[:owned_cells]
        # Firedrake numbers simplex facets by the vertex they omit, which is
        # the sector convention of the target rules. Exterior facets come
        # from the mesh so partition boundaries are not mistaken for them.
        exterior_facets: list[list[int]] = [[] for _ in range(owned_cells)]
        exterior = mesh.exterior_facets
        # Both arrays include halo facets; only facets of owned cells count.
        for cell, local_facet in zip(
            np.asarray(exterior.facet_cell).ravel(),
            np.asarray(exterior.local_facet_dat.data_ro_with_halos).ravel(),
            strict=True,
        ):
            if int(cell) < owned_cells:
                exterior_facets[int(cell)].append(int(local_facet))
        local_records = [
            (
                tuple(int(index) for index in vertex_global_cell),
                np.asarray(vertex_values[vertex_local_cell]).copy(),
                tuple(int(index) for index in field_global_cell),
                np.asarray(dof_coordinate_values[field_local_cell]).copy(),
                tuple(sorted(cell_exterior_facets)),
            )
            for (
                vertex_local_cell,
                vertex_global_cell,
                field_local_cell,
                field_global_cell,
                cell_exterior_facets,
            ) in zip(
                vertex_local_cells,
                vertex_global_cells,
                field_local_cells,
                field_global_cells,
                exterior_facets,
                strict=True,
            )
        ]
        quadrature: SimplexQuadrature
        if dimension == 2:
            quadrature = (
                FacetFittedQuadrature.build(
                    lambda facets: edge_triangle_quadrature(
                        target_quadrature_degree,
                        order,
                        zero_trace=zero_trace,
                        exterior_facets=facets,
                    )
                )
                if target_quadrature_rule == "boundary"
                else triangle_quadrature(target_quadrature_degree)
            )
            geometry_type = TriangleGeometry
        else:
            quadrature = (
                FacetFittedQuadrature.build(
                    lambda facets: face_tetrahedron_quadrature(
                        target_quadrature_degree,
                        order,
                        zero_trace=zero_trace,
                        exterior_facets=facets,
                    )
                )
                if target_quadrature_rule == "boundary"
                else tetrahedron_quadrature(target_quadrature_degree)
            )
            geometry_type = TetrahedronGeometry
        self._distributed_hmatrix = assembly == "hmatrix" and mesh.comm.size > 1
        if self._distributed_hmatrix:
            validate_geometry(
                mesh.comm,
                [record[1] for record in local_records],
            )
            with self._source.dat.vec_ro as vector:
                local_range = vector.getOwnershipRange()
            ownership_ranges = tuple(mesh.comm.allgather(local_range))
            contributions = []
            for (
                _geometry_cell,
                cell_vertices,
                field_cell,
                cell_dof_coordinates,
                cell_exterior_facets,
            ) in local_records:
                geometry = geometry_type.from_vertices(cell_vertices)
                basis = local_polynomial_basis(
                    cell_dof_coordinates,
                    degree,
                )
                for index, coordinate, polynomial in zip(
                    field_cell,
                    cell_dof_coordinates,
                    basis,
                    strict=True,
                ):
                    contributions.append(
                        (
                            int(index),
                            np.asarray(coordinate).copy(),
                            SimplexPiece(geometry, polynomial),
                            cell_exterior_facets,
                        )
                    )
            local_dofs = distribute_dofs(
                mesh.comm,
                ownership_ranges,
                contributions,
                quadrature,
            )
            regional_geometries = (
                tuple(
                    geometry_type.from_vertices(cell_vertices)
                    for rank_vertices in mesh.comm.allgather(
                        [record[1] for record in local_records]
                    )
                    for cell_vertices in rank_vertices
                )
                if regional
                else None
            )
            self.backend = DistributedHierarchicalRieszBackend(
                mesh.comm,
                local_dofs,
                order,
                quadrature,
                source_evaluation=source_evaluation,
                source_quadrature_degree=source_quadrature_degree,
                compression_tolerance=compression_tolerance,
                admissibility=admissibility,
                leaf_size=leaf_size,
                regional_geometries=regional_geometries,
            )
        else:
            records_by_rank = mesh.comm.allgather(local_records)
            records = [
                record for rank_records in records_by_rank for record in rank_records
            ]
            global_vertices = np.zeros(
                (vertex_space.dim(), dimension),
                dtype=np.float64,
            )
            global_dof_coordinates = np.zeros(
                (space.dim(), dimension),
                dtype=np.float64,
            )
            geometry_cells = []
            field_cells = []
            cell_exterior_facets = []
            for (
                geometry_cell,
                cell_vertices,
                field_cell,
                cell_dof_coordinates,
                record_exterior_facets,
            ) in records:
                geometry_cells.append(geometry_cell)
                field_cells.append(field_cell)
                cell_exterior_facets.append(record_exterior_facets)
                global_vertices[np.asarray(geometry_cell, dtype=np.int64)] = (
                    cell_vertices
                )
                global_dof_coordinates[np.asarray(field_cell, dtype=np.int64)] = (
                    cell_dof_coordinates
                )
            mesh_data = RieszMeshData.build(
                global_vertices,
                geometry_cells,
                dof_coordinates=global_dof_coordinates,
                cell_dofs=field_cells,
                degree=degree,
                exterior_facets=cell_exterior_facets,
            )
            target_start = sum(
                len(records_by_rank[rank]) for rank in range(mesh.comm.rank)
            )
            self._target_cells = range(
                target_start,
                target_start + len(local_records),
            )
            if assembly == "dense":
                self.backend = DenseRieszBackend(
                    mesh_data,
                    order,
                    quadrature,
                    source_evaluation=source_evaluation,
                    source_quadrature_degree=source_quadrature_degree,
                    admissibility=admissibility,
                    regional=regional,
                )
            elif assembly == "matfree":
                self.backend = MatrixFreeRieszBackend(
                    mesh_data,
                    order,
                    quadrature,
                    source_evaluation=source_evaluation,
                    source_quadrature_degree=source_quadrature_degree,
                    admissibility=admissibility,
                    regional=regional,
                )
            else:
                self.backend = HierarchicalRieszBackend(
                    mesh_data,
                    order,
                    quadrature,
                    source_evaluation=source_evaluation,
                    source_quadrature_degree=source_quadrature_degree,
                    compression_tolerance=compression_tolerance,
                    admissibility=admissibility,
                    leaf_size=leaf_size,
                    regional=regional,
                )
        trial = fd.TrialFunction(space)
        test = fd.TestFunction(space)
        mass = fd.assemble(fd.inner(trial, test) * fd.dx, bcs=bcs)
        self._mass_solver = fd.LinearSolver(
            mass,
            solver_parameters=mass_solver_parameters,
        )
        self.mass_solver_parameters = dict(mass_solver_parameters)
        self.riesz_solve_count = 0

    def _zero_boundary(self, field: Any) -> None:
        for bc in self.bcs:
            bc.zero(field)

    def _gather_coefficients(self, field: Any) -> np.ndarray:
        """Replicate a distributed field's coefficients on every rank."""
        with field.dat.vec_ro as vector:
            start, end = vector.getOwnershipRange()
            local_values = np.asarray(vector.array_r).copy()
        coefficient_parts = self._comm.allgather((start, end, local_values))
        coefficients = np.empty(self.space.dim(), dtype=np.float64)
        for part_start, part_end, part_values in coefficient_parts:
            coefficients[part_start:part_end] = part_values
        return coefficients

    def _owned_cofunction(self, values: np.ndarray) -> Any:
        """Store the owned slice of replicated values as a zeroed covector."""
        result = self._fd.Cofunction(self.space.dual())
        with result.dat.vec as vector:
            start, end = vector.getOwnershipRange()
            indices = np.arange(start, end, dtype=PETSc.IntType)
            vector.setValues(
                indices,
                values[start:end],
                addv=PETSc.InsertMode.INSERT_VALUES,
            )
            vector.assemble()
        self._zero_boundary(result)
        return result

    def weak_apply(self, operand: Any) -> Any:
        fd = self._fd
        try:
            self._source.assign(operand)
        except NotImplementedError:
            self._source.interpolate(operand)
        self._zero_boundary(self._source)
        if self._distributed_hmatrix:
            with self._source.dat.vec_ro as vector:
                local_values = np.asarray(vector.array_r).copy()
            values = (
                self._regional_values(local_values)
                if self.realization == "regional"
                else self.backend.apply_local(local_values)
            )
            result = fd.Cofunction(self.space.dual())
            with result.dat.vec as vector:
                vector.array[:] = values
                vector.assemble()
            self._zero_boundary(result)
            return result
        coefficients = self._gather_coefficients(self._source)
        if self.realization == "regional":
            return self._owned_cofunction(self._regional_values(coefficients))
        return self._owned_cofunction(self._galerkin_values(coefficients))

    def _galerkin_values(
        self,
        coefficients: np.ndarray,
        *,
        transpose: bool = False,
    ) -> np.ndarray:
        """Apply the target-quadrature Galerkin matrix or its transpose."""
        if self._comm.size == 1 or isinstance(self.backend, DenseRieszBackend):
            if transpose:
                return np.asarray(self.backend.apply_transpose(coefficients))
            return np.asarray(self.backend.apply(coefficients))
        if transpose:
            local_values = self.backend.apply_transpose_owned(
                coefficients,
                self._target_cells,
            )
        else:
            local_values = self.backend.apply_owned(coefficients, self._target_cells)
        values = np.empty_like(local_values)
        self._comm.Allreduce(local_values, values)
        return np.asarray(values)

    def _regional_values(self, coefficients: np.ndarray) -> np.ndarray:
        """Apply ``C = S - diag(S 1)``, ``S`` the symmetric part of ``A``.

        The energy matrix of the regional Neumann form is symmetric and
        annihilates constants from both sides. The target quadrature of the
        Galerkin matrix ``A`` keeps ``A 1 = 0`` to rounding but perturbs its
        symmetry and its column sums, and with them the conservation of the
        mean. ``C`` restores both at the size of the quadrature error.
        """
        if self._row_sums is None:
            self._row_sums = 0.5 * sum(self._galerkin_pair(np.ones_like(coefficients)))
        forward, transpose = self._galerkin_pair(coefficients)
        return 0.5 * (forward + transpose) - self._row_sums * coefficients

    def _galerkin_pair(self, coefficients: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return ``A u`` and ``A^T u``, from one kernel sweep if matrix-free.

        On distributed H-matrices both act on and return the owned segment.
        """
        if self._distributed_hmatrix:
            return (
                np.asarray(self.backend.apply_local(coefficients)),
                np.asarray(self.backend.apply_transpose_local(coefficients)),
            )
        if not isinstance(self.backend, MatrixFreeRieszBackend):
            return (
                self._galerkin_values(coefficients),
                self._galerkin_values(coefficients, transpose=True),
            )
        if self._comm.size == 1:
            return self.backend.apply_pair(coefficients)
        local = np.concatenate(
            self.backend.apply_pair_owned(coefficients, self._target_cells)
        )
        total = np.empty_like(local)
        self._comm.Allreduce(local, total)
        return total[: coefficients.size], total[coefficients.size :]

    def apply(self, operand: Any) -> Any:
        weak = self.weak_apply(operand)
        result = self._fd.Function(self.space, name="riesz_fractional_action")
        self._mass_solver.solve(result, weak)
        self._zero_boundary(result)
        self.riesz_solve_count += 1
        return result

    def apply_adjoint(self, covector: Any) -> Any:
        """Apply the transpose of ``apply``.

        ``apply`` is ``P M^-1 P R P`` with ``P`` the boundary projector, so
        the transpose is the same mass solve followed by ``R^T``.
        """
        fd = self._fd
        rhs = fd.Cofunction(self.space.dual())
        rhs.assign(covector)
        self._zero_boundary(rhs)
        primal = fd.Function(self.space, name="riesz_adjoint_source")
        self._mass_solver.solve(primal, rhs)
        self._zero_boundary(primal)
        self.riesz_solve_count += 1
        if self._distributed_hmatrix:
            with primal.dat.vec_ro as vector:
                local_values = np.asarray(vector.array_r).copy()
            values = (
                self._regional_values(local_values)
                if self.realization == "regional"
                else self.backend.apply_transpose_local(local_values)
            )
            result = fd.Cofunction(self.space.dual())
            with result.dat.vec as vector:
                vector.array[:] = values
                vector.assemble()
            self._zero_boundary(result)
            return result
        coefficients = self._gather_coefficients(primal)
        if self.realization == "regional":
            # The regional matrix is symmetric.
            return self._owned_cofunction(self._regional_values(coefficients))
        return self._owned_cofunction(
            self._galerkin_values(coefficients, transpose=True)
        )

    def diagnostics(self) -> dict[str, Any]:
        result = dict(self.backend.diagnostics())
        # Every backend reports every constructor argument, as the operator
        # does before the first application.
        for name, value in self._hmatrix_settings.items():
            result.setdefault(name, value)
        result["realization"] = self.realization
        result["riesz_mass_solves"] = self.riesz_solve_count
        result["mass_solver_parameters"] = dict(self.mass_solver_parameters)
        return result


class RieszExternalOperator(LinearExternalOperator):
    """The operator that :func:`~yonderdrake.RieszFractionalLaplacian` returns.

    :func:`~yonderdrake.RegionalFractionalLaplacian` returns it too.

    Assembly of the operator alone returns a
    :class:`firedrake.function.Function`. The first application builds the data
    that later applications reuse.
    """

    basis_name = "riesz"

    @assemble_method(1, (None, 0))
    def assemble_jacobian_adjoint_action(
        self,
        *,
        assembly_opts: Any = None,
    ) -> Cofunction:
        return self._manager().apply_adjoint(self.argument_slots()[0])

    def _build_manager(self) -> RieszApplyManager:
        return RieszApplyManager(
            self.function_space(),
            self.operator_data["order"],
            self.operator_data["source_evaluation"],
            self.operator_data["source_quadrature_degree"],
            self.operator_data["target_quadrature_degree"],
            self.operator_data["target_quadrature_rule"],
            self.operator_data["assembly"],
            self.operator_data["compression_tolerance"],
            self.operator_data["admissibility"],
            self.operator_data["leaf_size"],
            self.operator_data["bcs"],
            self.operator_data["mass_solver_parameters"],
            self.operator_data.get("realization", "zero_exterior"),
        )

    def diagnostics(self) -> dict[str, Any]:
        """Return the settings and the counters of the backend.

        The first application adds keys. It removes none.

        Returns
        -------
        dict
            A new dictionary with the keys below.

        Notes
        -----
        The keys ``assembly``, ``source_evaluation``, ``source_quadrature_degree``,
        ``target_quadrature_degree``, ``target_quadrature_rule``,
        ``compression_tolerance``, ``admissibility`` and ``leaf_size`` hold the
        values of the constructor arguments of the same names.

        Every backend returns those eight keys and these four:

        ``realization``
            ``'zero_exterior'`` for
            :func:`~yonderdrake.RieszFractionalLaplacian` and ``'regional'``
            for :func:`~yonderdrake.RegionalFractionalLaplacian`.
        ``mass_solver_parameters``
            A copy of the PETSc options for the mass solve.
        ``applications``
            The number of applications of the operator.
        ``riesz_mass_solves``
            The number of mass solves.

        After the first application, every backend adds:

        ``source_endpoint_evaluations``
            The number of source evaluations by an analytic formula.
        ``source_gauss_evaluations``
            The number of source evaluations by Gauss quadrature.
        ``target_quadrature_points_per_cell``
            The number of points of the target rule on one cell.
        ``stored_entries``
            The number of stored matrix entries. It is zero for ``'matfree'``.
        ``transpose_applications``
            The number of applications of the transpose.

        ``'dense'`` adds:

        ``assembly_seconds``
            The time of the matrix assembly.
        ``relative_asymmetry``
            The Frobenius norm of the matrix minus its transpose, divided by the
            Frobenius norm of the matrix. For the regional operator, this is
            the matrix before it is made symmetric: a measure of the target
            quadrature error.

        ``'matfree'`` adds:

        ``apply_seconds``
            The total time of the applications.

        ``'hmatrix'`` adds:

        ``admissible_blocks``
            The number of compressed far blocks.
        ``near_field_blocks``
            The number of dense near blocks.
        ``average_far_field_rank``, ``maximum_far_field_rank``
            The mean and the maximum ACA rank of the far blocks.
        ``dense_entries``
            The number of entries of the full matrix.
        ``compression_ratio``
            ``stored_entries`` divided by ``dense_entries``.
        ``entry_evaluations``
            The number of matrix entries that the build evaluated.
        ``build_seconds``
            The time of the build.
        ``apply_seconds``
            The total time of the applications.
        ``clusters``, ``leaf_clusters``
            On one MPI rank only: the numbers of clusters and of leaf clusters.
        ``distribution``
            On several MPI ranks only: ``'rank_block'``.
        ``replicated_source_dofs``
            On several MPI ranks only: zero.
        """
        manager = self.operator_data.get("manager")
        if manager is None:
            return {
                "assembly": self.operator_data["assembly"],
                "realization": self.operator_data.get("realization", "zero_exterior"),
                "source_evaluation": self.operator_data["source_evaluation"],
                "source_quadrature_degree": self.operator_data[
                    "source_quadrature_degree"
                ],
                "target_quadrature_degree": self.operator_data[
                    "target_quadrature_degree"
                ],
                "target_quadrature_rule": self.operator_data["target_quadrature_rule"],
                "compression_tolerance": self.operator_data["compression_tolerance"],
                "admissibility": self.operator_data["admissibility"],
                "leaf_size": self.operator_data["leaf_size"],
                "mass_solver_parameters": dict(
                    self.operator_data["mass_solver_parameters"]
                ),
                "applications": 0,
                "riesz_mass_solves": 0,
            }
        return manager.diagnostics()
