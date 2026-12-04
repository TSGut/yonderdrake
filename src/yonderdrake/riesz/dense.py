"""Serial dense reference Galerkin assembly for the Riesz operator."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull

from yonderdrake.riesz.admissibility import _admissible_cells
from yonderdrake.riesz.geometry import (
    SimplexGeometry,
    TetrahedronGeometry,
    TriangleGeometry,
)
from yonderdrake.riesz.outer_quadrature import SimplexQuadrature
from yonderdrake.riesz.regional import constant_source_weights, target_points
from yonderdrake.riesz.source_evaluation import (
    PreparedSourcePiece,
    SourceActionEvaluator,
    SourceEvaluation,
)
from yonderdrake.riesz.triangle_action import (
    AffinePolynomial,
    QuadraticPolynomial,
    SimplexPiece,
    SimplexPolynomial,
)


def mesh_regional_weights(
    mesh_data: RieszMeshData,
    quadrature: SimplexQuadrature,
    source_action: SourceActionEvaluator,
    admissibility: float,
) -> dict[int, np.ndarray]:
    """Return ``(-Delta)^s 1_Omega`` at the target points of every cell."""
    return constant_source_weights(
        mesh_data.geometries,
        target_points(mesh_data.geometries, mesh_data.exterior_facets, quadrature),
        range(len(mesh_data.geometries)),
        source_action,
        admissibility,
    )


def local_polynomial_basis(
    coordinates: np.ndarray,
    degree: int,
) -> tuple[SimplexPolynomial, ...]:
    """Construct the physical nodal basis on one affine simplex."""
    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in {2, 3}:
        raise ValueError("basis coordinates must have shape (N, 2) or (N, 3)")
    if degree not in {1, 2}:
        raise NotImplementedError("Riesz basis supports degree 1 or 2")
    dimension = int(points.shape[1])
    local_dimension = (
        dimension + 1 if degree == 1 else ((dimension + 1) * (dimension + 2) // 2)
    )
    if points.shape != (local_dimension, dimension):
        raise ValueError(
            f"degree-{degree} basis coordinates must have shape "
            f"({local_dimension}, {dimension})"
        )
    if degree == 1:
        coefficients = np.linalg.solve(
            np.column_stack((np.ones(local_dimension), points)),
            np.eye(local_dimension),
        ).T
        return tuple(AffinePolynomial(values[0], values[1:]) for values in coefficients)
    quadratic_columns = [0.5 * points[:, axis] ** 2 for axis in range(dimension)]
    cross_pairs = [
        (left, right)
        for left in range(dimension)
        for right in range(left + 1, dimension)
    ]
    quadratic_columns.extend(
        points[:, left] * points[:, right] for left, right in cross_pairs
    )
    coefficients = np.linalg.solve(
        np.column_stack((np.ones(local_dimension), points, *quadratic_columns)),
        np.eye(local_dimension),
    ).T
    basis = []
    for values in coefficients:
        hessian = np.zeros((dimension, dimension), dtype=np.float64)
        hessian[np.diag_indices(dimension)] = values[1 + dimension : 1 + 2 * dimension]
        for value, (left, right) in zip(
            values[1 + 2 * dimension :],
            cross_pairs,
            strict=True,
        ):
            hessian[left, right] = value
            hessian[right, left] = value
        basis.append(
            QuadraticPolynomial(
                values[0],
                values[1 : 1 + dimension],
                hessian,
            )
        )
    return tuple(basis)


@dataclass
class RieszMeshData:
    vertex_coordinates: np.ndarray
    geometry_cells: np.ndarray
    dof_coordinates: np.ndarray
    cell_dofs: np.ndarray
    degree: int
    geometries: tuple[SimplexGeometry, ...]
    local_basis: tuple[tuple[SimplexPolynomial, ...], ...]
    supports: tuple[tuple[SimplexPiece, ...], ...]
    support_cells: tuple[tuple[int, ...], ...]
    # Per cell, the local indices (opposite vertex) of its facets on the
    # domain boundary; the target rule is refitted on those sectors.
    exterior_facets: tuple[tuple[int, ...], ...]

    @property
    def coordinates(self) -> np.ndarray:
        """Return field-DOF coordinates."""
        return self.dof_coordinates

    @property
    def cells(self) -> np.ndarray:
        """Return cell-to-field-DOF maps."""
        return self.cell_dofs

    @property
    def dimension(self) -> int:
        return int(self.dof_coordinates.shape[0])

    @classmethod
    def build(
        cls,
        coordinates: object,
        cells: object,
        *,
        dof_coordinates: object | None = None,
        cell_dofs: object | None = None,
        degree: int = 1,
        exterior_facets: Sequence[Sequence[int]] | None = None,
    ) -> RieszMeshData:
        """Build the serial mesh record.

        ``exterior_facets`` lists, per cell, the local facets on the domain
        boundary. When omitted they are the facets shared by no other cell of
        this (complete) mesh.
        """
        vertex_array = np.asarray(coordinates, dtype=np.float64)
        geometry_cell_array = np.asarray(cells, dtype=np.int64)
        if (
            vertex_array.ndim != 2
            or vertex_array.shape[1] not in {2, 3}
            or geometry_cell_array.ndim != 2
            or geometry_cell_array.shape[1] != vertex_array.shape[1] + 1
        ):
            raise ValueError(
                "Riesz mesh data requires 2D vertices and triangular cells, "
                "or 3D vertices and tetrahedral cells"
            )
        if degree not in {1, 2}:
            raise NotImplementedError("Riesz mesh data supports degree 1 or 2")
        dof_array = np.asarray(
            vertex_array if dof_coordinates is None else dof_coordinates,
            dtype=np.float64,
        )
        field_cell_array = np.asarray(
            geometry_cell_array if cell_dofs is None else cell_dofs,
            dtype=np.int64,
        )
        dimension = int(vertex_array.shape[1])
        if dof_array.ndim != 2 or dof_array.shape[1] != dimension:
            raise ValueError(
                f"Riesz field DOF coordinates must have shape (N, {dimension})"
            )
        local_dimension = (
            dimension + 1 if degree == 1 else ((dimension + 1) * (dimension + 2) // 2)
        )
        if (
            field_cell_array.ndim != 2
            or field_cell_array.shape[0] != geometry_cell_array.shape[0]
            or field_cell_array.shape[1] != local_dimension
        ):
            raise ValueError(
                f"degree-{degree} Riesz cells require {local_dimension} field DOFs"
            )
        geometry_type = TriangleGeometry if dimension == 2 else TetrahedronGeometry
        geometries = tuple(
            geometry_type.from_vertices(vertex_array[cell])
            for cell in geometry_cell_array
        )
        local_basis = tuple(
            local_polynomial_basis(dof_array[cell], degree) for cell in field_cell_array
        )
        cell_measure = sum(geometry.measure for geometry in geometries)
        hull_measure = float(ConvexHull(vertex_array).volume)
        if cell_measure > hull_measure + 1.0e-10 * max(1.0, hull_measure):
            raise ValueError(
                "overlapping cell geometry is unsupported; "
                "periodic meshes cannot define a zero exterior"
            )
        mutable_supports: list[list[SimplexPiece]] = [
            [] for _ in range(dof_array.shape[0])
        ]
        mutable_support_cells: list[list[int]] = [[] for _ in range(dof_array.shape[0])]
        for cell_index, (cell, geometry, basis) in enumerate(
            zip(
                field_cell_array,
                geometries,
                local_basis,
                strict=True,
            )
        ):
            for global_index, polynomial in zip(cell, basis, strict=True):
                mutable_supports[int(global_index)].append(
                    SimplexPiece(geometry, polynomial)
                )
                mutable_support_cells[int(global_index)].append(cell_index)
        if exterior_facets is None:
            facet_list = unshared_facets(geometry_cell_array)
        else:
            facet_list = tuple(
                tuple(sorted({int(facet) for facet in facets}))
                for facets in exterior_facets
            )
            if len(facet_list) != geometry_cell_array.shape[0] or any(
                facet not in range(dimension + 1)
                for facets in facet_list
                for facet in facets
            ):
                raise ValueError("exterior_facets must list local facets per cell")
        return cls(
            vertex_coordinates=vertex_array.copy(),
            geometry_cells=geometry_cell_array.copy(),
            dof_coordinates=dof_array.copy(),
            cell_dofs=field_cell_array.copy(),
            degree=degree,
            geometries=geometries,
            local_basis=local_basis,
            supports=tuple(tuple(support) for support in mutable_supports),
            support_cells=tuple(tuple(cells) for cells in mutable_support_cells),
            exterior_facets=facet_list,
        )


def unshared_facets(cells: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Per cell, the local facets (opposite vertex) no other cell shares."""
    cell_array = np.asarray(cells, dtype=np.int64)
    vertex_count = cell_array.shape[1]
    counts: dict[frozenset[int], int] = {}
    keys = []
    for cell in cell_array:
        cell_keys = []
        for opposite in range(vertex_count):
            key = frozenset(
                int(vertex) for local, vertex in enumerate(cell) if local != opposite
            )
            counts[key] = counts.get(key, 0) + 1
            cell_keys.append(key)
        keys.append(cell_keys)
    return tuple(
        tuple(opposite for opposite, key in enumerate(cell_keys) if counts[key] == 1)
        for cell_keys in keys
    )


class GalerkinEntryEvaluator:
    """Sample target-quadrature Galerkin rows and columns.

    Adaptive cross approximation asks for whole rows and columns, which are
    evaluated through the cell-pair assembler: one visit per target cell of
    the row's support, batched over the source cells of every requested
    column. Entries requested one at a time cost a full cell-pair visit each.
    """

    def __init__(
        self,
        mesh_data: RieszMeshData,
        order: float,
        quadrature: SimplexQuadrature,
        *,
        cache: bool = False,
        source_evaluation: SourceEvaluation = "endpoint",
        source_quadrature_degree: int = 4,
        admissibility: float = 1.0,
        pair_admissible: bool | None = None,
        source_action: SourceActionEvaluator | None = None,
        regional_weights: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.mesh_data = mesh_data
        self.order = order
        self.quadrature = quadrature
        self.cache = cache
        self.admissibility = admissibility
        self.pair_admissible = pair_admissible
        self.evaluation_count = 0
        self._entries: dict[tuple[int, int], float] = {}
        self._assembler = CellPairAssembler(
            mesh_data,
            order,
            quadrature,
            source_evaluation=source_evaluation,
            source_quadrature_degree=source_quadrature_degree,
            admissibility=admissibility,
            pair_admissible=pair_admissible,
            source_action=source_action,
            regional_weights=regional_weights,
        )
        self.source_action = self._assembler.source_action

    def _accumulate(
        self,
        rows: np.ndarray,
        columns: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the ``rows x columns`` entries that are not cached.

        Repeated indices are evaluated once and expanded on return.
        """
        unique_rows, row_inverse = np.unique(rows, return_inverse=True)
        unique_columns, column_inverse = np.unique(columns, return_inverse=True)
        if unique_rows.size < rows.size or unique_columns.size < columns.size:
            unique = self._accumulate(unique_rows, unique_columns)
            return unique[np.ix_(row_inverse.ravel(), column_inverse.ravel())]
        values = np.zeros((rows.size, columns.size))
        row_position = {int(row): index for index, row in enumerate(rows)}
        column_position = {int(column): index for index, column in enumerate(columns)}
        support_cells = self.mesh_data.support_cells
        source_cells = sorted(
            {cell for column in columns for cell in support_cells[int(column)]}
        )
        target_cells = sorted(
            {cell for row in rows for cell in support_cells[int(row)]}
        )
        for cell_rows, cell_columns, cell_values in self._assembler.evaluate(
            target_cells,
            source_cells,
            set(column_position),
        ):
            row_indices = [
                (local, row_position[int(row)])
                for local, row in enumerate(cell_rows)
                if int(row) in row_position
            ]
            column_indices = [
                (local, column_position[int(column)])
                for local, column in enumerate(cell_columns)
                if int(column) in column_position
            ]
            if not row_indices or not column_indices:
                continue
            local_rows, global_rows = zip(*row_indices, strict=True)
            local_columns, global_columns = zip(*column_indices, strict=True)
            np.add.at(
                values,
                (np.asarray(global_rows)[:, None], np.asarray(global_columns)[None, :]),
                cell_values[np.ix_(local_rows, local_columns)],
            )
        self.evaluation_count += values.size
        return values

    def _lookup(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        if not self.cache:
            return self._accumulate(rows, columns)
        values = np.full((rows.size, columns.size), np.nan)
        missing_rows: set[int] = set()
        missing_columns: set[int] = set()
        for row_index, row in enumerate(rows):
            for column_index, column in enumerate(columns):
                cached = self._entries.get((int(row), int(column)))
                if cached is None:
                    missing_rows.add(row_index)
                    missing_columns.add(column_index)
                else:
                    values[row_index, column_index] = cached
        if missing_rows:
            row_subset = np.asarray(sorted(missing_rows))
            column_subset = np.asarray(sorted(missing_columns))
            fresh = self._accumulate(rows[row_subset], columns[column_subset])
            for i, row_index in enumerate(row_subset):
                for j, column_index in enumerate(column_subset):
                    key = (int(rows[row_index]), int(columns[column_index]))
                    if key not in self._entries:
                        self._entries[key] = float(fresh[i, j])
                    values[row_index, column_index] = self._entries[key]
        return values

    def entry(self, row: int, column: int) -> float:
        """Evaluate one target-quadrature matrix entry."""
        return float(
            self._lookup(
                np.asarray([row], dtype=np.int64),
                np.asarray([column], dtype=np.int64),
            )[0, 0]
        )

    def row(self, row: int, columns: np.ndarray) -> np.ndarray:
        """Evaluate one row on the requested column index set."""
        return self._lookup(
            np.asarray([row], dtype=np.int64),
            np.asarray(columns, dtype=np.int64),
        )[0]

    def column(self, rows: np.ndarray, column: int) -> np.ndarray:
        """Evaluate one column on the requested row index set."""
        return self._lookup(
            np.asarray(rows, dtype=np.int64),
            np.asarray([column], dtype=np.int64),
        )[:, 0]

    def block(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Materialize one exact sub-block."""
        return self._lookup(
            np.asarray(rows, dtype=np.int64),
            np.asarray(columns, dtype=np.int64),
        )

    def clear_cache(self) -> None:
        """Discard temporary ACA samples after compression."""
        self._entries.clear()


class CellPairAssembler:
    """Evaluate Galerkin contributions one target cell at a time.

    Entry-wise evaluation revisits every cell pair once per pair of basis
    functions it carries; looping over cell pairs evaluates each source basis
    function once per target cell instead. The ``values`` returned for a
    target cell are ``sum_q w_q phi_i(x_q) (-Delta)^s (phi_j 1_S)(x_q)`` for
    its rows ``i`` and the basis functions ``j`` of the requested source
    cells, to be accumulated over all target cells sharing a row.
    """

    def __init__(
        self,
        mesh_data: RieszMeshData,
        order: float,
        quadrature: SimplexQuadrature,
        *,
        source_evaluation: SourceEvaluation = "endpoint",
        source_quadrature_degree: int = 4,
        admissibility: float = 1.0,
        pair_admissible: bool | None = None,
        source_action: SourceActionEvaluator | None = None,
        regional_weights: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.mesh_data = mesh_data
        self.admissibility = admissibility
        self.pair_admissible = pair_admissible
        # With the regional realization, ``(-Delta)^s 1_Omega`` at the target
        # points of each cell: the coincident pair of a cell subtracts
        # ``phi_j(x) w(x)`` from the action of its basis function ``j``
        # before the target integration (see yonderdrake.riesz.regional).
        self.regional_weights = regional_weights
        dimension = int(mesh_data.dof_coordinates.shape[1])
        if quadrature.dimension != dimension:
            raise ValueError("quadrature dimension must match the Riesz mesh")
        self.source_action = source_action or SourceActionEvaluator(
            dimension,
            order,
            source_evaluation,
            source_quadrature_degree,
        )
        self._source_pieces = tuple(
            tuple(SimplexPiece(geometry, polynomial) for polynomial in basis)
            for geometry, basis in zip(
                mesh_data.geometries,
                mesh_data.local_basis,
                strict=True,
            )
        )
        self._prepared: tuple[tuple[PreparedSourcePiece, ...], ...] = (
            ()
            if self.source_action.mode == "endpoint" or pair_admissible is False
            else tuple(
                tuple(self.source_action.prepare(piece) for piece in pieces)
                for pieces in self._source_pieces
            )
        )
        cell_rules = tuple(
            quadrature.for_cell(facets) for facets in mesh_data.exterior_facets
        )
        self._target_points = tuple(
            rule.barycentric @ geometry.vertices
            for rule, geometry in zip(cell_rules, mesh_data.geometries, strict=True)
        )
        self._basis_values = tuple(
            np.array(
                [
                    np.fromiter(
                        (polynomial(point) for point in points),
                        dtype=np.float64,
                        count=points.shape[0],
                    )
                    for polynomial in basis
                ]
            )
            for basis, points in zip(
                mesh_data.local_basis,
                self._target_points,
                strict=True,
            )
        )
        self._weighted_basis = tuple(
            geometry.reference_jacobian * rule.weights * values
            for rule, geometry, values in zip(
                cell_rules,
                mesh_data.geometries,
                self._basis_values,
                strict=True,
            )
        )

    def target_cell(
        self,
        target_cell: int,
        source_cells: Iterable[int],
        columns: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(rows, columns, values)`` for one target cell."""
        return self.evaluate([target_cell], source_cells, columns)[0]

    def evaluate(
        self,
        target_cells: Sequence[int],
        source_cells: Iterable[int],
        columns: set[int] | None = None,
        *,
        points_per_batch: int = 4096,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return ``(rows, columns, values)`` for each target cell.

        The target cells are evaluated in batches of at most
        ``points_per_batch`` quadrature points, with one kernel call per
        source basis function per batch: the per-piece kernels cost more per
        call than per point, so batching across target cells is what makes
        the cell-pair sweep cheap where the rules have few points. ``columns``
        restricts the source basis functions to those degrees of freedom; by
        default every basis function of every source cell is evaluated.
        """
        mesh_data = self.mesh_data
        selection = []
        for source_cell in source_cells:
            source_cell = int(source_cell)
            selected = [
                (int(dof), local)
                for local, dof in enumerate(mesh_data.cell_dofs[source_cell])
                if columns is None or int(dof) in columns
            ]
            if selected:
                selection.append((source_cell, selected))
        column_array = np.asarray(
            [dof for _, selected in selection for dof, _ in selected],
            dtype=np.int64,
        )
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        batch: list[int] = []
        batch_points = 0
        for target_cell in [*target_cells, None]:
            if target_cell is None or (
                batch
                and batch_points + self._target_points[target_cell].shape[0]
                > points_per_batch
            ):
                results.extend(self._evaluate_batch(batch, selection, column_array))
                batch = []
                batch_points = 0
            if target_cell is not None:
                batch.append(int(target_cell))
                batch_points += self._target_points[target_cell].shape[0]
        return results

    def _evaluate_batch(
        self,
        target_cells: list[int],
        selection: list[tuple[int, list[tuple[int, int]]]],
        column_array: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        mesh_data = self.mesh_data
        if not target_cells:
            return []
        point_counts = [self._target_points[cell].shape[0] for cell in target_cells]
        offsets = np.concatenate([[0], np.cumsum(point_counts)])
        total = int(offsets[-1])
        rows_list = [
            np.asarray(mesh_data.cell_dofs[cell], dtype=np.int64)
            for cell in target_cells
        ]
        if not selection:
            return [
                (rows, column_array, np.zeros((rows.size, 0))) for rows in rows_list
            ]
        points = np.concatenate([self._target_points[cell] for cell in target_cells])
        batch_position = {cell: index for index, cell in enumerate(target_cells)}
        actions = np.empty((column_array.size, total), dtype=np.float64)
        piece_offset = 0
        for source_cell, selected in selection:
            count = len(selected)
            # Each target cell routes this source cell to the boundary
            # formula or to Gauss quadrature; both routes see every point of
            # the batch that chose them in one call.
            quadrature_mask = np.zeros(total, dtype=bool)
            if (
                self.source_action.mode == "hybrid"
                and self.pair_admissible is not False
            ):
                for index, target_cell in enumerate(target_cells):
                    admissible = (
                        self.pair_admissible
                        if self.pair_admissible is not None
                        else _admissible_cells(
                            mesh_data.geometries[target_cell],
                            mesh_data.geometries[source_cell],
                            self.admissibility,
                        )
                    )
                    if self.source_action.uses_quadrature(
                        admissible=admissible,
                        coincident=target_cell == source_cell,
                    ):
                        quadrature_mask[offsets[index] : offsets[index + 1]] = True
            block = actions[piece_offset : piece_offset + count]
            if not quadrature_mask.all():
                pieces = self._source_pieces[source_cell]
                block[:, ~quadrature_mask] = self.source_action.boundary_action_each(
                    tuple(pieces[local] for _, local in selected),
                    points[~quadrature_mask],
                )
            if quadrature_mask.any():
                prepared = self._prepared[source_cell]
                block[:, quadrature_mask] = self.source_action.quadrature_action_each(
                    tuple(prepared[local] for _, local in selected),
                    points[quadrature_mask],
                )
            if self.regional_weights is not None and source_cell in batch_position:
                index = batch_position[source_cell]
                locals_ = [local for _, local in selected]
                block[:, offsets[index] : offsets[index + 1]] -= (
                    self._basis_values[source_cell][locals_]
                    * self.regional_weights[source_cell][None, :]
                )
            piece_offset += count
        return [
            (
                rows,
                column_array,
                self._weighted_basis[cell]
                @ actions[:, offsets[index] : offsets[index + 1]].T,
            )
            for index, (cell, rows) in enumerate(
                zip(target_cells, rows_list, strict=True)
            )
        ]


class DenseRieszBackend:
    """Assemble and cache the weak Galerkin matrix."""

    def __init__(
        self,
        mesh_data: RieszMeshData,
        order: float,
        quadrature: SimplexQuadrature,
        *,
        source_evaluation: SourceEvaluation = "endpoint",
        source_quadrature_degree: int = 4,
        admissibility: float = 1.0,
        regional: bool = False,
    ) -> None:
        self.mesh_data = mesh_data
        self.regional = regional
        self.order = order
        self.quadrature = quadrature
        self.source_evaluation = source_evaluation
        self.source_quadrature_degree = source_quadrature_degree
        self.admissibility = admissibility
        self.matrix: np.ndarray | None = None
        self.assembly_seconds = 0.0
        self.apply_count = 0
        self.transpose_count = 0
        self._source_endpoint_evaluations = 0
        self._source_gauss_evaluations = 0

    def assemble(self) -> np.ndarray:
        if self.matrix is not None:
            return self.matrix
        started = perf_counter()
        source_action = SourceActionEvaluator(
            int(self.mesh_data.dof_coordinates.shape[1]),
            self.order,
            self.source_evaluation,
            self.source_quadrature_degree,
        )
        assembler = CellPairAssembler(
            self.mesh_data,
            self.order,
            self.quadrature,
            admissibility=self.admissibility,
            source_action=source_action,
            regional_weights=(
                mesh_regional_weights(
                    self.mesh_data,
                    self.quadrature,
                    source_action,
                    self.admissibility,
                )
                if self.regional
                else None
            ),
        )
        matrix = np.zeros((self.mesh_data.dimension, self.mesh_data.dimension))
        all_cells = range(len(self.mesh_data.cell_dofs))
        for rows, columns, values in assembler.evaluate(all_cells, all_cells):
            np.add.at(matrix, (rows[:, None], columns[None, :]), values)
        self._source_endpoint_evaluations = assembler.source_action.endpoint_evaluations
        self._source_gauss_evaluations = assembler.source_action.quadrature_evaluations
        self.matrix = matrix
        self.assembly_seconds = perf_counter() - started
        return matrix

    def apply(self, coefficients: np.ndarray) -> np.ndarray:
        self.apply_count += 1
        return self.assemble() @ np.asarray(coefficients, dtype=np.float64)

    def apply_transpose(self, weights: np.ndarray) -> np.ndarray:
        """Apply the exact transpose of the weak Galerkin matrix."""
        self.transpose_count += 1
        return self.assemble().T @ np.asarray(weights, dtype=np.float64)

    def diagnostics(self) -> dict[str, float | int | str]:
        matrix = self.assemble()
        asymmetry = np.linalg.norm(matrix - matrix.T) / max(
            np.linalg.norm(matrix),
            np.finfo(np.float64).tiny,
        )
        return {
            "assembly": "dense",
            "source_evaluation": self.source_evaluation,
            "source_quadrature_degree": self.source_quadrature_degree,
            "source_endpoint_evaluations": self._source_endpoint_evaluations,
            "source_gauss_evaluations": self._source_gauss_evaluations,
            "target_quadrature_degree": self.quadrature.degree,
            "target_quadrature_rule": self.quadrature.rule,
            "target_quadrature_points_per_cell": self.quadrature.num_points,
            "stored_entries": int(matrix.size),
            "assembly_seconds": self.assembly_seconds,
            "applications": self.apply_count,
            "transpose_applications": self.transpose_count,
            "relative_asymmetry": float(asymmetry),
        }
