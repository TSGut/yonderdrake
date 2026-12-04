"""Serial O(N²) matrix-free reference action using the frozen pointwise kernel."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from time import perf_counter

import numpy as np

from yonderdrake.riesz.admissibility import _admissible_cells
from yonderdrake.riesz.dense import RieszMeshData
from yonderdrake.riesz.outer_quadrature import SimplexQuadrature
from yonderdrake.riesz.regional import constant_source_weights
from yonderdrake.riesz.source_evaluation import (
    PreparedSourcePiece,
    SourceActionEvaluator,
    SourceEvaluation,
)
from yonderdrake.riesz.triangle_action import (
    SimplexPiece,
    combine_polynomials,
)


class MatrixFreeRieszBackend:
    """Apply without storing an ``N x N`` Galerkin matrix."""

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
        # The regional realization subtracts u(x) (-Delta)^s 1_Omega(x) at
        # every target point (see yonderdrake.riesz.regional).
        self.regional = regional
        self._regional_weights: dict[int, np.ndarray] = {}
        self._basis_cache: dict[int, np.ndarray] = {}
        self.order = order
        self.quadrature = quadrature
        self.source_evaluation = source_evaluation
        self.source_quadrature_degree = source_quadrature_degree
        self.admissibility = admissibility
        dimension = int(mesh_data.dof_coordinates.shape[1])
        if quadrature.dimension != dimension:
            raise ValueError("quadrature dimension must match the Riesz mesh")
        self._source_action = SourceActionEvaluator(
            dimension,
            order,
            source_evaluation,
            source_quadrature_degree,
        )
        cell_rules = tuple(
            quadrature.for_cell(facets) for facets in mesh_data.exterior_facets
        )
        self._target_points = tuple(
            rule.barycentric @ geometry.vertices
            for rule, geometry in zip(cell_rules, mesh_data.geometries, strict=True)
        )
        self._target_weights = tuple(
            geometry.reference_jacobian * rule.weights
            for rule, geometry in zip(cell_rules, mesh_data.geometries, strict=True)
        )
        self.apply_count = 0
        self.transpose_count = 0
        self.apply_seconds = 0.0
        # Target cells per kernel batch, bounded by their quadrature points.
        self.points_per_batch = 4096

    def apply(self, coefficients: np.ndarray) -> np.ndarray:
        return self.apply_owned(
            coefficients,
            range(len(self.mesh_data.cell_dofs)),
        )

    def apply_owned(
        self,
        coefficients: np.ndarray,
        target_cells: Iterable[int],
    ) -> np.ndarray:
        """Apply contributions from a deterministic subset of target cells."""
        started = perf_counter()
        values = np.asarray(coefficients, dtype=np.float64)
        cell_pieces = tuple(
            (SimplexPiece(geometry, combine_polynomials(basis, values[cell])),)
            for cell, geometry, basis in zip(
                self.mesh_data.cell_dofs,
                self.mesh_data.geometries,
                self.mesh_data.local_basis,
                strict=True,
            )
        )
        result = np.zeros_like(values)
        target_cells = [int(cell) for cell in target_cells]
        weights = self._killing_weights(target_cells)
        for index, actions in self._source_actions(target_cells, cell_pieces):
            pointwise = np.sum(actions, axis=0)
            if self.regional:
                field = values[self.mesh_data.cell_dofs[index]] @ self._basis_values(
                    index
                )
                pointwise = pointwise - field * weights[index]
            weighted_actions = self._target_weights[index] * pointwise
            points = self._target_points[index]
            for global_index, polynomial in zip(
                self.mesh_data.cell_dofs[index],
                self.mesh_data.local_basis[index],
                strict=True,
            ):
                basis_values = np.fromiter(
                    (polynomial(point) for point in points),
                    dtype=np.float64,
                    count=points.shape[0],
                )
                result[int(global_index)] += float(
                    np.dot(weighted_actions, basis_values)
                )
        self.apply_count += 1
        self.apply_seconds += perf_counter() - started
        return result

    def apply_transpose(self, weights: np.ndarray) -> np.ndarray:
        return self.apply_transpose_owned(
            weights,
            range(len(self.mesh_data.cell_dofs)),
        )

    def apply_transpose_owned(
        self,
        weights: np.ndarray,
        target_cells: Iterable[int],
    ) -> np.ndarray:
        """Apply the exact transpose over a deterministic subset of targets.

        Each target cell combines ``weights`` with its test functions, so the
        sources must stay separated by basis function instead of being summed
        into one polynomial per cell.
        """
        started = perf_counter()
        values = np.asarray(weights, dtype=np.float64)
        cell_pieces = tuple(
            tuple(SimplexPiece(geometry, polynomial) for polynomial in basis)
            for geometry, basis in zip(
                self.mesh_data.geometries,
                self.mesh_data.local_basis,
                strict=True,
            )
        )
        piece_dofs = np.asarray(
            [
                int(global_index)
                for cell in self.mesh_data.cell_dofs
                for global_index in cell
            ],
            dtype=np.int64,
        )
        active = []
        test_values = {}
        for target_index in target_cells:
            index = int(target_index)
            points = self._target_points[index]
            combined = np.zeros(points.shape[0], dtype=np.float64)
            for global_index, polynomial in zip(
                self.mesh_data.cell_dofs[index],
                self.mesh_data.local_basis[index],
                strict=True,
            ):
                weight = values[int(global_index)]
                if weight == 0.0:
                    continue
                combined += weight * np.fromiter(
                    (polynomial(point) for point in points),
                    dtype=np.float64,
                    count=points.shape[0],
                )
            if np.any(combined):
                active.append(index)
                test_values[index] = combined * self._target_weights[index]
        result = np.zeros_like(values)
        weights = self._killing_weights(active)
        for index, actions in self._source_actions(active, cell_pieces):
            np.add.at(result, piece_dofs, actions @ test_values[index])
            if self.regional:
                np.add.at(
                    result,
                    self.mesh_data.cell_dofs[index],
                    -self._basis_values(index) @ (test_values[index] * weights[index]),
                )
        self.transpose_count += 1
        self.apply_seconds += perf_counter() - started
        return result

    def apply_pair(self, coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.apply_pair_owned(
            coefficients,
            range(len(self.mesh_data.cell_dofs)),
        )

    def apply_pair_owned(
        self,
        coefficients: np.ndarray,
        target_cells: Iterable[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``A u`` and ``A^T u`` from one sweep over the given targets.

        Both products need the action of every source basis function at
        every target point: ``A u`` sums them with the coefficients of
        ``u`` and tests with the target basis, ``A^T u`` tests them with
        ``u`` at the target points. One evaluation of those actions serves
        both.
        """
        started = perf_counter()
        values = np.asarray(coefficients, dtype=np.float64)
        cell_pieces = self._basis_pieces()
        piece_dofs = self._piece_dofs()
        piece_values = values[piece_dofs]
        forward = np.zeros_like(values)
        transpose = np.zeros_like(values)
        cells = [int(cell) for cell in target_cells]
        weights = self._killing_weights(cells)
        for index, actions in self._source_actions(cells, cell_pieces):
            dofs = self.mesh_data.cell_dofs[index]
            basis = self._basis_values(index)
            field = values[dofs] @ basis
            target_weights = self._target_weights[index]
            pointwise = piece_values @ actions
            if self.regional:
                pointwise = pointwise - field * weights[index]
            forward[dofs] += basis @ (target_weights * pointwise)
            tested = target_weights * field
            np.add.at(transpose, piece_dofs, actions @ tested)
            if self.regional:
                transpose[dofs] -= basis @ (tested * weights[index])
        self.apply_count += 1
        self.transpose_count += 1
        self.apply_seconds += perf_counter() - started
        return forward, transpose

    def _basis_pieces(self) -> tuple[tuple[SimplexPiece, ...], ...]:
        return tuple(
            tuple(SimplexPiece(geometry, polynomial) for polynomial in basis)
            for geometry, basis in zip(
                self.mesh_data.geometries,
                self.mesh_data.local_basis,
                strict=True,
            )
        )

    def _piece_dofs(self) -> np.ndarray:
        return np.asarray(
            [
                int(global_index)
                for cell in self.mesh_data.cell_dofs
                for global_index in cell
            ],
            dtype=np.int64,
        )

    def _basis_values(self, index: int) -> np.ndarray:
        """Return the local basis at the target points of one cell."""
        values = self._basis_cache.get(index)
        if values is None:
            points = self._target_points[index]
            values = np.array(
                [
                    [polynomial(point) for point in points]
                    for polynomial in self.mesh_data.local_basis[index]
                ],
                dtype=np.float64,
            )
            self._basis_cache[index] = values
        return values

    def _killing_weights(self, target_cells: list[int]) -> dict[int, np.ndarray]:
        """Return ``(-Delta)^s 1_Omega`` at the points of the given cells."""
        if not self.regional:
            return {}
        missing = [cell for cell in target_cells if cell not in self._regional_weights]
        if missing:
            self._regional_weights.update(
                constant_source_weights(
                    self.mesh_data.geometries,
                    self._target_points,
                    missing,
                    self._source_action,
                    self.admissibility,
                    points_per_batch=self.points_per_batch,
                )
            )
        return self._regional_weights

    def _source_actions(
        self,
        target_cells: Iterable[int],
        cell_pieces: tuple[tuple[SimplexPiece, ...], ...],
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield every source piece's action on each target cell's points.

        Target cells are batched so that each source piece is evaluated in
        one kernel call per batch rather than once per target cell; the
        per-piece kernels cost more per call than per point. Under ``hybrid``
        each target cell routes a source cell to the boundary formula or to
        Gauss quadrature, and each route sees every point of the batch that
        chose it.
        """
        prepared = (
            ()
            if self.source_evaluation == "endpoint"
            else tuple(
                tuple(self._source_action.prepare(piece) for piece in pieces)
                for pieces in cell_pieces
            )
        )
        piece_count = sum(len(pieces) for pieces in cell_pieces)
        batch: list[int] = []
        batch_points = 0
        for target_cell in [*(int(cell) for cell in target_cells), None]:
            if target_cell is None or (
                batch
                and batch_points + self._target_points[target_cell].shape[0]
                > self.points_per_batch
            ):
                yield from self._batch_actions(
                    batch, cell_pieces, prepared, piece_count
                )
                batch = []
                batch_points = 0
            if target_cell is not None:
                batch.append(target_cell)
                batch_points += self._target_points[target_cell].shape[0]

    def _batch_actions(
        self,
        target_cells: list[int],
        cell_pieces: tuple[tuple[SimplexPiece, ...], ...],
        prepared: tuple[tuple[PreparedSourcePiece, ...], ...],
        piece_count: int,
    ) -> Iterator[tuple[int, np.ndarray]]:
        if not target_cells:
            return
        offsets = np.concatenate(
            [
                [0],
                np.cumsum(
                    [self._target_points[cell].shape[0] for cell in target_cells]
                ),
            ]
        )
        total = int(offsets[-1])
        points = np.concatenate([self._target_points[cell] for cell in target_cells])
        actions = np.empty((piece_count, total), dtype=np.float64)
        piece_offset = 0
        for source_cell, pieces in enumerate(cell_pieces):
            quadrature_mask = np.zeros(total, dtype=bool)
            if self.source_evaluation == "hybrid":
                source_geometry = self.mesh_data.geometries[source_cell]
                for index, target_cell in enumerate(target_cells):
                    if self._source_action.uses_quadrature(
                        admissible=_admissible_cells(
                            self.mesh_data.geometries[target_cell],
                            source_geometry,
                            self.admissibility,
                        ),
                        coincident=target_cell == source_cell,
                    ):
                        quadrature_mask[offsets[index] : offsets[index + 1]] = True
            block = actions[piece_offset : piece_offset + len(pieces)]
            if not quadrature_mask.all():
                block[:, ~quadrature_mask] = self._source_action.boundary_action_each(
                    pieces,
                    points[~quadrature_mask],
                )
            if quadrature_mask.any():
                block[:, quadrature_mask] = self._source_action.quadrature_action_each(
                    prepared[source_cell],
                    points[quadrature_mask],
                )
            piece_offset += len(pieces)
        for index, target_cell in enumerate(target_cells):
            yield target_cell, actions[:, offsets[index] : offsets[index + 1]]

    def diagnostics(self) -> dict[str, float | int | str]:
        return {
            "assembly": "matfree",
            "source_evaluation": self.source_evaluation,
            "source_quadrature_degree": self.source_quadrature_degree,
            "source_endpoint_evaluations": self._source_action.endpoint_evaluations,
            "source_gauss_evaluations": self._source_action.quadrature_evaluations,
            "target_quadrature_degree": self.quadrature.degree,
            "target_quadrature_rule": self.quadrature.rule,
            "target_quadrature_points_per_cell": self.quadrature.num_points,
            "stored_entries": 0,
            "applications": self.apply_count,
            "transpose_applications": self.transpose_count,
            "apply_seconds": self.apply_seconds,
        }
