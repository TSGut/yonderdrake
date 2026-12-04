"""The killing weight that turns the zero-exterior action into the regional one.

For ``u`` on ``Omega`` and a target ``x`` in ``Omega``, splitting the
whole-space integral of the zero extension gives

    L_Omega u(x) = (-Delta)^s (u 1_Omega)(x) - u(x) w(x),
    w(x) = (-Delta)^s 1_Omega(x) = C_(d,s) int_(Omega^c) |x - y|^(-d-2s) dy.

Near the boundary both terms grow like ``dist^(-2s)`` and their difference
like ``dist^(1-2s)``. The backends therefore subtract ``u(x) w(x)`` at every
target quadrature point before the target integration, never as a separately
integrated mass matrix. ``w`` is the sum over the source cells of the action
of the constant source, routed per cell pair exactly as the backends route
the basis sources. The source actions are linear in the polynomial, so a
constant field is annihilated to rounding.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from yonderdrake.riesz.admissibility import _admissible_cells
from yonderdrake.riesz.geometry import SimplexGeometry
from yonderdrake.riesz.outer_quadrature import SimplexQuadrature
from yonderdrake.riesz.source_evaluation import (
    PreparedSourcePiece,
    SourceActionEvaluator,
)
from yonderdrake.riesz.triangle_action import AffinePolynomial, SimplexPiece


def target_points(
    geometries: tuple[SimplexGeometry, ...],
    exterior_facets: tuple[tuple[int, ...], ...],
    quadrature: SimplexQuadrature,
) -> tuple[np.ndarray, ...]:
    """Return the physical target quadrature points of every cell."""
    return tuple(
        quadrature.for_cell(facets).barycentric @ geometry.vertices
        for geometry, facets in zip(geometries, exterior_facets, strict=True)
    )


def constant_source_weights(
    geometries: tuple[SimplexGeometry, ...],
    target_points: Sequence[np.ndarray] | Mapping[int, np.ndarray],
    target_cells: Iterable[int],
    source_action: SourceActionEvaluator,
    admissibility: float,
    *,
    points_per_batch: int = 4096,
) -> dict[int, np.ndarray]:
    """Return ``w = (-Delta)^s 1_Omega`` at the target points of each cell.

    ``geometries`` are all cells of the domain, which are also the sources;
    ``target_points`` holds the points of at least the requested cells.
    Under ``hybrid`` a source cell is integrated by Gauss quadrature for an
    admissible, non-coincident target cell and by the boundary formula
    otherwise, as in the dense and matrix-free backends.
    """
    dimension = int(geometries[0].vertices.shape[1])
    constant = AffinePolynomial(1.0, np.zeros(dimension))
    pieces = tuple(SimplexPiece(geometry, constant) for geometry in geometries)
    prepared = (
        tuple(source_action.prepare(piece) for piece in pieces)
        if source_action.mode == "hybrid"
        else ()
    )
    result: dict[int, np.ndarray] = {}
    batch: list[int] = []
    batch_points = 0
    for target_cell in [*(int(cell) for cell in target_cells), None]:
        if target_cell is None or (
            batch
            and batch_points + target_points[target_cell].shape[0] > points_per_batch
        ):
            result.update(
                _batch_weights(
                    batch,
                    geometries,
                    target_points,
                    pieces,
                    prepared,
                    source_action,
                    admissibility,
                )
            )
            batch = []
            batch_points = 0
        if target_cell is not None:
            batch.append(target_cell)
            batch_points += target_points[target_cell].shape[0]
    return result


def _batch_weights(
    target_cells: list[int],
    geometries: tuple[SimplexGeometry, ...],
    target_points: Sequence[np.ndarray] | Mapping[int, np.ndarray],
    pieces: tuple[SimplexPiece, ...],
    prepared: tuple[PreparedSourcePiece, ...],
    source_action: SourceActionEvaluator,
    admissibility: float,
) -> dict[int, np.ndarray]:
    if not target_cells:
        return {}
    offsets = np.concatenate(
        [[0], np.cumsum([target_points[cell].shape[0] for cell in target_cells])]
    )
    total = int(offsets[-1])
    points = np.concatenate([target_points[cell] for cell in target_cells])
    weights = np.zeros(total, dtype=np.float64)
    for source_cell, piece in enumerate(pieces):
        quadrature_mask = np.zeros(total, dtype=bool)
        if source_action.mode == "hybrid":
            for index, target_cell in enumerate(target_cells):
                if source_action.uses_quadrature(
                    admissible=_admissible_cells(
                        geometries[target_cell],
                        piece.geometry,
                        admissibility,
                    ),
                    coincident=target_cell == source_cell,
                ):
                    quadrature_mask[offsets[index] : offsets[index + 1]] = True
        if not quadrature_mask.all():
            weights[~quadrature_mask] += source_action.boundary_action_each(
                (piece,),
                points[~quadrature_mask],
            )[0]
        if quadrature_mask.any():
            weights[quadrature_mask] += source_action.quadrature_action_each(
                (prepared[source_cell],),
                points[quadrature_mask],
            )[0]
    return {
        cell: weights[offsets[index] : offsets[index + 1]].copy()
        for index, cell in enumerate(target_cells)
    }
