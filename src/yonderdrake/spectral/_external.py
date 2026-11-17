"""Firedrake external-operator registrations for the spectral action."""

from __future__ import annotations

from typing import Any

from firedrake import Cofunction, assemble_method

from yonderdrake._external import LinearExternalOperator
from yonderdrake.spectral.shifted_solves import (
    MINIMUM_NEUMANN_SHIFT,
    ShiftedSolveManager,
)


class SpectralExternalOperator(LinearExternalOperator):
    """The operator that :func:`~yonderdrake.SpectralFractionalLaplacian` returns.

    Assembly of the operator alone returns a
    :class:`firedrake.function.Function`. The first application builds the data
    that later applications reuse.
    """

    basis_name = "spectral"

    def _build_manager(self) -> ShiftedSolveManager:
        return ShiftedSolveManager(
            self.function_space(),
            self.operator_data["bcs"],
            self.operator_data["quadrature"],
            self.operator_data["shift_cache"],
            self.operator_data["shift_solver_parameters"],
            self.operator_data["mass_solver_parameters"],
        )

    def diagnostics(self) -> dict[str, Any]:
        """Return the sinc rule and the solver counters of the operator.

        Returns
        -------
        dict
            A new dictionary with the keys below.

        Notes
        -----
        ``num_nodes``
            The number of sinc nodes.
        ``step``
            The step of the sinc rule.
        ``log_shifts``
            A ``numpy.ndarray`` with the logarithm of the shift of each node.
        ``requested_truncation_target``
            The value of ``sinc_truncation_target``.
        ``effective_truncation_target``
            The target that the rule uses. It differs from the requested value
            only when that value is below the float64 machine epsilon.
        ``estimated_model_error``
            The truncation estimate of the rule that was built.
        ``shift_cache``
            ``'stream'`` or ``'all'``.
        ``cached_shift_solvers``
            The number of stored shifted solvers. It is zero under ``'stream'``.
        ``matrix_setups``
            The number of matrices set up: three under ``'stream'``, and the
            stored shifted solvers plus one under ``'all'``.
        ``matrix_assemblies``
            The number of matrix assemblies since the first application.
        ``applications``
            The number of applications of the operator.
        ``shift_solves``
            The number of shifted solves.
        ``cache_reuses``
            Under ``'all'``, the number of applications after the first. Zero
            under ``'stream'``.
        ``mass_solver_parameters``
            A copy of the PETSc options for the mass solve.
        ``minimum_neumann_shift``
            Without ``bcs``, the operator skips the solve of a node whose shift
            is below this value. With ``bcs``, the value is ``None``.

        The counters are zero before the first application.
        """
        manager = self.operator_data.get("manager")
        if manager is None:
            quadrature = self.operator_data["quadrature"]
            return {
                "num_nodes": quadrature.num_nodes,
                "step": quadrature.step,
                "log_shifts": quadrature.log_shifts.copy(),
                "requested_truncation_target": (quadrature.truncation_target),
                "effective_truncation_target": (quadrature.effective_truncation_target),
                "estimated_model_error": quadrature.estimated_model_error,
                "shift_cache": self.operator_data["shift_cache"],
                "cached_shift_solvers": 0,
                "matrix_setups": 0,
                "matrix_assemblies": 0,
                "applications": 0,
                "shift_solves": 0,
                "cache_reuses": 0,
                "mass_solver_parameters": dict(
                    self.operator_data["mass_solver_parameters"]
                ),
                "minimum_neumann_shift": (
                    None if self.operator_data["bcs"] else MINIMUM_NEUMANN_SHIFT
                ),
            }
        return manager.diagnostics()

    @assemble_method(1, (None, 0))
    def assemble_jacobian_adjoint_action(
        self,
        *,
        assembly_opts: Any = None,
    ) -> Cofunction:
        del assembly_opts
        manager = self._manager()
        return manager.primal_to_dual(
            manager.apply(
                manager.dual_to_primal(self.argument_slots()[0]),
            )
        )
