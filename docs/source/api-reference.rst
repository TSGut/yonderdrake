Detailed API reference
======================

This page is generated from Yonderdrake's public Python objects.

Time-memory operators
---------------------

.. automodule:: yonderdrake

Markers
~~~~~~~

.. autofunction:: yonderdrake.CaputoDerivative

.. autofunction:: yonderdrake.RiemannLiouvilleDerivative

.. autofunction:: yonderdrake.ExponentialMemory

.. autofunction:: yonderdrake.CaputoFabrizioOperator

Representations
~~~~~~~~~~~~~~~

.. autoclass:: yonderdrake.BirkSong
   :members: spectrum, describe
   :inherited-members:

.. autoclass:: yonderdrake.Cayley
   :members: power, spectrum, describe
   :inherited-members:

.. autoclass:: yonderdrake.Jacobi
   :members: sigma, rho, spectrum, describe

.. autoclass:: yonderdrake.Diethelm2008
   :members: spectrum, describe
   :inherited-members:

.. autoclass:: yonderdrake.SumOfExponentials
   :members:

.. autoclass:: yonderdrake.Diethelm2022
   :members:

.. autoclass:: yonderdrake.YuanAgrawal
   :members:

.. autoclass:: yonderdrake.SineDiffusive
   :members:

.. autoclass:: yonderdrake.FullHistory
   :members:

.. autoclass:: yonderdrake.LubichCQ
   :members:

.. autoclass:: yonderdrake.AlikhanovL21Sigma
   :members:

.. autoclass:: yonderdrake.FastObliviousCQ
   :members:

Spectra
~~~~~~~

The ``spectrum`` method of a representation returns one of these objects.

.. autoclass:: yonderdrake.time.representations.core.DiffusiveSpectrum

.. autoclass:: yonderdrake.time.representations.core.OscillatorSpectrum

.. autoclass:: yonderdrake.time.representations.core.ComplexContourSpectrum

Formulations and steppers
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: yonderdrake.Recurrence
   :members:

.. autoclass:: yonderdrake.AuxiliaryODE
   :members:

.. autoclass:: yonderdrake.Oscillator
   :members:

.. autofunction:: yonderdrake.TimeMemoryStepper

.. autoclass:: yonderdrake.ExponentialMemoryCompatibilityWarning

.. autoclass:: yonderdrake.ModeCountAdvisoryWarning

.. autoclass:: yonderdrake.StartingCorrectionAdvisoryWarning

.. _stepper-objects:

Stepper objects
~~~~~~~~~~~~~~~

:func:`~yonderdrake.TimeMemoryStepper` returns an object of one of the
classes below. Every class has the methods ``advance``, ``reset``,
``solver_stats``, ``invalidate_jacobian``, ``checkpoint_state``,
``restore_checkpoint``, ``save_checkpoint`` and ``load_checkpoint``. Every
class has the properties ``history``, ``term_values`` and
``transformed_residual``.

.. autoclass:: yonderdrake.time.stepper._ModalStepper()
   :members: advance, reset, history, term_histories, term_values,
             oscillator_velocities, term_oscillator_velocities,
             transformed_residual, solver_stats, invalidate_jacobian,
             checkpoint_state, restore_checkpoint, save_checkpoint,
             load_checkpoint

.. autoclass:: yonderdrake.time.auxiliary_ode.AuxiliaryODEStepper()
   :members: advance, reset, history, term_values, transformed_residual,
             mode_residuals, appctx, solver_stats, invalidate_jacobian,
             checkpoint_state, restore_checkpoint, save_checkpoint,
             load_checkpoint

.. autoclass:: yonderdrake.time.full_history.FullHistoryStepper()
   :members: advance, reset, history, term_values, transformed_residual,
             solver_stats, invalidate_jacobian, checkpoint_state,
             restore_checkpoint, save_checkpoint, load_checkpoint

.. autoclass:: yonderdrake.time.full_history.LubichCQStepper()
   :members: solver_stats

.. autoclass:: yonderdrake.time.full_history.AlikhanovL21SigmaStepper()
   :members: solver_stats

.. autoclass:: yonderdrake.time.fast_cq.FastObliviousCQStepper()
   :members: advance, reset, history, term_values, solver_stats,
             checkpoint_state, restore_checkpoint, save_checkpoint,
             load_checkpoint

Spatial operators
-----------------

.. autofunction:: yonderdrake.SpectralFractionalLaplacian

.. autofunction:: yonderdrake.RieszFractionalLaplacian

.. autofunction:: yonderdrake.RegionalFractionalLaplacian

.. autofunction:: yonderdrake.PeriodicFractionalLaplacian

.. _spatial-operator-objects:

Operator objects
~~~~~~~~~~~~~~~~

Each constructor above returns an object of one of the classes below.

.. autoclass:: yonderdrake.spectral._external.SpectralExternalOperator()
   :members: diagnostics, invalidate_cache

.. autoclass:: yonderdrake.riesz._external.RieszExternalOperator()
   :members: diagnostics, invalidate_cache

.. autoclass:: yonderdrake.periodic._external.PeriodicExternalOperator()
   :members: diagnostics, invalidate_cache

Actions on one simplex
~~~~~~~~~~~~~~~~~~~~~~

These functions evaluate the Riesz fractional Laplacian of a polynomial on one
triangle or tetrahedron. They do not need Firedrake. :ref:`riesz-simplex-action`
has an example.

.. autofunction:: yonderdrake.riesz.triangle_action.triangle_action

.. autofunction:: yonderdrake.riesz.triangle_action.triangle_action_many

.. autofunction:: yonderdrake.riesz.tetrahedron_action.tetrahedron_action

.. autofunction:: yonderdrake.riesz.tetrahedron_action.tetrahedron_action_many

.. autoclass:: yonderdrake.riesz.polynomial.MonomialPolynomial()
   :members: from_terms

.. autoclass:: yonderdrake.riesz.geometry.TriangleGeometry()
   :members: from_vertices

.. autoclass:: yonderdrake.riesz.geometry.TetrahedronGeometry()
   :members: from_vertices

.. autoclass:: yonderdrake.riesz.triangle_action.SingularPointError

Caputo-Wismer applications
---------------------------

.. automodule:: yonderdrake.applications

.. autoclass:: yonderdrake.applications.CaputoWismerMaterial
   :members:

.. autoclass:: yonderdrake.applications.SensorArray
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerStepper
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerSource
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerArraySource
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerImpedanceBoundary
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerPML
   :members:

.. autofunction:: yonderdrake.applications.ring_sensor_locations

.. autofunction:: yonderdrake.applications.sphere_sensor_locations

.. autoclass:: yonderdrake.applications.CaputoWismerModel
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerPropagation
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerInverseProblem
   :members:

.. autoclass:: yonderdrake.applications.CaputoWismerReconstruction
   :members:

.. autofunction:: yonderdrake.applications.reconstruct_initial_pressure

.. autoclass:: yonderdrake.applications.ReconstructionConvergenceWarning

.. autofunction:: yonderdrake.applications.time_reverse_sensor_data
