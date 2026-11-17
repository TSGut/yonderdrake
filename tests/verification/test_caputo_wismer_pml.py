"""Independent verification of the perfectly matched layer of the model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

fd = pytest.importorskip("firedrake")

from yonderdrake.applications import (  # noqa: E402
    CaputoWismerMaterial,
    CaputoWismerModel,
    CaputoWismerPML,
)


def _dense(matrix: object) -> np.ndarray:
    petsc_matrix = matrix.petscmat  # type: ignore[attr-defined]
    indptr, indices, data = petsc_matrix.getValuesCSR()
    shape = petsc_matrix.getSize()
    return sp.csr_matrix((data, indices, indptr), shape=shape).toarray()


def _box_mesh(dimension: int, cells: int, half_width: float) -> object:
    width = 2.0 * half_width
    mesh = (
        fd.RectangleMesh(cells, cells, width, width)
        if dimension == 2
        else fd.BoxMesh(cells, cells, cells, width, width, width)
    )
    mesh.coordinates.dat.data[:] -= half_width
    return mesh


def _cell_vertices(mesh: object) -> np.ndarray:
    coordinates = mesh.coordinates  # type: ignore[attr-defined]
    return np.asarray(coordinates.dat.data_ro)[coordinates.cell_node_map().values]


def _cell_function(cells: object, values: np.ndarray) -> object:
    function = fd.Function(cells)
    function.dat.data[cells.cell_node_list[:, 0]] = values  # type: ignore[attr-defined]
    return function


def _point_space(space: object) -> object:
    mesh = space.mesh()  # type: ignore[attr-defined]
    degree = 2 * (space.ufl_element().degree() - 1)  # type: ignore[attr-defined]
    element = fd.FiniteElement(
        "Quadrature", mesh.ufl_cell(), degree, quad_scheme="default"
    )
    return fd.FunctionSpace(mesh, element)


def _layer_system(
    space: object,
    sigma: tuple[object, ...],
    compressibility: object,
    inverse_density: object,
    *,
    integral_coupling: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    """Assemble ``M y' + A y = 0`` with the auxiliary fields at the points.

    The unknowns are the pressure, the velocity ``p'``, one auxiliary field
    for each axis on the points of the rule of degree ``2 (k - 1)``, and in 3D
    the time integral of the pressure. ``integral_coupling`` adds the term of
    the stretched coordinates that couples the auxiliary fields to the
    integral in 3D, which the reduced layer of the model drops.
    """
    dimension = len(sigma)
    points = _point_space(space)
    rule = fd.dx(degree=2 * (space.ufl_element().degree() - 1), scheme="default")  # type: ignore[attr-defined]
    p, w = fd.TrialFunction(space), fd.TestFunction(space)
    phi, tau = fd.TrialFunction(points), fd.TestFunction(points)
    size, point_size = space.dim(), points.dim()  # type: ignore[attr-defined]
    sizes = [size, size] + [point_size] * dimension + [size] * (dimension == 3)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    blocks = [slice(offsets[i], offsets[i + 1]) for i in range(len(sizes))]
    total = int(offsets[-1])
    mass = np.zeros((total, total))
    operator = np.zeros((total, total))

    def add(target: np.ndarray, row: int, column: int, form: object) -> None:
        target[blocks[row], blocks[column]] += _dense(fd.assemble(form, mat_type="aij"))

    pairs = sum(
        sigma[a] * sigma[b] for a in range(dimension) for b in range(a + 1, dimension)
    )
    add(mass, 0, 0, p * w * fd.dx)
    add(mass, 1, 1, compressibility * p * w * fd.dx)
    add(operator, 0, 1, -p * w * fd.dx)
    add(operator, 1, 1, sum(sigma) * compressibility * p * w * fd.dx)
    add(operator, 1, 0, pairs * compressibility * p * w * fd.dx)
    add(operator, 1, 0, inverse_density * fd.inner(fd.grad(p), fd.grad(w)) * fd.dx)
    integral = 2 + dimension
    if dimension == 3:
        product = sigma[0] * sigma[1] * sigma[2]
        add(mass, integral, integral, p * w * fd.dx)
        add(operator, integral, 0, -p * w * fd.dx)
        add(operator, 1, integral, product * compressibility * p * w * fd.dx)
    for axis in range(dimension):
        others = [sigma[b] for b in range(dimension) if b != axis]
        field = 2 + axis
        add(mass, field, field, phi * tau * rule)
        add(operator, field, field, sigma[axis] * phi * tau * rule)
        add(operator, 1, field, phi * w.dx(axis) * rule)
        add(
            operator,
            field,
            0,
            inverse_density * (sigma[axis] - sum(others)) * p.dx(axis) * tau * rule,
        )
        if dimension == 3 and integral_coupling:
            add(
                operator,
                field,
                integral,
                -inverse_density * others[0] * others[1] * p.dx(axis) * tau * rule,
            )
    return mass, operator, blocks


@pytest.mark.verification
@pytest.mark.parametrize(
    ("dimension", "cells", "degree"),
    [(2, 6, 1), (2, 4, 2), (2, 3, 4), (3, 3, 1)],
)
def test_layer_system_is_the_galerkin_form_of_the_layer(
    dimension: int,
    cells: int,
    degree: int,
) -> None:
    # With the mode exp(s t), the wave equation in the stretched coordinates of
    # the layer has the weak form
    #     s^2 prod_a(s_a) m p w + sum_a (prod_{b != a} s_b / s_a) d_a p d_a w / rho,
    # s_a = 1 + sigma_a / s. The reduced layer replaces prod_{b != a} s_b by
    # 1 + sum_{b != a} (s_b - 1), which is the same in 2D. The test eliminates
    # the auxiliary fields from s M + A and compares the result with a
    # separate assembly of this form. Damping and material are constant in
    # each cell, so the rule of the auxiliary fields integrates the gradient
    # term exactly.
    mesh = _box_mesh(dimension, cells, 1.0)
    space = fd.FunctionSpace(mesh, "CG", degree)
    cell_space = fd.FunctionSpace(mesh, "DG", 0)
    centroids = _cell_vertices(mesh).mean(axis=1)
    rng = np.random.default_rng(431 + 10 * dimension + degree)
    sigma = [
        np.where(
            np.abs(centroids[:, axis]) > 0.4,
            rng.uniform(1.0, 20.0, size=centroids.shape[0]),
            0.0,
        )
        for axis in range(dimension)
    ]
    left = (centroids[:, 0] < 0.1).astype(np.float64)
    parts = (
        (_cell_function(cell_space, left), 1.0, 1.0),
        (_cell_function(cell_space, 1.0 - left), 1.7, 1.3),
    )
    compressibility = sum(i / (density * c**2) for i, density, c in parts)
    inverse_density = sum(i / density for i, density, _ in parts)
    mass_matrix, operator, blocks = _layer_system(
        space,
        tuple(_cell_function(cell_space, values) for values in sigma),
        compressibility,
        inverse_density,
    )
    size = space.dim()
    front = np.arange(2 * size)
    rest = np.arange(2 * size, mass_matrix.shape[0])

    p, w = fd.TrialFunction(space), fd.TestFunction(space)
    weight = fd.Function(cell_space)
    mass_form = weight * compressibility * p * w * fd.dx
    gradient_forms = [
        weight * inverse_density * p.dx(axis) * w.dx(axis) * fd.dx
        for axis in range(dimension)
    ]

    def weighted(values: np.ndarray, form: object) -> np.ndarray:
        parts = []
        for part in (values.real, values.imag):
            weight.dat.data[cell_space.cell_node_list[:, 0]] = part
            parts.append(_dense(fd.assemble(form, mat_type="aij")))
        return parts[0] + 1j * parts[1]

    mass = _dense(fd.assemble(p * w * fd.dx, mat_type="aij"))
    for s in (0.7 + 2.3j, 0.05 + 9.0j):
        system = s * mass_matrix + operator
        eliminated = system[np.ix_(front, front)] - system[
            np.ix_(front, rest)
        ] @ np.linalg.solve(system[np.ix_(rest, rest)], system[np.ix_(rest, front)])

        stretch = [1.0 + values / s for values in sigma]
        product = np.prod(stretch, axis=0)
        # The system holds the form as the pair p' = v and an equation for v.
        # The equation for v carries the part s (s + sum_a sigma_a) m p w of
        # the mass term on v, and the remainder on p.
        on_velocity = weighted(s + sum(sigma), mass_form)
        on_pressure = weighted(s**2 * product - s * (s + sum(sigma)), mass_form)
        for axis in range(dimension):
            others = sum(stretch[b] - 1.0 for b in range(dimension) if b != axis)
            on_pressure = on_pressure + weighted(
                (1.0 + others) / stretch[axis], gradient_forms[axis]
            )
        expected = np.block([[s * mass, -mass], [on_pressure, on_velocity]])
        assert np.linalg.norm(eliminated - expected) <= 1.0e-12 * np.linalg.norm(
            expected
        )


def _box_layer(
    dimension: int, cells: int, half_width: float, layer_cells: float
) -> tuple[object, CaputoWismerPML]:
    mesh = _box_mesh(dimension, cells, half_width)
    inner = half_width - layer_cells * (2.0 * half_width / cells)
    pml = CaputoWismerPML.box(mesh, ((-inner, inner),) * dimension, reference_speed=1.0)
    return mesh, pml


def _trapezoidal_step(
    mass: np.ndarray, operator: np.ndarray, dt: float, outer: np.ndarray
) -> np.ndarray:
    left = mass / dt + 0.5 * operator
    right = mass / dt - 0.5 * operator
    # The pressure is zero on the outer boundary.
    left[outer, :] = 0.0
    left[outer, outer] = 1.0
    right[outer, :] = 0.0
    return np.linalg.solve(left, right)


@pytest.mark.verification
@pytest.mark.parametrize(
    ("dimension", "cells", "degree"),
    [(2, 6, 1), (2, 4, 3), (2, 3, 4), (3, 3, 2)],
)
def test_model_step_is_the_trapezoidal_rule_of_the_layer_system(
    dimension: int,
    cells: int,
    degree: int,
) -> None:
    # The model eliminates the auxiliary fields from the solve. One step of the
    # model from a random state must equal one step of the trapezoidal rule
    # for the whole system, with the smooth damping profile of the box and two
    # materials. The materials are constant in each cell, so that both sides
    # integrate them exactly.
    mesh, pml = _box_layer(dimension, cells, 1.5, 1.0)
    space = fd.FunctionSpace(mesh, "CG", degree)
    cell_space = fd.FunctionSpace(mesh, "DG", 0)
    centroids = _cell_vertices(mesh).mean(axis=1)
    left = _cell_function(cell_space, (centroids[:, 0] < 0.1).astype(np.float64))
    parts = ((left, 1.0, 1.0), (1.0 - left, 1.7, 1.3))
    materials = tuple(
        CaputoWismerMaterial(
            indicator=indicator,
            density=density,
            wave_speed=speed,
            damping=0.0,
            alpha=0.5,
        )
        for indicator, density, speed in parts
    )
    dt = 0.02
    model = CaputoWismerModel(
        space, materials=materials, dt=dt, num_steps=1, num_modes=2, pml=pml
    )
    mass, operator, blocks = _layer_system(
        space,
        pml.damping,
        sum(i / (density * c**2) for i, density, c in parts),
        sum(i / density for i, density, _ in parts),
    )
    outer = np.asarray(model._outer_nodes)
    step = _trapezoidal_step(mass, operator, dt, outer)

    rng = np.random.default_rng(97 + 10 * dimension + degree)
    state = rng.standard_normal(mass.shape[0])
    state[outer] = 0.0
    current, velocity = fd.Function(space), fd.Function(space)
    current.dat.data[:] = state[blocks[0]]
    velocity.dat.data[:] = state[blocks[1]]
    auxiliaries, integral = model._new_pml_state()
    for axis, auxiliary in enumerate(auxiliaries):
        auxiliary.dat.data[:] = state[blocks[2 + axis]]
    if integral is not None:
        integral.dat.data[:] = state[blocks[2 + dimension]]
    size = space.dim()
    modes = tuple(np.zeros((c.decay.size, size)) for c in model._recurrence)
    memory = tuple(np.zeros((2, size)) for _ in model._recurrence)
    pressure, next_velocity, next_auxiliaries, next_integral = model._solve_pml_step(
        current, np.zeros(size), velocity, modes, memory, auxiliaries, integral, 0
    )
    result = np.concatenate(
        [pressure.dat.data_ro, next_velocity.dat.data_ro]
        + [auxiliary.dat.data_ro for auxiliary in next_auxiliaries]
        + ([] if next_integral is None else [next_integral.dat.data_ro])
    )
    expected = step @ state
    assert np.linalg.norm(result - expected) <= 1.0e-11 * np.linalg.norm(expected)


@pytest.mark.verification
@pytest.mark.parametrize(
    ("dimension", "cells", "degree"),
    [
        (2, 8, 1),
        (2, 8, 2),
        (2, 8, 3),
        pytest.param(2, 8, 4, marks=pytest.mark.slow),
        pytest.param(3, 5, 1, marks=pytest.mark.slow),
    ],
)
def test_layer_step_has_no_growing_mode(
    dimension: int,
    cells: int,
    degree: int,
) -> None:
    # The layer is two cells wide on every side. Without sources and without
    # attenuation, one step is y -> G y. A mode grows when an eigenvalue of G
    # is outside the unit circle.
    half_width = 1.0 if dimension == 2 else 1.25
    mesh, pml = _box_layer(dimension, cells, half_width, 2.0)
    space = fd.FunctionSpace(mesh, "CG", degree)
    mass, operator, _ = _layer_system(space, pml.damping, 1.0, 1.0)
    outer = fd.DirichletBC(space, 0.0, "on_boundary").nodes
    step = _trapezoidal_step(mass, operator, 0.02, outer)
    keep = np.ones(step.shape[0], dtype=bool)
    keep[outer] = False
    # The eigenvalue 1 of the static states is defective, and rounding moves
    # it by about 1e-8. A growing mode of a layer one cell wide at degree 4
    # in 2D, with four times this damping, is outside the circle by 1e-2.
    assert np.max(np.abs(np.linalg.eigvals(step[np.ix_(keep, keep)]))) <= 1.0 + 1.0e-6


@pytest.mark.verification
@pytest.mark.slow
def test_reduced_layer_has_no_growing_mode_on_unstructured_tetrahedra() -> None:
    # Unstructured tetrahedra of size 0.5 on [-1.5, 1.5]^3 from
    # data/pml-box-3d.geo, and a layer 0.5 wide. On this mesh the layer of the
    # stretched coordinates grows at a rate of about 0.2 per unit time, while
    # regular meshes hide the growth. The reduced layer of the model has no
    # growing mode.
    mesh = fd.Mesh(str(Path(__file__).parent / "data" / "pml-box-3d.msh"))
    space = fd.FunctionSpace(mesh, "CG", 1)
    pml = CaputoWismerPML.box(mesh, ((-1.0, 1.0),) * 3, reference_speed=1.0)
    outer = fd.DirichletBC(space, 0.0, "on_boundary").nodes
    largest = {}
    for integral_coupling in (True, False):
        mass, operator, _ = _layer_system(
            space, pml.damping, 1.0, 1.0, integral_coupling=integral_coupling
        )
        step = _trapezoidal_step(mass, operator, 0.02, outer)
        keep = np.ones(step.shape[0], dtype=bool)
        keep[outer] = False
        largest[integral_coupling] = np.max(
            np.abs(np.linalg.eigvals(step[np.ix_(keep, keep)]))
        )
    assert largest[True] > 1.0 + 1.0e-3
    assert largest[False] <= 1.0 + 1.0e-6
