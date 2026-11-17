"""Damped waves on a dragon-shaped 2D domain with three damping laws.

The script solves ``u_tt - c^2 Delta u - b Delta D u = 0`` with zero Dirichlet
values three times. ``D`` is the first time derivative in the classical
Kelvin-Voigt row. ``D`` is a Caputo derivative of order 0.58 or 0.82 in the two
rows with Caputo's fractional Kelvin-Voigt damping, the model of Wismer.

The fractional rows use ``CaputoWismerStepper`` with ``density=1`` and
``damping=b/c^2``. The classical row uses the same Newmark update with a
centred first difference in the damping term.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "yonderdrake-matplotlib"),
)
import matplotlib
import numpy as np

matplotlib.use("Agg")

try:
    from ._gallery_path import add_gallery_path  # type: ignore[import-not-found]
except ImportError:
    from _gallery_path import add_gallery_path  # type: ignore[no-redef]

add_gallery_path()

from _visual_data import save_plot_csv  # noqa: E402
from _visual_mpi import gather_p1_animation_data  # noqa: E402
from _visual_style import (  # noqa: E402
    BLUE,
    CORAL,
    INK,
    PAPER,
    configure_matplotlib,
    output_directory,
    signature,
    time_counter,
)
from matplotlib import animation, colors, ticker, tri  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402


def dragon_outline() -> np.ndarray:
    """Return a detailed side-profile dragon silhouette."""
    return np.asarray(
        [
            # Tapered tail and a ridge of dorsal spines.
            (-3.92, 0.04),
            (-3.73, 0.17),
            (-3.55, 0.31),
            (-3.33, 0.44),
            (-3.08, 0.55),
            (-2.87, 0.60),
            (-2.72, 0.83),
            (-2.60, 0.62),
            (-2.40, 0.91),
            (-2.26, 0.66),
            (-2.03, 0.96),
            (-1.88, 0.72),
            (-1.66, 0.91),
            (-1.48, 0.96),
            # A bat-like wing with several articulated fingers.
            (-1.91, 2.49),
            (-1.59, 2.30),
            (-1.29, 2.08),
            (-1.00, 1.84),
            (-0.76, 1.66),
            (-0.43, 2.89),
            (-0.30, 2.58),
            (-0.23, 2.25),
            (-0.17, 1.88),
            (-0.11, 1.59),
            (0.70, 2.49),
            (0.61, 2.18),
            (0.54, 1.89),
            (0.44, 1.61),
            (0.31, 1.37),
            (0.47, 1.10),
            (0.72, 1.13),
            # Neck crest, swept horns, brow, and muzzle.
            (0.91, 1.35),
            (1.08, 1.62),
            (1.11, 2.20),
            (1.31, 1.94),
            (1.57, 2.50),
            (1.55, 1.96),
            (1.91, 2.25),
            (1.78, 1.78),
            (2.03, 1.74),
            (2.18, 1.58),
            (2.45, 1.55),
            (2.60, 1.70),
            (2.69, 1.48),
            (2.96, 1.42),
            (3.27, 1.36),
            (3.56, 1.28),
            (3.84, 1.13),
            (3.66, 1.02),
            # Deep mouth notch followed by the lower jaw.
            (3.32, 1.00),
            (3.01, 0.96),
            (2.76, 0.88),
            (3.04, 0.84),
            (3.34, 0.75),
            (3.70, 0.63),
            (3.91, 0.49),
            (3.68, 0.41),
            (3.37, 0.43),
            (3.06, 0.48),
            (2.79, 0.56),
            (2.51, 0.53),
            (2.28, 0.39),
            (2.08, 0.20),
            # Chest, foreleg, four small claws, and wrist spur.
            (1.90, 0.05),
            (1.72, -0.12),
            (1.64, -0.42),
            (1.72, -0.77),
            (1.94, -1.05),
            (2.23, -1.14),
            (2.04, -1.23),
            (2.30, -1.34),
            (2.01, -1.35),
            (1.82, -1.50),
            (1.70, -1.32),
            (1.46, -1.40),
            (1.61, -1.18),
            (1.39, -0.98),
            (1.22, -0.67),
            (0.91, -0.57),
            (0.64, -0.55),
            # Belly, powerful rear leg, ankle spur, and hind claws.
            (0.39, -0.67),
            (0.25, -0.96),
            (0.34, -1.24),
            (0.58, -1.50),
            (0.37, -1.47),
            (0.20, -1.63),
            (0.05, -1.47),
            (-0.18, -1.55),
            (-0.01, -1.31),
            (-0.21, -1.08),
            (-0.37, -0.76),
            (-0.67, -0.66),
            (-0.95, -0.61),
            (-1.11, -0.84),
            (-1.03, -1.10),
            (-0.83, -1.36),
            (-1.06, -1.31),
            (-1.24, -1.45),
            (-1.36, -1.27),
            (-1.60, -1.32),
            (-1.42, -1.11),
            (-1.55, -0.88),
            (-1.67, -0.56),
            # Underside of the body and tail.
            (-1.94, -0.45),
            (-2.22, -0.35),
            (-2.50, -0.24),
            (-2.79, -0.12),
            (-3.07, -0.02),
            (-3.34, 0.03),
            (-3.61, 0.03),
        ],
        dtype=np.float64,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[2] / "demo-output"),
    )
    parser.add_argument(
        "--mesh",
        type=Path,
        help="Gmsh mesh; defaults to the committed dragon mesh",
    )
    parser.add_argument("--dt", type=float, default=0.0015625)
    parser.add_argument(
        "--steps-per-frame",
        type=int,
        default=8,
        help="number of timesteps between two frames of the animation",
    )
    parser.add_argument("--final-time", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument(
        "--degree",
        type=int,
        choices=(1, 2),
        default=2,
        help="CG degree for the solve; output is sampled at mesh vertices",
    )
    args = parser.parse_args()
    if args.steps_per_frame < 1:
        parser.error("--steps-per-frame must be at least 1")

    import firedrake as fd

    from yonderdrake.applications import CaputoWismerMaterial, CaputoWismerStepper

    configure_matplotlib(plt)
    destination = output_directory(args.output)
    caputo_orders = (0.58, 0.82)
    wave_speed = 1.85
    damping = 0.055
    mesh_path = args.mesh or (
        Path(__file__).resolve().parent.parent / "meshes" / "dragon.msh"
    )
    outline_points = dragon_outline()
    outline = np.vstack((outline_points, outline_points[0]))
    mesh = fd.Mesh(str(mesh_path))
    communicator = mesh.comm
    space = fd.FunctionSpace(mesh, "CG", args.degree)
    output_view = (
        None
        if args.degree == 1
        else fd.Function(fd.FunctionSpace(mesh, "CG", 1), name="p1_output_view")
    )

    def p1_snapshot(field: Any) -> np.ndarray:
        if output_view is None:
            return np.asarray(field.dat.data_ro).copy()
        return np.asarray(output_view.interpolate(field).dat.data_ro).copy()

    x, y = fd.SpatialCoordinate(mesh)
    throat_radius_squared = (x - 1.82) ** 2 + (y - 0.72) ** 2
    initial_expression = 1.45 * fd.exp(-17.0 * throat_radius_squared) - 0.72 * fd.exp(
        -4.8 * throat_radius_squared
    )
    classical_name = "Classical"
    fractional_orders = {
        rf"Caputo  $D_C^{{{order:.2f}}}$": order for order in caputo_orders
    }
    model_names = (classical_name, *fractional_orders)
    boundary_condition = fd.DirichletBC(space, 0.0, "on_boundary")
    fields = {}
    for name in model_names:
        fields[name] = fd.Function(space, name=name).interpolate(initial_expression)
        boundary_condition.apply(fields[name])
    time = fd.Constant(0.0)
    step_size = fd.Constant(args.dt)
    solver_parameters = (
        {
            "snes_type": "ksponly",
            "ksp_type": "cg",
            "ksp_rtol": 1.0e-9,
            "pc_type": "gamg",
        }
        if communicator.size > 1
        else {
            "snes_type": "ksponly",
            "ksp_type": "preonly",
            "pc_type": "lu",
        }
    )

    # The stepper divides the equation by c^2: its mass term is 1/(rho c^2)
    # and its damping term is damping/rho, so rho = 1 and damping = b/c^2.
    fractional_steppers = {
        name: CaputoWismerStepper(
            fields[name],
            time,
            step_size,
            materials=(
                CaputoWismerMaterial(
                    indicator=fd.Constant(1.0),
                    density=1.0,
                    wave_speed=wave_speed,
                    damping=damping / wave_speed**2,
                    alpha=order,
                ),
            ),
            bcs=boundary_condition,
            solver_parameters=solver_parameters,
        )
        for name, order in fractional_orders.items()
    }

    # A Caputo marker needs 0 < alpha < 1, so the classical row writes the
    # stepper's update by hand: the Newmark second difference, the stiffness
    # average with weights 1/4, 1/2, 1/4, and a centred first difference.
    classical = fields[classical_name]
    classical_previous = classical.copy(deepcopy=True)
    # The start level of the stepper does not contain the damping term, and
    # all rows have the same initial data, so the classical row copies it.
    classical_older = classical.copy(deepcopy=True)
    classical_older.assign(next(iter(fractional_steppers.values())).older)
    test = fd.TestFunction(space)
    classical_residual = (
        fd.inner(
            (classical - 2.0 * classical_previous + classical_older) / step_size**2,
            test,
        )
        / wave_speed**2
        * fd.dx
        + fd.inner(
            fd.grad(
                0.25 * classical + 0.5 * classical_previous + 0.25 * classical_older
            ),
            fd.grad(test),
        )
        * fd.dx
        + damping
        / wave_speed**2
        * fd.inner(
            fd.grad((classical - classical_older) / (2.0 * step_size)),
            fd.grad(test),
        )
        * fd.dx
    )
    classical_solver = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(
            classical_residual,
            classical,
            bcs=boundary_condition,
        ),
        solver_parameters=solver_parameters,
    )

    times = [0.0]
    histories = {name: [p1_snapshot(field)] for name, field in fields.items()}
    number_of_steps = round(args.final_time / args.dt)
    for index in range(1, number_of_steps + 1):
        classical_solver.solve()
        classical_older.assign(classical_previous)
        classical_previous.assign(classical)
        for stepper in fractional_steppers.values():
            stepper.advance()
        time.assign(index * args.dt)
        if index % args.steps_per_frame == 0:
            times.append(float(time))
            for name, field in fields.items():
                histories[name].append(p1_snapshot(field))

    history_arrays = {name: np.asarray(values) for name, values in histories.items()}
    gathered = gather_p1_animation_data(mesh, history_arrays, communicator)
    if communicator.rank != 0:
        communicator.barrier()
        return
    assert gathered is not None
    coordinates, cells, history_arrays = gathered
    triangulation = tri.Triangulation(
        coordinates[:, 0],
        coordinates[:, 1],
        cells,
    )
    all_values = np.concatenate(
        [values.reshape(-1) for values in history_arrays.values()]
    )
    value_limit = max(float(np.max(np.abs(all_values))), 1.0e-8)
    pressure_norm = colors.SymLogNorm(
        linthresh=0.03 * value_limit,
        vmin=-value_limit,
        vmax=value_limit,
        base=10,
    )
    x_min, y_min = outline.min(axis=0)
    x_max, y_max = outline.max(axis=0)
    x_padding = 0.04 * (x_max - x_min)
    y_padding = 0.05 * (y_max - y_min)

    # Plane waves exp(i(kx - omega t)) of the continuous equation have
    # k = omega / sqrt(c^2 + b (-i omega)^alpha). The panel plots Im k.
    frequencies = np.geomspace(0.04, 8.0, 180)
    slope_region = frequencies <= 0.8
    attenuation_curves = []
    for label, order, color in (
        ("Classical", 1.0, INK),
        (rf"Caputo  $\alpha={caputo_orders[0]:.2f}$", caputo_orders[0], CORAL),
        (rf"Caputo  $\alpha={caputo_orders[1]:.2f}$", caputo_orders[1], BLUE),
    ):
        wave_numbers = frequencies / np.sqrt(
            wave_speed**2 + damping * (-1j * frequencies) ** order
        )
        attenuation = np.imag(wave_numbers)
        slope = float(
            np.polyfit(
                np.log(frequencies[slope_region]),
                np.log(attenuation[slope_region]),
                deg=1,
            )[0]
        )
        attenuation_curves.append((label, color, attenuation, slope))

    data_path = destination / "time-derivative-dragon-wave-data.csv.gz"
    save_plot_csv(
        data_path,
        times=times,
        coordinates=coordinates,
        cells=cells,
        fields=history_arrays,
        metadata={
            "demo": "time-derivative-dragon-wave",
            "equation": ("u_tt-c^2 Delta u-b Delta D_t^alpha u=0"),
            "operators": model_names,
            "caputo_orders": caputo_orders,
            "wave_speed": wave_speed,
            "damping": damping,
            "dt": args.dt,
            "steps_per_frame": args.steps_per_frame,
            "final_time": args.final_time,
            "fps": args.fps,
            "element_degree": args.degree,
            "mesh": mesh_path.name,
            "mpi_ranks": communicator.size,
            "pressure_limit": value_limit,
            "pressure_linthresh": pressure_norm.linthresh,
            "attenuation_slopes": {
                label: slope
                for label, _color, _attenuation, slope in attenuation_curves
            },
        },
        anatomy=(
            outline,
            np.ones(outline.shape[0], dtype=np.uint8),
        ),
        series={
            f"{label}:attenuation": (frequencies, attenuation)
            for label, _color, attenuation, _slope in attenuation_curves
        },
    )

    figure = plt.figure(figsize=(17.0, 14.0), facecolor=PAPER)
    grid = figure.add_gridspec(
        3,
        3,
        left=0.065,
        right=0.885,
        bottom=0.085,
        top=0.765,
        width_ratios=(0.84, 1.00, 1.16),
        hspace=0.23,
        wspace=0.20,
    )
    figure.suptitle(
        "Damped waves on the dragon",
        x=0.040,
        y=0.973,
        ha="left",
        color=INK,
        fontsize=25,
        fontweight="bold",
    )
    figure.text(
        0.041,
        0.923,
        (
            rf"$c={wave_speed:g}$,  $b={damping:g}$,  "
            rf"$\Delta t={args.dt:g}$,  "
            f"{coordinates.shape[0]:,} vertices"
        ),
        color=INK,
        fontsize=24,
    )
    figure.text(
        0.041,
        0.875,
        (
            r"$u_{tt}-c^2\Delta u-b\Delta\mathcal{D}_t u=0,"
            r"\qquad \mathcal{D}_t\in"
            rf"\{{\partial_t,D_C^{{{caputo_orders[0]:.2f}}},"
            rf"D_C^{{{caputo_orders[1]:.2f}}}\}},"
            r"\qquad u|_{\partial\Omega}=0$"
        ),
        color=INK,
        fontsize=26,
    )
    figure.text(
        0.041,
        0.833,
        (
            r"$u(\mathbf{x},0)=1.45e^{-17r^2}-0.72e^{-4.8r^2},"
            r"\quad u_t(\mathbf{x},0)=0,"
            r"\quad r^2=(x-1.82)^2+(y-0.72)^2$"
        ),
        color=INK,
        fontsize=22,
    )
    surfaces = []
    surface_axes = []
    heatmaps = []
    diagnostic_axis = figure.add_subplot(grid[:, 2])
    diagnostic_axis.text(
        0.5,
        1.015,
        "plane-wave attenuation",
        transform=diagnostic_axis.transAxes,
        ha="center",
        color=INK,
        fontsize=24,
    )
    diagnostic_axis.set_xlabel(r"angular frequency  $\omega$")
    diagnostic_axis.set_ylabel(
        r"attenuation  $\operatorname{Im}k$",
        labelpad=12,
    )
    diagnostic_axis.yaxis.set_label_position("right")
    diagnostic_axis.yaxis.tick_right()
    diagnostic_axis.grid(True, which="both", alpha=0.18)
    initial_values = history_arrays[model_names[0]][0]
    for row, _name in enumerate(model_names):
        surface_axis = figure.add_subplot(grid[row, 0], projection="3d")
        heatmap_axis = figure.add_subplot(grid[row, 1])
        surface = surface_axis.plot_trisurf(
            coordinates[:, 0],
            coordinates[:, 1],
            initial_values,
            triangles=cells,
            cmap="viridis",
            norm=pressure_norm,
            shade=False,
            antialiased=False,
            linewidth=0.0,
        )
        heatmap = heatmap_axis.tripcolor(
            triangulation,
            initial_values,
            shading="gouraud",
            cmap="viridis",
            norm=pressure_norm,
        )
        heatmap_axis.plot(
            outline[:, 0],
            outline[:, 1],
            color=INK,
            linewidth=0.8,
            alpha=0.80,
        )
        surface_axis.set_xlim(x_min - x_padding, x_max + x_padding)
        surface_axis.set_ylim(y_min - y_padding, y_max + y_padding)
        surface_axis.set_zlim(-value_limit, value_limit)
        surface_axis.set_box_aspect(
            (x_max - x_min, 0.88 * (y_max - y_min), 3.65),
            zoom=1.27,
        )
        surface_axis.view_init(elev=31, azim=-66)
        surface_axis.set_axis_off()
        heatmap_axis.set_xlim(x_min - x_padding, x_max + x_padding)
        heatmap_axis.set_ylim(y_min - y_padding, y_max + y_padding)
        heatmap_axis.set_aspect("equal")
        heatmap_axis.set_axis_off()
        if row == 0:
            surface_axis.text2D(
                0.5,
                1.02,
                "graph of u",
                transform=surface_axis.transAxes,
                ha="center",
                color=INK,
                fontsize=24,
            )
            heatmap_axis.text(
                0.5,
                1.02,
                "heatmap of u",
                transform=heatmap_axis.transAxes,
                ha="center",
                color=INK,
                fontsize=24,
            )
        surface_axes.append(surface_axis)
        surfaces.append(surface)
        heatmaps.append(heatmap)

    for axis, name in zip(surface_axes, model_names, strict=True):
        position = axis.get_position()
        figure.text(
            0.027,
            0.5 * (position.y0 + position.y1),
            name,
            rotation=90,
            ha="center",
            va="center",
            color=INK,
            fontsize=24,
        )

    for label, color, attenuation, slope in attenuation_curves:
        diagnostic_axis.loglog(
            frequencies,
            attenuation,
            color=color,
            linewidth=3.2,
            alpha=0.94,
            label=rf"{label}  ($m={slope:.2f}$)",
        )
    diagnostic_axis.legend(
        loc="upper left",
        title=r"$m$: fitted slope for $\omega\leq 0.8$",
        title_fontsize=14,
        fontsize=14,
        frameon=False,
        handlelength=2.1,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.35,
    )
    colorbar_axis = figure.add_axes((0.270, 0.040, 0.300, 0.012))
    pressure_colorbar = figure.colorbar(
        heatmaps[0],
        cax=colorbar_axis,
        orientation="horizontal",
        label="u",
    )
    pressure_colorbar.set_ticks((-value_limit, 0.0, value_limit))
    pressure_colorbar.formatter = ticker.FuncFormatter(
        lambda value, _position: f"{value:.2g}"
    )
    pressure_colorbar.update_ticks()
    pressure_colorbar.ax.xaxis.set_label_position("top")
    signature(figure)
    time_label = time_counter(figure)
    times_array = np.asarray(times)

    def update(frame: int):
        artists = []
        for row, name in enumerate(model_names):
            values = history_arrays[name][frame]
            triangle_values = values[cells]
            vertices = np.concatenate(
                (
                    coordinates[cells],
                    triangle_values[:, :, None],
                ),
                axis=2,
            )
            surfaces[row].set_verts(vertices)
            surfaces[row].set_array(triangle_values.mean(axis=1))
            surfaces[row].set_clim(pressure_norm.vmin, pressure_norm.vmax)
            heatmaps[row].set_array(values)
            heatmaps[row].set_clim(pressure_norm.vmin, pressure_norm.vmax)
            artists.extend((surfaces[row], heatmaps[row]))
        time_label.set_text(f"t = {times_array[frame]:.3f}")
        artists.append(time_label)
        return artists

    movie = animation.FuncAnimation(
        figure,
        update,
        frames=len(times),
        interval=1000 / args.fps,
        blit=False,
    )
    gif_path = destination / "time-derivative-dragon-wave.gif"
    movie.save(
        gif_path,
        writer=animation.PillowWriter(fps=args.fps),
        dpi=120,
    )
    plt.close(figure)

    print(gif_path)
    print(data_path)
    print(f"mesh: {coordinates.shape[0]} vertices, {cells.shape[0]} triangles")
    for name in model_names:
        print(f"{name}: final peak {np.max(np.abs(history_arrays[name][-1])):.6e}")
    for name, stepper in fractional_steppers.items():
        print(name, stepper.solver_stats())
    communicator.barrier()


if __name__ == "__main__":
    main()
