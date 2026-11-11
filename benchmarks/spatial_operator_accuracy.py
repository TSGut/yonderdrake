"""Measure the spectral sinc-truncation error against the analytic power."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "yonderdrake-matplotlib"),
)

from yonderdrake.spectral.sinc import positive_power_sinc


def _floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _spectral_action(rule: object, eigenvalues: np.ndarray) -> np.ndarray:
    negative_mask = rule.log_shifts <= 0.0
    negative_shifts = np.exp(rule.log_shifts[negative_mask])
    positive_inverse_shifts = np.exp(-rule.log_shifts[~negative_mask])
    negative = np.sum(
        rule.weights[negative_mask, None]
        * eigenvalues[None, :]
        / (negative_shifts[:, None] + eigenvalues[None, :]),
        axis=0,
    )
    positive = np.sum(
        rule.weights[~negative_mask, None]
        * eigenvalues[None, :]
        / (1.0 + positive_inverse_shifts[:, None] * eigenvalues[None, :]),
        axis=0,
    )
    return negative + positive


def _spectral_rows(targets: list[float], order: float) -> list[dict[str, object]]:
    eigenvalues = np.logspace(-2.0, 2.0, 161)
    exact = eigenvalues**order
    rows = []
    for target in targets:
        rule = positive_power_sinc(order, target)
        approximation = _spectral_action(rule, eigenvalues)
        rows.append(
            {
                "operator": "spectral",
                "control": "sinc_truncation_target",
                "control_value": target,
                "relative_error": float(np.max(np.abs(approximation / exact - 1.0))),
                "reference": "analytic scalar eigenvalue power",
                "reference_control": "",
                "order": order,
                "nodes": rule.num_nodes,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    enriched = [{**row, **metadata} for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(enriched[0]))
        writer.writeheader()
        writer.writerows(enriched)


def _plot(path: Path, rows: list[dict[str, object]], dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(6.0, 4.4))
    axis.loglog(
        [float(row["control_value"]) for row in rows],
        [float(row["relative_error"]) for row in rows],
        marker="o",
        linewidth=2.0,
    )
    axis.set_title("Spectral sinc representation")
    axis.set_xlabel("Truncation target")
    axis.set_ylabel("Relative error")
    axis.grid(alpha=0.3)
    axis.invert_xaxis()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sinc-targets",
        default="1e-2,5e-3,2e-3,1e-3,5e-4,2e-4,1e-4",
    )
    parser.add_argument("--order", type=float, default=0.58)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "benchmarks-output"
            / "spatial-operator-accuracy.csv"
        ),
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--plot-output",
        type=Path,
        help="write the figure somewhere other than beside the CSV",
    )
    parser.add_argument("--plot-dpi", type=int, default=220)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.no_plots and find_spec("matplotlib") is None:
        parser.error("plot output requires `python -m pip install -e '.[visual]'`")
    targets = _floats(args.sinc_targets)
    if args.smoke:
        targets = [1.0e-2]
    if not targets or min(targets) <= 0.0:
        parser.error("sinc targets must be positive")
    if not 0.0 < args.order < 1.0:
        parser.error("order must lie in (0, 1)")
    if args.plot_dpi < 72:
        parser.error("plot-dpi must be at least 72")

    rows = _spectral_rows(targets, args.order)
    _write_csv(args.output, rows)
    print(args.output)
    if not args.no_plots:
        plot_path = args.plot_output or args.output.with_suffix(".png")
        _plot(plot_path, rows, args.plot_dpi)
        print(plot_path)


if __name__ == "__main__":
    main()
