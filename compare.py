#!/usr/bin/env python3
"""Compare Chorin solver benchmarks across finite-element pairs and experiments.

Expected directory layout:

    benchmark_runs/
        P2P1/
            serial_pressure_no_preconditioner/
                results_1/
                    simulation_stats.csv
                    mesh_stats.csv
                    ...
                results_2/
                    ...
            serial_pressure_incomplete_cholesky/
                results_1/
                    ...
        P1MINI/
            serial_pressure_no_preconditioner/
                results_1/
                    ...

The script creates only two plots:
  1. Total simulation time versus mesh size h.
  2. Average time per timestep versus total number of DOFs.

All measurements are also written to comparison_summary.csv.

Dependencies:
    pip install pandas matplotlib

Example:
    python compare_experiments.py ./benchmark_runs
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR_RE = re.compile(r"^results_(\d+)$", re.IGNORECASE)


def clean_name(value: object) -> str:
    """Normalize CSV headers, including headers such as '*calls*'."""
    return str(value).replace("\ufeff", "").strip().strip("*").strip()


def normalized(value: object) -> str:
    """Case- and punctuation-insensitive form used for CSV field matching."""
    return re.sub(r"[^a-z0-9]+", "", clean_name(value).lower())


def read_csv(path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError,
        UnicodeError,
    ) as exc:
        warnings.warn(f"Skipping {path}: {exc}")
        return None

    if frame.empty:
        return None

    frame.columns = [clean_name(column) for column in frame.columns]
    frame = frame.dropna(axis=0, how="all").reset_index(drop=True)
    return frame if not frame.empty else None


def result_directories(experiment_dir: Path) -> dict[str, Path]:
    """Return the results_N directories directly inside an experiment folder."""
    found: dict[str, Path] = {}
    for child in experiment_dir.iterdir():
        if child.is_dir():
            match = RESULTS_DIR_RE.match(child.name)
            if match:
                found[match.group(1)] = child
    return found


def discover_experiments(root: Path) -> list[tuple[str, Path]]:
    """Discover (finite-element pair, experiment directory) entries."""
    if not root.is_dir():
        raise FileNotFoundError(
            f"Benchmark root does not exist or is not a directory: {root}"
        )

    discovered: list[tuple[str, Path]] = []
    for pair_dir in sorted(
        (p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.lower()
    ):
        for experiment_dir in sorted(
            (p for p in pair_dir.iterdir() if p.is_dir()), key=lambda p: p.name.lower()
        ):
            if result_directories(experiment_dir):
                discovered.append((pair_dir.name, experiment_dir))

    if not discovered:
        raise ValueError(
            f"No benchmark experiments found under {root}. Expected the structure "
            "<root>/<finite-element-pair>/<experiment>/results_N/."
        )
    return discovered


def as_number(value: object) -> float | None:
    try:
        number = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


def metric_row(frame: pd.DataFrame | None, metric_name: str) -> pd.Series | None:
    """Find a row by its 'metric' field, ignoring case and punctuation."""
    if frame is None:
        return None
    metric_column = next((c for c in frame.columns if normalized(c) == "metric"), None)
    if metric_column is None:
        return None
    wanted = normalized(metric_name)
    matches = frame[frame[metric_column].map(normalized) == wanted]
    return matches.iloc[0] if not matches.empty else None


def value_from_metric(
    frame: pd.DataFrame | None,
    metric_name: str,
    preferred_columns: tuple[str, ...],
) -> float | None:
    row = metric_row(frame, metric_name)
    if row is None:
        return None
    by_normalized_name = {normalized(column): column for column in row.index}
    for preferred in preferred_columns:
        column = by_normalized_name.get(normalized(preferred))
        if column is not None:
            value = as_number(row[column])
            if value is not None:
                return value
    # Support simple metric,value CSVs as a fallback.
    value_column = by_normalized_name.get("value")
    if value_column is not None:
        return as_number(row[value_column])
    return None


def mesh_value(frame: pd.DataFrame | None, metric_name: str) -> float | None:
    """Read a scalar mesh metric from the usual metric,value format."""
    return value_from_metric(frame, metric_name, ("value",))


def read_result_summary(
    pair_name: str,
    experiment_name: str,
    mesh_id: str,
    result_dir: Path,
) -> dict[str, object]:
    simulation = read_csv(result_dir / "simulation_stats.csv")
    mesh = read_csv(result_dir / "mesh_stats.csv")

    total_time_ms = value_from_metric(
        simulation,
        "total_computational_time",
        ("total_ms", "average_ms", "value"),
    )
    timestep_time_ms = value_from_metric(
        simulation,
        "time_per_timestep",
        ("average_ms", "total_ms", "value"),
    )

    # If average_ms is absent, estimate the average from total_ms / calls.
    if timestep_time_ms is None:
        timestep_row = metric_row(simulation, "time_per_timestep")
        if timestep_row is not None:
            fields = {normalized(column): column for column in timestep_row.index}
            total_column = fields.get("totalms")
            calls_column = fields.get("calls")
            if total_column is not None and calls_column is not None:
                total = as_number(timestep_row[total_column])
                calls = as_number(timestep_row[calls_column])
                if total is not None and calls is not None and calls > 0:
                    timestep_time_ms = total / calls

    h = mesh_value(mesh, "h")
    ndofs = mesh_value(mesh, "NDOFS")
    if ndofs is None:
        velocity_dofs = mesh_value(mesh, "NV")
        pressure_dofs = mesh_value(mesh, "np")
        if velocity_dofs is not None and pressure_dofs is not None:
            ndofs = velocity_dofs + pressure_dofs

    if total_time_ms is None:
        warnings.warn(
            f"Could not find total_computational_time in {result_dir}/simulation_stats.csv"
        )
    if timestep_time_ms is None:
        warnings.warn(
            f"Could not find time_per_timestep in {result_dir}/simulation_stats.csv"
        )
    if h is None:
        warnings.warn(f"Could not find h in {result_dir}/mesh_stats.csv")
    if ndofs is None:
        warnings.warn(
            f"Could not find NDOFS (or NV + np) in {result_dir}/mesh_stats.csv"
        )

    return {
        "finite_element_pair": pair_name,
        "experiment": experiment_name,
        "mesh_id": mesh_id,
        "h": h,
        "NDOFS": ndofs,
        "total_computational_time_ms": total_time_ms,
        "average_time_per_timestep_ms": timestep_time_ms,
        "result_directory": str(result_dir),
    }


def collect_summaries(experiments: list[tuple[str, Path]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair_name, experiment_dir in experiments:
        result_dirs = result_directories(experiment_dir)
        for mesh_id, result_dir in sorted(
            result_dirs.items(), key=lambda item: int(item[0])
        ):
            rows.append(
                read_result_summary(pair_name, experiment_dir.name, mesh_id, result_dir)
            )

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError(
            "No results_N directories were found in the discovered experiments."
        )
    return summary


def plot_by_pair(
    summary: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: Path,
    invert_x: bool = False,
) -> bool:
    """Create one compact figure, with one panel for each finite-element pair."""
    valid = summary.dropna(subset=[x_column, y_column]).copy()
    if valid.empty:
        warnings.warn(f"No usable values for plot '{title}'. Skipping it.")
        return False

    pairs = sorted(valid["finite_element_pair"].unique(), key=str.lower)
    fig_width = max(6.0, 5.2 * len(pairs))
    fig, axes = plt.subplots(
        1, len(pairs), figsize=(fig_width, 4.8), sharey=True, squeeze=False
    )
    axes_flat = axes[0]

    for ax, pair_name in zip(axes_flat, pairs):
        pair_data = valid[valid["finite_element_pair"] == pair_name]
        experiments = sorted(pair_data["experiment"].unique(), key=str.lower)

        for experiment_name in experiments:
            run = pair_data[pair_data["experiment"] == experiment_name].copy()
            run = run.sort_values(x_column)
            ax.plot(
                run[x_column],
                run[y_column],
                marker="o",
                linewidth=1.8,
                markersize=5,
                label=experiment_name,
            )

        ax.set_title(pair_name)
        ax.set_xlabel(x_label)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
        ax.legend(fontsize="small")
        if invert_x:
            ax.invert_xaxis()

        # A log x-axis is useful for DOFs and for h spanning multiple scales.
        x_values = pair_data[x_column].dropna()
        if (
            len(x_values)
            and (x_values > 0).all()
            and x_values.max() / x_values.min() >= 10
        ):
            ax.set_xscale("log")

    axes_flat[0].set_ylabel(y_label)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare solver performance across finite-element pairs and experiments."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Top-level directory containing finite-element-pair folders (e.g. P2P1, P1MINI).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: ROOT/fe_pair_comparison).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()

    try:
        experiments = discover_experiments(root)
        summary = collect_summaries(experiments)

        output_dir = args.output
        if output_dir is None:
            output_dir = root / "fe_pair_comparison"
        elif not output_dir.is_absolute():
            output_dir = Path.cwd() / output_dir
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        summary = summary.sort_values(
            ["finite_element_pair", "experiment", "h", "mesh_id"],
            na_position="last",
        )
        summary.to_csv(output_dir / "comparison_summary.csv", index=False)

        plots_dir = output_dir / "plots"
        # Display total time in seconds, while preserving milliseconds in CSV.
        summary_for_total = summary.copy()
        summary_for_total["total_computational_time_s"] = (
            summary_for_total["total_computational_time_ms"] / 1000.0
        )
        total_plot = plot_by_pair(
            summary=summary_for_total,
            x_column="h",
            y_column="total_computational_time_s",
            x_label="Mesh size h",
            y_label="Total computational time (s)",
            title="Total simulation time versus mesh size",
            output_path=plots_dir / "total_time_vs_h.png",
            invert_x=True,
        )

        timestep_plot = plot_by_pair(
            summary=summary,
            x_column="NDOFS",
            y_column="average_time_per_timestep_ms",
            x_label="Total degrees of freedom",
            y_label="Average time per timestep (ms)",
            title="Per-timestep cost versus problem size",
            output_path=plots_dir / "timestep_time_vs_dofs.png",
        )

        print("\nComparison complete.")
        print(f"  Finite-element pairs: {summary['finite_element_pair'].nunique()}")
        print(f"  Experiments:          {len(experiments)}")
        print(f"  Mesh result folders:  {len(summary)}")
        print(
            f"  Plots created:        {int(total_plot) + int(timestep_plot)} (maximum 2)"
        )
        print(f"  Summary CSV:          {output_dir / 'comparison_summary.csv'}")
        print(f"  Plots:                {plots_dir}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
