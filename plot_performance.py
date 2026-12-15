#!/usr/bin/env python3
"""Generate diagnostic plots for one NSFEM results_N directory.

Usage:
    python3 plot_performance.py PATH/TO/results_1

The directory must contain the CSV files produced by the C++ benchmark:
    mesh_stats.csv
    performance_stats.csv
    cg_iteration_stats.csv
    matrix_stats.csv
    simulation_stats.csv

Plots are written to PATH/TO/results_1/plots.
"""

from __future__ import annotations

import argparse
import re
import warnings
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Argument parsing and paths
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simulation performance plots for one results directory."
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Path to a results_N directory containing the simulation CSV files.",
    )
    return parser.parse_args()


args = parse_args()
BASE = args.results_dir.expanduser().resolve()

if not BASE.is_dir():
    raise FileNotFoundError(f"Results directory does not exist: {BASE}")

OUTPUT = BASE / "plots"
OUTPUT.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# General CSV helpers
# -----------------------------------------------------------------------------


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize CSV headers, including headers such as '*calls*'."""
    df.columns = [str(column).strip().replace("*", "") for column in df.columns]
    return df


def read_key_value(filename: str) -> dict[str, float]:
    """Read a two-column metric,value CSV such as mesh_stats.csv."""
    path = BASE / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    df = clean_columns(pd.read_csv(path))
    if len(df.columns) < 2:
        raise ValueError(f"Expected at least two columns in {path}")

    key_column, value_column = df.columns[:2]
    result: dict[str, float] = {}
    for key, value in df[[key_column, value_column]].itertuples(index=False, name=None):
        if pd.isna(key) or pd.isna(value):
            continue
        try:
            result[str(key).strip()] = float(value)
        except (TypeError, ValueError):
            warnings.warn(f"Ignoring non-numeric value for {key!r} in {path}")

    return result


def read_table(filename: str) -> pd.DataFrame:
    """Read a table whose first column contains a 'metric' identifier."""
    path = BASE / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    df = clean_columns(pd.read_csv(path))
    if "metric" not in df.columns:
        raise ValueError(f"Expected a 'metric' column in {path}")

    df["metric"] = df["metric"].astype(str).str.strip()
    df = df.set_index("metric")
    return df.apply(pd.to_numeric, errors="coerce")


def read_matrix_stats() -> pd.DataFrame:
    """Read matrix statistics in either key/value or conventional wide format.

    Supported key/value layout:
        key,value
        name,M
        rows,100
        ...
        name,A
        rows,100
        ...

    Supported wide layout:
        name,rows,cols,nnz,sparsity_percent,memory_bytes
        M,100,100,500,5,10000
        ...
    """
    path = BASE / "matrix_stats.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    df = clean_columns(pd.read_csv(path))
    if df.empty:
        raise ValueError(f"Matrix statistics file is empty: {path}")

    required = ["name", "rows", "cols", "nnz", "sparsity_percent", "memory_bytes"]

    # Conventional one-row-per-matrix format.
    if set(required).issubset(df.columns):
        matrices = df[required].copy()
    else:
        # Repeated key/value records, where each "name" starts a matrix record.
        if len(df.columns) < 2:
            raise ValueError(f"Unrecognized matrix statistics format in {path}")

        records: list[dict[str, object]] = []
        current: dict[str, object] | None = None
        key_column, value_column = df.columns[:2]

        for key, value in df[[key_column, value_column]].itertuples(
            index=False, name=None
        ):
            if pd.isna(key):
                continue

            key = str(key).strip()
            if key == "name":
                if current is not None:
                    records.append(current)
                current = {"name": str(value).strip()}
            elif current is not None:
                current[key] = value

        if current is not None:
            records.append(current)

        matrices = pd.DataFrame(records)
        missing = [column for column in required if column not in matrices.columns]
        if missing:
            raise ValueError(
                f"Missing matrix statistics columns in {path}: {', '.join(missing)}"
            )
        matrices = matrices[required].copy()

    for column in required[1:]:
        matrices[column] = pd.to_numeric(matrices[column], errors="coerce")

    matrices = matrices.dropna(subset=["name", "nnz", "memory_bytes"])
    if matrices.empty:
        raise ValueError(f"No valid matrix records found in {path}")

    return matrices


def read_simulation_stats() -> tuple[pd.DataFrame, dict[str, float]]:
    """Read the two sections in simulation_stats.csv.

    Section 1 contains timing statistics. Section 2 contains simulation
    parameters. Sections are separated by a blank line.
    """
    path = BASE / "simulation_stats.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    content = path.read_text(encoding="utf-8-sig")
    sections = [
        section.strip()
        for section in re.split(r"\r?\n[ \t]*\r?\n", content.strip())
        if section.strip()
    ]

    if len(sections) < 2:
        raise ValueError(
            f"Expected timing statistics and simulation parameters sections in {path}"
        )

    timing = clean_columns(pd.read_csv(StringIO(sections[0])))
    if "metric" not in timing.columns:
        raise ValueError(f"The first section of {path} must contain a 'metric' column")
    timing["metric"] = timing["metric"].astype(str).str.strip()
    timing = timing.set_index("metric").apply(pd.to_numeric, errors="coerce")

    parameters_df = clean_columns(pd.read_csv(StringIO(sections[1])))
    if not {"parameter", "value"}.issubset(parameters_df.columns):
        raise ValueError(
            f"The second section of {path} must contain 'parameter' and 'value' columns"
        )

    parameters_df["parameter"] = parameters_df["parameter"].astype(str).str.strip()
    parameters = pd.to_numeric(
        parameters_df.set_index("parameter")["value"], errors="coerce"
    )
    parameters = parameters.dropna().to_dict()

    return timing, parameters


def require_metric(
    frame: pd.DataFrame, metric: str, required_columns: tuple[str, ...]
) -> pd.Series:
    """Fetch one metric row and verify its required fields are present."""
    if metric not in frame.index:
        raise KeyError(f"Metric {metric!r} is missing from the relevant CSV file")

    row = frame.loc[metric]
    missing = [column for column in required_columns if column not in row.index]
    if missing:
        raise KeyError(f"Metric {metric!r} is missing column(s): {', '.join(missing)}")
    return row


def parameter_value(parameters: dict[str, float], name: str) -> float:
    if name not in parameters:
        raise KeyError(
            f"Simulation parameter {name!r} is missing from simulation_stats.csv"
        )
    return float(parameters[name])


# -----------------------------------------------------------------------------
# Load benchmark data
# -----------------------------------------------------------------------------

mesh = read_key_value("mesh_stats.csv")
performance = read_table("performance_stats.csv")
cg = read_table("cg_iteration_stats.csv")
matrices = read_matrix_stats()
simulation_timing, simulation_parameters = read_simulation_stats()

executed_steps = int(parameter_value(simulation_parameters, "steps"))
simulation_dt = parameter_value(simulation_parameters, "dt")
if executed_steps <= 0:
    raise ValueError(f"Invalid executed step count: {executed_steps}")
if simulation_dt <= 0:
    raise ValueError(f"Invalid simulation timestep: {simulation_dt}")

simulated_physical_time = executed_steps * simulation_dt


# -----------------------------------------------------------------------------
# 1. Computational cost breakdown
# -----------------------------------------------------------------------------

phase_names = [
    "convection_assembly",
    "convection_spmv",
    "convection_operator",
    "predictor_rhs_assembly",
    "predictor_solve",
    "pressure_rhs_assembly",
    "pressure_solve",
    "corrector_rhs_assembly",
    "corrector_solve",
]

labels = {
    "mass_matrix_assembly": "Mass matrix assembly",
    "pressure_stiffness_assembly": "Pressure stiffness assembly",
    "velocity_stiffness_assembly": "Velocity stiffness assembly",
    "divergence_assembly": "Divergence assembly",
    "gradient_assembly": "Gradient assembly",
    "convection_assembly": "Convection Assembly",
    "convection_spmv": "Convection SpMV",
    "convection_operator": "Convection operator (matrix-free)",
    "predictor_rhs_assembly": "Predictor RHS",
    "predictor_solve": "Predictor CG solve",
    "pressure_rhs_assembly": "Pressure RHS",
    "pressure_solve": "Pressure CG solve",
    "corrector_rhs_assembly": "Corrector RHS",
    "corrector_solve": "Corrector CG solve",
}

available_phases = [name for name in phase_names if name in performance.index]
phase = performance.loc[available_phases].copy()

if phase.empty:
    warnings.warn(
        "No recognized recurring solver phases found; skipping timing breakdown."
    )
else:
    if "total_ms" not in phase.columns:
        raise KeyError("performance_stats.csv must contain a 'total_ms' column")

    # Use accumulated time, not average invocation time. This remains correct
    # even when an operation is called a different number of times per step.
    phase_total_ms = phase["total_ms"].sum()
    if not np.isfinite(phase_total_ms) or phase_total_ms <= 0:
        raise ValueError("Invalid total time for the selected instrumented phases.")

    phase["share_percent"] = phase["total_ms"] / phase_total_ms * 100.0
    phase["per_timestep_ms"] = phase["total_ms"] / executed_steps
    phase = phase.sort_values("per_timestep_ms", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    phase_labels = [labels.get(name, name) for name in phase.index]
    ax.barh(phase_labels, phase["per_timestep_ms"])
    ax.invert_yaxis()

    for index, (_, row) in enumerate(phase.iterrows()):
        ax.text(
            row["per_timestep_ms"],
            index,
            f"  {row['per_timestep_ms']:.3f} ms ({row['share_percent']:.1f}%)",
            va="center",
        )

    ax.set_xlabel("Accumulated phase time per executed timestep (ms)")
    ax.set_title("Chorin: Instrumented Computational Cost per Timestep")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, phase["per_timestep_ms"].max() * 1.5)
    plt.tight_layout()
    plt.savefig(OUTPUT / "timing_breakdown.png", dpi=180)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. CG iteration statistics
# -----------------------------------------------------------------------------

solver_names = [
    "predictor_iterations",
    "pressure_iterations",
    "corrector_iterations",
]
solver_labels = {
    "predictor_iterations": "Predictor",
    "pressure_iterations": "Pressure",
    "corrector_iterations": "Corrector",
}

available_solvers = [name for name in solver_names if name in cg.index]
if not available_solvers:
    warnings.warn("No CG iteration records found; skipping CG iteration plot.")
    solvers = cg.iloc[0:0].copy()
else:
    solvers = cg.loc[available_solvers].copy()
    if not {"iterations", "calls"}.issubset(solvers.columns):
        raise KeyError(
            "cg_iteration_stats.csv must contain 'iterations' and 'calls' columns"
        )

    calls = solvers["calls"].replace(0, np.nan)
    means = solvers["iterations"] / calls
    valid = means.notna() & np.isfinite(means)
    solvers = solvers.loc[valid].copy()
    means = means.loc[valid]

    if solvers.empty:
        warnings.warn(
            "CG iteration records have no valid calls; skipping CG iteration plot."
        )
    else:
        x = np.arange(len(solvers))
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x, means.to_numpy())

        if {"min_iterations", "max_iterations"}.issubset(solvers.columns):
            minimum = solvers["min_iterations"].to_numpy(dtype=float)
            maximum = solvers["max_iterations"].to_numpy(dtype=float)
            mean_values = means.to_numpy(dtype=float)
            lower_error = np.maximum(0.0, mean_values - minimum)
            upper_error = np.maximum(0.0, maximum - mean_values)
            ax.errorbar(
                x,
                mean_values,
                yerr=np.vstack([lower_error, upper_error]),
                fmt="none",
                capsize=6,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([solver_labels.get(name, name) for name in solvers.index])
        ax.set_ylabel("CG iterations per solve")
        ax.set_title("Conjugate Gradient Iteration Statistics")

        for index, mean in enumerate(means.to_numpy(dtype=float)):
            ax.text(index, mean, f"{mean:.2f}", ha="center", va="bottom")

        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT / "cg_iterations.png", dpi=180)
        plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Sparse matrix nonzero counts
# -----------------------------------------------------------------------------

matrix_plot = matrices.sort_values("nnz", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(matrix_plot["name"], matrix_plot["nnz"])
ax.invert_yaxis()

for index, (_, row) in enumerate(matrix_plot.iterrows()):
    ax.text(
        row["nnz"],
        index,
        f"  {row['nnz']:,.0f} nnz | {row['sparsity_percent']:.3f}% sparse",
        va="center",
    )

ax.set_xlabel("Number of nonzero entries")
ax.set_title("Sparse Matrix Structure")
ax.set_xlim(0, matrix_plot["nnz"].max() * 1.55)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "matrix_nonzeros.png", dpi=180)
plt.close(fig)


# -----------------------------------------------------------------------------
# 4. Sparse matrix memory requirements
# -----------------------------------------------------------------------------

matrix_plot = matrices.sort_values("memory_bytes", ascending=False)
memory_mib = matrix_plot["memory_bytes"] / (1024**2)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(matrix_plot["name"], memory_mib)
ax.invert_yaxis()

for index, value in enumerate(memory_mib):
    ax.text(value, index, f"  {value:.2f} MiB", va="center")

ax.set_xlabel("Estimated matrix storage (MiB)")
ax.set_title("Sparse Matrix Storage Requirements")
ax.set_xlim(0, memory_mib.max() * 1.4)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "matrix_memory.png", dpi=180)
plt.close(fig)


# -----------------------------------------------------------------------------
# 5. Per-timestep runtime
# -----------------------------------------------------------------------------

step_stats = require_metric(
    simulation_timing,
    "time_per_timestep",
    ("average_ms", "min_ms", "max_ms", "calls"),
)

step_average = float(step_stats["average_ms"])
step_minimum = float(step_stats["min_ms"])
step_maximum = float(step_stats["max_ms"])
step_calls = int(step_stats["calls"])

if not (0 <= step_minimum <= step_average <= step_maximum):
    raise ValueError(
        "Invalid timestep runtime statistics: expected 0 <= min <= average <= max."
    )

fig, ax = plt.subplots(figsize=(9, 4))
ax.errorbar(
    step_average,
    0,
    xerr=np.array([[step_average - step_minimum], [step_maximum - step_average]]),
    fmt="o",
    capsize=7,
    markersize=9,
    linewidth=2,
)

ax.text(
    step_maximum * 1.03 if step_maximum > 0 else 0.01,
    0,
    (
        f"Mean: {step_average:.3f} ms\n"
        f"Min:  {step_minimum:.3f} ms\n"
        f"Max:  {step_maximum:.3f} ms"
    ),
    va="center",
)
ax.set_yticks([0])
ax.set_yticklabels(["Timestep"])
ax.set_ylim(-0.6, 0.6)
ax.set_xlabel("Execution time (ms)")
ax.set_title(f"Per-Timestep Runtime (n = {step_calls:,})")
ax.set_xlim(0, max(step_maximum * 1.65, 0.1))
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "timestep_runtime.png", dpi=180)
plt.close(fig)


# -----------------------------------------------------------------------------
# 6. Computational time versus simulated physical time
# -----------------------------------------------------------------------------

total_stats = require_metric(
    simulation_timing, "total_computational_time", ("total_ms",)
)
total_computational_seconds = float(total_stats["total_ms"]) / 1000.0

if not np.isfinite(total_computational_seconds) or total_computational_seconds <= 0:
    raise ValueError("Total computational time must be positive.")

simulation_speed_ratio = simulated_physical_time / total_computational_seconds

runtime_labels = ["Computational time", "Simulated physical time"]
runtime_values = [total_computational_seconds, simulated_physical_time]
runtime_plot = pd.Series(runtime_values, index=runtime_labels).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(runtime_plot.index, runtime_plot.values)

for index, value in enumerate(runtime_plot.values):
    ax.text(value, index, f"  {value:.3f} s", va="center")

ax.set_xlabel("Time (seconds)")
ax.set_title("Computational Runtime vs Simulated Physical Time")
ax.set_xlim(0, runtime_plot.max() * 1.35)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "simulation_runtime.png", dpi=180)
plt.close(fig)


# -----------------------------------------------------------------------------
# 7. Numerical and performance summary
# -----------------------------------------------------------------------------


def mesh_value(name: str) -> float | None:
    value = mesh.get(name)
    return None if value is None else float(value)


def print_mesh_value(label: str, key: str, integer: bool = False) -> None:
    value = mesh_value(key)
    if value is None:
        print(f"{label:<17} N/A")
    elif integer:
        print(f"{label:<17} {int(value):,}")
    else:
        print(f"{label:<17} {value:g}")


print("\n========== MESH INFORMATION ==========")
print_mesh_value("Triangles:", "n_triangles", integer=True)
print_mesh_value("Velocity DOFs:", "NV", integer=True)
print_mesh_value("Pressure DOFs:", "np", integer=True)
print_mesh_value("Total DOFs:", "NDOFS", integer=True)
print_mesh_value("Mesh size h:", "h")
print_mesh_value("Mesh dt:", "dt")
print(f"{'Simulation dt:':<17} {simulation_dt:.8g} s")
print_mesh_value("Planned steps:", "n_dt", integer=True)
print(f"{'Executed steps:':<17} {executed_steps:,}")
print(f"{'Simulated time:':<17} {simulated_physical_time:.4f} s")

mesh_dt = mesh_value("dt")
if mesh_dt is not None and not np.isclose(simulation_dt, mesh_dt):
    print("WARNING: Simulation dt differs from mesh_stats.csv!")


print("\n========== COMPUTATIONAL PERFORMANCE ==========")
if not phase.empty:
    total_measured_ms = float(phase["total_ms"].sum())
    phase_total_per_step = float(phase["per_timestep_ms"].sum())
    print(f"Selected instrumented operations: {total_measured_ms / 1000.0:.3f} s")
    print(
        f"Selected instrumented operations per timestep: "
        f"{phase_total_per_step:.3f} ms/step"
    )
    print("\nOperation contributions (share of selected instrumented time):")
    for name, row in phase.sort_values("share_percent", ascending=False).iterrows():
        print(
            f"{labels.get(name, name):<25s} "
            f"{row['per_timestep_ms']:9.3f} ms/step "
            f"({row['share_percent']:5.1f}%)"
        )
else:
    print("No recognized recurring solver phases were available.")


print("\n========== SIMULATION RUNTIME ==========")
print(f"Average timestep runtime: {step_average:.3f} ms")
print(f"Minimum timestep runtime: {step_minimum:.3f} ms")
print(f"Maximum timestep runtime: {step_maximum:.3f} ms")
print(f"Total computational time: {total_computational_seconds:.3f} s")
print(
    f"Simulation throughput: {executed_steps / total_computational_seconds:.2f} steps/s"
)
print(f"Simulation/computation ratio: {simulation_speed_ratio:.3f}x")


print("\n========== CG SOLVERS ==========")
if solvers.empty:
    print("No valid CG iteration records were available.")
else:
    for name, row in solvers.iterrows():
        mean = float(row["iterations"] / row["calls"])
        minimum = row.get("min_iterations", np.nan)
        maximum = row.get("max_iterations", np.nan)
        min_text = "N/A" if pd.isna(minimum) else str(int(minimum))
        max_text = "N/A" if pd.isna(maximum) else str(int(maximum))
        print(f"{name:<25s} avg={mean:.3f}, min={min_text}, max={max_text}")


print("\n========== MATRIX INFORMATION ==========")
print(f"Number of matrices: {len(matrices)}")
print(f"Total reported nonzeros: {int(matrices['nnz'].sum()):,}")
print(
    "Sum of reported matrix storage: "
    f"{matrices['memory_bytes'].sum() / (1024**2):.2f} MiB"
)


# -----------------------------------------------------------------------------
# Generated plots
# -----------------------------------------------------------------------------

print("\nGenerated plots:")
for plot_file in sorted(OUTPUT.glob("*.png")):
    print(f"  {plot_file.name}")

print(f"\nPlots saved in: {OUTPUT}")
