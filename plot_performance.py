from pathlib import Path
from io import StringIO
import re
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Configuration
# --------------------------------------------------

parser = argparse.ArgumentParser(description="Generate simulation result plots.")

parser.add_argument(
    "mesh_id",
    type=int,
    help="Mesh identifier (e.g. 1, 2, 3)",
)

args = parser.parse_args()

BASE = Path(__file__).resolve().parent / f"results_{args.mesh_id}"

if not BASE.exists():
    raise FileNotFoundError(f"Results directory does not exist: {BASE}")

OUTPUT = BASE / "plots"
OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CSV readers
# --------------------------------------------------


def clean_columns(df):
    df.columns = [str(c).strip().replace("*", "") for c in df.columns]

    return df


def read_key_value(filename):
    df = clean_columns(pd.read_csv(BASE / filename))

    return {str(k).strip(): float(v) for k, v in df.itertuples(index=False, name=None)}


def read_table(filename):
    df = clean_columns(pd.read_csv(BASE / filename))

    df["metric"] = df["metric"].astype(str).str.strip()
    df = df.set_index("metric")

    return df.apply(pd.to_numeric, errors="coerce")


def read_matrix_stats():
    df = clean_columns(pd.read_csv(BASE / "matrix_stats.csv"))

    records = []
    current = None

    for key, value in df.itertuples(index=False, name=None):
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

    numeric_columns = [
        "rows",
        "cols",
        "nnz",
        "sparsity_percent",
        "memory_bytes",
    ]

    for col in numeric_columns:
        matrices[col] = pd.to_numeric(matrices[col])

    return matrices


def read_simulation_stats():
    """
    Reads simulation_stats.csv, which contains two CSV sections:

    1. Timing statistics
    2. Simulation parameters
    """

    path = BASE / "simulation_stats.csv"

    content = path.read_text(encoding="utf-8")

    sections = [
        section.strip()
        for section in re.split(r"\n\s*\n", content.strip())
        if section.strip()
    ]

    if len(sections) != 2:
        raise ValueError(
            "Expected two CSV sections in simulation_stats.csv "
            "(timing statistics and simulation parameters)."
        )

    # ----------------------------------------------
    # Timing statistics
    # ----------------------------------------------

    timing = clean_columns(pd.read_csv(StringIO(sections[0])))

    timing["metric"] = timing["metric"].astype(str).str.strip()
    timing = timing.set_index("metric")

    timing = timing.apply(pd.to_numeric, errors="coerce")

    # ----------------------------------------------
    # Simulation parameters
    # ----------------------------------------------

    parameters = clean_columns(pd.read_csv(StringIO(sections[1])))

    parameters["parameter"] = parameters["parameter"].astype(str).str.strip()

    parameters = parameters.set_index("parameter")["value"]

    parameters = pd.to_numeric(parameters, errors="coerce")

    return timing, parameters.to_dict()


# --------------------------------------------------
# Load data
# --------------------------------------------------

mesh = read_key_value("mesh_stats.csv")

performance = read_table("performance_stats.csv")
cg = read_table("cg_iteration_stats.csv")

matrices = read_matrix_stats()

simulation_timing, simulation_parameters = read_simulation_stats()


# --------------------------------------------------
# 1. Computational cost breakdown
# --------------------------------------------------

phase_names = [
    "convection_assembly",
    "predictor_rhs_assembly",
    "predictor_solve",
    "pressure_rhs_assembly",
    "pressure_solve",
    "corrector_rhs_assembly",
    "corrector_solve",
]

phase = performance.loc[
    [name for name in phase_names if name in performance.index]
].copy()

# Percentage of all individually timed recurring operations.
phase_total = phase["average_ms"].sum()

if phase_total <= 0:
    raise ValueError("Invalid total average phase execution time.")

phase["share_percent"] = phase["average_ms"] / phase_total * 100

phase = phase.sort_values("average_ms", ascending=False)

labels = {
    "mass_matrix_assembly": "Mass matrix assembly",
    "pressure_stiffness_assembly": "Pressure stiffness assembly",
    "velocity_stiffness_assembly": "Velocity stiffness assembly",
    "divergence_assembly": "Divergence assembly",
    "gradient_assembly": "Gradient assembly",
    "convection_assembly": "Convection assembly",
    "predictor_rhs_assembly": "Predictor RHS",
    "predictor_solve": "Predictor CG solve",
    "pressure_rhs_assembly": "Pressure RHS",
    "pressure_solve": "Pressure CG solve",
    "corrector_rhs_assembly": "Corrector RHS",
    "corrector_solve": "Corrector CG solve",
}

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh([labels.get(name, name) for name in phase.index], phase["average_ms"])

ax.invert_yaxis()

for i, (_, row) in enumerate(phase.iterrows()):
    ax.text(
        row["average_ms"],
        i,
        f"  {row['average_ms']:.2f} ms ({row['share_percent']:.1f}%)",
        va="center",
    )

ax.set_xlabel("Average execution time (ms)")
ax.set_title("Chorin: Computational Cost Breakdown per Timestep")
ax.grid(axis="x", alpha=0.3)

ax.set_xlim(0, phase["average_ms"].max() * 1.5)

plt.tight_layout()
plt.savefig(OUTPUT / "timing_breakdown.png", dpi=180)
plt.close()


# --------------------------------------------------
# 2. CG iteration statistics
# --------------------------------------------------

solver_names = [
    "predictor_iterations",
    "pressure_iterations",
    "corrector_iterations",
]

solvers = cg.loc[solver_names].copy()

# Calculate exact averages instead of relying on
# potentially integer-truncated CSV averages.
means = solvers["iterations"] / solvers["calls"]

minimum = solvers["min_iterations"]
maximum = solvers["max_iterations"]

x = np.arange(len(solver_names))

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(x, means)

ax.errorbar(
    x,
    means,
    yerr=np.array(
        [
            means - minimum,
            maximum - means,
        ]
    ),
    fmt="none",
    capsize=6,
)

ax.set_xticks(x)
ax.set_xticklabels(
    [
        "Predictor",
        "Pressure",
        "Corrector",
    ]
)

ax.set_ylabel("CG iterations")
ax.set_title("Conjugate Gradient Iteration Statistics")

for i, mean in enumerate(means):
    ax.text(
        i,
        mean + 2,
        f"{mean:.2f}",
        ha="center",
    )

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT / "cg_iterations.png", dpi=180)
plt.close()


# --------------------------------------------------
# 3. Sparse matrix nonzero counts
# --------------------------------------------------

matrix_plot = matrices.sort_values("nnz", ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(matrix_plot["name"], matrix_plot["nnz"])

ax.invert_yaxis()

for i, (_, row) in enumerate(matrix_plot.iterrows()):
    ax.text(
        row["nnz"],
        i,
        f"  {row['nnz']:,.0f} nnz | {row['sparsity_percent']:.3f}% sparse",
        va="center",
    )

ax.set_xlabel("Number of nonzero entries")
ax.set_title("Sparse Matrix Structure")

ax.set_xlim(0, matrix_plot["nnz"].max() * 1.55)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT / "matrix_nonzeros.png", dpi=180)
plt.close()


# --------------------------------------------------
# 4. Sparse matrix memory requirements
# --------------------------------------------------

matrix_plot = matrices.sort_values("memory_bytes", ascending=False)

memory_mib = matrix_plot["memory_bytes"] / (1024**2)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(matrix_plot["name"], memory_mib)

ax.invert_yaxis()

for i, value in enumerate(memory_mib):
    ax.text(
        value,
        i,
        f"  {value:.2f} MiB",
        va="center",
    )

ax.set_xlabel("Estimated matrix storage (MiB)")
ax.set_title("Sparse Matrix Storage Requirements")

ax.set_xlim(0, memory_mib.max() * 1.4)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT / "matrix_memory.png", dpi=180)
plt.close()


# --------------------------------------------------
# 5. Per-timestep runtime
# --------------------------------------------------

step_stats = simulation_timing.loc["time_per_timestep"]

step_average = step_stats["average_ms"]
step_minimum = step_stats["min_ms"]
step_maximum = step_stats["max_ms"]
step_calls = int(step_stats["calls"])

if not step_minimum <= step_average <= step_maximum:
    raise ValueError("Invalid timestep runtime statistics.")

fig, ax = plt.subplots(figsize=(9, 4))

ax.errorbar(
    step_average,
    0,
    xerr=np.array(
        [
            [step_average - step_minimum],
            [step_maximum - step_average],
        ]
    ),
    fmt="o",
    capsize=7,
    markersize=9,
    linewidth=2,
)

ax.text(
    step_maximum * 1.03,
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

ax.set_xlim(0, step_maximum * 1.65)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT / "timestep_runtime.png", dpi=180)
plt.close()


# --------------------------------------------------
# 6. Computational time vs simulated physical time
# --------------------------------------------------

total_stats = simulation_timing.loc["total_computational_time"]

total_computational_seconds = total_stats["total_ms"] / 1000.0

simulation_dt = float(simulation_parameters["dt"])
executed_steps = int(simulation_parameters["steps"])

simulated_physical_time = executed_steps * simulation_dt

if total_computational_seconds <= 0:
    raise ValueError("Total computational time must be positive.")

simulation_speed_ratio = simulated_physical_time / total_computational_seconds

runtime_labels = [
    "Computational time",
    "Simulated physical time",
]

runtime_values = [
    total_computational_seconds,
    simulated_physical_time,
]

runtime_plot = pd.Series(
    runtime_values,
    index=runtime_labels,
).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(runtime_plot.index, runtime_plot.values)

for i, value in enumerate(runtime_plot.values):
    ax.text(
        value,
        i,
        f"  {value:.3f} s",
        va="center",
    )

ax.set_xlabel("Time (seconds)")

ax.set_title("Computational Runtime vs Simulated Physical Time")

ax.set_xlim(0, runtime_plot.max() * 1.35)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT / "simulation_runtime.png", dpi=180)
plt.close()


# --------------------------------------------------
# 7. Numerical summary
# --------------------------------------------------

print("\n========== MESH INFORMATION ==========")

print(f"Triangles:       {int(mesh['n_triangles']):,}")

print(f"Velocity DOFs:   {int(mesh['NV']):,}")

print(f"Pressure DOFs:   {int(mesh['np']):,}")

print(f"Total DOFs:      {int(mesh['NDOFS']):,}")

print(f"Mesh size h:     {mesh['h']}")

print(f"Mesh dt:         {mesh['dt']}")

simulation_dt = float(simulation_parameters["dt"])
executed_steps = int(simulation_parameters["steps"])

planned_steps = int(mesh["n_dt"])

print(f"Simulation dt:   {simulation_dt:.8g} s")

print(f"Planned steps:   {planned_steps:,}")

print(f"Executed steps:  {executed_steps:,}")

simulated_physical_time = executed_steps * simulation_dt

print(f"Simulated time:  {simulated_physical_time:.4f} s")

if not np.isclose(simulation_dt, mesh["dt"]):
    print("WARNING: Simulation dt differs from mesh_stats.csv!")


print("\n========== COMPUTATIONAL PERFORMANCE ==========")

total_measured_ms = phase["total_ms"].sum()

phase_total = phase["average_ms"].sum()

print(f"Instrumented recurring operations: {total_measured_ms / 1000:.3f} s")

print(f"Average measured phase time: {phase_total:.3f} ms/step")

print("\nOperation contributions:")

for name, row in phase.sort_values("share_percent", ascending=False).iterrows():
    print(
        f"{labels.get(name, name):25s} "
        f"{row['average_ms']:9.3f} ms "
        f"({row['share_percent']:5.1f}%)"
    )


print("\n========== SIMULATION RUNTIME ==========")

step_stats = simulation_timing.loc["time_per_timestep"]

total_stats = simulation_timing.loc["total_computational_time"]

total_computational_seconds = total_stats["total_ms"] / 1000.0

print(f"Average timestep runtime: {step_stats['average_ms']:.3f} ms")

print(f"Minimum timestep runtime: {step_stats['min_ms']:.3f} ms")

print(f"Maximum timestep runtime: {step_stats['max_ms']:.3f} ms")

print(f"Total computational time: {total_computational_seconds:.3f} s")

print(
    f"Simulation throughput: {executed_steps / total_computational_seconds:.2f} steps/s"
)

print(
    f"Simulation/computation ratio: "
    f"{simulated_physical_time / total_computational_seconds:.3f}x"
)


print("\n========== CG SOLVERS ==========")

for name in solver_names:
    row = solvers.loc[name]

    mean = row["iterations"] / row["calls"]

    print(
        f"{name:25s} "
        f"avg={mean:.3f}, "
        f"min={int(row['min_iterations'])}, "
        f"max={int(row['max_iterations'])}"
    )


print("\n========== MATRIX INFORMATION ==========")

print(f"Number of matrices: {len(matrices)}")

print(f"Total reported nonzeros: {int(matrices['nnz'].sum()):,}")

print(
    f"Sum of reported matrix storage: "
    f"{matrices['memory_bytes'].sum() / (1024**2):.2f} MiB"
)


# --------------------------------------------------
# Generated plots
# --------------------------------------------------

print("\nGenerated plots:")

for file in sorted(OUTPUT.glob("*.png")):
    print(f"  {file.name}")
