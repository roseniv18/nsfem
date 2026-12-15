
#!/usr/bin/env bash

set -euo pipefail

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

BINARY="$ROOT_DIR/build-release/nsfem"
PLOT_SCRIPT="$ROOT_DIR/plot_performance.py"
COMPARE_SCRIPT="$ROOT_DIR/compare.py"

# Permanent benchmark root
BENCHMARK_ROOT="$ROOT_DIR/results/benchmark_runs"

# Experiment name supplied as the first argument.
# Defaults to cpu_serial_baseline.
EXPERIMENT_NAME="${1:-cpu_serial_baseline}"

# Validate experiment name to prevent accidental paths.
if [[ ! "$EXPERIMENT_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "ERROR: Invalid experiment name: $EXPERIMENT_NAME"
    exit 1
fi

# Finite element pairs and mesh IDs
FE_PAIRS=(P2P1 P1bP1)
MESH_IDS=(1 2 3)

# --------------------------------------------------
# Prepare benchmark directories
# --------------------------------------------------

mkdir -p "$BENCHMARK_ROOT"

echo "================================="
echo "Benchmark configuration"
echo "================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Root:       $BENCHMARK_ROOT"
echo "================================="

# --------------------------------------------------
# Run benchmarks
# --------------------------------------------------

for e in "${FE_PAIRS[@]}"; do

    echo
    echo "================================="
    echo "Finite element pair: $e"
    echo "================================="

    FE_DIR="$BENCHMARK_ROOT/$e/$EXPERIMENT_NAME"

    # Clear ONLY the current experiment.
    # Other experiments remain untouched.
    rm -rf "$FE_DIR"
    mkdir -p "$FE_DIR"

    TIMINGS_FILE="$FE_DIR/timings.txt"

    for i in "${MESH_IDS[@]}"; do

        echo
        echo "Processing $e, mesh ID $i"

        # C++ creates results_<mesh_id> in ROOT_DIR.
        ROOT_RUN_DIR="$ROOT_DIR/results_$i"
        FINAL_RUN_DIR="$FE_DIR/results_$i"

        # Remove stale output from previous executions.
        rm -rf "$ROOT_RUN_DIR"

        # Run from project root to preserve relative mesh paths.
        (
            cd "$ROOT_DIR"

            /usr/bin/time \
                -a \
                -f "fe=$e mesh=$i wall=%e user=%U sys=%S CPU=%P" \
                -o "$TIMINGS_FILE" \
                "$BINARY" \
                    -m chorin \
                    -element "$e" \
                    -meshid "$i" \
                > "$FE_DIR/mesh_${i}.log" 2>&1
        )

        # Verify simulation output.
        if [[ ! -d "$ROOT_RUN_DIR" ]]; then
            echo "ERROR: Results directory not found:"
            echo "$ROOT_RUN_DIR"
            exit 1
        fi

        # Move results into the experiment directory.
        mv "$ROOT_RUN_DIR" "$FINAL_RUN_DIR"

        # Generate diagnostic plots.
        python3 "$PLOT_SCRIPT" "$FINAL_RUN_DIR"

    done

    echo
    echo "Completed $e"
    echo "Timing results:"
    cat "$TIMINGS_FILE"

done

# --------------------------------------------------
# Compare all available experiments
# --------------------------------------------------

echo
echo "================================="
echo "Generating benchmark comparisons"
echo "================================="

python3 "$COMPARE_SCRIPT" "$BENCHMARK_ROOT"

echo
echo "================================="
echo "All benchmarks complete!"
echo "Experiment: $EXPERIMENT_NAME"
echo "Results:    $BENCHMARK_ROOT"
echo "================================="
