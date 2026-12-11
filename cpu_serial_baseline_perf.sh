#!/bin/bash

# Stop if a command fails
set -e

# Clear previous results
rm -f cpu_serial_baseline_results.txt mesh_*.log

# Run benchmarks for different mesh step sizes
for i in {1..3}; do
  echo "Processing mesh with id $i"

  /usr/bin/time \
  	-a \
	-f "mesh=${i} wall=%e user=%U sys=%S CPU=%P" \
	-o cpu_serial_baseline_timings.txt \
	./build-release/nsfem -m chorin -meshid $i \
	> "mesh_${i}.log" 2>&1

	python plot_performance.py $i
done

echo "All benchmarks complete!"
echo "Results: "
cat cpu_serial_baseline_timings.txt
