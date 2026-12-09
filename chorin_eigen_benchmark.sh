#!/bin/bash

# Stop if a command fails
set -e

# Clear previous results
rm -f timings.txt run_*.log

# Run benchmarks with different number of threads
for n in 1 2 4 6 12; do
	echo "Running with $n threads"

	/usr/bin/time \
	-f "threads=$n wall=%e user=%U sys=%S CPU=%P RSS=%M" \
	-o timings.txt \
	-a env OMP_NUM_THREADS=$n \
	OMP_DYNAMIC=FALSE \
	./build-release/nsfem -m chorin \
	> "run_${n}.log" 2>&1
done

echo "All benchmarks completed!"
echo "Results:"
cat timings.txt
