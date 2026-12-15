import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

threads = np.array([1, 2, 4, 6, 12])
times = np.array([19.763529054, 13.53389806, 9.813655356, 10.352257428, 15.585270854])

baseline = times[0]

speedup = baseline / times
efficiency = speedup / threads * 100

# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Execution time
axes[0].plot(threads, times, marker="o", linewidth=2)
axes[0].set_title("Execution Time")
axes[0].set_xlabel("Number of Threads")
axes[0].set_ylabel("Time (seconds)")
axes[0].set_xticks(threads)
axes[0].grid(True, alpha=0.3)

# 2. Speedup
axes[1].plot(threads, speedup, marker="o", color="green", linewidth=2)

# Ideal linear speedup
axes[1].plot(threads, threads, "--", color="gray", label="Ideal speedup")

axes[1].set_title("Speedup")
axes[1].set_xlabel("Number of Threads")
axes[1].set_ylabel("Speedup")
axes[1].set_xticks(threads)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 3. Efficiency
axes[2].plot(threads, efficiency, marker="o", color="orange", linewidth=2)

axes[2].axhline(100, linestyle="--", color="gray", label="Ideal efficiency")

axes[2].set_title("Parallel Efficiency")
axes[2].set_xlabel("Number of Threads")
axes[2].set_ylabel("Efficiency (%)")
axes[2].set_xticks(threads)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
