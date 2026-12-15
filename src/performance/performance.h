#ifndef PERFORMANCE_H
#define PERFORMANCE_H

#include <Eigen/Sparse>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "mesh/mesh.h"

namespace nsfem::performance {
using SpMatrix = Eigen::SparseMatrix<double>;

struct MeshStats {
  // velocity dofs (scalar)
  std::size_t nv;
  // velocity dofs (vector)
  std::size_t NV;
  // pressure dofs (scalar)
  std::size_t np;
  // total dofs
  std::size_t NDOFS;
  // triangular elements
  std::size_t n_triangles;
  // spatial step size
  double h;
  // n time steps
  std::size_t n_dt;
  // time step
  double dt;
};

struct SpMatrixStats {
  // name
  std::string name;
  // rows
  std::size_t rows;
  // cols
  std::size_t cols;
  // nonzeros
  std::size_t nnz;
  // sparsity percent
  float sparsity_percent;
  // memory usage in bytes
  std::size_t memory_bytes;
};

struct TimingStats {
  double total_ms = 0.0;
  double min_ms = std::numeric_limits<double>::max();
  double max_ms = 0.0;
  std::uint64_t calls = 0;

  void add(double ms) {
    total_ms += ms;
    min_ms = std::min(min_ms, ms);
    max_ms = std::max(max_ms, ms);
    calls++;
  }

  double average_ms() const { return calls > 0 ? total_ms / calls : 0.0; }
};

struct CGIterationStats {
  std::size_t iterations = 0;
  std::size_t min_iterations = std::numeric_limits<std::size_t>::max();
  std::size_t max_iterations = 0;
  std::size_t failures = 0;
  std::size_t calls = 0;

  void add(std::size_t iters, bool failed) {
    iterations += iters;
    min_iterations = std::min(min_iterations, iters);
    max_iterations = std::max(max_iterations, iters);
    calls++;

    if (failed)
      failures++;
  }

  std::size_t average_iterations() const {
    return calls > 0 ? iterations / calls : 0;
  }
};

struct PerformanceStats {
  // assembly
  //   constant
  TimingStats mass_matrix_assembly;
  TimingStats pressure_stiffness_assembly;
  TimingStats velocity_stiffness_assembly;
  TimingStats divergence_assembly;
  TimingStats gradient_assembly;
  //   dynamic
  TimingStats convection_assembly;
  TimingStats convection_spmv;
  TimingStats convection_operator;

  TimingStats predictor_rhs_assembly;
  TimingStats pressure_rhs_assembly;
  TimingStats corrector_rhs_assembly;

  // linear algebra
  TimingStats predictor_setup;
  TimingStats predictor_solve;

  TimingStats pressure_setup;
  TimingStats pressure_solve;

  TimingStats corrector_solve;

  // solver
  CGIterationStats predictor_iterations;
  CGIterationStats pressure_iterations;
  CGIterationStats corrector_iterations;

  // Overall computational time
  TimingStats time_per_timestep;
  TimingStats total_computational_time;

  // Simulation parameters
  double dt = 0.0;
  std::size_t steps = 0;
};

class RAIITimer {
  using Clock = std::chrono::steady_clock;

 public:
  explicit RAIITimer(TimingStats& stats_)
      : stats(stats_), start(Clock::now()) {}

  ~RAIITimer() {
    const auto end = Clock::now();

    const double ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    stats.add(ms);
  }

  RAIITimer(const RAIITimer&) = delete;
  RAIITimer& operator=(const RAIITimer&) = delete;

 private:
  TimingStats& stats;
  Clock::time_point start;
};

class Counter {
 public:
  explicit Counter(CGIterationStats& stats_,
                   std::size_t iterations,
                   bool failed)
      : stats(stats_) {
    stats.add(iterations, failed);
  }

  Counter& operator=(const Counter&) = delete;

 private:
  CGIterationStats& stats;
};

class Performance {
 public:
  void print_mesh_info(const MeshStats& stats);
  void print_sp_matrix_info(const SpMatrixStats& stats);
};

MeshStats inspect_mesh(const nsfem::mesh::Mesh& mesh,
                       const std::size_t nv,
                       const std::size_t np,
                       const double h,
                       const std::size_t n_dt,
                       const double dt);

SpMatrixStats inspect_spmatrix(const std::string& name, const SpMatrix& matrix);

std::size_t estimate_spmatrix_memory_bytes(const SpMatrix& matrix);

void write_perf_stats_to_csv(const std::string& filename,
                             const PerformanceStats& perf_stats);

void write_simulation_stats_to_csv(const std::string& filename,
                                   const PerformanceStats& time_stats);

void write_cg_iteration_stats_to_csv(const std::string& filename,
                                     const PerformanceStats& perf_stats);

void write_mesh_stats_to_csv(const std::string& filename,
                             const MeshStats& mesh_stats);

void write_matrix_stats_to_csv(const std::string& filename,
                               const std::vector<SpMatrixStats>& matrix_stats);

}  // namespace nsfem::performance

#endif
