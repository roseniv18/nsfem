#include "performance.h"

namespace nsfem::performance {
void Performance::print_mesh_info(const MeshStats& stats) {
  std::cout << "--- MESH INFORMATION ---" << "\n\n";

  std::cout << "Velocity DOFs [scalar]: " << stats.nv << '\n';
  std::cout << "Velocity DOFs [vector]: " << stats.NV << '\n';
  std::cout << "Pressure DOFs [scalar]: " << stats.np << '\n';
  std::cout << "Total DOFs: " << stats.NDOFS << '\n';
  std::cout << "N Triangles: " << stats.n_triangles << '\n';
  std::cout << "N Time Steps: " << stats.n_dt << '\n';
  std::cout << "Time Step dt: " << stats.dt << '\n';
  std::cout << "Spatial Step h: " << stats.h << "\n\n";

  std::cout << "--- ---" << "\n";
}

void Performance::print_sp_matrix_info(const SpMatrixStats& stats) {
  std::cout << "--- SPARSE MATRIX INFORMATION ---" << "\n\n";

  std::cout << "Name: " << stats.name << '\n';
  std::cout << "Rows: " << stats.rows << '\n';
  std::cout << "Columns: " << stats.cols << '\n';
  std::cout << "Nonzero elements: " << stats.nnz << '\n';
  std::cout << "Sparsity percent: " << stats.sparsity_percent << '\n';

  std::cout << "--- ---" << "\n";
}

MeshStats inspect_mesh(const nsfem::mesh::Mesh& mesh,
                       const std::size_t nv,
                       const std::size_t np,
                       const double h,
                       const std::size_t n_dt,
                       const double dt) {
  MeshStats stats;

  std::size_t n_triangles = 0;

  for (const nsfem::mesh::Element& element : mesh.elements) {
    if (nsfem::mesh::is_triangle_type(element.type))
      n_triangles++;
  }

  stats.nv = nv;
  stats.NV = 2 * nv;
  stats.np = np;
  stats.NDOFS = 2 * nv + np;
  stats.n_triangles = n_triangles;
  stats.h = h;
  stats.n_dt = n_dt;
  stats.dt = dt;

  return stats;
}

SpMatrixStats inspect_spmatrix(const std::string& name,
                               const SpMatrix& matrix) {
  SpMatrixStats stats;

  stats.name = name;
  stats.rows = matrix.rows();
  stats.cols = matrix.cols();
  stats.nnz = matrix.nonZeros();
  stats.sparsity_percent = 0.0;

  const std::size_t total_entries =
      static_cast<std::size_t>(matrix.rows()) * matrix.cols();

  if (total_entries > 0) {
    const float density = static_cast<float>(matrix.nonZeros()) / total_entries;

    stats.sparsity_percent = 100.0f * (1.0f - density);
  }

  stats.memory_bytes = estimate_spmatrix_memory_bytes(matrix);

  return stats;
}

std::size_t estimate_spmatrix_memory_bytes(const SpMatrix& matrix) {
  if (!matrix.isCompressed()) {
    throw std::invalid_argument(
        "Matrix must be compressed to estimate memory usage.");
  }
  // Estimate memory usage in bytes for a sparse matrix
  std::size_t rows = matrix.rows();
  std::size_t nnz = matrix.nonZeros();

  // Memory usage = size of values + size of inner indices + size of outer
  // indices
  std::size_t memory_bytes =
      nnz * sizeof(typename SpMatrix::Scalar) +              // values
      nnz * sizeof(typename SpMatrix::StorageIndex) +        // inner indices
      (rows + 1) * sizeof(typename SpMatrix::StorageIndex);  // outer indices

  return memory_bytes;
}

void write_perf_stats_to_csv(const std::string& filename,
                             const PerformanceStats& perf_stats) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << "metric,total_ms,average_ms,min_ms,max_ms,calls\n";

  auto write_perf = [&file](const std::string& name, const TimingStats& stats) {
    file << name << ',' << stats.total_ms << ',' << stats.average_ms() << ','
         << stats.min_ms << ',' << stats.max_ms << ',' << stats.calls << '\n';
  };

  file << std::setprecision(12);

  write_perf("mass_matrix_assembly", perf_stats.mass_matrix_assembly);
  write_perf("pressure_stiffness_assembly",
             perf_stats.pressure_stiffness_assembly);
  write_perf("velocity_stiffness_assembly",
             perf_stats.velocity_stiffness_assembly);
  write_perf("divergence_assembly", perf_stats.divergence_assembly);
  write_perf("gradient_assembly", perf_stats.gradient_assembly);
  write_perf("convection_assembly", perf_stats.convection_assembly);
  write_perf("convection_spmv", perf_stats.convection_spmv);
  write_perf("convection_operator", perf_stats.convection_operator);
  write_perf("predictor_rhs_assembly", perf_stats.predictor_rhs_assembly);
  write_perf("pressure_rhs_assembly", perf_stats.pressure_rhs_assembly);
  write_perf("corrector_rhs_assembly", perf_stats.corrector_rhs_assembly);

  write_perf("predictor_setup", perf_stats.predictor_setup);
  write_perf("pressure_setup", perf_stats.pressure_setup);

  write_perf("predictor_solve", perf_stats.predictor_solve);
  write_perf("pressure_solve", perf_stats.pressure_solve);
  write_perf("corrector_solve", perf_stats.corrector_solve);

  file.close();
}

void write_simulation_stats_to_csv(const std::string& filename,
                                   const PerformanceStats& perf_stats) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << std::setprecision(12);

  file << "metric,total_ms,average_ms,min_ms,max_ms,calls\n";

  auto write_timing = [&file](const std::string& name,
                              const TimingStats& stats) {
    file << name << ',' << stats.total_ms << ',' << stats.average_ms() << ','
         << (stats.calls > 0 ? stats.min_ms : 0.0) << ',' << stats.max_ms << ','
         << stats.calls << '\n';
  };

  write_timing("time_per_timestep", perf_stats.time_per_timestep);
  write_timing("total_computational_time", perf_stats.total_computational_time);

  file << "\nparameter,value\n";
  file << "dt," << perf_stats.dt << '\n';
  file << "steps," << perf_stats.steps << '\n';

  file.close();
}

void write_cg_iteration_stats_to_csv(const std::string& filename,
                                     const PerformanceStats& perf_stats) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << "metric,iterations,average_iterations,min_iterations,max_iterations,"
          "calls\n";

  auto write_cg_iterations = [&file](const std::string& name,
                                     const CGIterationStats& stats) {
    file << name << ',' << stats.iterations << ',' << stats.average_iterations()
         << ',' << stats.min_iterations << ',' << stats.max_iterations << ','
         << stats.calls << '\n';
  };

  write_cg_iterations("predictor_iterations", perf_stats.predictor_iterations);
  write_cg_iterations("pressure_iterations", perf_stats.pressure_iterations);
  write_cg_iterations("corrector_iterations", perf_stats.corrector_iterations);

  file.close();
}

void write_mesh_stats_to_csv(const std::string& filename,
                             const MeshStats& mesh_stats) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << "metric,value\n";
  file << "n_triangles," << mesh_stats.n_triangles << '\n';
  file << "nv," << mesh_stats.nv << '\n';
  file << "NV," << mesh_stats.NV << '\n';
  file << "np," << mesh_stats.np << '\n';
  file << "NDOFS," << mesh_stats.NDOFS << '\n';
  file << "h," << mesh_stats.h << '\n';
  file << "dt," << mesh_stats.dt << '\n';
  file << "n_dt," << mesh_stats.n_dt << '\n';

  file.close();
}

void write_matrix_stats_to_csv(const std::string& filename,
                               const std::vector<SpMatrixStats>& matrix_stats) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << "metric,value\n";

  for (const auto& stat : matrix_stats) {
    file << "name," << stat.name << '\n';
    file << "rows," << stat.rows << '\n';
    file << "cols," << stat.cols << '\n';
    file << "nnz," << stat.nnz << '\n';
    file << "sparsity_percent," << stat.sparsity_percent << '\n';
    file << "memory_bytes," << stat.memory_bytes << '\n';
  }

  file.close();
}
}  // namespace nsfem::performance
