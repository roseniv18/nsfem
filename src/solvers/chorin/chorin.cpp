#include "chorin.h"
#include <filesystem>

namespace nsfem::solvers {
Chorin::Chorin(const Mesh& mesh_,
               const FE& velocity_fe_,
               const FE& pressure_fe_,
               const DOFHandler& velocity_dofh_,
               const DOFHandler& pressure_dofh_,
               const double dt_,
               double T_,
               VecFunction ns_u_dir_func_,
               STFunction ns_p_dir_func_,
               double viscosity_,
               std::size_t mesh_id_,
               double mesh_step_size_,
               bool stop_when_stationary_)
    : mesh(mesh_),
      velocity_fe(velocity_fe_),
      pressure_fe(pressure_fe_),
      velocity_dofh(velocity_dofh_),
      pressure_dofh(pressure_dofh_),
      ns_u_dir_func(ns_u_dir_func_),
      ns_p_dir_func(ns_p_dir_func_),
      viscosity(viscosity_),
      nv(velocity_dofh_.get_global_ndofs()),
      NV(2 * velocity_dofh_.get_global_ndofs()),
      np(pressure_dofh_.get_global_ndofs()),
      mesh_id(mesh_id_),
      mesh_step_size(mesh_step_size_),
      stop_when_stationary(stop_when_stationary_),
      reached_stationarity(false) {
  if (dt_ <= 1e-14 || T_ <= 1e-14)
    throw std::invalid_argument("Timestep dt and time T must be > 0");

  dt = dt_;
  T = T_;
  //   monitor every 0.05s of simulation time
  monitoring_interval = 0.05;
  n_steps = static_cast<std::size_t>(std::floor(T_ / dt_));

  const auto inflow_dofs =
      get_physical_group_dofs(mesh, velocity_dofh, {"Inlet"});

  const VectorXd u_initial_ = interpolate_at_dofs(
      mesh, velocity_fe, velocity_dofh, ns_u_dir_func, inflow_dofs, 0.0);

  if (u_initial_.size() != NV)
    throw std::runtime_error(
        "Initial condition vector size does not match the count of velocity "
        "DOFs!");

  u_initial = u_initial_;
  u = u_initial_;
}

void Chorin::solve() {
  if (mesh.nodes.empty() || mesh.elements.empty())
    throw std::runtime_error("Mesh parsing failed: empty mesh.");

  PerformanceStats perf_stats;
  DFGErrors dfg_errors;

  computational_time = 0.0;
  simulation_time = 0.0;
  reached_stationarity = false;

  perf_stats.dt = dt;

  // Assemble matrices
  // Velocity mass matrix
  SparseMatrix M;
  SparseMatrix MM;
  {
    RAIITimer timer(perf_stats.mass_matrix_assembly);
    M = asm_mass_matrix(mesh, velocity_fe, velocity_dofh);
    MM = build_block_diagonal_matrix(M);
  }
  SparseMatrix MM_bc = MM;

  SpMatrixStats MM_stats = inspect_spmatrix("MM", MM);

  //   Boundary conditions
  const auto& u_dirichlet_mask_v = get_physical_group_dofs_v(
      mesh, velocity_dofh, {"Inlet", "Walls", "Cylinder"});

  // scalar mask for get_dirichlet_values
  const auto& u_dirichlet_mask = get_physical_group_dofs(
      mesh, velocity_dofh, {"Inlet", "Walls", "Cylinder"});

  const auto& u_dirichlet_vals = get_dirichlet_values(
      mesh, velocity_fe, velocity_dofh, u_dirichlet_mask, ns_u_dir_func, 0.0);

  apply_dirichlet_bc_matr(MM_bc, u_dirichlet_mask_v);

  const auto& p_dirichlet_mask =
      get_physical_group_dofs(mesh, pressure_dofh, {"Outlet"});

  const auto& p_dirichlet_vals = get_dirichlet_values(
      mesh, pressure_fe, pressure_dofh, p_dirichlet_mask, ns_p_dir_func, 0.0);

  //   Pressure stiffness matrix
  SparseMatrix A;
  {
    RAIITimer timer(perf_stats.pressure_stiffness_assembly);
    A = asm_stiffness_matrix(mesh, pressure_fe, pressure_dofh);
  }

  SparseMatrix A_bc = A;

  SpMatrixStats A_stats = inspect_spmatrix("A", A);

  apply_dirichlet_bc_matr(A_bc, p_dirichlet_mask);

  // Velocity stiffness matrix
  SparseMatrix KK;
  {
    RAIITimer timer(perf_stats.velocity_stiffness_assembly);
    KK = asm_velocity_stiffness_matrix(mesh, velocity_fe, viscosity,
                                       velocity_dofh);
  }

  SpMatrixStats KK_stats = inspect_spmatrix("KK", KK);

  //   Divergence matrix
  SparseMatrix BB;
  {
    RAIITimer timer(perf_stats.divergence_assembly);
    BB = asm_divergence_matrix(mesh, velocity_fe, pressure_fe, velocity_dofh,
                               pressure_dofh);
  }

  SpMatrixStats BB_stats = inspect_spmatrix("BB", BB);

  //   Pressure gradient matrix
  SparseMatrix GG;
  {
    RAIITimer timer(perf_stats.gradient_assembly);
    GG = asm_pressure_gradient_matrix(mesh, velocity_fe, pressure_fe,
                                      velocity_dofh, pressure_dofh);
  }

  SpMatrixStats GG_stats = inspect_spmatrix("GG", GG);

  //   Tentative velocity
  VectorXd u_tentative = VectorXd::Zero(NV);

  //   Sparse factorizations
  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IdentityPreconditioner>
      predictor_cg_solver;

  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IdentityPreconditioner>
      pressure_cg_solver;

  {
    RAIITimer timer(perf_stats.predictor_setup);
    predictor_cg_solver.compute(MM_bc);
  }

  {
    RAIITimer timer(perf_stats.pressure_setup);
    pressure_cg_solver.compute(A_bc);
  }

  if (predictor_cg_solver.info() != Eigen::Success) {
    throw std::runtime_error("Mass matrix solver initialization failed!");
  }

  if (pressure_cg_solver.info() != Eigen::Success) {
    throw std::runtime_error("Pressure matrix solver initialization failed!");
  }

  predictor_cg_solver.setTolerance(1e-8);
  pressure_cg_solver.setTolerance(1e-8);

  predictor_cg_solver.setMaxIterations(250);
  pressure_cg_solver.setMaxIterations(1250);

  //   baseline profiling results
  bool is_first_profile = true;
  int stationary_hits{};
  double prev_cd{};
  double prev_cl{};
  double prev_pressure_difference{};

  const auto relative_difference = [](const double previous,
                                      const double current,
                                      const double scale_floor) {
    const double scale = std::max(
        {std::abs(current), std::abs(previous), std::abs(scale_floor)});

    return std::abs(previous - current) / std::abs(scale);
  };

  auto fe_geo = find_fe_geo_type(mesh);
  ConvectionOperator convection_operator(
      mesh, velocity_fe, *fe_geo, velocity_dofh, quad_nodes, quad_weights);

  SpMatrixStats CC_stats;

  {
    RAIITimer timer(perf_stats.total_computational_time);

    for (int i = 0; i < n_steps; i++) {
      {
        RAIITimer timer(perf_stats.time_per_timestep);
        /* 1. Solve predictor equation and obtain tentative velocity */
        // Convection matrix
        SparseMatrix CC;
        {
          RAIITimer timer(perf_stats.convection_assembly);

          CC = asm_convection_matrix(mesh, velocity_fe, velocity_dofh,
                                     u.head(nv), u.tail(nv));
        }

        VectorXd convection;
        {
          // matrix-free approach
          //   RAIITimer timer(perf_stats.convection_operator);
          //   convection = convection_operator.apply(u.head(nv), u.tail(nv));
          // spmv approach
          RAIITimer timer(perf_stats.convection_spmv);
          convection = CC * u;
        }

        VectorXd predictor_rhs;
        {
          RAIITimer timer(perf_stats.predictor_rhs_assembly);
          predictor_rhs = MM * u - dt * (KK * u + convection);

          apply_dirichlet_bc_vec(MM, predictor_rhs, u_dirichlet_mask_v,
                                 u_dirichlet_vals);
        }

        {
          RAIITimer timer(perf_stats.predictor_solve);

          u_tentative =
              predictor_cg_solver.solveWithGuess(predictor_rhs, u_tentative);

          Counter counter(perf_stats.predictor_iterations,
                          predictor_cg_solver.iterations(),
                          predictor_cg_solver.info() != Eigen::Success);
        }

        /* 2. Solve the Poisson pressure equation and obtain pressure */
        VectorXd pressure_rhs;
        {
          RAIITimer timer(perf_stats.pressure_rhs_assembly);
          pressure_rhs = (-1.0 / dt) * BB * u_tentative;

          apply_dirichlet_bc_vec(A, pressure_rhs, p_dirichlet_mask,
                                 p_dirichlet_vals);
        }

        {
          RAIITimer timer(perf_stats.pressure_solve);
          p = pressure_cg_solver.solveWithGuess(pressure_rhs, p);

          Counter counter(perf_stats.pressure_iterations,
                          pressure_cg_solver.iterations(),
                          pressure_cg_solver.info() != Eigen::Success);
        }

        if (pressure_cg_solver.info() != Eigen::Success) {
          throw std::runtime_error("Pressure CG solve failed!");
        }

        /* 3. Solve corrector equation and obtain velocity at next timestep */
        VectorXd corrector_rhs;
        {
          RAIITimer timer(perf_stats.corrector_rhs_assembly);
          corrector_rhs = MM * u_tentative - dt * GG * p;

          apply_dirichlet_bc_vec(MM, corrector_rhs, u_dirichlet_mask_v,
                                 u_dirichlet_vals);
        }

        {
          RAIITimer timer(perf_stats.corrector_solve);

          u = predictor_cg_solver.solveWithGuess(corrector_rhs, u);

          Counter counter(perf_stats.corrector_iterations,
                          predictor_cg_solver.iterations(),
                          predictor_cg_solver.info() != Eigen::Success);
        }

        if (predictor_cg_solver.info() != Eigen::Success) {
          throw std::runtime_error("Corrector CG solve failed!");
        }
      }

      /* Check against reference results and check for stationarity */

      const int curr_step = i + 1;
      const double curr_time = curr_step * dt;

      perf_stats.steps = static_cast<std::size_t>(curr_step);
      simulation_time = curr_time;

      const int monitoring_steps =
          static_cast<int>(std::round(monitoring_interval / dt));

      if (stop_when_stationary && (curr_step % monitoring_steps == 0)) {
        const Eigen::Vector2d cylinder_force = compute_cylinder_forces(
            mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh, u, p,
            viscosity);

        const double cd = factor * cylinder_force.x();
        const double cl = factor * cylinder_force.y();

        const double pressure_difference =
            compute_pressure_difference(mesh, pressure_dofh, p);

        if (is_first_profile) {
          prev_cd = cd;
          prev_cl = cl;
          prev_pressure_difference = pressure_difference;
          is_first_profile = false;

        } else {
          const double cd_relative_change =
              relative_difference(prev_cd, cd, 1.0);
          const double cl_relative_change =
              relative_difference(prev_cl, cl, 0.01);
          const double pressure_relative_change = relative_difference(
              prev_pressure_difference, pressure_difference, 0.1);

          const bool is_stationary = cd_relative_change < tol_drag &&
                                     cl_relative_change < tol_lift &&
                                     pressure_relative_change < tol_pressure;

          if (is_stationary) {
            stationary_hits++;

          } else {
            stationary_hits = 0;

            print_stationarity_info(curr_time, curr_step, n_steps, cd, cl,
                                    pressure_difference, is_stationary);
          }

          prev_cd = cd;
          prev_cl = cl;
          prev_pressure_difference = pressure_difference;

          dfg_errors.drag_abs_err = std::abs(cd - ref_drag_coefficient);
          dfg_errors.lift_abs_err = std::abs(cl - ref_lift_coefficient);
          dfg_errors.pressure_difference_abs_err =
              std::abs(pressure_difference - ref_pressure_difference);

          if (stationary_hits >= 5) {
            print_stationarity_info(curr_time, curr_step, n_steps, cd, cl,
                                    pressure_difference, true);
            reached_stationarity = true;

            break;
          }
        }
      }
    }
  }

  computational_time = perf_stats.total_computational_time.total_ms;

  // Simulation finished, write output

  const std::filesystem::path results_dir =
      "results_" + std::to_string(mesh_id);

  std::filesystem::create_directories(results_dir);

  const auto output_path = [&results_dir](const std::string& filename) {
    return (results_dir / filename).string();
  };

  write_abs_err_to_csv(output_path("abs_errors.csv"), dfg_errors);

  write_perf_stats_to_csv(output_path("performance_stats.csv"), perf_stats);

  write_simulation_stats_to_csv(output_path("simulation_stats.csv"),
                                perf_stats);

  write_cg_iteration_stats_to_csv(output_path("cg_iteration_stats.csv"),
                                  perf_stats);

  write_mesh_stats_to_csv(
      output_path("mesh_stats.csv"),
      inspect_mesh(mesh, nv, np, mesh_step_size, n_steps, dt));

  write_matrix_stats_to_csv(output_path("matrix_stats.csv"),
                            {MM_stats, A_stats, KK_stats, BB_stats, GG_stats});
}

std::size_t Chorin::get_nsteps() const {
  return n_steps;
}

double Chorin::find_max_cfl_timestep(const Mesh& mesh,
                                     const double viscosity,
                                     const double max_velocity,
                                     const double factor) {
  const double min_inradius = nsfem::mesh::find_min_inradius(mesh);

  if (!std::isfinite(min_inradius) || min_inradius <= 0.0)
    throw std::invalid_argument("Invalid minimum inradius");

  if (!std::isfinite(viscosity) || viscosity <= 0.0)
    throw std::invalid_argument("Invalid kinematic viscosity");

  if (!std::isfinite(max_velocity))
    throw std::invalid_argument("Invalid velocity");

  // Maximum absolute velocity components

  // Explicit diffusion stability restriction
  /* dt_diff <= h^2 / (4 * nu) = 250h^2 */
  const double dt_diffusion = (min_inradius * min_inradius) / (4.0 * viscosity);

  // Explicit convection stability restriction
  const double dt_convection =
      viscosity / (std::abs(max_velocity) * std::abs(max_velocity));

  // Apply the most restrictive condition
  const double dt_max = std::min(dt_diffusion, dt_convection);

  return factor * dt_max;
}

void Chorin::print_stationarity_info(const double curr_time,
                                     const int curr_step,
                                     const std::size_t n_steps,
                                     const double cd,
                                     const double cl,
                                     const double pressure_difference,
                                     bool is_stationary) {
  if (is_stationary) {
    std::cout << "========================================\n";
    std::cout << "STATIONARY SOLUTION DETECTED\n";
    std::cout << "========================================\n";

    std::cout << "Stopping at step: " << curr_step << '\n';

    std::cout << "Simulation time: " << curr_time << '\n';

    std::cout << "Final drag coefficient: " << cd << '\n';

    std::cout << "Final lift coefficient: " << cl << '\n';

    std::cout << "Final pressure difference: " << pressure_difference << '\n';
  } else {
    std::cout << "--- Stationarity diagnostics ---'\n";
    std::cout << "Simulation current time: " << curr_time << "s" << '\n';
    std::cout << "Step: " << curr_step << " / " << n_steps << '\n';
    std::cout << "Drag coefficient: " << cd << '\n';
    std::cout << "Lift coefficient: " << cl << '\n';
    std::cout << "Pressure difference: " << pressure_difference << '\n';
  }
}

void write_abs_err_to_csv(const std::string& filename,
                          const DFGErrors& errors) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open file for writing: " + filename);
  }

  file << "name,error\n";

  auto write_abs_err = [&file](const std::string& name,
                               const double abs_error) {
    file << name << ',' << abs_error << '\n';
  };

  file << std::setprecision(12);

  write_abs_err("c_d", errors.drag_abs_err);
  write_abs_err("c_l", errors.lift_abs_err);
  write_abs_err("p_d", errors.pressure_difference_abs_err);

  file.close();
}

double Chorin::get_computational_time() const {
  return computational_time;
}

double Chorin::get_simulation_time() const {
  return simulation_time;
}

double Chorin::get_abs_cd_err() const {
  return abs_cd_err;
}

double Chorin::get_abs_cl_err() const {
  return abs_cl_err;
}

double Chorin::get_abs_pd_err() const {
  return abs_pd_err;
}

}  // namespace nsfem::solvers
