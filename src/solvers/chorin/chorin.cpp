#include "chorin.h"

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
      stop_when_stationary(stop_when_stationary_) {
  if (dt_ <= 1e-14 || T_ <= 1e-14)
    throw std::invalid_argument("Timestep dt and time T must be > 0");

  dt = dt_;
  T = T_;
  //   monitor every 0.25s of simulation time
  monitoring_interval = 0.25;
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

  nsfem::performance::Performance perf;
  nsfem::performance::PerformanceStats perf_stats;

  perf_stats.dt = dt;

  // Assemble matrices
  // Velocity mass matrix
  SparseMatrix M;
  SparseMatrix MM;
  {
    nsfem::performance::RAIITimer timer(perf_stats.mass_matrix_assembly);
    M = asm_mass_matrix(mesh, velocity_fe, velocity_dofh);
    MM = build_block_diagonal_matrix(M);
  }
  SparseMatrix MM_bc = MM;

  nsfem::performance::SpMatrixStats MM_stats =
      nsfem::performance::inspect_spmatrix("MM", MM);

  perf.print_sp_matrix_info(MM_stats);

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
    nsfem::performance::RAIITimer timer(perf_stats.pressure_stiffness_assembly);
    A = asm_stiffness_matrix(mesh, pressure_fe, pressure_dofh);
  }

  SparseMatrix A_bc = A;

  nsfem::performance::SpMatrixStats A_stats =
      nsfem::performance::inspect_spmatrix("A", A);

  perf.print_sp_matrix_info(A_stats);

  apply_dirichlet_bc_matr(A_bc, p_dirichlet_mask);

  // Velocity stiffness matrix
  SparseMatrix KK;
  {
    nsfem::performance::RAIITimer timer(perf_stats.velocity_stiffness_assembly);
    KK = asm_velocity_stiffness_matrix(mesh, velocity_fe, viscosity,
                                       velocity_dofh);
  }

  nsfem::performance::SpMatrixStats KK_stats =
      nsfem::performance::inspect_spmatrix("KK", KK);

  perf.print_sp_matrix_info(KK_stats);

  //   Divergence matrix
  SparseMatrix BB;
  {
    nsfem::performance::RAIITimer timer(perf_stats.divergence_assembly);
    BB = asm_divergence_matrix(mesh, velocity_fe, pressure_fe, velocity_dofh,
                               pressure_dofh);
  }

  nsfem::performance::SpMatrixStats BB_stats =
      nsfem::performance::inspect_spmatrix("BB", BB);

  perf.print_sp_matrix_info(BB_stats);

  //   Pressure gradient matrix
  SparseMatrix GG;
  {
    nsfem::performance::RAIITimer timer(perf_stats.gradient_assembly);
    GG = asm_pressure_gradient_matrix(mesh, velocity_fe, pressure_fe,
                                      velocity_dofh, pressure_dofh);
  }

  nsfem::performance::SpMatrixStats GG_stats =
      nsfem::performance::inspect_spmatrix("GG", GG);

  perf.print_sp_matrix_info(GG_stats);

  //   Tentative velocity
  VectorXd u_tentative = VectorXd::Zero(NV);

  //   Sparse factorizations
  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IdentityPreconditioner>
      predictor_cg_solver;

  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IncompleteCholesky<double>>
      pressure_cg_solver;

  {
    nsfem::performance::RAIITimer timer(perf_stats.predictor_setup);
    predictor_cg_solver.compute(MM_bc);
  }

  {
    nsfem::performance::RAIITimer timer(perf_stats.pressure_setup);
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

  nsfem::performance::SpMatrixStats CC_stats;

  {
    nsfem::performance::RAIITimer timer(perf_stats.total_computational_time);

    for (int i = 0; i < n_steps; i++) {
      {
        nsfem::performance::RAIITimer timer(perf_stats.time_per_timestep);
        /* 1. Solve predictor equation and obtain tentative velocity */
        // Convection matrix
        SparseMatrix CC;
        {
          nsfem::performance::RAIITimer timer(perf_stats.convection_assembly);
          CC = asm_convection_matrix(mesh, velocity_fe, velocity_dofh,
                                     u.head(nv), u.tail(nv));
        }

        if (i == 1) {
          CC_stats = nsfem::performance::inspect_spmatrix("CC", CC);
        }

        VectorXd predictor_rhs;
        {
          nsfem::performance::RAIITimer timer(
              perf_stats.predictor_rhs_assembly);
          predictor_rhs = MM * u - dt * (KK * u + CC * u);

          apply_dirichlet_bc_vec(MM, predictor_rhs, u_dirichlet_mask_v,
                                 u_dirichlet_vals);
        }

        {
          nsfem::performance::RAIITimer timer(perf_stats.predictor_solve);

          u_tentative =
              predictor_cg_solver.solveWithGuess(predictor_rhs, u_tentative);

          nsfem::performance::Counter counter(
              perf_stats.predictor_iterations, predictor_cg_solver.iterations(),
              predictor_cg_solver.info() != Eigen::Success);
        }

        if (predictor_cg_solver.info() != Eigen::Success) {
          std::cerr << "\nPredictor CG solver failed!\n";

          std::cerr << "Iterations: " << predictor_cg_solver.iterations()
                    << '\n';

          std::cerr << "Estimated error: " << predictor_cg_solver.error()
                    << '\n';

          std::cerr << "Solver info: " << predictor_cg_solver.info() << '\n';

          const VectorXd residual = MM_bc * u_tentative - predictor_rhs;

          const double relative_residual =
              residual.norm() / std::max(predictor_rhs.norm(), 1e-30);

          std::cout << "Predictor relative residual: " << relative_residual
                    << '\n';

          throw std::runtime_error("Predictor CG solve failed!");
        }

        /* 2. Solve the Poisson pressure equation and obtain pressure */
        VectorXd pressure_rhs;
        {
          nsfem::performance::RAIITimer timer(perf_stats.pressure_rhs_assembly);
          pressure_rhs = (-1.0 / dt) * BB * u_tentative;

          apply_dirichlet_bc_vec(A, pressure_rhs, p_dirichlet_mask,
                                 p_dirichlet_vals);
        }

        {
          nsfem::performance::RAIITimer timer(perf_stats.pressure_solve);
          p = pressure_cg_solver.solveWithGuess(pressure_rhs, p);

          nsfem::performance::Counter counter(
              perf_stats.pressure_iterations, pressure_cg_solver.iterations(),
              pressure_cg_solver.info() != Eigen::Success);
        }

        if (pressure_cg_solver.info() != Eigen::Success) {
          throw std::runtime_error("Pressure CG solve failed!");
        }

        /* 3. Solve corrector equation and obtain velocity at next timestep */
        VectorXd corrector_rhs;
        {
          nsfem::performance::RAIITimer timer(
              perf_stats.corrector_rhs_assembly);
          corrector_rhs = MM * u_tentative - dt * GG * p;

          apply_dirichlet_bc_vec(MM, corrector_rhs, u_dirichlet_mask_v,
                                 u_dirichlet_vals);
        }

        {
          nsfem::performance::RAIITimer timer(perf_stats.corrector_solve);

          u = predictor_cg_solver.solveWithGuess(corrector_rhs, u);

          nsfem::performance::Counter counter(
              perf_stats.corrector_iterations, predictor_cg_solver.iterations(),
              predictor_cg_solver.info() != Eigen::Success);
        }

        if (predictor_cg_solver.info() != Eigen::Success) {
          throw std::runtime_error("Corrector CG solve failed!");
        }
      }
      /* Check against reference results */

      const int curr_step = i + 1;
      const double curr_time = curr_step * dt;

      const int monitoring_steps =
          static_cast<int>(std::round(monitoring_interval / dt));

      if (stop_when_stationary && (curr_step % monitoring_steps == 0)) {
        const Eigen::Vector2d cylinder_force = compute_cylinder_forces(
            mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh, u, p,
            viscosity);

        const double cd = nsfem::postprocessing::factor * cylinder_force.x();
        const double cl = nsfem::postprocessing::factor * cylinder_force.y();

        const double pressure_difference =
            compute_pressure_difference(mesh, pressure_dofh, p);

        std::cout << "--- Stationarity diagnostics ---'\n";
        std::cout << "Simulation current time: " << curr_time << "s" << '\n';
        std::cout << "Step: " << curr_step << " / " << n_steps << '\n';
        std::cout << "Drag coefficient: " << cd << '\n';
        std::cout << "Lift coefficient: " << cl << '\n';
        std::cout << "Pressure difference: " << pressure_difference << '\n';

        if (is_first_profile) {
          prev_cd = cd;
          prev_cl = cl;
          prev_pressure_difference = pressure_difference;
          is_first_profile = false;

        } else {
          const double cd_change = relative_difference(prev_cd, cd, 1.0);
          const double cl_change = relative_difference(prev_cl, cl, 0.01);
          const double pressure_change = relative_difference(
              prev_pressure_difference, pressure_difference, 0.1);

          std::cout << "\nChanges since previous profiling point" << '\n';
          std::cout << "Drag relative change: " << cd_change << '\n';
          std::cout << "Lift relative change: " << cl_change << '\n';
          std::cout << "Pressure difference relative change: "
                    << pressure_change << '\n';

          const bool is_stationary =
              cd_change < nsfem::postprocessing::tol_drag &&
              cl_change < nsfem::postprocessing::tol_lift &&
              pressure_change < nsfem::postprocessing::tol_pressure;

          if (is_stationary) {
            stationary_hits++;
          } else {
            stationary_hits = 0;
          }

          prev_cd = cd;
          prev_cl = cl;
          prev_pressure_difference = pressure_difference;

          if (stationary_hits >= 5) {
            std::cout << "========================================\n";
            std::cout << "STATIONARY SOLUTION DETECTED\n";
            std::cout << "========================================\n";

            std::cout << "Stopping at step: " << curr_step << '\n';

            std::cout << "Simulation time: " << curr_time << '\n';

            std::cout << "Final drag coefficient: " << cd << '\n';

            std::cout << "Final lift coefficient: " << cl << '\n';

            std::cout << "Final pressure difference: " << pressure_difference
                      << '\n';

            perf_stats.steps = static_cast<std::size_t>(curr_step);
            break;
          }
        }
      }
    }
  }
  // Simulation finished, write performance stats to CSV
  nsfem::performance::write_perf_stats_to_csv(
      "results_" + std::to_string(mesh_id) + "/performance_stats.csv",
      perf_stats);

  nsfem::performance::write_simulation_stats_to_csv(
      "results_" + std::to_string(mesh_id) + "/simulation_stats.csv",
      perf_stats);

  nsfem::performance::write_cg_iteration_stats_to_csv(
      "results_" + std::to_string(mesh_id) + "/cg_iteration_stats.csv",
      perf_stats);

  nsfem::performance::write_mesh_stats_to_csv(
      "results_" + std::to_string(mesh_id) + "/mesh_stats.csv",
      nsfem::performance::inspect_mesh(mesh, nv, np, mesh_step_size, n_steps,
                                       dt));

  nsfem::performance::write_matrix_stats_to_csv(
      "results_" + std::to_string(mesh_id) + "/matrix_stats.csv",
      {MM_stats, A_stats, KK_stats, BB_stats, GG_stats, CC_stats});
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

}  // namespace nsfem::solvers
