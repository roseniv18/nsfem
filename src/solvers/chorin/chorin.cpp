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
               double viscosity_)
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
      np(pressure_dofh_.get_global_ndofs()) {
  if (dt_ <= 1e-14 || T_ <= 1e-14)
    throw std::invalid_argument("Timestep dt and time T must be > 0");

  dt = dt_;
  T = T_;
  //   monitor every 0.25s of simulation time
  monitoring_interval = 0.25;
  n_steps = static_cast<int>(T_ / dt_);

  const auto inflow_dofs =
      get_physical_group_dofs(mesh, velocity_dofh, {"Inlet"});

  const VectorXd u_initial_ = interpolate_at_dofs(
      mesh, velocity_fe, velocity_dofh, ns_u_dir_func, inflow_dofs, 0.0);

  if (u_initial_.size() != NV)
    throw std::runtime_error(
        "Initial condition vector size does not match the count of velocity "
        "DOFs!");

  const auto inlet_count =
      std::count(inflow_dofs.begin(), inflow_dofs.end(), true);

  //   std::cout << "\n--- Chorin initialization ---\n";
  //   std::cout << "Velocity DOFs: " << velocity_dofh.get_global_ndofs() <<
  //   '\n'; std::cout << "Pressure DOFs: " << pressure_dofh.get_global_ndofs()
  //   << '\n'; std::cout << "Scalar inlet DOFs: " << inlet_count << '\n';
  //   std::cout << "Initial velocity norm: " << u_initial_.norm() << '\n';
  //   std::cout << "Initial max |ux|: " <<
  //   u_initial_.head(nv).cwiseAbs().maxCoeff()
  //             << '\n';
  //   std::cout << "Initial max |uy|: " <<
  //   u_initial_.tail(nv).cwiseAbs().maxCoeff()
  //             << '\n';

  u_initial = u_initial_;
  u = u_initial_;
}

void Chorin::solve() {
  if (mesh.nodes.empty() || mesh.elements.empty())
    throw std::runtime_error("Mesh parsing failed: empty mesh.");

  // Assemble matrices
  // Velocity mass matrix
  SparseMatrix M = asm_mass_matrix(mesh, velocity_fe, velocity_dofh);
  SparseMatrix MM = build_block_diagonal_matrix(M);
  SparseMatrix MM_bc = MM;

  //   Boundary conditions
  const auto u_dirichlet_mask_v = get_physical_group_dofs_v(
      mesh, velocity_dofh, {"Inlet", "Walls", "Cylinder"});

  // scalar mask for get_dirichlet_values
  const auto u_dirichlet_mask = get_physical_group_dofs(
      mesh, velocity_dofh, {"Inlet", "Walls", "Cylinder"});

  const auto u_dirichlet_vals = get_dirichlet_values(
      mesh, velocity_fe, velocity_dofh, u_dirichlet_mask, ns_u_dir_func, 0.0);

  const auto scalar_bc_count =
      std::count(u_dirichlet_mask.begin(), u_dirichlet_mask.end(), true);

  const auto vector_bc_count =
      std::count(u_dirichlet_mask_v.begin(), u_dirichlet_mask_v.end(), true);

  std::cout << "\n--- Velocity boundary conditions ---\n";
  std::cout << "Scalar constrained DOFs: " << scalar_bc_count << '\n';
  std::cout << "Vector constrained DOFs: " << vector_bc_count << '\n';
  std::cout << "Velocity BC vector size: " << u_dirichlet_vals.size() << '\n';

  apply_dirichlet_bc_matr(MM_bc, u_dirichlet_mask_v);

  const auto p_dirichlet_mask =
      get_physical_group_dofs(mesh, pressure_dofh, {"Outlet"});

  const auto p_dirichlet_vals = get_dirichlet_values(
      mesh, pressure_fe, pressure_dofh, p_dirichlet_mask, ns_p_dir_func, 0.0);

  //   Pressure stiffness matrix
  SparseMatrix A = asm_stiffness_matrix(mesh, pressure_fe, pressure_dofh);
  SparseMatrix A_bc = A;

  apply_dirichlet_bc_matr(A_bc, p_dirichlet_mask);

  // Velocity stiffness matrix
  SparseMatrix KK = asm_velocity_stiffness_matrix(mesh, velocity_fe, viscosity,
                                                  velocity_dofh);

  //   Divergence matrix
  SparseMatrix BB = asm_divergence_matrix(mesh, velocity_fe, pressure_fe,
                                          velocity_dofh, pressure_dofh);

  //   Pressure gradient matrix
  SparseMatrix GG = asm_pressure_gradient_matrix(mesh, velocity_fe, pressure_fe,
                                                 velocity_dofh, pressure_dofh);

  //   Tentative velocity
  VectorXd u_tentative = VectorXd::Zero(NV);

  //   Sparse factorizations
  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IncompleteCholesky<double>>
      predictor_cg_solver;

  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper,
                           Eigen::IncompleteCholesky<double>>
      pressure_cg_solver;

  predictor_cg_solver.compute(MM_bc);
  pressure_cg_solver.compute(A_bc);

  if (predictor_cg_solver.info() != Eigen::Success) {
    throw std::runtime_error("Mass matrix solver initialization failed!");
  }

  if (pressure_cg_solver.info() != Eigen::Success) {
    throw std::runtime_error("Pressure matrix solver initialization failed!");
  }

  constexpr double tol_drag = 1e-3;
  constexpr double tol_lift = 1e-2;
  constexpr double tol_pressure = 1e-3;

  constexpr double U_mean = 0.2;
  constexpr double cylinder_diameter = 0.1;
  constexpr double factor = 2.0 / (U_mean * U_mean * cylinder_diameter);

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

  for (int i = 0; i < n_steps; i++) {
    /* 1. Solve predictor equation and obtain tentative velocity */
    // Convection matrix
    SparseMatrix CC = asm_convection_matrix(mesh, velocity_fe, velocity_dofh,
                                            u.head(nv), u.tail(nv));

    VectorXd predictor_rhs = MM * u - dt * (KK * u + CC * u);

    apply_dirichlet_bc_vec(MM, predictor_rhs, u_dirichlet_mask_v,
                           u_dirichlet_vals);

    const double div_before = (BB * u).norm();

    u_tentative = predictor_cg_solver.solve(predictor_rhs);

    const double div_tentative = (BB * u_tentative).norm();

    if (predictor_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Predictor CG solve failed!");
    }

    // if (i == 0) {
    //   std::cout << "Tentative velocity norm: " << u_tentative.norm() << '\n';
    //   std::cout << "Tentative velocity max: "
    //             << u_tentative.cwiseAbs().maxCoeff() << '\n';
    // }

    // if (i == 0) {
    //   std::cout << "\n--- First timestep ---\n";
    //   std::cout << "u before predictor: " << u.cwiseAbs().maxCoeff() << '\n';

    //   std::cout << "Predictor RHS norm: " << predictor_rhs.norm() << '\n';

    //   std::cout << "Predictor RHS max: " <<
    //   predictor_rhs.cwiseAbs().maxCoeff()
    //             << '\n';

    //   double max_constrained_rhs = 0.0;

    //   for (Eigen::Index j = 0; j < predictor_rhs.size(); ++j) {
    //     if (u_dirichlet_mask_v[j]) {
    //       max_constrained_rhs =
    //           std::max(max_constrained_rhs, std::abs(predictor_rhs[j]));
    //     }
    //   }

    //   std::cout << "Max constrained predictor RHS: " << max_constrained_rhs
    //             << '\n';

    //   std::cout << "Predictor CG iterations: "
    //             << predictor_cg_solver.iterations()
    //             << ", estimated error: " << predictor_cg_solver.error() <<
    //             '\n';
    // }

    /* 2. Solve the Poisson pressure equation and obtain pressure */
    VectorXd pressure_rhs = (-1.0 / dt) * BB * u_tentative;

    apply_dirichlet_bc_vec(A, pressure_rhs, p_dirichlet_mask, p_dirichlet_vals);

    p = pressure_cg_solver.solve(pressure_rhs);

    if (pressure_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Pressure CG solve failed!");
    }

    // if (i == 0) {
    //   std::cout << "\n--- First pressure solution ---\n";
    //   std::cout << "Pressure min: " << p.minCoeff() << '\n';
    //   std::cout << "Pressure max: " << p.maxCoeff() << '\n';
    //   std::cout << "Pressure max abs: " << p.cwiseAbs().maxCoeff() << '\n';

    //   std::cout << "Outlet pressure DOFs: "
    //             << std::count(p_dirichlet_mask.begin(),
    //             p_dirichlet_mask.end(),
    //                           true)
    //             << '\n';

    //   std::cout << "Pressure linear-system residual: "
    //             << (A_bc * p - pressure_rhs).norm() / pressure_rhs.norm()
    //             << '\n';

    //   std::cout << "Pressure RHS norm: " << pressure_rhs.norm() << '\n';
    //   std::cout << "Pressure norm: " << p.norm() << '\n';

    //   std::cout << "Pressure CG iterations: " <<
    //   pressure_cg_solver.iterations()
    //             << ", estimated error: " << pressure_cg_solver.error() <<
    //             '\n';
    // }

    /* 3. Solve corrector equation and obtain velocity at next timestep */
    VectorXd corrector_rhs = MM * u_tentative - dt * GG * p;

    apply_dirichlet_bc_vec(MM, corrector_rhs, u_dirichlet_mask_v,
                           u_dirichlet_vals);

    u = predictor_cg_solver.solve(corrector_rhs);

    const double div_corrected = (BB * u).norm();

    // if (i == 0 || i == n_steps - 1) {
    //   std::cout << "\n--- Divergence diagnostics, step " << i + 1 << "
    //   ---\n";

    //   std::cout << "Before predictor: " << div_before << '\n';

    //   std::cout << "Tentative velocity: " << div_tentative << '\n';

    //   std::cout << "After correction: " << div_corrected << '\n';
    // }

    if (predictor_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Corrector CG solve failed!");
    }

    // if (i == 0) {
    //   std::cout << "Corrected velocity norm: " << u.norm() << '\n';
    //   std::cout << "Corrected velocity max: " << u.cwiseAbs().maxCoeff()
    //             << '\n';

    //   std::cout << "Corrector CG iterations: "
    //             << predictor_cg_solver.iterations()
    //             << ", estimated error: " << predictor_cg_solver.error() <<
    //             '\n';
    // }

    /* Check against reference results */

    const int curr_step = i + 1;
    const double curr_time = curr_step * dt;

    const int monitoring_steps =
        static_cast<int>(std::round(monitoring_interval / dt));

    if (curr_step % monitoring_steps == 0) {
      const Eigen::Vector2d cylinder_force =
          compute_cylinder_forces(mesh, velocity_fe, pressure_fe, velocity_dofh,
                                  pressure_dofh, u, p, viscosity);

      const double cd = factor * cylinder_force.x();
      const double cl = factor * cylinder_force.y();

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
        std::cout << "Pressure difference relative change: " << pressure_change
                  << '\n';

        const bool is_stationary = cd_change < tol_drag &&
                                   cl_change < tol_lift &&
                                   pressure_change < tol_pressure;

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

          break;
        }
      }
    }
  }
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
