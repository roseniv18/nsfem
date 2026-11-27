#include "chorin.h"

namespace nsfem::solvers {
Chorin::Chorin(const Mesh& mesh_,
               const FE& velocity_fe_,
               const FE& pressure_fe_,
               const DOFHandler& velocity_dofh_,
               const DOFHandler& pressure_dofh_,
               const double dt_,
               double T_,
               VecFunction u_inflow_func_,
               VecFunction ns_u_dir_func_,
               STFunction ns_p_dir_func_,
               double viscosity_)
    : mesh(mesh_),
      velocity_fe(velocity_fe_),
      pressure_fe(pressure_fe_),
      velocity_dofh(velocity_dofh_),
      pressure_dofh(pressure_dofh_),
      u_inflow_func(u_inflow_func_),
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
  n_steps = static_cast<int>(T_ / dt_);

  const auto inflow_dofs =
      get_physical_group_dofs(mesh, velocity_dofh, {"Inlet"});

  const VectorXd u_initial_ = interpolate_at_dofs(
      mesh, velocity_fe, velocity_dofh, u_inflow_func, inflow_dofs, 0.0);

  if (u_initial_.size() != NV)
    throw std::runtime_error(
        "Initial condition vector size does not match the count of velocity "
        "DOFs!");

  u_initial = u_initial_;
  u = u_initial_;
}

void Chorin::solve() {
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

  for (int i = 0; i < n_steps; i++) {
    /* 1. Solve predictor equation and obtain tentative velocity */
    // Convection matrix
    SparseMatrix CC = asm_convection_matrix(mesh, velocity_fe, velocity_dofh,
                                            u.head(nv), u.tail(nv));

    VectorXd predictor_rhs = MM * u - dt * (KK * u + CC * u);

    apply_dirichlet_bc_vec(MM, predictor_rhs, u_dirichlet_mask_v,
                           u_dirichlet_vals);

    u_tentative = predictor_cg_solver.solve(predictor_rhs);

    if (predictor_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Predictor CG solve failed!");
    }

    /* 2. Solve the Poisson pressure equation and obtain pressure */
    VectorXd pressure_rhs = (-1.0 / dt) * BB * u_tentative;

    apply_dirichlet_bc_vec(A, pressure_rhs, p_dirichlet_mask, p_dirichlet_vals);

    p = pressure_cg_solver.solve(pressure_rhs);

    if (pressure_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Pressure CG solve failed!");
    }

    /* 3. Solve corrector equation and obtain velocity at next timestep */
    VectorXd corrector_rhs = MM * u_tentative - dt * GG * p;

    apply_dirichlet_bc_vec(MM, corrector_rhs, u_dirichlet_mask_v,
                           u_dirichlet_vals);

    u = predictor_cg_solver.solve(corrector_rhs);

    if (predictor_cg_solver.info() != Eigen::Success) {
      throw std::runtime_error("Predictor CG solve failed!");
    }
  }
}
}  // namespace nsfem::solvers
