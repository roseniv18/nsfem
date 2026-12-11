#include "stokes.h"

namespace nsfem::solvers {
Stokes::Stokes(const Mesh& mesh_,
               const FE& velocity_fe_,
               const FE& pressure_fe_,
               const DOFHandler& velocity_dofh_,
               const DOFHandler& pressure_dofh_,
               StokesFunction stokes_f_func_,
               VecFunction stokes_dir_func_,
               double viscosity_)
    : mesh(mesh_),
      velocity_fe(velocity_fe_),
      pressure_fe(pressure_fe_),
      velocity_dofh(velocity_dofh_),
      pressure_dofh(pressure_dofh_),
      global_ndofs(2 * velocity_dofh_.get_global_ndofs() +
                   pressure_dofh_.get_global_ndofs()),
      stokes_f_func(stokes_f_func_),
      stokes_dir_func(stokes_dir_func_),
      viscosity(viscosity_) {
  rhs_vec.resize(global_ndofs);
}

Eigen::VectorXd Stokes::solve() {
  // Assemble velocity stiffness matrix
  // Assmeble velocity-pressure coupling matrix
  Eigen::SparseMatrix G = asm_stokes_matrix(
      mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh, viscosity);
  // Assemble RHS
  rhs_vec = asm_stokes_rhs(mesh, velocity_fe, velocity_dofh, pressure_dofh,
                           stokes_f_func, viscosity);

  const Eigen::Index n_velocity_dofs =
      static_cast<Eigen::Index>(velocity_dofh.get_global_ndofs());

  const Eigen::Index n_pressure_dofs =
      static_cast<Eigen::Index>(pressure_dofh.get_global_ndofs());

  const Eigen::Index pressure_offset = n_velocity_dofs * 2;

  const Eigen::Index total_dofs = 2 * n_velocity_dofs + n_pressure_dofs;

  if (G.rows() != total_dofs || G.cols() != total_dofs ||
      rhs_vec.size() != total_dofs) {
    throw std::runtime_error(
        "Stokes: Assembled system dimensions are incorrect!");
  }

  /**
   * Apply Dirichlet BCs
   */
  std::vector<bool> is_dirichlet(total_dofs, false);
  std::vector<double> dirichlet_vals(total_dofs, 0.0);

  const std::vector<bool> velocity_dirichlet_dofs =
      nsfem::mesh::get_physical_group_dofs(mesh, velocity_dofh, {"Dirichlet"});

  /**
   * Account for both velocity components
   */
  for (Eigen::Index i = 0; i < n_velocity_dofs; i++) {
    if (!velocity_dirichlet_dofs.at(i))
      continue;

    is_dirichlet.at(i) = true;
    is_dirichlet.at(i + n_velocity_dofs) = true;
  }

  /**
   * Pin an arbitrary pressure DOF (set it to dirichlet val)
   * This is done to remove the singularity from the global matrix G, which
   * arises from the pressure being defined only up to a constant. Another
   * approach would be  to use a Lagrange multiplier.
   */
  constexpr Eigen::Index pinned_pressure_dof = 0;

  const Eigen::Index global_pressure_dof =
      pinned_pressure_dof + pressure_offset;

  // the process of pinning the pressure DOF is equivalent to applying Dirichlet
  is_dirichlet.at(global_pressure_dof) = true;

  nsfem::assembly::apply_dirichlet_bc(G, rhs_vec, is_dirichlet, dirichlet_vals);

  Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;

  solver.compute(G);

  if (solver.info() != Eigen::Success) {
    throw std::runtime_error("Stokes: Sparse LU factorization failed!");
  }

  Eigen::VectorXd solution = solver.solve(rhs_vec);

  if (solver.info() != Eigen::Success || !solution.allFinite()) {
    throw std::runtime_error("Stokes: Linear system solve failed!");
  }

  return solution;
}

void solve_stokes(const double viscosity) {
  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");
  build_unique_edges_list(mesh);

  const nsfem::fem::P2_FE velocity_fe;
  const nsfem::fem::P1_FE pressure_fe;

  const DOFHandler velocity_dofh(mesh, velocity_fe);
  const DOFHandler pressure_dofh(mesh, pressure_fe);

  nsfem::solvers::Stokes stokes(mesh, velocity_fe, pressure_fe, velocity_dofh,
                                pressure_dofh, nsfem::convergence::stokes_func,
                                nsfem::convergence::stokes_dir_func, viscosity);

  const VectorXd stokes_sol = stokes.solve();

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();
  const Eigen::Index np = pressure_dofh.get_global_ndofs();

  const VectorXd ux = stokes_sol.head(nv);
  const VectorXd uy = stokes_sol.segment(nv, nv);
  const VectorXd p = stokes_sol.tail(np);

  const auto first_triangle = std::find_if(
      mesh.elements.begin(), mesh.elements.end(), [](const auto& element) {
        return nsfem::mesh::is_triangle_type(element.type);
      });

  if (first_triangle == mesh.elements.end())
    throw std::runtime_error("No triangular elements found!");

  const double pressure_reference_x =
      mesh.nodes.at(first_triangle->node_ids.at(0)).x;

  VectorXd pressure_aligned = p;
  pressure_aligned.array() += pressure_reference_x;

  const double ux_l2_err = nsfem::convergence::global_l2_err(
      mesh, velocity_fe, velocity_dofh, ux, nsfem::convergence::stokes_ux_func,
      0.0);

  const double uy_l2_err = nsfem::convergence::global_l2_err(
      mesh, velocity_fe, velocity_dofh, uy, nsfem::convergence::stokes_uy_func,
      0.0);

  const double velocity_l2_err =
      std::sqrt(ux_l2_err * ux_l2_err + uy_l2_err * uy_l2_err);

  const double pressure_l2_err = nsfem::convergence::global_l2_err(
      mesh, pressure_fe, pressure_dofh, pressure_aligned,
      nsfem::convergence::stokes_p_func, 0.0);

  std::cout << "\n========================================\n";
  std::cout << "Stokes equation\n";
  std::cout << "========================================\n";

  std::cout << "Velocity DOFs (scalar): " << nv << '\n';
  std::cout << "Pressure DOFs: " << np << '\n';
  std::cout << "Total DOFs: " << stokes_sol.size() << '\n';

  std::cout << "----------\n";
  std::cout << "L2 error (ux): " << ux_l2_err << '\n';
  std::cout << "L2 error (uy): " << uy_l2_err << '\n';
  std::cout << "L2 error (velocity): " << velocity_l2_err << '\n';
  std::cout << "L2 error (pressure): " << pressure_l2_err << '\n';

  std::cout << "Pinned pressure DOF: " << p(0) << '\n';

  std::cout << "Expected L2 convergence: " << '\n';
  std::cout << "P2 Velocity: O(h^3) " << '\n';
  std::cout << "P1 Pressure: O(h^2)" << '\n';
}
}  // namespace nsfem::solvers
