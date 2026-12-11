#include "poisson.h"

namespace nsfem::solvers {
using nsfem::assembly::asm_stiffness_matrix, nsfem::assembly::asm_global_vec;
using nsfem::fem::FE, nsfem::fem::DOFHandler;

Poisson::Poisson(const Mesh& mesh_,
                 const FE& fe_,
                 const DOFHandler& dofh_,
                 STFunction f_func_,
                 STFunction dir_func_)
    : mesh(mesh_), fe(fe_), dofh(dofh_), f_func(f_func_), dir_func(dir_func_) {
  rhs_vec.resize(dofh.get_global_ndofs());
}

VectorXd Poisson::solve() {
  const int global_ndofs = dofh.get_global_ndofs();

  // Assemble stiffness matrix
  SparseMatrix K = asm_stiffness_matrix(mesh, fe, dofh);

  // Find Dirichlet DOFs
  const std::vector<bool> is_dirichlet =
      get_physical_group_dofs(mesh, dofh, {"Dirichlet"});

  // Assemble RHS
  rhs_vec = asm_global_vec(mesh, fe, dofh, f_func, 0.0);

  //   Compute Dirichlet values
  const auto dirichlet_values =
      get_dirichlet_values(mesh, fe, dofh, is_dirichlet, dir_func, 0.0);

  // Apply Dirichlet BC to system
  apply_dirichlet_bc(K, rhs_vec, is_dirichlet, dirichlet_values);

  //   Solve with CG
  const VectorXd initial_guess = VectorXd::Zero(global_ndofs);
  Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower | Eigen::Upper> cg;

  cg.compute(K);

  std::cout << "global ndofs = " << global_ndofs << '\n';
  std::cout << "initial_guess =       = " << initial_guess.size() << '\n';
  std::cout << "K       = " << K.rows() << " x " << K.cols() << '\n';
  std::cout << "rhs_vec = " << rhs_vec.size() << '\n';
  std::cout << "nodes   = " << mesh.nodes.size() << '\n';

  VectorXd solution = cg.solveWithGuess(rhs_vec, initial_guess);

  return solution;
}

void solve_poisson() {
  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");
  build_unique_edges_list(mesh);

  const nsfem::fem::P2_FE fe;

  const DOFHandler dofh(mesh, fe);

  std::cout << "========================================\n";
  std::cout << "Poisson equation\n";
  std::cout << "========================================\n";

  nsfem::solvers::Poisson poisson(mesh, fe, dofh, nsfem::convergence::func,
                                  nsfem::convergence::dir_func);

  const VectorXd poisson_sol = poisson.solve();

  const VectorXd poisson_exact = nsfem::convergence::analytical_sol(
      mesh, fe, dofh, nsfem::convergence::sol_func, 0.0);

  std::cout << "----------\n";
  std::cout << "L2 error = "
            << nsfem::convergence::global_l2_err(mesh, fe, dofh, poisson_sol,
                                                 nsfem::convergence::sol_func,
                                                 0.0)
            << '\n';

  double poisson_max_error = 0.0;

  std::cout << "poisson_sol.size() = " << poisson_sol.size() << '\n';
  std::cout << "mesh.nodes.size() = " << mesh.nodes.size() << '\n';
  std::cout << "global ndofs = " << dofh.get_global_ndofs() << '\n';

  for (Eigen::Index i = 0; i < poisson_sol.size(); ++i) {
    poisson_max_error = std::max(poisson_max_error,
                                 std::abs(poisson_sol(i) - poisson_exact(i)));
  }

  std::cout << "Max nodal error = " << poisson_max_error << '\n';

  auto [poisson_min_it, poisson_max_it] =
      std::minmax_element(poisson_sol.begin(), poisson_sol.end());

  std::cout << "FEM min = " << *poisson_min_it << '\n';
  std::cout << "FEM max = " << *poisson_max_it << '\n';
}

}  // namespace nsfem::solvers
