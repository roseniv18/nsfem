#ifndef HEAT_EQ_H
#define HEAT_EQ_H

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <vector>
#include "FEM/assemble/assemble.h"
#include "FEM/convergence/convergence.h"
#include "FEM/finite_element/finite_element.h"
#include "helpers/helpers.h"
#include "linalg/conjugate_gradient.h"
#include "mesh/mesh.h"

/** Solve the 2D heat equation on the unit square
 * du/dt​ − Δu = 0
 * u(x,y,0) = sin(πx) * sin(πy)
 * u(.,.,t) = 0, dOmega (homogeneous Dirichlet BC)
 */
namespace nsfem::solvers {
using Eigen::MatrixXd, Eigen::VectorXd;
using nsfem::fem::FE, nsfem::fem::DOFHandler;
using SparseMatrix = Eigen::SparseMatrix<double>;
using std::exp;
using std::sin;
using std::numbers::pi;

class HeatEq {
 public:
  HeatEq(const Mesh& mesh,
         const FE& fe,
         const DOFHandler& dofh,
         const double dt,
         double T,
         STFunction h_func,
         STFunction h_dir_func);
  void update_rhs(double t);
  VectorXd solve();

 private:
  const Mesh& mesh;
  const FE& fe;
  const DOFHandler& dofh;

  VectorXd initial_condition;
  VectorXd rhs_vec;

  STFunction h_func;
  STFunction h_dir_func;

  double dt{};
  double T{};
  int n_steps{};
};

void solve_heat_eq(const double dt, const double T);

}  // namespace nsfem::solvers

#endif
