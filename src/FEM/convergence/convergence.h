#ifndef CONVERGENCE_H
#define CONVERGENCE_H

#include <Eigen/Dense>
#include <functional>
#include <vector>
#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"
#include "FEM/quadrature/quadrature.h"
#include "math/function.h"
#include "mesh/mesh.h"

namespace nsfem::convergence {

using Eigen::MatrixXd, Eigen::VectorXd, Eigen::Vector2d;
using nsfem::fem::FE, nsfem::fem::DOFHandler;
using nsfem::mapping::FEMap2D;
using nsfem::mesh::Mesh, nsfem::mesh::Element, nsfem::mesh::Node;
using std::sin, std::numbers::pi, std::exp;

double element_l2_err_sq(const std::size_t element_id,
                         const Mesh& mesh,
                         const Element& element,
                         const FE& fe,
                         const DOFHandler& dofh,
                         const VectorXd& fem_sol,
                         STFunction exact_sol,
                         const double t);

double global_l2_err(const Mesh& mesh,
                     const FE& fe,
                     const DOFHandler& dofh,
                     const VectorXd& fem_sol,
                     STFunction exact_sol,
                     const double t);

//  STOKES
Vector2d stokes_func(const double x, const double y, const double viscosity);
Vector2d stokes_dir_func(const double x, const double y, const double t);
double stokes_ux_func(const double x, const double y, const double t);
double stokes_uy_func(const double x, const double y, const double t);
double stokes_p_func(const double x, const double y, const double t);

// NAVIER STOKES
Vector2d u_inflow_func(const double x, const double y, const double t = 0.0);
Vector2d ns_u_dir_func(const double x, const double y, const double t);
double ns_p_dir_func(const double x, const double y, const double t);

//  POISSON
double dir_func(const double x, const double y, const double t = 0.0);
double func(const double x, const double y, const double t = 0.0);
double sol_func(const double x, const double y, const double t = 0.0);
VectorXd analytical_sol(const Mesh& mesh,
                        const FE& fe,
                        const DOFHandler& dofh,
                        STFunction exact_sol,
                        const double t);

// HEAT
double h_dir_func(const double x, const double y, const double t);
double h_func(const double x, const double y, const double t);
double h_initial_func(const double x, const double y, const double t = 0.0);
double h_sol_func(const double x, const double y, const double t);

}  // namespace nsfem::convergence
#endif
