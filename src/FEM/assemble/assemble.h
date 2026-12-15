#ifndef FEM_ASSEMBLE_H
#define FEM_ASSEMBLE_H

#include <stdlib.h>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <memory>
#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"
#include "FEM/mapping/phys_node.h"
#include "FEM/mapping/ref_node.h"
#include "FEM/quadrature/quadrature.h"
#include "math/function.h"
#include "mesh/mesh.h"

namespace nsfem::assembly {

using Eigen::MatrixXd, Eigen::VectorXd, Eigen::Vector2d;
using SparseMatrix = Eigen::SparseMatrix<double>;
using nsfem::fem::FE, nsfem::fem::DOFHandler,
    nsfem::fem::component_major_global_dof;
using nsfem::mapping::FEMap2D;
using nsfem::mesh::Mesh, nsfem::mesh::Element, nsfem::mesh::is_triangle_type,
    nsfem::mesh::get_element_nodes;

// generate a local stiffness matrix for given element
MatrixXd gen_local_stiffness_matr(const FEMap2D& mapping, const FE& fe);

// assemble global stiffness matrix
SparseMatrix asm_stiffness_matrix(const Mesh& mesh,
                                  const FE& fe,
                                  const DOFHandler& dofh);

// generate a local mass matrix for given element
MatrixXd gen_local_mass_matr(const FEMap2D& mapping, const FE& fe);

// assemble global mass matrix
SparseMatrix asm_mass_matrix(const Mesh& mesh,
                             const FE& fe,
                             const DOFHandler& dofh);

// assemble a global block matrix MM = [[M 0] [0 M]]
SparseMatrix build_block_diagonal_matrix(const SparseMatrix& M);

// generate a local load vector
VectorXd gen_local_vec(const FEMap2D& mapping,
                       STFunction func,
                       const FE& element,
                       double t);

// assemble global load vector
VectorXd asm_global_vec(const Mesh& mesh,
                        const FE& fe,
                        const DOFHandler& dofh,
                        STFunction func,
                        double t);

// generate local velocity stiffness matrix (stokes)
MatrixXd gen_local_velocity_stiffness_matr(const FEMap2D& mapping,
                                           const FE& fe,
                                           const double viscosity);

SparseMatrix asm_velocity_stiffness_matrix(const Mesh& mesh,
                                           const FE& fe,
                                           const double viscosity,
                                           const DOFHandler& dofh);

// generate local velocity-pressure coupling matrix (stokes)
MatrixXd gen_local_velocity_pressure_matr(const FEMap2D& mapping,
                                          const FE& velocity_fe,
                                          const FE& pressure_fe);

// assemble Stokes system
SparseMatrix asm_stokes_matrix(const Mesh& mesh,
                               const FE& velocity_fe,
                               const FE& pressure_fe,
                               const DOFHandler& velocity_dofh,
                               const DOFHandler& pressure_dofh,
                               double viscosity);

//   generate local convection matrix (navier-stokes)
MatrixXd gen_local_convection_matr(const FEMap2D& mapping,
                                   const FE& velocity_fe,
                                   const VectorXd& ux_local,
                                   const VectorXd& uy_local);

//    assemble global convection matrix
SparseMatrix asm_convection_matrix(const Mesh& mesh,
                                   const FE& fe,
                                   const DOFHandler& dofh,
                                   const VectorXd& ux,
                                   const VectorXd& uy);

//    apply convection operator directly (matrix-free method)
VectorXd apply_convection_operator(const Mesh& mesh,
                                   const FE& fe,
                                   const DOFHandler& dofh,
                                   const VectorXd& ux,
                                   const VectorXd& uy);

//    generate local div matrix
MatrixXd gen_local_divergence_matr(const FEMap2D& mapping,
                                   const FE& velocity_fe,
                                   const FE& pressure_fe);

//    assemble global divergence matrix B = [Bxx Byy]
SparseMatrix asm_divergence_matrix(const Mesh& mesh,
                                   const FE& velocity_fe,
                                   const FE& pressure_fe,
                                   const DOFHandler& velocity_dofh,
                                   const DOFHandler& pressure_dofh);

//    generate local pressure gradient matrix
MatrixXd gen_local_pressure_gradient_matr(const FEMap2D& mapping,
                                          const FE& velocity_fe,
                                          const FE& pressure_fe);

//   assemble global pressure gradient matrix Bp = [Bp_xx Bp_yy]^T
SparseMatrix asm_pressure_gradient_matrix(const Mesh& mesh,
                                          const FE& velocity_fe,
                                          const FE& pressure_fe,
                                          const DOFHandler& velocity_dofh,
                                          const DOFHandler& pressure_dofh);

//   assemble velocity load vector
VectorXd asm_velocity_load_vector(const Mesh& mesh,
                                  const FE& velocity_fe,
                                  const DOFHandler& velocity_dofh,
                                  VecFunction forcing,
                                  double t);

// generate local forcing vector for Stokes
VectorXd gen_local_stokes_forcing_vector(const FEMap2D& mapping,
                                         const FE& velocity_fe,
                                         const StokesFunction& forcing,
                                         const double viscosity);

//  assemble global Stokes RHS
VectorXd asm_stokes_rhs(const Mesh& mesh,
                        const FE& velocity_fe,
                        const DOFHandler& velocity_dofh,
                        const DOFHandler& pressure_dofh,
                        StokesFunction stokes_f_func,
                        const double viscosity);

// apply Dirichlet boundary conditions
void apply_dirichlet_bc(SparseMatrix& A,
                        VectorXd& vec,
                        const std::vector<bool>& is_dirichlet,
                        const std::vector<double>& dirichlet_vals);

void apply_dirichlet_bc_matr(SparseMatrix& A,
                             const std::vector<bool>& is_dirichlet);

void apply_dirichlet_bc_vec(const SparseMatrix& A,
                            VectorXd& vec,
                            const std::vector<bool>& is_dirichlet,
                            const std::vector<double>& dirichlet_vals);

}  // namespace nsfem::assembly

#endif
