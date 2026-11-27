#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "FEM/assemble/assemble.h"
#include "FEM/finite_element/P1_element.h"
#include "FEM/finite_element/P2_element.h"
#include "FEM/finite_element/dof_handler.h"
#include "helpers/helpers.h"
#include "mesh/mesh.h"

using Eigen::VectorXd, Eigen::MatrixXd, Eigen::SparseMatrix;

using nsfem::assembly::asm_velocity_stiffness_matrix,
    nsfem::assembly::asm_convection_matrix,
    nsfem::assembly::asm_divergence_matrix,
    nsfem::assembly::asm_pressure_gradient_matrix,
    nsfem::assembly::asm_stokes_rhs, nsfem::assembly::asm_global_vec;
using nsfem::fem::DOFHandler, nsfem::fem::P1_FE, nsfem::fem::P2_FE;
using nsfem::mesh::Mesh;

/** VELOCITY STIFFNESS MATRIX
 * - Dimensions
 * - Symmetry
 * - Identical diagonal blocks
 * - Zero off-diagonal blocks
 */
TEST(NavierStokesGlobalAssemblyTest, VelocityStiffnessMatrix) {
  const Mesh& mesh = make_two_triangle_mesh();

  const P2_FE velocity_fe;
  const DOFHandler velocity_dofh(mesh, velocity_fe);

  const double viscosity = 1.0;

  const SparseMatrix K = asm_velocity_stiffness_matrix(
      mesh, velocity_fe, viscosity, velocity_dofh);

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();
  const Eigen::Index NV = 2 * nv;

  ASSERT_EQ(K.rows(), NV);
  ASSERT_EQ(K.cols(), NV);

  const MatrixXd K_dense = MatrixXd(K);

  const MatrixXd Kxx = K_dense.topLeftCorner(nv, nv);
  const MatrixXd Kyy = K_dense.bottomRightCorner(nv, nv);

  const MatrixXd Kxy = K_dense.topRightCorner(nv, nv);
  const MatrixXd Kyx = K_dense.bottomLeftCorner(nv, nv);

  EXPECT_LT((Kxx - Kyy).norm(), test_dtol);

  //   Off-diagonal blocks should be 0
  EXPECT_LT(Kxy.norm(), test_dtol);
  EXPECT_LT(Kyx.norm(), test_dtol);

  EXPECT_GT(Kxx.norm(), test_dtol);

  EXPECT_LT((Kxx - Kxx.transpose()).norm(), test_dtol);
  EXPECT_LT((Kyy - Kyy.transpose()).norm(), test_dtol);
}

/** CONVECTION MATRIX
 * Using a constant velocity field u_h = (1, 0)
 * - Dimensions
 * - Symmetry
 * - Identical diagonal blocks
 * - Zero off-diagonal blocks
 */
TEST(NavierStokesGlobalAssemblyTest, ConvectionMatrix) {
  Mesh mesh = make_two_triangle_mesh();

  const P2_FE velocity_fe;
  const DOFHandler velocity_dofh(mesh, velocity_fe);

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();

  const VectorXd ux = VectorXd::Ones(nv);
  const VectorXd uy = VectorXd::Zero(nv);

  const SparseMatrix C =
      asm_convection_matrix(mesh, velocity_fe, velocity_dofh, ux, uy);

  const Eigen::Index NV = 2 * nv;

  ASSERT_EQ(C.rows(), NV);
  ASSERT_EQ(C.cols(), NV);

  const MatrixXd C_dense = MatrixXd(C);

  const MatrixXd Cxx = C_dense.topLeftCorner(nv, nv);
  const MatrixXd Cyy = C_dense.bottomRightCorner(nv, nv);

  const MatrixXd Cxy = C_dense.topRightCorner(nv, nv);
  const MatrixXd Cyx = C_dense.bottomLeftCorner(nv, nv);

  EXPECT_LT((Cxx - Cyy).norm(), test_dtol);
  EXPECT_LT(Cxy.norm(), test_dtol);
  EXPECT_LT(Cyx.norm(), test_dtol);

  EXPECT_GT(Cxx.norm(), test_dtol);
}

/** DIVERGENCE MATRIX B = [B1 B2]
 * - Dimensions
 * - Nonzero blocks B1 and B2
 * - Check if constant u_h is in nullspace of B
 */
TEST(NavierStokesGlobalAssemblyTest, DivergenceMatrix) {
  Mesh mesh = make_two_triangle_mesh();

  const P2_FE velocity_fe;
  const P1_FE pressure_fe;

  const DOFHandler velocity_dofh(mesh, velocity_fe);
  const DOFHandler pressure_dofh(mesh, pressure_fe);

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();
  const Eigen::Index np = pressure_dofh.get_global_ndofs();

  const SparseMatrix B = asm_divergence_matrix(mesh, velocity_fe, pressure_fe,
                                               velocity_dofh, pressure_dofh);

  ASSERT_EQ(B.rows(), np);
  ASSERT_EQ(B.cols(), 2 * nv);

  const MatrixXd B_dense = MatrixXd(B);

  EXPECT_GT(B_dense.leftCols(nv).norm(), test_dtol);

  EXPECT_GT(B_dense.rightCols(nv).norm(), test_dtol);

  // Constant x-velocity field
  VectorXd ux = VectorXd::Zero(2 * nv);
  ux.head(nv).setOnes();

  // Constant y-velocity field
  VectorXd uy = VectorXd::Zero(2 * nv);
  uy.tail(nv).setOnes();

  EXPECT_LT((B * ux).norm(), 10.0 * test_dtol);
  EXPECT_LT((B * uy).norm(), 10.0 * test_dtol);
}

/** PRESSURE GRADIENT MATRIX Gp = [Gp1 Gp2]^T
 * - Dimensions
 * - Nonzero blocks Gp1 and Gp2
 * - Check if constant pressure vector is in nullspace of Gp
 */
TEST(NavierStokesGlobalAssemblyTest, PressureGradientMatrixProperties) {
  Mesh mesh = make_two_triangle_mesh();

  const P2_FE velocity_fe;
  const P1_FE pressure_fe;

  const DOFHandler velocity_dofh(mesh, velocity_fe);
  const DOFHandler pressure_dofh(mesh, pressure_fe);

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();
  const Eigen::Index np = pressure_dofh.get_global_ndofs();

  const SparseMatrix Gp = asm_pressure_gradient_matrix(
      mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh);

  ASSERT_EQ(Gp.rows(), 2 * nv);
  ASSERT_EQ(Gp.cols(), np);

  const MatrixXd Gp_dense = MatrixXd(Gp);

  EXPECT_GT(Gp_dense.topRows(nv).norm(), test_dtol);

  EXPECT_GT(Gp_dense.bottomRows(nv).norm(), test_dtol);

  const VectorXd constant_pressure = VectorXd::Ones(np);

  EXPECT_LT((Gp * constant_pressure).norm(), 10.0 * test_dtol);
}
