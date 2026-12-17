
#include <gtest/gtest.h>
#include <Eigen/Dense>

#include "FEM/assemble/assemble.h"
#include "FEM/assemble/element_cache.h"
#include "FEM/convergence/convergence.h"
#include "FEM/finite_element/P1_element.h"
#include "FEM/finite_element/P2_element.h"
#include "helpers/helpers.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;

using namespace nsfem::assembly;
using nsfem::fem::FEType;
using nsfem::fem::P1_FE;
using nsfem::fem::P2_FE;

void expect_matrix_near(const MatrixXd& actual, const MatrixXd& expected) {
  EXPECT_EQ(actual.rows(), expected.rows());
  EXPECT_EQ(actual.cols(), expected.cols());

  if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
    return;
  }

  for (int i = 0; i < actual.rows(); i++) {
    for (int j = 0; j < actual.cols(); j++) {
      EXPECT_NEAR(actual(i, j), expected(i, j), test_dtol)
          << "Mismatch at (" << i << ", " << j << ")";
    }
  }
}

// Take a scalar matrix and generate two diagonal blocks
MatrixXd duplicate_diagonal_blocks(const MatrixXd& A) {
  MatrixXd result = MatrixXd::Zero(2 * A.rows(), 2 * A.cols());

  result.topLeftCorner(A.rows(), A.cols()) = A;
  result.bottomRightCorner(A.rows(), A.cols()) = A;

  return result;
}

// Local pressure gradient

TEST(LocalPressureGradientTest, HasExpectedEntries) {
  const P1_FE pressure_fe;
  const P2_FE velocity_fe;

  const std::vector<Node> nodes{{1, 0.0, 0.0}, {2, 1.0, 0.0}, {3, 0.0, 1.0},
                                {4, 0.5, 0.0}, {5, 0.5, 0.5}, {6, 0.0, 0.5}};

  const FEMap2D mapping(phys_element_tr6, nodes, velocity_fe);

  const MatrixXd Gp =
      gen_local_pressure_gradient_matr(mapping, velocity_fe, pressure_fe);

  ASSERT_EQ(Gp.rows(), 12);
  ASSERT_EQ(Gp.cols(), 3);

  MatrixXd expected_Gx = MatrixXd::Zero(6, 3);
  MatrixXd expected_Gy = MatrixXd::Zero(6, 3);

  for (int i = 3; i < 6; i++) {
    expected_Gx(i, 0) = -1.0 / 6.0;
    expected_Gx(i, 1) = 1.0 / 6.0;

    expected_Gy(i, 0) = -1.0 / 6.0;
    expected_Gy(i, 2) = 1.0 / 6.0;
  }

  MatrixXd expected_Gp(12, 3);

  expected_Gp.topRows(6) = expected_Gx;
  expected_Gp.bottomRows(6) = expected_Gy;

  expect_matrix_near(Gp, expected_Gp);
}

// Local divergence

TEST(LocalDivergenceTest, HasExpectedEntries) {
  const P1_FE pressure_fe;
  const P2_FE velocity_fe;

  const std::vector<Node> nodes{{1, 0.0, 0.0}, {2, 1.0, 0.0}, {3, 0.0, 1.0},
                                {4, 0.5, 0.0}, {5, 0.5, 0.5}, {6, 0.0, 0.5}};

  const FEMap2D mapping(phys_element_tr6, nodes, velocity_fe);

  const MatrixXd B =
      gen_local_divergence_matr(mapping, velocity_fe, pressure_fe);

  ASSERT_EQ(B.rows(), 3);
  ASSERT_EQ(B.cols(), 12);

  MatrixXd expected_Bx(3, 6);

  expected_Bx << -1.0 / 6.0, 0, 0, 1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0, 0,
      1.0 / 6.0, 0, -1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0, 0, 0, 0, 0, 1.0 / 3.0,
      -1.0 / 3.0;

  MatrixXd expected_By(3, 6);

  expected_By << -1.0 / 6.0, 0, 0, -1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0, 0, 0,
      -1.0 / 3.0, 1.0 / 3.0, 0, 0, 0, 1.0 / 6.0, -1.0 / 6.0, 1.0 / 6.0,
      -1.0 / 6.0;

  MatrixXd expected_B(3, 12);

  expected_B.leftCols(6) = expected_Bx;
  expected_B.rightCols(6) = expected_By;

  expect_matrix_near(B, expected_B);
}

// Helper: create local element cache for a single triangle

static ElementData create_local_element_cache(const FE& fe,
                                              const FE& fe_geo,
                                              const std::vector<Node>& nodes) {
  const Element& element = phys_element_tr6;

  const FEMap2D mapping(element, nodes, fe_geo);

  ElementData element_data;

  const std::size_t n_quad_points = quad_nodes.size();

  element_data.mapping_data.reserve(n_quad_points);

  for (std::size_t q = 0; q < n_quad_points; q++) {
    const RefNode& pt = quad_nodes[q];

    MappingData mapping_data;

    mapping_data.weight = std::abs(mapping.det_jacobian(pt)) * quad_weights[q];

    mapping_data.phys_grads = mapping.gen_local_phys_grads(fe, pt);

    element_data.mapping_data.push_back(std::move(mapping_data));
  }

  return element_data;
}

// Local convection: constant velocity

TEST(LocalConvectionTest, HasExpectedEntriesForConstantVelocity) {
  const P2_FE velocity_fe;

  const std::vector<Node> nodes{{1, 0.0, 0.0}, {2, 1.0, 0.0}, {3, 0.0, 1.0},
                                {4, 0.5, 0.0}, {5, 0.5, 0.5}, {6, 0.0, 0.5}};

  // Precompute cache
  const auto bf_values = precompute_basis(velocity_fe, quad_nodes);

  const auto element_data =
      create_local_element_cache(velocity_fe, velocity_fe, nodes);

  const int n = velocity_fe.get_ndofs();

  // Constant velocity fields
  const VectorXd one = VectorXd::Ones(n);
  const VectorXd zero = VectorXd::Zero(n);

  const MatrixXd Cx =
      gen_local_convection_matr(bf_values, element_data, one, zero);

  const MatrixXd Cy =
      gen_local_convection_matr(bf_values, element_data, zero, one);

  ASSERT_EQ(Cx.rows(), 12);
  ASSERT_EQ(Cx.cols(), 12);

  ASSERT_EQ(Cy.rows(), 12);
  ASSERT_EQ(Cy.cols(), 12);

  MatrixXd expected_Cx(6, 6);

  expected_Cx << -1.0 / 15.0, -1.0 / 30.0, 0, 1.0 / 10.0, -1.0 / 30.0,
      1.0 / 30.0, 1.0 / 30.0, 1.0 / 15.0, 0, -1.0 / 10.0, -1.0 / 30.0,
      1.0 / 30.0, 1.0 / 30.0, -1.0 / 30.0, 0, 0, 1.0 / 15.0, -1.0 / 15.0,
      -1.0 / 10.0, 1.0 / 10.0, 0, 0, 2.0 / 15.0, -2.0 / 15.0, 1.0 / 30.0,
      1.0 / 10.0, 0, -2.0 / 15.0, 4.0 / 15.0, -4.0 / 15.0, -1.0 / 10.0,
      -1.0 / 30.0, 0, 2.0 / 15.0, 4.0 / 15.0, -4.0 / 15.0;

  MatrixXd expected_Cy(6, 6);

  expected_Cy << -1.0 / 15.0, 0, -1.0 / 30.0, 1.0 / 30.0, -1.0 / 30.0,
      1.0 / 10.0, 1.0 / 30.0, 0, -1.0 / 30.0, -1.0 / 15.0, 1.0 / 15.0, 0,
      1.0 / 30.0, 0, 1.0 / 15.0, 1.0 / 30.0, -1.0 / 30.0, -1.0 / 10.0,
      -1.0 / 10.0, 0, -1.0 / 30.0, -4.0 / 15.0, 4.0 / 15.0, 2.0 / 15.0,
      1.0 / 30.0, 0, 1.0 / 10.0, -4.0 / 15.0, 4.0 / 15.0, -2.0 / 15.0,
      -1.0 / 10.0, 0, 1.0 / 10.0, -2.0 / 15.0, 2.0 / 15.0, 0;

  const MatrixXd expected_Cx_full = duplicate_diagonal_blocks(expected_Cx);

  const MatrixXd expected_Cy_full = duplicate_diagonal_blocks(expected_Cy);

  expect_matrix_near(Cx, expected_Cx_full);
  expect_matrix_near(Cy, expected_Cy_full);
}

// Local convection: quadratic velocity

TEST(LocalConvectionTest, HasExpectedEntriesForQuadraticVelocity) {
  const P2_FE velocity_fe;

  const std::vector<Node> nodes{{1, 0.0, 0.0}, {2, 1.0, 0.0}, {3, 0.0, 1.0},
                                {4, 0.5, 0.0}, {5, 0.5, 0.5}, {6, 0.0, 0.5}};

  // Precompute cache
  const auto bf_values = precompute_basis(velocity_fe, quad_nodes);

  const auto element_data =
      create_local_element_cache(velocity_fe, velocity_fe, nodes);

  // P2 interpolation coefficients for:
  // u_h(x,y) = (x^2, y^2)

  VectorXd u1(6);
  u1 << 0, 1, 0, 0.25, 0.25, 0;

  VectorXd u2(6);
  u2 << 0, 0, 1, 0, 0.25, 0.25;

  const MatrixXd C = gen_local_convection_matr(bf_values, element_data, u1, u2);

  ASSERT_EQ(C.rows(), 12);
  ASSERT_EQ(C.cols(), 12);

  MatrixXd expected_C0(6, 6);

  expected_C0 << -6, -11, -11, 20, -12, 20, 14, 51, -11, -62, 2, 6, 14, -11, 51,
      6, 2, -62, -8, 54, 10, -64, 40, -32, 36, 54, 54, -120, 96, -120, -8, 10,
      54, -32, 40, -64;

  expected_C0 /= 1260.0;

  const MatrixXd expected_C = duplicate_diagonal_blocks(expected_C0);

  expect_matrix_near(C, expected_C);
}
