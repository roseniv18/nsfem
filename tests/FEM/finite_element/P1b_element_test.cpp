#include <gtest/gtest.h>

#include "FEM/finite_element/P1b_element.h"
#include "helpers/helpers.h"

using nsfem::fem::P1b_FE;

TEST(P1b_Element_Test, NodalProperty) {
  const P1b_FE fe;
  const auto ref_nodes = fe.get_ref_nodes();

  const std::size_t nodal_dofs = fe.get_ndofs() - 1;

  //   nodal property at the 3 vertices
  for (std::size_t i = 0; i < nodal_dofs; i++) {
    auto bfs = fe.evaluate_bfs(ref_nodes.at(i));

    for (int j = 0; j < fe.get_ndofs(); j++) {
      double expected{};
      if (i == j)
        expected = 1.0;
      else
        expected = 0.0;

      EXPECT_NEAR(bfs[j], expected, test_dtol);
    }
  }
}

/*
The value of the interior basis function of the P1b element should satisfy:
- 0 on the nodes
- 0 on the edges
- max value (1) at the barycenter (1/3, 1/3)
? note that P1b implementation assumes normalized bubble function, so max
? value is 1, instead of 1/27
- positive in the interior
*/
TEST(P1b_Element_Test, InteriorProperty) {
  const P1b_FE fe;
  const auto ref_nodes = fe.get_ref_nodes();

  const auto bubble_value = [&fe](const double xi, const double eta) {
    const auto bfs = fe.evaluate_bfs({xi, eta});
    return bfs[3];
  };

  //   node value check
  for (std::size_t i = 0; i < fe.get_ndofs() - 1; i++) {
    auto bfs = fe.evaluate_bfs(ref_nodes.at(i));
    EXPECT_NEAR(bfs[3], 0.0, test_dtol);
  }

  //   edge value check
  for (const double t : {0.25, 0.5, 0.75}) {
    // edge between (0,0) and (1,0)
    EXPECT_NEAR(bubble_value(t, 0.0), 0.0, test_dtol);

    // edge between (0,0) and (0,1)
    EXPECT_NEAR(bubble_value(0.0, t), 0.0, test_dtol);

    // edge between (1,0) and (0,1)
    EXPECT_NEAR(bubble_value(t, 1.0 - t), 0.0, test_dtol);
  }

  //   interior value check
  EXPECT_NEAR(bubble_value(1.0 / 3.0, 1.0 / 3.0), 1.0, test_dtol);

  EXPECT_GT(bubble_value(0.2, 0.3), 0.0);
}

TEST(P1b_Element_Test, BubbleSquaredIntegral) {
  double integral = 0.0;

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const auto& pt = quad_nodes.at(q);

    const double xi = pt.xi;
    const double eta = pt.eta;

    const double bubble = 27.0 * xi * eta * (1.0 - xi - eta);

    integral += quad_weights.at(q) * bubble * bubble;
  }

  EXPECT_NEAR(integral, 81.0 / 560.0, 1e-12);
}
