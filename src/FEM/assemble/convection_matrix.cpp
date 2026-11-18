#include "assemble.h"

namespace nsfem::assembly {

MatrixXd gen_local_convection_matr(const FEMap2D& mapping,
                                   const FE& velocity_fe) {
  const int ndofs = velocity_fe.get_ndofs();

  MatrixXd ls_matrix = MatrixXd::Zero(ndofs, ndofs);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const auto ref_grads = velocity_fe.evaluate_grad_bfs(pt);

    const double detJ = std::abs(mapping.det_jacobian(pt));
    const MatrixXd JinvT = mapping.jacobianInvT(pt);

    // Physical gradients' values at this quadrature point (xi, eta)
    std::vector<PhysNode> phys_grads(ndofs);

    for (int i = 0; i < ndofs; i++) {
      phys_grads.at(i).x = JinvT(0, 0) * ref_grads.at(i).at(0) +
                           JinvT(0, 1) * ref_grads.at(i).at(1);

      phys_grads.at(i).y = JinvT(1, 0) * ref_grads.at(i).at(0) +
                           JinvT(1, 1) * ref_grads.at(i).at(1);
    }

    for (int i = 0; i < ndofs; i++) {
      for (int j = 0; j < ndofs; j++) {
        const double dot = phys_grads.at(i).x * phys_grads.at(j).x +
                           phys_grads.at(i).y * phys_grads.at(j).y;

        ls_matrix(i, j) += detJ * quad_weights.at(q) * dot;
      }
    }
  }

  return ls_matrix;
}
}  // namespace nsfem::assembly
