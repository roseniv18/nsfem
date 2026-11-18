#include "assemble.h"

namespace nsfem::assembly {
MatrixXd gen_local_velocity_stiffness_matr(const FEMap2D& mapping,
                                           const FE& fe,
                                           const double viscosity) {
  const int ndofs = fe.get_ndofs();

  // ndofs vector basis functions with 2 components each
  MatrixXd K = MatrixXd::Zero(2 * ndofs, 2 * ndofs);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);
    const double weight = quad_weights.at(q);

    const double detJ = std::abs(mapping.det_jacobian(pt));
    const auto grad_bfs = fe.evaluate_grad_bfs(pt);
    const auto JinvT = mapping.jacobianInvT(pt);

    // ref grad -> phys grad
    std::vector<Eigen::Vector2d> phys_grads(ndofs);
    for (int i = 0; i < ndofs; i++) {
      const Eigen::Vector2d ref_grad(grad_bfs.at(i).at(0),
                                     grad_bfs.at(i).at(1));

      phys_grads.at(i) = JinvT * ref_grad;
    }

    for (int i = 0; i < ndofs; i++) {
      for (int j = 0; j < ndofs; j++) {
        const double kij =
            viscosity * weight * detJ * phys_grads.at(i).dot(phys_grads.at(j));

        K(i, j) += kij;

        K(ndofs + i, ndofs + j) += kij;
      }
    }
  }

  return K;
}

}  // namespace nsfem::assembly
