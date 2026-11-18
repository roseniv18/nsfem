#include "assemble.h"

namespace nsfem::assembly {
MatrixXd gen_local_velocity_pressure_matr(const FEMap2D& mapping,
                                          const FE& velocity_fe,
                                          const FE& pressure_fe) {
  const int velocity_ndofs = velocity_fe.get_ndofs();
  const int pressure_ndofs = pressure_fe.get_ndofs();

  MatrixXd B = MatrixXd::Zero(2 * velocity_ndofs, pressure_ndofs);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode pt = quad_nodes.at(q);
    const double weight = quad_weights.at(q);

    const auto vel_grad_bfs = velocity_fe.evaluate_grad_bfs(pt);
    const auto p_bfs = pressure_fe.evaluate_bfs(pt);

    const auto detJ = mapping.det_jacobian(pt);
    const auto JinvT = mapping.jacobianInvT(pt);

    std::vector<Eigen::Vector2d> phys_grads(velocity_ndofs);

    for (int i = 0; i < velocity_ndofs; i++) {
      const Eigen::Vector2d grad_ref(vel_grad_bfs.at(i).at(0),
                                     vel_grad_bfs.at(i).at(1));

      phys_grads.at(i) = JinvT * grad_ref;
    }

    for (int i = 0; i < velocity_ndofs; i++) {
      for (int a = 0; a < pressure_ndofs; a++) {
        B(i, a) += std::abs(detJ) * weight * p_bfs.at(a) * phys_grads.at(i).x();

        B(i + velocity_ndofs, a) +=
            std::abs(detJ) * weight * p_bfs.at(a) * phys_grads.at(i).y();
      }
    }
  }

  return B;
}

}  // namespace nsfem::assembly
