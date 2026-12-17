#include "convection_operator.h"

ConvectionOperator::ConvectionOperator(const Mesh& mesh_,
                                       const FE& fe_,
                                       const FE& fe_geo_,
                                       const DOFHandler& dofh_,
                                       const std::vector<RefNode>& quad_nodes_,
                                       const std::vector<double>& quad_weights_)
    : mesh(mesh_),
      fe(fe_),
      fe_geo(fe_geo_),
      dofh(dofh_),
      quad_nodes(quad_nodes_),
      quad_weights(quad_weights_) {
  local_nv = static_cast<Eigen::Index>(fe_.get_ndofs());
  nv = static_cast<Eigen::Index>(dofh.get_global_ndofs());

  /* Pre-compute basis function values at quad points */
  bf_values.resize(quad_nodes.size());

  for (std::size_t i = 0; i < bf_values.size(); i++) {
    bf_values.at(i).resize(local_nv);
  }

  for (std::size_t q = 0; q < quad_nodes.size(); ++q) {
    const auto bfs = fe.evaluate_bfs(quad_nodes[q]);

    for (std::size_t a = 0; a < local_nv; ++a) {
      bf_values[q][a] = bfs[a];
    }
  }

  //   Pre-compute geometry mapping data
  element_cache = precompute_mapping(mesh_, fe_, fe_geo_, dofh_, quad_nodes_,
                                     quad_weights_);
}

VectorXd ConvectionOperator::apply(const VectorXd& ux,
                                   const VectorXd& uy) const {
  if (ux.size() != nv || uy.size() != nv) {
    throw std::invalid_argument("Velocity dimensions do not match DOF count!");
  }

  const int max_threads = 12;

  omp_set_num_threads(max_threads);

  const std::size_t n_threads = max_threads;

  std::vector<VectorXd> thread_convection;
  thread_convection.reserve(n_threads);

  for (std::size_t t = 0; t < n_threads; t++) {
    thread_convection.emplace_back(VectorXd::Zero(2 * nv));
  }

  VectorXd convection = VectorXd::Zero(2 * nv);

#pragma omp parallel num_threads(max_threads)
  {
    VectorXd ux_local(local_nv);
    VectorXd uy_local(local_nv);

    VectorXd local_acc_x(local_nv);
    VectorXd local_acc_y(local_nv);

    const int tid = omp_get_thread_num();
    VectorXd& local_convection = thread_convection[tid];

#pragma omp for schedule(static)
    for (std::size_t k = 0; k < element_cache.size(); k++) {
      const auto& element_data = element_cache[k];

      local_acc_x.setZero();
      local_acc_y.setZero();

      for (Eigen::Index a = 0; a < local_nv; a++) {
        const std::size_t I =
            static_cast<Eigen::Index>(element_data.global_dofs[a]);

        ux_local(a) = ux[I];
        uy_local(a) = uy[I];
      }

      for (std::size_t q = 0; q < element_data.mapping_data.size(); q++) {
        const auto& bfs = bf_values[q];

        const auto& mapping_data = element_data.mapping_data[q];

        const auto& phys_grads = mapping_data.phys_grads;

        double uh_x = 0.0;
        double uh_y = 0.0;

        Vector2d grad_uh_x = Vector2d::Zero();
        Vector2d grad_uh_y = Vector2d::Zero();

        //   evaluate velocity and its gradients
        for (Eigen::Index a = 0; a < local_nv; a++) {
          uh_x += ux_local(a) * bfs[static_cast<std::size_t>(a)];
          uh_y += uy_local(a) * bfs[static_cast<std::size_t>(a)];

          grad_uh_x += ux_local(a) * phys_grads[static_cast<std::size_t>(a)];
          grad_uh_y += uy_local(a) * phys_grads[static_cast<std::size_t>(a)];
        }

        const double convection_x = uh_x * grad_uh_x.x() + uh_y * grad_uh_x.y();
        const double convection_y = uh_x * grad_uh_y.x() + uh_y * grad_uh_y.y();

        //   accumulate local convection
        for (Eigen::Index i = 0; i < local_nv; i++) {
          local_acc_x(i) += mapping_data.weight *
                            bfs[static_cast<std::size_t>(i)] * convection_x;
          local_acc_y(i) += mapping_data.weight *
                            bfs[static_cast<std::size_t>(i)] * convection_y;
        }
      }

      //   scatter local convection contributions into global vector
      for (Eigen::Index a = 0; a < local_nv; a++) {
        const Eigen::Index I =
            static_cast<Eigen::Index>(element_data.global_dofs[a]);

        local_convection(I) += local_acc_x(a);
        local_convection(I + nv) += local_acc_y(a);
      }
    }

//   combine thread-local results
#pragma omp for schedule(static)
    for (Eigen::Index i = 0; i < 2 * nv; i++) {
      double sum = 0.0;

      for (std::size_t t = 0; t < n_threads; t++) {
        sum += thread_convection[t](i);
      }

      convection(i) = sum;
    }
  }

  return convection;
}
