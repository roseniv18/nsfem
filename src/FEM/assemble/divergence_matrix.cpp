#include "assemble.h"

namespace nsfem::assembly {
MatrixXd gen_local_divergence_matr(const FEMap2D& mapping,
                                   const FE& velocity_fe,
                                   const FE& pressure_fe) {
  const int nv = velocity_fe.get_ndofs();
  const int np = pressure_fe.get_ndofs();

  MatrixXd B = MatrixXd::Zero(np, 2 * nv);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const auto pressure_bfs = pressure_fe.evaluate_bfs(pt);

    const auto velocity_phys_grads =
        mapping.gen_local_phys_grads(velocity_fe, pt);

    const double detJ = std::abs(mapping.det_jacobian(pt));

    const double weight = quad_weights.at(q) * detJ;

    for (int i = 0; i < np; i++) {
      for (int j = 0; j < nv; j++) {
        B(i, j) += weight * velocity_phys_grads.at(j).x() * pressure_bfs.at(i);
        B(i, j + nv) +=
            weight * velocity_phys_grads.at(j).y() * pressure_bfs.at(i);
      }
    }
  }

  return B;
}

SparseMatrix asm_divergence_matrix(const Mesh& mesh,
                                   const FE& velocity_fe,
                                   const FE& pressure_fe,
                                   const DOFHandler& velocity_dofh,
                                   const DOFHandler& pressure_dofh) {
  const std::size_t local_nv =
      static_cast<std::size_t>(velocity_fe.get_ndofs());
  const std::size_t local_NV = 2 * local_nv;

  const std::size_t local_np =
      static_cast<std::size_t>(pressure_fe.get_ndofs());

  const std::size_t nv = velocity_dofh.get_global_ndofs();
  const std::size_t NV = 2 * nv;
  const std::size_t np = pressure_dofh.get_global_ndofs();

  const std::size_t entries_per_element = local_NV * local_np;

  std::vector<Eigen::Triplet<double>> triplets;

  triplets.reserve(mesh.elements.size() * entries_per_element);

  /* Determine the geometric element's type from the mesh elements. This assumes
  that:
  - All computational triangular elements are the same type ( for example
  Triangle3)
  */
  nsfem::mesh::ElementType el_type{};

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (is_triangle_type(element.type)) {
      el_type = element.type;
      break;
    }
  }

  const auto fe_geo = FE::build_geo_type(el_type);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto el_nodes = get_element_nodes(element, mesh);

    const auto el_vel_dofs = velocity_dofh.get_element_dof_indices(e);
    const auto el_pres_dofs = pressure_dofh.get_element_dof_indices(e);

    const FEMap2D mapping(element, el_nodes, *fe_geo);

    const MatrixXd B =
        gen_local_divergence_matr(mapping, velocity_fe, pressure_fe);

    // precompute global DOF mapping for this element
    std::vector<Eigen::Index> global_vel_dofs;
    global_vel_dofs.reserve(local_NV);

    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index global_dof = static_cast<Eigen::Index>(
          component_major_global_dof(i, local_nv, nv, el_vel_dofs));

      global_vel_dofs.push_back(global_dof);
    }

    for (std::size_t i = 0; i < local_np; i++) {
      const Eigen::Index I = static_cast<Eigen::Index>(el_pres_dofs.at(i));

      for (std::size_t j = 0; j < local_NV; j++) {
        const double value = B(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J = global_vel_dofs.at(j);

        triplets.emplace_back(I, J, value);
      }
    }
  }

  SparseMatrix BB(np, NV);

  BB.setFromTriplets(triplets.begin(), triplets.end());
  BB.makeCompressed();

  return BB;
}

}  // namespace nsfem::assembly
