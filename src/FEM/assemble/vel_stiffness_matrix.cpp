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

    // ref grad -> phys grad
    std::vector<Eigen::Vector2d> phys_grads =
        mapping.gen_local_phys_grads(fe, pt);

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

SparseMatrix asm_velocity_stiffness_matrix(const Mesh& mesh,
                                           const FE& fe,
                                           const double viscosity,
                                           const DOFHandler& dofh) {
  const std::size_t local_nv = static_cast<std::size_t>(fe.get_ndofs());
  //   total DOFs = n DOFs * 2 (components)
  const std::size_t local_NV = 2 * local_nv;
  const std::size_t nv = dofh.get_global_ndofs();
  const std::size_t NV = 2 * nv;

  std::vector<Eigen::Triplet<double>> triplets;

  const std::size_t entries_per_element = local_NV * local_NV;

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

    const auto el_vel_dofs = dofh.get_element_dof_indices(e);

    const FEMap2D mapping(element, el_nodes, *fe_geo);

    const MatrixXd K =
        gen_local_velocity_stiffness_matr(mapping, fe, viscosity);

    // precompute global DOF mapping for this element
    std::vector<Eigen::Index> global_dofs;
    global_dofs.reserve(local_NV);

    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index global_dof = static_cast<Eigen::Index>(
          component_major_global_dof(i, local_nv, nv, el_vel_dofs));

      global_dofs.push_back(global_dof);
    }

    // Assemble velocity stiffness block
    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index I = global_dofs.at(i);

      for (std::size_t j = 0; j < local_NV; j++) {
        const double value = K(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J = global_dofs.at(j);

        triplets.emplace_back(I, J, value);
      }
    }
  }

  SparseMatrix KK(NV, NV);

  KK.setFromTriplets(triplets.begin(), triplets.end());
  KK.makeCompressed();

  return KK;
}

}  // namespace nsfem::assembly
