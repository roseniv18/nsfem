#include "assemble.h"

namespace nsfem::assembly {

MatrixXd gen_local_convection_matr(const FEMap2D& mapping,
                                   const FE& velocity_fe,
                                   const VectorXd& ux_local,
                                   const VectorXd& uy_local) {
  const int local_nv = velocity_fe.get_ndofs();

  if (ux_local.size() != local_nv || uy_local.size() != local_nv)
    throw std::invalid_argument(
        "Local velocity coefficient dimensions do not match DOF count!");

  /* Pre-compute basis function values at quad points */
  std::vector<std::vector<double>> basis_values(quad_nodes.size(),
                                                std::vector<double>(local_nv));

  for (std::size_t q = 0; q < quad_nodes.size(); ++q) {
    const auto bfs = velocity_fe.evaluate_bfs(quad_nodes[q]);

    for (std::size_t a = 0; a < local_nv; ++a) {
      basis_values[q][a] = bfs[a];
    }
  }

  MatrixXd C = MatrixXd::Zero(2 * local_nv, 2 * local_nv);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes[q];

    const auto bfs = basis_values[q];

    const double detJ = std::abs(mapping.det_jacobian(pt));

    const double weight = quad_weights[q] * detJ;

    // Physical gradients' values at this quadrature point (xi, eta)
    const std::vector<Vector2d> phys_grads =
        mapping.gen_local_phys_grads(velocity_fe, pt);

    double u_h_x = 0.0;
    double u_h_y = 0.0;

    for (int a = 0; a < local_nv; a++) {
      u_h_x += ux_local(a) * bfs[a];
      u_h_y += uy_local(a) * bfs[a];
    }

    for (int j = 0; j < local_nv; j++) {
      const double adv = u_h_x * phys_grads[j].x() + u_h_y * phys_grads[j].y();
      for (int i = 0; i < local_nv; i++) {
        C(i, j) += weight * adv * bfs[i];
        C(i + local_nv, j + local_nv) += weight * adv * bfs[i];
      }
    }
  }

  return C;
}

SparseMatrix asm_convection_matrix(const Mesh& mesh,
                                   const FE& fe,
                                   const DOFHandler& dofh,
                                   const VectorXd& ux,
                                   const VectorXd& uy) {
  const std::size_t local_nv = static_cast<std::size_t>(fe.get_ndofs());
  const std::size_t local_NV = 2 * local_nv;
  const std::size_t nv = dofh.get_global_ndofs();
  const std::size_t NV = 2 * nv;

  if (static_cast<std::size_t>(ux.size()) != nv ||
      static_cast<std::size_t>(uy.size()) != nv) {
    throw std::invalid_argument(
        "Dimensions of solution vector u_h do not match DOF count!");
  }

  std::vector<Eigen::Triplet<double>> triplets;

  const std::size_t entries_per_element = 2 * local_nv * local_nv;

  triplets.reserve(mesh.elements.size() * entries_per_element);

  /* Determine the geometric element's type from the mesh elements. This assumes
  that:
  - All computational triangular elements are the same type ( for example
  Triangle3)
  */
  nsfem::mesh::ElementType el_type{};

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements[e];

    if (is_triangle_type(element.type)) {
      el_type = element.type;
      break;
    }
  }
  const auto fe_geo = FE::build_geo_type(el_type);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements[e];

    if (!is_triangle_type(element.type))
      continue;

    const auto el_nodes = get_element_nodes(element, mesh);

    const auto el_vel_dofs = dofh.get_global_dofs(e);

    const FEMap2D mapping(element, el_nodes, *fe_geo);

    VectorXd ux_local;
    VectorXd uy_local;
    ux_local.resize(el_vel_dofs.size());
    uy_local.resize(el_vel_dofs.size());

    for (Eigen::Index i = 0; i < ux_local.size(); i++) {
      const Eigen::Index I = static_cast<Eigen::Index>(el_vel_dofs[i]);
      ux_local(i) = ux(I);
      uy_local(i) = uy(I);
    }

    // precompute global DOF mapping for this element
    std::vector<Eigen::Index> global_dofs;
    global_dofs.reserve(local_NV);

    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index global_dof = static_cast<Eigen::Index>(
          component_major_global_dof(i, local_nv, nv, el_vel_dofs));

      global_dofs.push_back(global_dof);
    }

    const MatrixXd C =
        gen_local_convection_matr(mapping, fe, ux_local, uy_local);

    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index I = global_dofs[i];

      for (std::size_t j = 0; j < local_NV; j++) {
        const double value = C(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J = global_dofs[j];

        triplets.emplace_back(I, J, value);
      }
    }
  }

  SparseMatrix CC(NV, NV);

  CC.setFromTriplets(triplets.begin(), triplets.end());
  CC.makeCompressed();

  return CC;
}

}  // namespace nsfem::assembly
