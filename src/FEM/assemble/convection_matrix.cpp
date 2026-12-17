
#include "assemble.h"

#include <stdexcept>
#include <utility>

namespace nsfem::assembly {

MatrixXd gen_local_convection_matr(
    const std::vector<std::vector<double>>& bf_values,
    const ElementData& element_data,
    const VectorXd& ux_local,
    const VectorXd& uy_local) {
  const Eigen::Index local_nv = ux_local.size();

  if (uy_local.size() != local_nv)
    throw std::invalid_argument(
        "Local velocity coefficient dimensions do not match DOF count!");

  MatrixXd C = MatrixXd::Zero(2 * local_nv, 2 * local_nv);

  for (std::size_t q = 0; q < element_data.mapping_data.size(); q++) {
    const auto& bfs = bf_values[q];

    const auto& mapping_data = element_data.mapping_data[q];

    const auto& phys_grads = mapping_data.phys_grads;

    const double weight = mapping_data.weight;

    double u_h_x = 0.0;
    double u_h_y = 0.0;

    for (Eigen::Index a = 0; a < local_nv; a++) {
      u_h_x += ux_local(a) * bfs[static_cast<std::size_t>(a)];
      u_h_y += uy_local(a) * bfs[static_cast<std::size_t>(a)];
    }

    for (Eigen::Index j = 0; j < local_nv; j++) {
      const double adv = u_h_x * phys_grads[static_cast<std::size_t>(j)].x() +
                         u_h_y * phys_grads[static_cast<std::size_t>(j)].y();

      for (Eigen::Index i = 0; i < local_nv; i++) {
        const double contribution =
            weight * adv * bfs[static_cast<std::size_t>(i)];

        C(i, j) += contribution;
        C(i + local_nv, j + local_nv) += contribution;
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

  const auto bf_values = precompute_basis(fe, quad_nodes);

  nsfem::mesh::ElementType el_type{};

  bool found_triangle = false;

  for (const Element& element : mesh.elements) {
    if (is_triangle_type(element.type)) {
      el_type = element.type;
      found_triangle = true;
      break;
    }
  }

  if (!found_triangle)
    throw std::runtime_error("No triangular elements found in mesh!");

  const auto fe_geo = FE::build_geo_type(el_type);

  const auto element_cache =
      precompute_mapping(mesh, fe, *fe_geo, dofh, quad_nodes, quad_weights);

  std::vector<Eigen::Triplet<double>> triplets;

  const std::size_t entries_per_element = 2 * local_nv * local_nv;

  triplets.reserve(element_cache.size() * entries_per_element);

  // Local velocity vectors
  VectorXd ux_local(local_nv);
  VectorXd uy_local(local_nv);

  for (const auto& element_data : element_cache) {
    for (std::size_t a = 0; a < local_nv; a++) {
      const Eigen::Index I =
          static_cast<Eigen::Index>(element_data.global_dofs[a]);

      ux_local(a) = ux(I);
      uy_local(a) = uy(I);
    }

    const MatrixXd C =
        gen_local_convection_matr(bf_values, element_data, ux_local, uy_local);

    for (std::size_t i = 0; i < local_NV; i++) {
      const Eigen::Index I =
          static_cast<Eigen::Index>(component_major_global_dof(
              i, local_nv, nv, element_data.global_dofs));

      for (std::size_t j = 0; j < local_NV; j++) {
        const double value = C(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J =
            static_cast<Eigen::Index>(component_major_global_dof(
                j, local_nv, nv, element_data.global_dofs));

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
