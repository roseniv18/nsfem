#include "assemble.h"

namespace nsfem::assembly {

// generate local mass matrix
MatrixXd gen_local_mass_matr(const FEMap2D& mapping, const FE& element) {
  const int ndofs = element.get_ndofs();

  MatrixXd lm_matrix = MatrixXd::Zero(ndofs, ndofs);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const double detJ = std::abs(mapping.det_jacobian(pt));

    const auto bfs = element.evaluate_bfs(pt);

    for (int i = 0; i < ndofs; i++) {
      for (int j = 0; j < ndofs; j++) {
        lm_matrix(i, j) += detJ * quad_weights.at(q) * bfs.at(i) * bfs.at(j);
      }
    }
  }

  return lm_matrix;
}

// assemble global mass matrix
SparseMatrix asm_mass_matrix(const Mesh& mesh,
                             const FE& fe,
                             const DOFHandler& dofh) {
  const std::size_t global_ndofs = dofh.get_global_ndofs();
  const int local_ndofs = fe.get_ndofs();

  const Eigen::Index n = static_cast<Eigen::Index>(global_ndofs);

  std::vector<Eigen::Triplet<double>> triplets;

  //   Each triangle contributes at most ndofs*ndofs entries (9 for linear P1)

  triplets.reserve(mesh.elements.size() * local_ndofs * local_ndofs);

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
    const auto el_dofs = dofh.get_element_dof_indices(e);
    const FEMap2D tr_element(element, el_nodes, *fe_geo);

    const MatrixXd local_mass_matrix = gen_local_mass_matr(tr_element, fe);

    for (std::size_t i = 0; i < el_dofs.size(); i++) {
      for (std::size_t j = 0; j < el_dofs.size(); j++) {
        const std::size_t I = el_dofs.at(i);
        const std::size_t J = el_dofs.at(j);

        triplets.emplace_back(static_cast<Eigen::Index>(I),
                              static_cast<Eigen::Index>(J),
                              local_mass_matrix(i, j));
      }
    }
  }

  SparseMatrix global_mass_matrix(static_cast<Eigen::Index>(n),
                                  static_cast<Eigen::Index>(n));

  // setFromTriplets handles duplicate entries by summing them
  // this is exactly what FEM requires
  global_mass_matrix.setFromTriplets(triplets.begin(), triplets.end());

  // store in compressed memory format
  global_mass_matrix.makeCompressed();

  return global_mass_matrix;
}

}  // namespace nsfem::assembly
