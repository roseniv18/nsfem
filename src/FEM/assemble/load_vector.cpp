#include "assemble.h"

namespace nsfem::assembly {

// generate local load vector
VectorXd gen_local_vec(const FEMap2D& mapping,
                       STFunction func,
                       const FE& element,
                       double t) {
  const int n_dofs = element.get_ndofs();

  VectorXd lv = VectorXd::Zero(n_dofs);

  std::vector<std::vector<double>> bfs = element.bfs_at_quad(quad_nodes);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    auto phys_point = mapping.physical_point(pt);

    const double detJ = std::abs(mapping.det_jacobian(pt));
    double f_val = func(phys_point.x, phys_point.y, t);

    for (int i = 0; i < n_dofs; i++) {
      lv(i) += detJ * quad_weights.at(q) * bfs.at(i).at(q) * f_val;
    }
  }

  return lv;
}

// assemble global load vector
VectorXd asm_global_vec(const Mesh& mesh,
                        const FE& fe,
                        const DOFHandler& dofh,
                        STFunction func,
                        double t) {
  const std::size_t global_ndofs = dofh.get_global_ndofs();

  VectorXd gl_vector = VectorXd::Zero(global_ndofs);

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
    const FEMap2D mapping(element, el_nodes, *fe_geo);

    VectorXd lv = gen_local_vec(mapping, func, fe, t);

    for (std::size_t i = 0; i < el_dofs.size(); ++i) {
      const std::size_t I = el_dofs.at(i);

      gl_vector(I) += lv(i);
    }
  }

  return gl_vector;
}

VectorXd asm_velocity_load_vector(const Mesh& mesh,
                                  const FE& velocity_fe,
                                  const DOFHandler& velocity_dofh,
                                  VecFunction forcing,
                                  double t) {
  const Eigen::Index nv =
      static_cast<Eigen::Index>(velocity_dofh.get_global_ndofs());

  return VectorXd::Zero(2 * nv);
}
}  // namespace nsfem::assembly
