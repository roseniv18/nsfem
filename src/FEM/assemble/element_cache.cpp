#include "element_cache.h"

namespace nsfem::assembly {

std::vector<std::vector<double>> precompute_basis(
    const nsfem::fem::FE& fe,
    const std::vector<RefNode>& quad_nodes) {
  const std::size_t local_nv = fe.get_ndofs();

  std::vector<std::vector<double>> bf_values(quad_nodes.size(),
                                             std::vector<double>(local_nv));

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const auto bfs = fe.evaluate_bfs(quad_nodes[q]);

    for (std::size_t a = 0; a < local_nv; a++) {
      bf_values[q][a] = bfs[a];
    }
  }

  return bf_values;
}

std::vector<ElementData> precompute_mapping(
    const nsfem::mesh::Mesh& mesh,
    const nsfem::fem::FE& fe,
    const nsfem::fem::FE& fe_geo,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<RefNode>& quad_nodes,
    const std::vector<double>& quad_weights) {
  std::vector<ElementData> cached_element_data;

  const std::size_t n_elements = mesh.elements.size();
  const std::size_t n_quad_points = quad_nodes.size();

  cached_element_data.reserve(n_elements);

  for (std::size_t e = 0; e < n_elements; e++) {
    const nsfem::mesh::Element& element = mesh.elements[e];

    if (!is_triangle_type(element.type))
      continue;

    const auto& el_nodes = get_element_nodes(element, mesh);
    const auto& el_dofs = dofh.get_global_dofs(e);

    const nsfem::mapping::FEMap2D mapping(element, el_nodes, fe_geo);

    ElementData element_data;

    element_data.global_dofs.assign(el_dofs.begin(), el_dofs.end());

    element_data.mapping_data.reserve(n_quad_points);

    for (std::size_t q = 0; q < n_quad_points; q++) {
      const RefNode& pt = quad_nodes[q];

      MappingData mapping_data;

      mapping_data.weight =
          std::abs(mapping.det_jacobian(pt)) * quad_weights[q];

      mapping_data.phys_grads = mapping.gen_local_phys_grads(fe, pt);

      element_data.mapping_data.push_back(std::move(mapping_data));
    }

    cached_element_data.push_back(std::move(element_data));
  }

  return cached_element_data;
}
}  // namespace nsfem::assembly
