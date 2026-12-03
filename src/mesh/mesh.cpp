
#include "mesh/mesh.h"

#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"

namespace nsfem::mesh {
std::vector<Node> get_element_nodes(const Element& element, const Mesh& mesh) {
  std::vector<Node> nodes{};
  nodes.reserve(element.node_ids.size());

  for (std::size_t id : element.node_ids) {
    nodes.push_back(Node{mesh.nodes.at(id)});
  }

  return nodes;
}

void build_unique_edges_list(Mesh& mesh) {
  std::map<Edge, int> edge_to_id_map;
  int edge_counter = 0;

  mesh.unique_edges.reserve(mesh.nodes.size());

  //   1 - HANDLE TRIANGLES
  for (auto& element : mesh.elements) {
    if (element.type == ElementType::Triangle3 ||
        element.type == ElementType::Triangle6) {
      element.edge_ids.resize(3);

      std::array<Edge, 3> local_edges = {
          Edge{element.node_ids.at(0), element.node_ids.at(1)},
          Edge{element.node_ids.at(1), element.node_ids.at(2)},
          Edge{element.node_ids.at(2), element.node_ids.at(0)},
      };

      for (int i = 0; i < 3; i++) {
        const Edge& edge = local_edges.at(i);

        // If new edge (unique)
        if (edge_to_id_map.find(edge) == edge_to_id_map.end()) {
          edge_to_id_map[edge] = edge_counter;
          mesh.unique_edges.push_back(edge);
          edge_counter++;
        }

        // Assign the global edge id to the element
        element.edge_ids.at(i) = edge_to_id_map[edge];
      }
    }

    // 2 - HANDLE BOUNDARY LINES
    else if (element.type == ElementType::Line2 ||
             element.type == ElementType::Line3) {
      element.edge_ids.resize(1);

      //   corner nodes are always at index 0 and index 1 for line elements in
      //   gmsh
      Edge boundary_edge{element.node_ids.at(0), element.node_ids.at(1)};

      if (edge_to_id_map.find(boundary_edge) == edge_to_id_map.end()) {
        edge_to_id_map[boundary_edge] = edge_counter;
        mesh.unique_edges.push_back(boundary_edge);
        edge_counter++;
      }

      element.edge_ids.at(0) = edge_to_id_map[boundary_edge];
    }
  }
}

/**
 *  (Scalar)
 * returns a vector / mask which marks the global DOFs belonging to the given
 * set of physical groups
 */
std::vector<bool> get_physical_group_dofs(
    const Mesh& mesh,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<std::string>& groups) {
  std::vector<bool> belongs_to_groups(dofh.get_global_ndofs(), false);

  for (const Element& element : mesh.elements) {
    if (!is_line_type(element.type))
      continue;

    bool belongs = false;

    for (const int tag : element.physical_tags) {
      const auto& element_physical_group =
          mesh.physical_groups.at({element.dim, tag});

      const auto& it =
          find(groups.begin(), groups.end(), element_physical_group);

      if (it != groups.end()) {
        belongs = true;
        break;
      }
    }

    if (!belongs)
      continue;

    //   Mark the 2 endpoint vertex DOFS
    for (std::size_t i = 0; i < 2; i++) {
      const std::size_t node_id = element.node_ids.at(i);
      const std::size_t dof = dofh.get_vertex_dof_index(node_id);

      belongs_to_groups.at(dof) = true;
    }

    // Mark edge DOFs
    const auto edge_dofs = dofh.get_edge_dof_indices(element.node_ids.at(0),
                                                     element.node_ids.at(1));

    for (const std::size_t dof : edge_dofs)
      belongs_to_groups.at(dof) = true;
  }

  return belongs_to_groups;
}

/**
 *  (Vector component major ordering)
 * returns a vector / mask which marks the global DOFs belonging to the given
 * set of physical groups. X component DOFs are placed first, Y component DOFs
 * are placed second: [dof1_x dof2_x ... dofn_x dof1_y dof2_y ... dofn_y]
 */
std::vector<bool> get_physical_group_dofs_v(
    const Mesh& mesh,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<std::string>& groups) {
  const std::size_t ndofs = dofh.get_global_ndofs();
  const std::size_t NDOFS = 2 * ndofs;

  std::vector<bool> belongs_to_groups(NDOFS, false);

  for (const Element& element : mesh.elements) {
    if (!is_line_type(element.type))
      continue;

    bool belongs = false;

    for (const int tag : element.physical_tags) {
      const auto& element_physical_group =
          mesh.physical_groups.at({element.dim, tag});

      const auto& it =
          find(groups.begin(), groups.end(), element_physical_group);

      if (it != groups.end()) {
        belongs = true;
        break;
      }
    }

    if (!belongs)
      continue;

    //   Mark the 2 endpoint vertex DOFS
    for (std::size_t i = 0; i < 2; i++) {
      const std::size_t node_id = element.node_ids.at(i);
      const std::size_t dof = dofh.get_vertex_dof_index(node_id);

      belongs_to_groups.at(dof) = true;
      belongs_to_groups.at(dof + ndofs) = true;
    }

    // Mark edge DOFs
    const auto edge_dofs = dofh.get_edge_dof_indices(element.node_ids.at(0),
                                                     element.node_ids.at(1));

    for (const std::size_t dof : edge_dofs) {
      belongs_to_groups.at(dof) = true;
      belongs_to_groups.at(dof + ndofs) = true;
    }
  }

  return belongs_to_groups;
}

/* Check if element belongs to specified physical group */
bool belongs_to_physical_group(const Mesh& mesh,
                               const Element& element,
                               const std::string& group_name) {
  for (const int tag : element.physical_tags) {
    const auto it = mesh.physical_groups.find({element.dim, tag});

    if (it != mesh.physical_groups.end() && it->second == group_name) {
      return true;
    }
  }

  return false;
}

std::vector<double> get_dirichlet_values(const Mesh& mesh,
                                         const nsfem::fem::FE& fe,
                                         const nsfem::fem::DOFHandler& dofh,
                                         const std::vector<bool>& is_dirichlet,
                                         STFunction fn,
                                         double t) {
  const std::size_t global_ndofs = dofh.get_global_ndofs();

  if (is_dirichlet.size() != global_ndofs) {
    throw std::invalid_argument(
        "Dirichlet DOF count does not match global DOF count");
  }

  std::vector<double> values(global_ndofs, 0.0);

  const auto ref_nodes = fe.get_ref_nodes();

  if (ref_nodes.size() != static_cast<std::size_t>(fe.get_ndofs())) {
    throw std::runtime_error(
        "Reference node count does not match Finite Element DOF count");
  }

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto geo_fe = nsfem::fem::FE::build_geo_type(element.type);

    const auto element_nodes = get_element_nodes(element, mesh);

    const nsfem::mapping::FEMap2D mapping(element, element_nodes, *geo_fe);

    const auto element_dofs = dofh.get_element_dof_indices(e);

    for (std::size_t i = 0; i < element_dofs.size(); i++) {
      const std::size_t global_dof = element_dofs.at(i);

      if (!is_dirichlet.at(global_dof))
        continue;

      const auto phys_point = mapping.physical_point(ref_nodes.at(i));

      values.at(global_dof) = fn(phys_point.x, phys_point.y, t);
    }
  }

  return values;
}

std::vector<double> get_dirichlet_values(const Mesh& mesh,
                                         const nsfem::fem::FE& fe,
                                         const nsfem::fem::DOFHandler& dofh,
                                         const std::vector<bool>& is_dirichlet,
                                         VecFunction fn,
                                         double t) {
  const std::size_t global_ndofs = dofh.get_global_ndofs();

  // The mask contains scalar geometric DOFs
  if (is_dirichlet.size() != global_ndofs) {
    throw std::invalid_argument(
        "Dirichlet DOF count does not match global "
        "DOF count [VECTOR]");
  }

  // Component-major: [values_x, values_y]
  std::vector<double> values(2 * global_ndofs, 0.0);

  const auto ref_nodes = fe.get_ref_nodes();

  if (ref_nodes.size() != static_cast<std::size_t>(fe.get_ndofs())) {
    throw std::runtime_error(
        "Reference node count does not match "
        "Finite Element DOF count");
  }

  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto element_nodes = get_element_nodes(element, mesh);

    const auto geo_fe = nsfem::fem::FE::build_geo_type(element.type);

    const nsfem::mapping::FEMap2D mapping(element, element_nodes, *geo_fe);

    const auto element_dofs = dofh.get_element_dof_indices(e);

    for (std::size_t i = 0; i < element_dofs.size(); ++i) {
      const std::size_t global_dof = element_dofs.at(i);

      if (!is_dirichlet.at(global_dof))
        continue;

      const auto phys_point = mapping.physical_point(ref_nodes.at(i));

      const Eigen::Vector2d value = fn(phys_point.x, phys_point.y, t);

      values.at(global_dof) = value.x();

      values.at(global_ndofs + global_dof) = value.y();
    }
  }

  return values;
}

}  // namespace nsfem::mesh
