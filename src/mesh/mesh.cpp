
#include "mesh/mesh.h"

#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"

namespace nsfem::mesh {
void create_unit_square_mesh(const double h,
                             const int element_order,
                             const std::string& filename) {
  if (h <= 0.0)
    throw std::invalid_argument(
        "Cannot initialize mesh with non-positive step size!");

  if (element_order < 1 || element_order > 2)
    throw std::invalid_argument(
        "Please specify a correct element order (1, 2, 3) for the mesh!");

  gmsh::model::add("unit_square");

  // points
  const int p1 = gmsh::model::geo::addPoint(0.0, 0.0, 0.0, h, 1);
  const int p2 = gmsh::model::geo::addPoint(1.0, 0.0, 0.0, h, 2);
  const int p3 = gmsh::model::geo::addPoint(1.0, 1.0, 0.0, h, 3);
  const int p4 = gmsh::model::geo::addPoint(0.0, 1.0, 0.0, h, 4);

  // lines
  const int bottom = gmsh::model::geo::addLine(p1, p2, 1);
  const int right = gmsh::model::geo::addLine(p2, p3, 2);
  const int top = gmsh::model::geo::addLine(p3, p4, 3);
  const int left = gmsh::model::geo::addLine(p4, p1, 4);

  // surface
  const int loop =
      gmsh::model::geo::addCurveLoop({bottom, right, top, left}, 1);
  const int surface = gmsh::model::geo::addPlaneSurface({loop}, 1);

  gmsh::model::geo::synchronize();

  // physical groups
  gmsh::model::addPhysicalGroup(1, {bottom}, -1, "Bottom");
  gmsh::model::addPhysicalGroup(1, {right}, -1, "Right");
  gmsh::model::addPhysicalGroup(1, {top}, -1, "Top");
  gmsh::model::addPhysicalGroup(1, {left}, -1, "Left");
  gmsh::model::addPhysicalGroup(1, {bottom, right, top, left}, -1, "Dirichlet");
  gmsh::model::addPhysicalGroup(2, {surface}, -1, "Domain");

  // mesh options
  gmsh::option::setNumber("Mesh.ElementOrder", element_order);

  if (element_order > 1)
    gmsh::option::setNumber("Mesh.HighOrderOptimize", 2);

  gmsh::model::mesh::generate(2);

  gmsh::write(filename);
}

void create_dfg_mesh(const double h,
                     const int element_order,
                     const std::string& filename) {
  if (h <= 0.0)
    throw std::invalid_argument(
        "Cannot initialize mesh with non-positive step size!");

  if (element_order < 1 || element_order > 2)
    throw std::invalid_argument(
        "Please specify a correct element order (1, 2, 3) for the mesh!");

  // set DFG geometry constants
  constexpr double L = 2.2;
  constexpr double H = 0.41;
  constexpr double xc = 0.2;
  constexpr double yc = 0.2;
  constexpr double R = 0.05;

  gmsh::model::add("dfg_mesh");

  // points
  const int p1 = gmsh::model::geo::addPoint(0.0, 0.0, 0.0, h, 1);
  const int p2 = gmsh::model::geo::addPoint(L, 0.0, 0.0, h, 2);
  const int p3 = gmsh::model::geo::addPoint(L, H, 0.0, h, 3);
  const int p4 = gmsh::model::geo::addPoint(0.0, H, 0.0, h, 4);

  // lines
  const int bottom = gmsh::model::geo::addLine(p1, p2, 1);
  const int right = gmsh::model::geo::addLine(p2, p3, 2);
  const int top = gmsh::model::geo::addLine(p3, p4, 3);
  const int left = gmsh::model::geo::addLine(p4, p1, 4);

  // outer loop
  const int loop =
      gmsh::model::geo::addCurveLoop({bottom, right, top, left}, 1);

  // cylinder
  const int p5 = gmsh::model::geo::addPoint(xc, yc, 0.0, h, 5);
  const int p6 = gmsh::model::geo::addPoint(xc - R, yc, 0, h, 6);
  const int p7 = gmsh::model::geo::addPoint(xc, yc - R, 0, h, 7);
  const int p8 = gmsh::model::geo::addPoint(xc + R, yc, 0, h, 8);
  const int p9 = gmsh::model::geo::addPoint(xc, yc + R, 0, h, 9);

  const int c1 = gmsh::model::geo::addCircleArc(p6, p5, p7, 5);
  const int c2 = gmsh::model::geo::addCircleArc(p7, p5, p8, 6);
  const int c3 = gmsh::model::geo::addCircleArc(p8, p5, p9, 7);
  const int c4 = gmsh::model::geo::addCircleArc(p9, p5, p6, 8);

  const int inner_loop =
      gmsh::model::geo::addCurveLoop({-c4, -c3, -c2, -c1}, 2);

  // fluid domain
  const int surface = gmsh::model::geo::addPlaneSurface({loop, inner_loop}, 1);

  gmsh::model::geo::synchronize();

  // physical groups
  gmsh::model::addPhysicalGroup(1, {bottom, top}, 101, "Walls");
  gmsh::model::addPhysicalGroup(1, {right}, 102, "Outlet");
  gmsh::model::addPhysicalGroup(1, {left}, 103, "Inlet");
  gmsh::model::addPhysicalGroup(1, {c1, c2, c3, c4}, 104, "Cylinder");
  gmsh::model::addPhysicalGroup(2, {surface}, 201, "Domain");

  // mesh options
  gmsh::option::setNumber("Mesh.ElementOrder", element_order);

  if (element_order > 1)
    gmsh::option::setNumber("Mesh.HighOrderOptimize", 2);

  gmsh::model::mesh::generate(2);

  gmsh::write(filename);
}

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
