#include "helpers/helpers.h"

std::string strip_quotes(std::string& str) {
  if (str.size() >= 2 && str.front() == '"' && str.back() == '"') {
    return str.substr(1, str.size() - 2);
  }

  return str;
}

Mesh make_unit_square_mesh(int n) {
  Mesh mesh{};

  /*
      Unit square divided into n x n cells.

      Each square cell is split into two triangles:

      (i,j+1) ---- (i+1,j+1)
         |       / |
         |     /   |
         |   /     |
         | /       |
      (i,j) ---- (i+1,j)

      Triangles are oriented counter-clockwise,
      => det(J) > 0.
  */

  // ------------------------------------------------------------
  // Nodes
  // ------------------------------------------------------------

  const int nodes_per_row = n + 1;

  mesh.nodes.reserve(nodes_per_row * nodes_per_row);

  for (int j = 0; j <= n; ++j) {
    for (int i = 0; i <= n; ++i) {
      const double x = static_cast<double>(i) / static_cast<double>(n);

      const double y = static_cast<double>(j) / static_cast<double>(n);

      const int tag = j * nodes_per_row + i + 1;

      mesh.nodes.push_back(Node{tag, x, y, 0.0});
    }
  }

  // ------------------------------------------------------------
  // Physical group used for Dirichlet boundary
  // ------------------------------------------------------------

  constexpr int LINE_DIM{1};

  mesh.physical_groups[{LINE_DIM, 1}] = "Dirichlet";

  // ------------------------------------------------------------
  // Helper for converting (i,j) -> node index
  // ------------------------------------------------------------

  auto node_index = [nodes_per_row](int i, int j) {
    return static_cast<std::size_t>(j * nodes_per_row + i);
  };

  // ------------------------------------------------------------
  // Triangle elements
  // ------------------------------------------------------------

  int element_tag = 1;

  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const std::size_t bl = node_index(i, j);
      const std::size_t br = node_index(i + 1, j);
      const std::size_t tr = node_index(i + 1, j + 1);
      const std::size_t tl = node_index(i, j + 1);

      // Lower-right triangle
      mesh.elements.push_back(Element{.dim = 2,
                                      .element_tag = element_tag++,
                                      .type = ElementType::Triangle3,
                                      .physical_tags = {},
                                      .node_ids = {bl, br, tr},
                                      .edge_ids = {}});

      // Upper-left triangle
      mesh.elements.push_back(Element{.dim = 2,
                                      .element_tag = element_tag++,
                                      .type = ElementType::Triangle3,
                                      .physical_tags = {},
                                      .node_ids = {bl, tr, tl},
                                      .edge_ids = {}});
    }
  }

  // ------------------------------------------------------------
  // Boundary Line2 elements
  // ------------------------------------------------------------

  auto add_boundary_edge = [&](std::size_t a, std::size_t b) {
    mesh.elements.push_back(Element{.dim = 1,
                                    .element_tag = element_tag++,
                                    .type = ElementType::Line2,
                                    .physical_tags = {1},
                                    .node_ids = {a, b},
                                    .edge_ids = {}});
  };

  // Bottom
  for (int i = 0; i < n; ++i) {
    add_boundary_edge(node_index(i, 0), node_index(i + 1, 0));
  }

  // Right
  for (int j = 0; j < n; ++j) {
    add_boundary_edge(node_index(n, j), node_index(n, j + 1));
  }

  // Top
  for (int i = 0; i < n; ++i) {
    add_boundary_edge(node_index(i, n), node_index(i + 1, n));
  }

  // Left
  for (int j = 0; j < n; ++j) {
    add_boundary_edge(node_index(0, j), node_index(0, j + 1));
  }

  // build unique edges and element to edge mappings
  build_unique_edges_list(mesh);

  return mesh;
}

/**
 * Creates a mesh consisting of 2 triangles with a shared edge:
 * Nodes:
 * 0 = (0, 0)
 * 1 = (1, 0)
 * 2 = (0, 1)
 * 3 = (1, 1)
 *
 * Triangle 1 = (0, 1, 2)
 * Triangle 2 = (1, 3, 2)
 *
 * This gives:
 * 4 vertices
 * 5 unique edges
 * For P1: 4 DOFs
 * For P2: 9 DOFs
 */
Mesh make_two_triangle_mesh() {
  Mesh mesh{};

  const std::vector<Node> nodes = {{0, 0.0, 0.0, 0.0},
                                   {1, 1.0, 0.0, 0.0},
                                   {2, 0.0, 1.0, 0.0},
                                   {3, 1.0, 1.0, 0.0}};

  const Element triangle_1{.dim = 2,
                           .element_tag = 1,
                           .type = ElementType::Triangle3,
                           .physical_tags = {},
                           .node_ids = {0, 1, 2},
                           .edge_ids = {}};

  const Element triangle_2{.dim = 2,
                           .element_tag = 1,
                           .type = ElementType::Triangle3,
                           .physical_tags = {},
                           .node_ids = {1, 2, 3},
                           .edge_ids = {}};

  mesh.nodes = nodes;
  mesh.elements.push_back(triangle_1);
  mesh.elements.push_back(triangle_2);

  // build unique edges and element to edge mappings
  build_unique_edges_list(mesh);

  return mesh;
}

// scalar function
VectorXd interpolate_at_dofs(const Mesh& mesh,
                             const FE& fe,
                             const DOFHandler& dofh,
                             const STFunction& func,
                             double t) {
  const auto ndofs = dofh.get_global_ndofs();
  const auto ref_nodes = fe.get_ref_nodes();

  VectorXd values = VectorXd::Zero(ndofs);

  std::vector<bool> assigned(ndofs, false);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle(element))
      continue;

    const auto element_nodes = get_element_nodes(element, mesh);
    const auto element_global_dofs = dofh.get_element_dof_indices(e);

    const auto geometry_fe = FE::build_geo_type(element.type);

    FEMap2D mapping(element, element_nodes, *geometry_fe);

    for (std::size_t i = 0; i < element_global_dofs.size(); i++) {
      const auto element_global_dof = element_global_dofs.at(i);

      if (assigned.at(element_global_dof))
        continue;

      const RefNode& ref_point = ref_nodes.at(i);
      const auto phys_point = mapping.physical_point(ref_point);

      values(element_global_dof) = func(phys_point.x, phys_point.y, t);
      assigned.at(element_global_dof) = true;
    }
  }

  return values;
}

// 2D vector function
VectorXd interpolate_at_dofs(const Mesh& mesh,
                             const FE& fe,
                             const DOFHandler& dofh,
                             const VecFunction& func,
                             double t) {
  const auto ndofs = dofh.get_global_ndofs();
  const auto ref_nodes = fe.get_ref_nodes();

  VectorXd values = VectorXd::Zero(2 * ndofs);

  std::vector<bool> assigned(2 * ndofs, false);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle(element))
      continue;

    const auto element_nodes = get_element_nodes(element, mesh);
    const auto element_global_dofs = dofh.get_element_dof_indices(e);

    const auto geometry_fe = FE::build_geo_type(element.type);

    FEMap2D mapping(element, element_nodes, *geometry_fe);

    for (std::size_t i = 0; i < element_global_dofs.size(); i++) {
      const auto element_global_dof = element_global_dofs.at(i);

      if (assigned.at(element_global_dof))
        continue;

      const RefNode& ref_point = ref_nodes.at(i);
      const auto phys_point = mapping.physical_point(ref_point);

      values(element_global_dof) = func(phys_point.x, phys_point.y, t).x();
      values(element_global_dof + ndofs) =
          func(phys_point.x, phys_point.y, t).y();

      assigned.at(element_global_dof) = true;
      assigned.at(element_global_dof + ndofs) = true;
    }
  }

  return values;
}

/**
 * Interpolate (compute given function) only at DOFs that belong to a specific
 * set of physical groups. This is determined by the mask. (see the function
 * get_physical_group_dofs in mesh.cpp). All other DOFs are set to default
 * values of 0
 */
VectorXd interpolate_at_dofs(const Mesh& mesh,
                             const FE& fe,
                             const DOFHandler& dofh,
                             const VecFunction& func,
                             const std::vector<bool>& mask,
                             double t) {
  const auto ndofs = dofh.get_global_ndofs();
  const auto ref_nodes = fe.get_ref_nodes();

  if (mask.size() != ndofs)
    throw std::invalid_argument(
        "Mask size is not equal to ndofs! (interpolate_at_dofs)");

  VectorXd values = VectorXd::Zero(2 * ndofs);

  std::vector<bool> assigned(2 * ndofs, false);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle(element))
      continue;

    const auto element_nodes = get_element_nodes(element, mesh);
    const auto element_global_dofs = dofh.get_element_dof_indices(e);

    const auto geometry_fe = FE::build_geo_type(element.type);

    FEMap2D mapping(element, element_nodes, *geometry_fe);

    for (std::size_t i = 0; i < element_global_dofs.size(); i++) {
      const auto element_global_dof = element_global_dofs.at(i);

      if (assigned.at(element_global_dof) || !mask.at(element_global_dof))
        continue;

      const RefNode& ref_point = ref_nodes.at(i);
      const auto phys_point = mapping.physical_point(ref_point);

      values(element_global_dof) = func(phys_point.x, phys_point.y, t).x();
      values(element_global_dof + ndofs) =
          func(phys_point.x, phys_point.y, t).y();

      assigned.at(element_global_dof) = true;
      assigned.at(element_global_dof + ndofs) = true;
    }
  }

  return values;
}

double value_at_vertex(const Mesh& mesh,
                       const DOFHandler& dofh,
                       const Eigen::VectorXd& vector,
                       double x,
                       double y) {
  constexpr double tol = 1e-10;

  for (std::size_t node_id = 0; node_id < mesh.nodes.size(); node_id++) {
    const auto& node = mesh.nodes.at(node_id);

    if (std::abs(node.x - x) < tol && std::abs(node.y - y) < tol) {
      const std::size_t dof = dofh.get_vertex_dof_index(node_id);

      return vector(static_cast<Eigen::Index>(dof));
    }
  }

  throw std::runtime_error("Measurement point is not a mesh vertex!");
}
