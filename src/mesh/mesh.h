#ifndef MESH_H
#define MESH_H

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gmsh.h>

#include "FEM/mapping/phys_node.h"
#include "math/function.h"

namespace nsfem::fem {
class FE;
class DOFHandler;
}  // namespace nsfem::fem

namespace nsfem::mapping {
class FEMap2D;
}

namespace nsfem::mesh {

enum class ElementType {
  Line2,
  Line3,
  Triangle3,
  Triangle6,
  Triangle9,
  Triangle10,
  Triangle12,
  Triangle15,
  Triangle21
};

struct Node {
  int tag{};
  double x{};
  double y{};
  double z{};  // msh files store z coordinate even for 2D meshes
};

struct Edge {
  std::size_t node_id_1;
  std::size_t node_id_2;

  bool operator<(const Edge& other) const {
    int min_this = std::min(node_id_1, node_id_2);
    int max_this = std::max(node_id_1, node_id_2);

    int min_other = std::min(other.node_id_1, other.node_id_2);
    int max_other = std::max(other.node_id_1, other.node_id_2);

    if (min_this != min_other)
      return min_this < min_other;

    return max_this < max_other;
  }
};

struct Element {
  int dim;
  int element_tag;
  ElementType type;
  std::vector<int> physical_tags;
  //   store the global ids of the nodes
  std::vector<std::size_t> node_ids;
  //   store the global ids of the edges
  std::vector<std::size_t> edge_ids;
};

/** Entity Physical Groups
 *
 * gmsh allows a single entity to belong to multiple physical groups.
 * Physical groups can be used to describe mathematical notions like boundary
 * conditions.
 *
 */

//   gmsh identifies physical groups by (dimension, tag)
using PhysicalGroupKey = std::pair<int, int>;

struct Mesh {
  std::vector<Node> nodes;
  std::vector<Edge> unique_edges;
  std::vector<Element> elements;
  std::vector<Element> triangle_elements;
  //   key->name map
  std::map<PhysicalGroupKey, std::string> physical_groups;
};

void create_unit_square_mesh(const double h,
                             const int element_order,
                             const std::string& filename);

void create_dfg_mesh(const double h,
                     const int element_order,
                     const std::string& filename);

double triangle_inradius(const Node& a, const Node& b, const Node& c);

double find_min_inradius(const Mesh& mesh);

// get the nodes of an element
std::vector<Node> get_element_nodes(const Element& element, const Mesh& mesh);

// get the unique edges of the mesh elements
void build_unique_edges_list(Mesh& mesh);

/**
 *  (Scalar)
 * returns a vector / mask which marks the global DOFs belonging to the given
 * set of physical groups
 */
std::vector<bool> get_physical_group_dofs(
    const Mesh& mesh,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<std::string>& groups);

/**
 *  (Vector component major ordering)
 * returns a vector / mask which marks the global DOFs belonging to the given
 * set of physical groups. X component DOFs are placed first, Y component DOFs
 * are placed second: [dof1_x dof2_x ... dofn_x dof1_y dof2_y ... dofn_y]
 */
std::vector<bool> get_physical_group_dofs_v(
    const Mesh& mesh,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<std::string>& groups);

/* Check if element belongs to specified physical group */
bool belongs_to_physical_group(const Mesh& mesh,
                               const Element& element,
                               const std::string& name);

// get values of function at dirichlet nodes
// scalar value
std::vector<double> get_dirichlet_values(const Mesh& mesh,
                                         const nsfem::fem::FE& fe,
                                         const nsfem::fem::DOFHandler& dofh,
                                         const std::vector<bool>& is_dirichlet,
                                         STFunction fn,
                                         double t);
// 2D vector value (flattened vector with component-major ordering [.. ux .. uy
// ..])
std::vector<double> get_dirichlet_values(const Mesh& mesh,
                                         const nsfem::fem::FE& fe,
                                         const nsfem::fem::DOFHandler& dofh,
                                         const std::vector<bool>& is_dirichlet,
                                         VecFunction fn,
                                         double t);

// find the geometric FE type from the mesh (used for ref->phys mapping)
// assumes all triangles in mesh are of the same type
std::unique_ptr<nsfem::fem::FE> find_fe_geo_type(const Mesh& mesh);

/**
 * Check if provided element's type is a triangular type
 */
constexpr bool is_triangle_type(const ElementType type) {
  switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
    case ElementType::Triangle9:
    case ElementType::Triangle10:
    case ElementType::Triangle12:
    case ElementType::Triangle15:
    case ElementType::Triangle21:
      return true;

    default:
      return false;
  }
}
/**
 * Check for 3 things that define a triangle:
 * - ElementType should be a Triangular element (see is_triangle_type)
 * - Element should be 2D
 */
constexpr bool is_triangle(const Element& element) {
  return is_triangle_type(element.type) && element.dim == 2;
}

/**
 * Check if provided element's type is a line type
 */
constexpr bool is_line_type(const ElementType type) {
  switch (type) {
    case ElementType::Line2:
    case ElementType::Line3:
      return true;

    default:
      return false;
  }
}

}  // namespace nsfem::mesh

#endif
