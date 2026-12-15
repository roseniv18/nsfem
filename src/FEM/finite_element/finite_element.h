#ifndef FINITE_ELEMENT_H
#define FINITE_ELEMENT_H

#include <array>
#include <map>
#include <memory>
#include <vector>
#include "FEM/finite_element/dof.h"
#include "FEM/mapping/ref_node.h"

// forward declaration
namespace nsfem::mesh {
class Element;
enum class ElementType;
}  // namespace nsfem::mesh

namespace nsfem::fem {
using nsfem::fem::DOFLoc;

enum class FEType { P1, P1b, P2 };

using FE_PAIRS = std::map<std::string, std::array<FEType, 2>>;
const FE_PAIRS pairs = {{"P2P1", {FEType::P2, FEType::P1}},
                        {"P1bP1", {FEType::P1b, FEType::P1}}};

/**
 * An abstraction class (interface) for a finite element object
 * Note that the functions are pure virtual (=0)
 * Represents a reference element (2D simplex / triangle) ((0,0), (1,0), (0,1))
 */
class FE {
 public:
  /* This prevents undefined behaviour (and ultimately memory leaks) when
   * attempting to delete objects of type P1_FE, P2_FE via the base pointer *FE.
   * Examples throughout the code are found in the local matrix assembly
   * functions. */
  virtual ~FE() = default;

  // Type of finite element
  FEType type;
  // Build finite element object of given type
  static std::unique_ptr<FE> build_fe_type(const FEType type);
  // Create a geometry element
  static std::unique_ptr<FE> build_geo_type(
      const nsfem::mesh::ElementType& type);
  //  Get ref nodes
  virtual std::vector<RefNode> get_ref_nodes() const = 0;
  //   Get DOFs
  virtual std::vector<DOF> get_dofs() const = 0;
  // Get the number of degrees of freedom
  virtual int get_ndofs() const = 0;
  // Get the order of the finite element
  virtual int get_order() const = 0;
  // Evaluate basis (shape) functions at given reference point
  virtual std::vector<double> evaluate_bfs(const RefNode& pt) const = 0;
  // Evaluate the gradients of the basis (shape) functions at given reference
  // point
  virtual std::vector<std::vector<double>> evaluate_grad_bfs(
      const RefNode& pt) const = 0;
  // Evaluate basis (shape) functions at list of quadrature nodes
  virtual std::vector<std::vector<double>> bfs_at_quad(
      const std::vector<RefNode>& quad_nodes) const = 0;

  //   Check if element has edge DOFs
  virtual bool has_edge_dofs() const = 0;
  //   Number of DOFs per edge
  virtual std::size_t n_edge_dofs() const = 0;

  // Check if element has interior DOFs
  virtual bool has_interior_dofs() const = 0;
  //   Number of DOFs in interior
  virtual std::size_t n_interior_dofs() const = 0;
};
}  // namespace nsfem::fem

#endif
