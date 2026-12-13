#ifndef P2_ELEMENT_H
#define P2_ELEMENT_H

#include <vector>
#include "FEM/finite_element/dof.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/quadrature/quadrature.h"

namespace nsfem::fem {
// Quadratic Lagrange Triangle
class P2_FE : public FE {
 public:
  P2_FE();

  int get_ndofs() const override;
  int get_order() const override;

  std::vector<DOF> get_dofs() const override;

  std::vector<RefNode> get_ref_nodes() const override;

  std::vector<double> evaluate_bfs(const RefNode& pt) const override;

  std::vector<std::vector<double>> evaluate_grad_bfs(
      const RefNode& pt) const override;

  std::vector<std::vector<double>> bfs_at_quad(
      const std::vector<RefNode>& quad_nodes) const override;

  bool has_edge_dofs() const override;
  std::size_t n_edge_dofs() const override;

  bool has_interior_dofs() const override;
  std::size_t n_interior_dofs() const override;

 private:
  std::vector<DOF> dofs;
  std::vector<RefNode> ref_nodes;
};
}  // namespace nsfem::fem

#endif
