#include "P1b_element.h"

namespace nsfem::fem {
P1b_FE::P1b_FE()
    : dofs({{0, DOFLoc::Vertex, 0},
            {1, DOFLoc::Vertex, 1},
            {2, DOFLoc::Vertex, 2},
            {3, DOFLoc::Interior, 0}}) {
  type = FEType::P1b;
  //   ? Order should match with basis functions' ordering
  ref_nodes = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0 / 3.0, 1.0 / 3.0}};
}

std::vector<DOF> P1b_FE::get_dofs() const {
  return dofs;
}

int P1b_FE::get_ndofs() const {
  return dofs.size();
}

int P1b_FE::get_order() const {
  return 3;
}

std::vector<RefNode> P1b_FE::get_ref_nodes() const {
  return ref_nodes;
}

std::vector<double> P1b_FE::evaluate_bfs(const RefNode& pt) const {
  std::vector<double> bfs(4);
  const double xi = pt.xi;
  const double eta = pt.eta;

  //   normalized bubble function
  const double bubble = 27.0 * xi * eta * (1.0 - xi - eta);

  bfs[0] = 1.0 - xi - eta - bubble / 3.0;
  bfs[1] = xi - bubble / 3.0;
  bfs[2] = eta - bubble / 3.0;
  bfs[3] = bubble;
  return bfs;
}

std::vector<std::vector<double>> P1b_FE::evaluate_grad_bfs(
    const RefNode& pt) const {
  std::vector<std::vector<double>> grad_bfs(4, std::vector<double>(2));
  const double xi = pt.xi;
  const double eta = pt.eta;

  const double grad_bubble_xi = -27.0 * eta * (2.0 * xi + eta - 1.0);
  const double grad_bubble_eta = -27.0 * xi * (2.0 * eta + xi - 1.0);

  grad_bfs[0][0] = -1.0 - grad_bubble_xi / 3.0;
  grad_bfs[0][1] = -1.0 - grad_bubble_eta / 3.0;
  grad_bfs[1][0] = 1.0 - grad_bubble_xi / 3.0;
  grad_bfs[1][1] = -grad_bubble_eta / 3.0;
  grad_bfs[2][0] = -grad_bubble_xi / 3.0;
  grad_bfs[2][1] = 1.0 - grad_bubble_eta / 3.0;
  grad_bfs[3][0] = grad_bubble_xi;
  grad_bfs[3][1] = grad_bubble_eta;
  return grad_bfs;
}

// basis functions evaluated at quadrature points
// returns quad_val[i][j] = phi_i(x_j)
std::vector<std::vector<double>> P1b_FE::bfs_at_quad(
    const std::vector<RefNode>& quad_nodes) const {
  const int n_dofs = get_ndofs();
  const std::size_t n_quads = quad_nodes.size();

  // matrix with dimensions n_dofs x n_quads
  std::vector<std::vector<double>> vals(n_dofs, std::vector<double>(n_quads));

  for (int i = 0; i < n_dofs; i++) {
    for (std::size_t j = 0; j < n_quads; j++) {
      const RefNode& pt = quad_nodes.at(j);

      std::vector<double> bfs = evaluate_bfs(pt);

      vals.at(i).at(j) = bfs.at(i);
    }
  }

  return vals;
}

bool P1b_FE::has_edge_dofs() const {
  return false;
}

std::size_t P1b_FE::n_edge_dofs() const {
  return 0;
}

bool P1b_FE::has_interior_dofs() const {
  return true;
}

std::size_t P1b_FE::n_interior_dofs() const {
  return 1;
}
}  // namespace nsfem::fem
