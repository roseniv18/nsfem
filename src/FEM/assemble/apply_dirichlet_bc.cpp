#include "assemble.h"

namespace nsfem::assembly {

// apply Dirichlet boundary conditions
void apply_dirichlet_bc(SparseMatrix& A,
                        VectorXd& vec,
                        const std::vector<bool>& is_dirichlet,
                        const std::vector<double>& dirichlet_vals) {
  // RHS is modified using the original matrix
  apply_dirichlet_bc_vec(A, vec, is_dirichlet, dirichlet_vals);

  // Apply BC to matrix
  apply_dirichlet_bc_matr(A, is_dirichlet);
}

void apply_dirichlet_bc_matr(SparseMatrix& A,
                             const std::vector<bool>& is_dirichlet) {
  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(A.nonZeros());

  for (int k = 0; k < A.outerSize(); k++) {
    for (SparseMatrix::InnerIterator it(A, k); it; ++it) {
      const Eigen::Index row = it.row();
      const Eigen::Index col = it.col();

      // Copy the original value unchanged, if the row and col are not
      // Dirichlet otherwise, leave row and col value of 0
      if (!is_dirichlet.at(row) && !is_dirichlet.at(col)) {
        triplets.emplace_back(row, col, it.value());
      }
    }
  }

  //   Set diagonal to 1
  for (Eigen::Index i = 0; i < A.rows(); i++) {
    if (is_dirichlet.at(i)) {
      triplets.emplace_back(i, i, 1.0);
    }
  }

  SparseMatrix A_new(A.rows(), A.cols());

  A_new.setFromTriplets(triplets.begin(), triplets.end());

  A = std::move(A_new);
}

// apply Dirichlet boundary conditions
void apply_dirichlet_bc_vec(const SparseMatrix& A,
                            VectorXd& vec,
                            const std::vector<bool>& is_dirichlet,
                            const std::vector<double>& dirichlet_vals) {
  // Default SparseMatrix storage is column-major, so loop through columns
  for (int k = 0; k < A.outerSize(); k++) {
    for (SparseMatrix::InnerIterator it(A, k); it; ++it) {
      const Eigen::Index row = it.row();
      const Eigen::Index col = it.col();

      //   b_row -= A_col,row * u_D(col)
      if (is_dirichlet.at(col) && row != col) {
        vec(row) -= it.value() * dirichlet_vals.at(col);
      }
    }
  }

  //   apply Dirichlet value
  for (Eigen::Index i = 0; i < A.rows(); i++) {
    if (is_dirichlet.at(i)) {
      vec(i) = dirichlet_vals.at(i);
    }
  }
}
}  // namespace nsfem::assembly
