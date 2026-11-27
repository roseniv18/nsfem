#include "assemble.h"

namespace nsfem::assembly {
// Generate the global block mass matrix MM = [[M 0] [0 M]]
SparseMatrix build_block_diagonal_matrix(const SparseMatrix& M) {
  const Eigen::Index n = M.rows();

  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(2 * M.nonZeros());

  for (int k = 0; k < M.outerSize(); k++) {
    for (SparseMatrix::InnerIterator it(M, k); it; ++it) {
      triplets.emplace_back(it.row(), it.col(), it.value());
      triplets.emplace_back(it.row() + n, it.col() + n, it.value());
    }
  }

  SparseMatrix MM(2 * n, 2 * n);
  MM.setFromTriplets(triplets.begin(), triplets.end());
  MM.makeCompressed();

  return MM;
}
}  // namespace nsfem::assembly
