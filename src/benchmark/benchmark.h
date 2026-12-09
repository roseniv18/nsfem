#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <iostream>

#include "mesh/mesh.h"

namespace nsfem::benchmark {
class Benchmark {
 public:
  void print_mesh_info(const nsfem::mesh::Mesh& mesh,
                       const std::size_t nv,
                       const std::size_t np);
};
}  // namespace nsfem::benchmark

#endif
